"""Control the NexArm with a policy running behind nexarm-server. Runs on the laptop.

    uv run nexarm-client --task "put the blue block into the bowl" --fake-robot
    uv run nexarm-client --task "..." --config configs/inference.yaml --so101-mapping v1
    uv run nexarm-client --task "..." --config configs/inference.yaml --so101-mapping v1 --execute

Without --execute nothing is sent to the arm: plans are only requested, checked and logged.
--fake-robot needs no arm and no cameras; it tests the server and the tunnel end to end.
--sim SCENE.xml drives a simulated NexArm in MuJoCo instead (nexarm_sim.robot, extra [sim]).

Loop: observe -> ask the server for 32 commands -> check the plan -> send it at 30 Hz
while recording every tick -> repeat with the last 8 ticks as history. While the server is
planning, no command is sent and the arm holds its position.

Guards: every command may move a joint at most --arm-jump / --gripper-jump from the previous one.
For FLUX 3 Action (delta actions, /health policy_type flux3) --anchor-guard auto checks a plan's
first command and the pose after inference against the last sent command, because the follower
lags behind its commands (up to ~25 deg at p99 in clean_v2); Pi0.5 keeps the measured-pose checks.

RL / Queens Kiss policies (nexarm-rl-serve) on the real arm: see deploy/lab/run_queens_kiss.ps1.
--joint-limits FILE   range guard (+-range-margin deg beyond the training range; gripper not checked)
--home                drive slowly (15 deg/s) to start_pose of --joint-limits before plan 1
--scene-size WxH|native   old client's image path: scene at that size, wrist 256x256 (cv2 INTER_AREA)
--src-plan-checks     old client's full-plan check (step 10 deg / 25, chunk span 45 deg / 60)
On the real arm (--config without --sim) the camera guard and the run recording
(outputs/runs/<time>_<mode>, see nexarm-review-run) are on; --no-camera-guard / --no-record.

Use --eval-preset for reproducible live evaluations (locks prefetch_steps=0, blend_steps=0,
plan_steps=32, arm_jump=15.0, gripper_jump=30.0, defaults --config to
configs/inference_f3a_live.yaml when no robot mode is given, and requires
--so101-mapping defaulting to the bundled v1 mapping).
"""

import argparse
import math
import os
import time
from pathlib import Path

from nexarm_contract.mappings import resolve_mapping
from nexarm_contract.so101_mapping import load_so101_mapping
from nexarm_contract.wire import HISTORY, PLAN_STEPS

from . import recording
from .camera_guard import CameraGuard
from .guards import ANCHOR_STATE_ARM_LIMIT, ANCHOR_STATE_GRIPPER_LIMIT, load_joint_limits
from .homing import HOME_ARM_SPEED, HOME_GRIPPER_SPEED, home, resolve_home_pose
from .loop import SCENE_NATIVE, SRC_PLAN_CHECK_DEFAULTS, Client
from .negotiation import (
    describe_server,
    frame_mismatch,
    resolve_anchor_guard,
    resolve_image_indices,
    resolve_policy_settings,
    verify_mapping_compatibility,
)
from .robots import FakeRobot, extract_cameras, load_follower, wait_stable_state
from .run_log import build_run_header
from .transport import http_predict, probe_health, require_ready

DEFAULT_TIMEOUT = 30.0
EVAL_PRESET_CONFIG = Path("configs/inference_f3a_live.yaml")
EVAL_PRESET_MAPPING = resolve_mapping("v1")
EVAL_PRESET_VALUES = {
    "prefetch_steps": 0,
    "blend_steps": 0,
    "plan_steps": 32,
    "arm_jump": 15.0,
    "gripper_jump": 30.0,
}
PLAN_CHECK_FIELDS = tuple(SRC_PLAN_CHECK_DEFAULTS)


def parse_scene_size(text: str) -> tuple[int, int] | str:
    """``native`` or ``WxH`` (e.g. ``640x480``) -> ``"native"`` or ``(width, height)``."""
    if text.strip().lower() == SCENE_NATIVE:
        return SCENE_NATIVE
    try:
        size = tuple(int(v) for v in text.lower().split("x"))
    except ValueError:
        size = ()
    if len(size) != 2 or min(size) <= 0:
        raise argparse.ArgumentTypeError("must be WxH (e.g. 640x480) or 'native'")
    return size


def add_rl_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags of the optional RL / Queens Kiss features (all off unless given, except on the real arm
    the camera guard and the recording)."""
    parser.add_argument("--port", help="override robot.port from --config, e.g. COM10")
    parser.add_argument(
        "--scene-size",
        type=parse_scene_size,
        default=None,
        help=(
            "WxH or 'native': use the old client's image path (cv2 INTER_AREA) for both cameras, the "
            "scene at this size, the wrist at 256x256 (the 3-stage Queens Kiss server needs 640x480); "
            "default: the --resize/--no-resize path"
        ),
    )
    parser.add_argument(
        "--joint-limits",
        type=Path,
        default=None,
        help="training joint ranges (JSON: 'joints', optional 'start_pose') for the range guard and --home",
    )
    parser.add_argument(
        "--range-margin",
        type=float,
        default=5.0,
        help="degrees a plan may go beyond the training range before the run stops (default 5)",
    )
    parser.add_argument(
        "--no-range-guard", action="store_true", help="do not check plans against --joint-limits"
    )
    for field, default in SRC_PLAN_CHECK_DEFAULTS.items():
        unit = "gripper points" if "gripper" in field else "degrees"
        what = "between consecutive commands" if field.startswith("step") else "from the measured state"
        parser.add_argument(
            f"--{field.replace('_', '-')}",
            type=float,
            default=None,
            help=f"full-plan check: max {unit} {what}, 0 disables (off unless given; default {default:g})",
        )
    parser.add_argument(
        "--src-plan-checks",
        action="store_true",
        help="switch the full-plan check on with the old client's defaults for unset step/chunk limits",
    )
    parser.add_argument(
        "--home",
        action="store_true",
        help="before the first plan, drive slowly to start_pose from --joint-limits (dry-run: only print)",
    )
    parser.add_argument(
        "--home-pose",
        help="with --home: own start pose instead, 'pan,lift,elbow,wrist_flex,wrist_roll,gripper'",
    )
    parser.add_argument(
        "--home-speed",
        type=float,
        default=HOME_ARM_SPEED,
        help=f"peak arm speed of --home in degrees/s (default {HOME_ARM_SPEED:g})",
    )
    parser.add_argument(
        "--home-gripper-speed",
        type=float,
        default=HOME_GRIPPER_SPEED,
        help=f"peak gripper speed of --home in points/s (default {HOME_GRIPPER_SPEED:g})",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=None,
        help=(
            "save camera images, states and full plans here (real arm default: outputs/runs/<time>_<mode>; "
            "off for --fake-robot/--sim unless given); a folder that holds files gets _2, _3, ..."
        ),
    )
    parser.add_argument("--no-record", action="store_true", help="real arm: do not record the run")
    parser.add_argument(
        "--no-camera-guard",
        action="store_true",
        help="real arm: do not stop when a camera freezes or shows the other camera's picture",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--task", required=True, help="English instruction for the model")
    parser.add_argument("--config", type=Path, help="LeRobot YAML with the robot section")
    parser.add_argument("--fake-robot", action="store_true", help="no arm, no cameras")
    parser.add_argument(
        "--sim", type=Path, help="MuJoCo scene.xml of the NexArm model (needs the [sim] extra)"
    )
    parser.add_argument("--video", type=Path, help="with --sim: save scene and wrist view as MP4")
    parser.add_argument("--execute", action="store_true", help="really send commands to the arm")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--duration", type=float, default=30.0, help="seconds (default 30)")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"seconds to wait for a plan (default {DEFAULT_TIMEOUT:g})",
    )
    parser.add_argument("--arm-jump", type=float, default=None, help="degrees per command (default 15)")
    parser.add_argument("--gripper-jump", type=float, default=None, help="points per command (default 30)")
    parser.add_argument("--max-arm-travel", type=float, help="maximum degrees per joint from plan start")
    parser.add_argument("--max-plans", type=int, help="stop after this many plans")
    parser.add_argument("--log", type=Path, default=Path("outputs/cloud_client.jsonl"))
    parser.add_argument(
        "--so101-mapping",
        type=resolve_mapping,
        default=None,
        help=(
            "NexArm <-> SO-101 mapping: v1 (Pi0.5, gripper k=1.0), v2 (clean_v2 F3A, gripper k=0.4) "
            "or a JSON path"
        ),
    )
    parser.add_argument(
        "--auth-token",
        default=None,
        help="Bearer token for protected HTTPS servers (default: NEXARM_API_TOKEN env var)",
    )
    parser.add_argument(
        "--no-resize",
        dest="resize_images",
        action="store_false",
        default=None,
        help="send native camera resolution without 256x256 squashing (auto-detected from /health)",
    )
    parser.add_argument(
        "--resize",
        dest="resize_images",
        action="store_true",
        default=None,
        help="force 256x256 squashing regardless of server policy_type",
    )
    parser.add_argument(
        "--history",
        type=int,
        default=None,
        help=f"history ticks per request (auto from /health, fallback {HISTORY})",
    )
    parser.add_argument(
        "--plan-steps",
        type=int,
        default=None,
        help=f"expected commands per server plan (auto from /health, fallback {PLAN_STEPS})",
    )
    parser.add_argument(
        "--prefetch-steps",
        type=int,
        default=None,
        help="request next plan N steps before chunk end to remove stop-and-go (0=off; e.g. 6 for 24 steps)",
    )
    parser.add_argument(
        "--blend-steps",
        type=int,
        default=None,
        help="smoothly blend N overlap steps between consecutive plans (0=off; e.g. 4 with --prefetch-steps 6)",
    )
    parser.add_argument(
        "--eval-preset",
        action="store_true",
        default=False,
        help=(
            "lock standardized eval settings: prefetch=0, blend=0, plan_steps=32, "
            "arm_jump=15, gripper_jump=30, config=configs/inference_f3a_live.yaml "
            "(if no robot mode given), mapping=v1"
        ),
    )
    parser.add_argument(
        "--reduce-payload",
        action="store_true",
        default=False,
        help="send images only for /health['image_indices'] (opt-in; verify GPU parity script first)",
    )
    parser.add_argument(
        "--stable-timeout",
        type=float,
        default=5.0,
        help="seconds to wait for the real arm to settle before plan 1 (default 5)",
    )
    parser.add_argument(
        "--stable-arm-tol",
        type=float,
        default=2.0,
        help="max degrees between consecutive startup reads to consider the arm at rest (default 2)",
    )
    parser.add_argument(
        "--stable-gripper-tol",
        type=float,
        default=5.0,
        help="max gripper points between consecutive startup reads to consider the gripper at rest (default 5)",
    )
    parser.add_argument(
        "--anchor-guard",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "check a plan's first command and the pose after inference against the last sent command "
            "(auto: on for FLUX 3 Action, off for Pi0.5)"
        ),
    )
    parser.add_argument(
        "--anchor-state-arm-limit",
        type=float,
        default=ANCHOR_STATE_ARM_LIMIT,
        help=(
            "with the anchor guard: max degrees between command and measured pose "
            f"(default {ANCHOR_STATE_ARM_LIMIT:g})"
        ),
    )
    parser.add_argument(
        "--anchor-state-gripper-limit",
        type=float,
        default=ANCHOR_STATE_GRIPPER_LIMIT,
        help=(
            "with the anchor guard: max gripper points between command and measured pose "
            f"(default {ANCHOR_STATE_GRIPPER_LIMIT:g})"
        ),
    )
    add_rl_arguments(parser)
    args = parser.parse_args()
    if args.eval_preset and args.config is None and not args.fake_robot and args.sim is None:
        args.config = EVAL_PRESET_CONFIG
    if (args.config is not None or args.sim is not None) == args.fake_robot:
        parser.error("give exactly one of --config, --fake-robot or --sim (--sim may take --config too)")
    # The real follower; --config together with --sim only gives the sim its camera/calibration config.
    real_robot = args.config is not None and args.sim is None
    if args.eval_preset:
        for field, expected in EVAL_PRESET_VALUES.items():
            given = getattr(args, field)
            if given is not None and given != expected:
                parser.error(
                    f"--eval-preset conflicts with --{field.replace('_', '-')}={given} (requires {expected})"
                )
            setattr(args, field, expected)
        if args.so101_mapping is None:
            args.so101_mapping = EVAL_PRESET_MAPPING
        if not args.so101_mapping.is_file():
            parser.error(f"--eval-preset requires an existing mapping file: {args.so101_mapping}")
    else:
        if args.arm_jump is None:
            args.arm_jump = 15.0
        if args.gripper_jump is None:
            args.gripper_jump = 30.0
        if args.prefetch_steps is None:
            args.prefetch_steps = 0
        if args.blend_steps is None:
            args.blend_steps = 0
    if args.history is not None and args.history < 1:
        parser.error("--history must be >= 1")
    if args.plan_steps is not None and args.plan_steps < 1:
        parser.error("--plan-steps must be >= 1")
    if args.prefetch_steps < 0:
        parser.error("--prefetch-steps must be >= 0")
    if args.blend_steps < 0:
        parser.error("--blend-steps must be >= 0")
    if args.port is not None and not real_robot:
        parser.error("--port needs --config (without --sim)")
    if args.scene_size is not None and args.resize_images is not None:
        parser.error("--scene-size cannot be combined with --resize/--no-resize")
    if args.no_record and args.record_dir is not None:
        parser.error("--no-record cannot be combined with --record-dir")
    if args.home_pose and not args.home:
        parser.error("--home-pose needs --home")
    if args.src_plan_checks:
        for field in PLAN_CHECK_FIELDS:
            if getattr(args, field) is None:
                setattr(args, field, SRC_PLAN_CHECK_DEFAULTS[field])
    for arg in ("range_margin", *PLAN_CHECK_FIELDS):
        value = getattr(args, arg)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{arg.replace('_', '-')} must be finite and >= 0")
    loaded_limits = None
    if args.joint_limits is not None:
        try:
            loaded_limits = load_joint_limits(args.joint_limits)
        except (OSError, ValueError) as exc:
            parser.error(f"--joint-limits: {exc}")
    joint_limits = None if args.no_range_guard else loaded_limits
    home_pose = None
    for arg in (
        "home_speed",
        "home_gripper_speed",
        "duration",
        "timeout",
        "arm_jump",
        "gripper_jump",
        "max_arm_travel",
        "max_plans",
        "stable_timeout",
        "stable_arm_tol",
        "stable_gripper_tol",
        "anchor_state_arm_limit",
        "anchor_state_gripper_limit",
    ):
        value = getattr(args, arg)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{arg.replace('_', '-')} must be positive and finite")
    if args.home:
        try:
            home_pose = resolve_home_pose(args.home_pose, args.joint_limits, loaded_limits)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    url = args.url.rstrip("/")
    auth_token = (
        args.auth_token if args.auth_token is not None else os.environ.get("NEXARM_API_TOKEN", "")
    ).strip() or None
    auth_kw = {"auth_token": auth_token} if auth_token else {}
    is_remote_https = url.startswith("https://")
    health_timeout = max(args.timeout, 180.0) if is_remote_https else min(args.timeout, 10.0)
    if real_robot:
        if is_remote_https:
            print(f"Waiting for server at {url}/health (cold start may take 60-120 s)...", flush=True)
        try:
            health = require_ready(url, health_timeout, **auth_kw)
        except (OSError, ValueError) as exc:
            if is_remote_https:
                parser.exit(
                    1, f"Server unavailable at {url}. Check the deployment URL and auth token: {exc}\n"
                )
            parser.exit(1, f"Server unavailable at {url}. Check the SSH tunnel: {exc}\n")
    else:
        probe_timeout = health_timeout if is_remote_https else min(args.timeout, 1.0)
        health = probe_health(url, probe_timeout, **auth_kw)

    try:
        client_mapping_sha256 = verify_mapping_compatibility(
            health, args.so101_mapping, eval_preset=args.eval_preset
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Stopped before plan 1: {exc}\n")

    history, plan_steps, resize_images = resolve_policy_settings(
        health,
        history=args.history,
        plan_steps=args.plan_steps,
        resize_images=args.resize_images,
    )
    image_indices = resolve_image_indices(health, history)
    anchor_guard = resolve_anchor_guard(args.anchor_guard, health)
    if args.reduce_payload and image_indices is None:
        print(
            "Warning: --reduce-payload requested, but /health reported no image_indices; sending all images.",
            flush=True,
        )
    if args.prefetch_steps + args.blend_steps >= plan_steps:
        parser.error(
            f"--prefetch-steps + --blend-steps ({args.prefetch_steps + args.blend_steps}) "
            f"must be < plan_steps ({plan_steps})"
        )
    if isinstance(health, dict):
        print(
            f"Server ready: {health.get('model')} "
            f"(policy={health.get('policy_type')}, history={history}, "
            f"plan_steps={plan_steps}, resize={resize_images}, anchor_guard={anchor_guard})",
            flush=True,
        )
    if args.joint_limits is not None:
        # The client works in the robot frame; joint limits made from an SO-101-converted dataset
        # need a server that converts. Show the server's frame before the arm moves.
        print(describe_server(health if isinstance(health, dict) else None), flush=True)
        mismatch = None if args.no_range_guard else frame_mismatch(args.joint_limits, health)
        if mismatch:
            if args.execute and real_robot:
                parser.exit(1, f"Not executing: {mismatch}\n")
            print(f"WARNING: {mismatch}", flush=True)

    if args.sim:
        from nexarm_sim.robot import MujocoRobot  # needs the [sim] extra (nexarm-sim)

        if args.config is None:
            robot = MujocoRobot(args.sim, args.video)
        else:
            robot = MujocoRobot(args.sim, args.video, config_path=args.config)
    elif args.fake_robot:
        robot = FakeRobot()
    elif args.port is None:
        robot = load_follower(args.config)
    else:
        robot = load_follower(args.config, port=args.port)
    mapping = None
    if args.so101_mapping is not None:
        raw_cal = getattr(robot, "calibration_fpath", None)
        cal_path = raw_cal if isinstance(raw_cal, Path) and raw_cal.is_file() else None
        use_degrees = getattr(getattr(robot, "config", None), "use_degrees", True)
        mapping = load_so101_mapping(args.so101_mapping, calibration_path=cal_path, use_degrees=use_degrees)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    mode = "execute" if args.execute else "fake" if args.fake_robot else "sim" if args.sim else "dryrun"
    recorder = None
    if not args.no_record and (args.record_dir is not None or real_robot):
        wanted = args.record_dir or recording.default_record_dir(mode, recording.DEFAULT_RUNS_DIR)
        settings = {key: value for key, value in vars(args).items() if key != "auth_token"}
        settings.update(
            url=url,
            negotiated={
                "history": history,
                "plan_steps": plan_steps,
                "resize_images": resize_images,
                "anchor_guard": anchor_guard,
            },
            health=health if isinstance(health, dict) else None,
        )
        recorder = recording.RunRecorder.create(wanted, settings, mode)
        if recorder.directory != Path(wanted):
            print(f"{wanted} already holds a run, not overwriting it: using {recorder.directory}", flush=True)
    # Simulated and fake cameras legitimately repeat images while nothing moves.
    camera_guard = CameraGuard() if real_robot and not args.no_camera_guard else None
    predict_fn = http_predict(url, args.timeout, **auth_kw)
    client = Client(
        robot,
        predict_fn,
        args.task,
        execute=args.execute,
        arm_jump=args.arm_jump,
        gripper_jump=args.gripper_jump,
        max_arm_travel=args.max_arm_travel,
        log_path=args.log,
        mapping=mapping,
        history=history,
        plan_steps=plan_steps,
        resize_images=resize_images,
        prefetch_steps=args.prefetch_steps,
        blend_steps=args.blend_steps,
        reduce_payload=args.reduce_payload,
        image_indices=image_indices,
        anchor_guard=anchor_guard,
        anchor_state_arm_limit=args.anchor_state_arm_limit,
        anchor_state_gripper_limit=args.anchor_state_gripper_limit,
        scene_size=args.scene_size,
        joint_limits=joint_limits,
        range_margin=args.range_margin,
        step_arm_jump=args.step_arm_jump,
        step_gripper_jump=args.step_gripper_jump,
        chunk_arm_span=args.chunk_arm_span,
        chunk_gripper_span=args.chunk_gripper_span,
        camera_guard=camera_guard,
        recorder=recorder,
    )
    robot_mode = "real" if real_robot else ("sim" if args.sim is not None else "fake")
    client.log(
        **build_run_header(
            health=health,
            robot_mode=robot_mode,
            config_path=args.config,
            cameras=extract_cameras(robot),
            url=url,
            task=args.task,
            execute=args.execute,
            plan_steps=plan_steps,
            history=history,
            resize_images=resize_images,
            reduce_payload=args.reduce_payload,
            prefetch_steps=args.prefetch_steps,
            blend_steps=args.blend_steps,
            arm_jump=args.arm_jump,
            gripper_jump=args.gripper_jump,
            max_arm_travel=args.max_arm_travel,
            so101_mapping=args.so101_mapping,
            stable_timeout=args.stable_timeout,
            stable_arm_tol=args.stable_arm_tol,
            stable_gripper_tol=args.stable_gripper_tol,
            eval_preset=args.eval_preset,
            so101_mapping_sha256=client_mapping_sha256,
            anchor_guard=anchor_guard,
            anchor_state_arm_limit=args.anchor_state_arm_limit,
            anchor_state_gripper_limit=args.anchor_state_gripper_limit,
            options={
                "port": args.port,
                "scene_size": (
                    list(args.scene_size) if isinstance(args.scene_size, tuple) else args.scene_size
                ),
                "joint_limits": str(args.joint_limits) if args.joint_limits is not None else None,
                "range_guard": joint_limits is not None,
                "range_margin": args.range_margin,
                "plan_check_limits": client.plan_check_limits,
                "camera_guard": camera_guard is not None,
                "record_dir": str(recorder.directory) if recorder is not None else None,
                "home_pose": home_pose,
                "home_speed": args.home_speed if home_pose is not None else None,
                "home_gripper_speed": args.home_gripper_speed if home_pose is not None else None,
            },
        )
    )
    print(
        "EXECUTE: commands are sent to the arm." if args.execute else "Dry-run: nothing is sent to the arm."
    )
    if recorder is not None:
        print(f"Recording camera images, states and plans to {recorder.directory}", flush=True)
    if joint_limits is not None:
        print(f"Range guard: {args.joint_limits} +-{args.range_margin:g} deg", flush=True)
    robot.connect()  # the real follower switches torque on and holds its position, also in dry-run
    try:
        if real_robot:
            try:
                wait_stable_state(
                    robot,
                    args.stable_arm_tol,
                    args.stable_gripper_tol,
                    timeout_s=args.stable_timeout,
                )
            except RuntimeError as exc:
                client.log(
                    time=time.time(),
                    phase="startup_unstable",
                    executed=False,
                    sent_commands=0,
                    error=str(exc),
                )
                print(f"Stopped: {exc}", flush=True)
                if recorder is not None:
                    recorder.stop(str(exc))
                raise SystemExit(1) from exc
        if home_pose is not None:
            # Robot frame, outside the model history and the per-plan log; recorded in plans.jsonl.
            result = home(
                robot,
                home_pose,
                execute=args.execute,
                fps=client.fps,
                arm_speed=args.home_speed,
                gripper_speed=args.home_gripper_speed,
                arm_jump=client.arm_jump,
                gripper_jump=client.gripper_jump,
                record=recorder.add_home_move if recorder is not None else None,
            )
            if result.last_command is not None:
                # The first frames of the run show the arm holding the home pose. last_sent stays None on
                # purpose: with the anchor guard it would switch plan 1 from the measured-state checks
                # (arm_jump/gripper_jump) to the looser command-anchored limits.
                client.last_command = (
                    client.mapping.forward_vector(result.last_command)
                    if client.mapping is not None
                    else result.last_command
                )
            if result.problem:
                if recorder is not None:
                    recorder.stop(result.problem)
                print(f"Stopped: {result.problem}", flush=True)
                raise SystemExit(1)
        print("Stopped:", client.run(args.duration, max_plans=args.max_plans))
    except KeyboardInterrupt:
        if recorder is not None:
            recorder.stop("Ctrl+C")
        print("Stopped: Ctrl+C")
    finally:
        if close_predict := getattr(predict_fn, "close", None):
            close_predict()
        robot.disconnect()  # the arm keeps holding its position (disable_torque_on_disconnect: false)


if __name__ == "__main__":
    main()
