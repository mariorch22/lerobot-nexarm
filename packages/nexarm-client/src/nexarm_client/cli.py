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

from .guards import ANCHOR_STATE_ARM_LIMIT, ANCHOR_STATE_GRIPPER_LIMIT
from .loop import Client
from .negotiation import (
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
    args = parser.parse_args()
    if args.eval_preset and args.config is None and not args.fake_robot and args.sim is None:
        args.config = EVAL_PRESET_CONFIG
    if (args.config is not None) + args.fake_robot + (args.sim is not None) != 1:
        parser.error("give exactly one of --config, --fake-robot or --sim")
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
    for arg in (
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
    url = args.url.rstrip("/")
    auth_token = (
        args.auth_token if args.auth_token is not None else os.environ.get("NEXARM_API_TOKEN", "")
    ).strip() or None
    auth_kw = {"auth_token": auth_token} if auth_token else {}
    is_remote_https = url.startswith("https://")
    health_timeout = max(args.timeout, 180.0) if is_remote_https else min(args.timeout, 10.0)
    if args.config:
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

    if args.sim:
        from nexarm_sim.robot import MujocoRobot  # needs the [sim] extra (nexarm-sim)

        robot = MujocoRobot(args.sim, args.video)
    else:
        robot = FakeRobot() if args.fake_robot else load_follower(args.config)
    mapping = None
    if args.so101_mapping is not None:
        raw_cal = getattr(robot, "calibration_fpath", None)
        cal_path = raw_cal if isinstance(raw_cal, Path) and raw_cal.is_file() else None
        use_degrees = getattr(getattr(robot, "config", None), "use_degrees", True)
        mapping = load_so101_mapping(args.so101_mapping, calibration_path=cal_path, use_degrees=use_degrees)
    args.log.parent.mkdir(parents=True, exist_ok=True)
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
    )
    robot_mode = "real" if args.config is not None else ("sim" if args.sim is not None else "fake")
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
        )
    )
    print(
        "EXECUTE: commands are sent to the arm." if args.execute else "Dry-run: nothing is sent to the arm."
    )
    robot.connect()  # the real follower switches torque on and holds its position, also in dry-run
    try:
        if args.config is not None:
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
                raise SystemExit(1) from exc
        print("Stopped:", client.run(args.duration, max_plans=args.max_plans))
    except KeyboardInterrupt:
        print("Stopped: Ctrl+C")
    finally:
        if close_predict := getattr(predict_fn, "close", None):
            close_predict()
        robot.disconnect()  # the arm keeps holding its position (disable_torque_on_disconnect: false)


if __name__ == "__main__":
    main()
