"""loop.Client and the CLI with the RL / Queens Kiss features wired in. No hardware, no network.

Client-level tests ported from marius788/BlackForestLabFluxAction3
(nexarm-f3a/tests/test_cloud_integration.py): test_client_range_guard_stops_before_sending,
test_client_records_camera_images_states_and_plans, test_client_camera_guard_stops_on_a_failed_camera,
test_check_plan_rejects_mid_chunk_step_jump / _excessive_chunk_excursion (through the Client),
test_client_refuses_so101_limits_with_a_server_that_does_not_convert (through the CLI) and
test_load_follower_uses_user_config_and_port_override. Only imports and call sites are adjusted, plus
the tick count: this client's pre-execute read is not a tick.
"""

import base64
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from nexarm_client import cli, homing, loop, payload, robots
from nexarm_client.camera_guard import CameraGuard
from nexarm_client.recording import RunRecorder
from nexarm_contract.wire import HISTORY

LIMITS = {
    "shoulder_pan": (-11.7, 1.6),
    "shoulder_lift": (-31.6, 36.0),
    "elbow_flex": (-56.3, 22.2),
    "wrist_flex": (8.8, 86.2),
    "wrist_roll": (-9.5, 6.1),
    "gripper": (23.1, 99.8),
}
START = [-3.6, 20.66, -12.4, 64.7, -4.92, 36.94]


class DummyRobot:
    def __init__(self, state: list[float] | None = None):
        self.state = list(state or [0.0, 0.0, 0.0, 0.0, 0.0, 50.0])
        self.image = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.sent: list[list[float]] = []
        self.connected = False

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def get_observation(self) -> dict:
        return {**dict(zip(robots.KEYS, self.state, strict=True)), "scene": self.image, "wrist": self.image}

    def send_action(self, action: dict) -> dict:
        cmd = [float(action[key]) for key in robots.KEYS]
        self.sent.append(cmd)
        self.state = list(cmd)
        return action


class LiveCameraRobot(DummyRobot):
    """Small, changing pictures that differ per camera, so the camera guard never trips by accident."""

    def __init__(self, state: list[float] | None = None):
        super().__init__(state)
        self.rng = np.random.default_rng(3)

    def get_observation(self) -> dict:
        scene = self.rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        wrist = self.rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        return {**super().get_observation(), "scene": scene, "wrist": wrist}


def hold(task, frames):
    return {"commands": [list(frames[-1]["state"])] * 32, "seconds": 0.1}


def fast(robot, predict, **options):
    return loop.Client(robot, predict, "pawn", fps=1000.0, **options)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def decode(b64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


# -- rule 5: the pre-existing arguments behave as before -----------------------------------------------


def test_client_with_only_the_old_arguments_keeps_the_old_behaviour():
    robot = DummyRobot()
    robot.image = np.random.default_rng(0).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    seen = []

    def predict(task, frames):
        seen.append(frames)
        return hold(task, frames)

    client = fast(robot, predict, execute=True)
    assert client.scene_size is None and client.recorder is None and client.camera_guard is None
    assert client.joint_limits is None and client.plan_check_limits is None
    assert client.run(max_plans=2) == "plan limit reached"
    expected = payload.encode_image(robot.image, 90, resize=True)  # resize_for_flux3, 256x256
    for frames in seen:
        for frame in frames:
            assert set(frame) == {"state", "last_command", "image_scene", "image_wrist"}
            assert frame["image_scene"] == expected and frame["image_wrist"] == expected
    assert all("tick" not in frame and "image_scene" not in frame for frame in client.frames)
    assert len(robot.sent) == 64


def test_cli_fake_robot_neither_records_nor_guards_cameras_by_default(monkeypatch, tmp_path, runs_dir_in_tmp):
    seen = {}
    real_client = loop.Client

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_client(*args, **kwargs)

    run_cli(monkeypatch, tmp_path, ["--fake-robot"], client=spy)
    assert seen["camera_guard"] is None and seen["recorder"] is None
    assert seen["scene_size"] is None and seen["joint_limits"] is None
    assert all(seen[field] is None for field in cli.PLAN_CHECK_FIELDS)
    assert not runs_dir_in_tmp.exists()
    header = read_jsonl(tmp_path / "client.jsonl")[0]
    assert header["options"]["camera_guard"] is False and header["options"]["record_dir"] is None
    assert header["options"]["range_guard"] is False and header["options"]["plan_check_limits"] is None


# -- CLI helpers ------------------------------------------------------------------------------------------


def run_cli(monkeypatch, tmp_path, extra, *, health=None, predict=hold, robot=None, client=None):
    """Run cli.main() with a mocked server (and, for --config, a mocked follower)."""
    health = health or {"status": "ready", "model": "m", "n_obs_steps": 1, "n_action_steps": 32}
    monkeypatch.setattr(cli, "probe_health", lambda url, timeout, **kw: health)
    monkeypatch.setattr(cli, "require_ready", lambda url, timeout, **kw: health)
    monkeypatch.setattr(cli, "http_predict", lambda url, timeout, **kw: predict)
    monkeypatch.setattr(cli, "wait_stable_state", lambda *a, **kw: None)
    monkeypatch.setattr(loop, "precise_sleep", lambda _: None)
    monkeypatch.setattr(homing, "precise_sleep", lambda _: None)
    loaded = []
    if robot is not None:

        def load_follower(path, port=None):
            loaded.append((path, port))
            return robot

        monkeypatch.setattr(cli, "load_follower", load_follower)
    if client is not None:
        monkeypatch.setattr(cli, "Client", client)
    argv = ["client.py", "--task", "t", "--max-plans", "1", "--log", str(tmp_path / "client.jsonl"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    return loaded


def limits_file(tmp_path, **extra) -> Path:
    path = tmp_path / "limits.json"
    data = {"joints": {name: list(bounds) for name, bounds in LIMITS.items()}, **extra}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def start_pose() -> dict:
    return dict(zip(homing.JOINT_NAMES, START, strict=True))


# -- real arm defaults (D7, D8) and --port (D10) --------------------------------------------------------


def test_cli_real_arm_records_and_guards_cameras_by_default(monkeypatch, tmp_path, runs_dir_in_tmp):
    seen = {}
    real_client = loop.Client

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_client(*args, **kwargs)

    robot = LiveCameraRobot()
    loaded = run_cli(monkeypatch, tmp_path, ["--config", "robot.yaml"], robot=robot, client=spy)
    assert loaded == [(Path("robot.yaml"), None)]
    assert isinstance(seen["camera_guard"], CameraGuard)
    recorder = seen["recorder"]
    assert isinstance(recorder, RunRecorder) and recorder.directory.parent == runs_dir_in_tmp
    assert recorder.directory.name.endswith("_dryrun")
    run = json.loads((recorder.directory / "run.json").read_text(encoding="utf-8"))
    assert run["mode"] == "dryrun" and run["record_dir"] == str(recorder.directory)
    assert "auth_token" not in run and run["negotiated"]["plan_steps"] == 32
    ticks = read_jsonl(recorder.directory / "ticks.jsonl")
    assert len(ticks) == 1 + 32
    assert read_jsonl(recorder.directory / "plans.jsonl")[-1]["stopped"] == "plan limit reached"
    header = read_jsonl(tmp_path / "client.jsonl")[0]
    assert header["robot_mode"] == "real" and header["options"]["camera_guard"] is True
    assert header["options"]["record_dir"] == str(recorder.directory)


def test_cli_real_arm_opt_outs_and_port_override(monkeypatch, tmp_path, runs_dir_in_tmp):
    seen = {}
    real_client = loop.Client

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_client(*args, **kwargs)

    extra = ["--config", "robot.yaml", "--port", "COM99", "--no-record", "--no-camera-guard"]
    loaded = run_cli(monkeypatch, tmp_path, extra, robot=LiveCameraRobot(), client=spy)
    assert loaded == [(Path("robot.yaml"), "COM99")]
    assert seen["camera_guard"] is None and seen["recorder"] is None
    assert not runs_dir_in_tmp.exists()


def test_cli_record_dir_records_a_fake_run(monkeypatch, tmp_path):
    record = tmp_path / "run"
    run_cli(monkeypatch, tmp_path, ["--fake-robot", "--record-dir", str(record)])
    assert (record / "run.json").is_file()
    assert json.loads((record / "run.json").read_text(encoding="utf-8"))["mode"] == "fake"
    assert len(read_jsonl(record / "ticks.jsonl")) == 33


def test_load_follower_port_override(tmp_path, calibration, monkeypatch):
    from lerobot_robot_nexarm.calibration import save_calibration

    monkeypatch.chdir(tmp_path)  # calibration_dir in the example is relative
    save_calibration(tmp_path / "calibration" / "follower" / "follower.json", calibration)
    config = Path(__file__).resolve().parents[3] / "configs" / "inference.yaml"
    robot = robots.load_follower(config, port="COM99")
    assert robot.config.port == "COM99"
    assert set(robot.cameras) == {"scene", "wrist"}
    assert not robot.is_connected
    assert robots.load_follower(config).config.port != "COM99"


@pytest.mark.parametrize(
    "extra",
    [
        ["--fake-robot", "--port", "COM3"],
        ["--fake-robot", "--config", "robot.yaml"],
        ["--fake-robot", "--scene-size", "640x480", "--no-resize"],
        ["--fake-robot", "--scene-size", "64"],
        ["--fake-robot", "--no-record", "--record-dir", "x"],
        ["--fake-robot", "--home-pose", "0,0,0,0,0,50"],
        ["--fake-robot", "--home"],
        ["--fake-robot", "--joint-limits", "does/not/exist.json"],
        ["--fake-robot", "--range-margin", "-1"],
        ["--fake-robot", "--step-arm-jump", "nan"],
        ["--fake-robot", "--home", "--home-pose", "0,0,0,0,0,50", "--home-speed", "0"],
    ],
)
def test_cli_rejects_invalid_combinations(monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit) as exc_info:
        run_cli(monkeypatch, tmp_path, extra)
    assert exc_info.value.code == 2


def test_cli_rejects_an_invalid_joint_limits_file(monkeypatch, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"joints": {}}', encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        run_cli(monkeypatch, tmp_path, ["--fake-robot", "--joint-limits", str(bad)])
    assert exc_info.value.code == 2 and "--joint-limits" in capsys.readouterr().err


def test_cli_config_with_sim_passes_the_config_to_the_sim(monkeypatch, tmp_path, runs_dir_in_tmp):
    built = []

    class FakeMujocoRobot(DummyRobot):
        def __init__(self, scene, video=None, **kwargs):
            super().__init__()
            built.append((scene, video, kwargs))

    module = types.ModuleType("nexarm_sim.robot")
    module.MujocoRobot = FakeMujocoRobot
    monkeypatch.setitem(sys.modules, "nexarm_sim.robot", module)
    seen = {}
    real_client = loop.Client

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_client(*args, **kwargs)

    run_cli(monkeypatch, tmp_path, ["--sim", "scene.xml", "--config", "cfg.yaml"], client=spy)
    assert built == [(Path("scene.xml"), None, {"config_path": Path("cfg.yaml")})]
    assert seen["camera_guard"] is None and seen["recorder"] is None  # a sim, not the real arm
    assert read_jsonl(tmp_path / "client.jsonl")[0]["robot_mode"] == "sim"
    built.clear()
    run_cli(monkeypatch, tmp_path, ["--sim", "scene.xml"])
    assert built == [(Path("scene.xml"), None, {})]  # unchanged call without --config


# -- range guard (D2) ----------------------------------------------------------------------------------


def test_client_range_guard_stops_before_sending(tmp_path):
    robot = DummyRobot([-16.6, 65.2, -60.0, 9.4, -11.8, 46.9])  # far outside the training range
    log_file = tmp_path / "client.jsonl"
    client = fast(robot, hold, execute=True, log_path=log_file, joint_limits=LIMITS)
    reason = client.run(duration=5.0)
    # pan -16.6 is just inside -11.7 - 5; the upright shoulder (65.2 > 36.0 + 5) is the first violation
    assert reason.startswith("range guard rejected plan 1: step 0 shoulder_lift: target 65.2")
    assert robot.sent == []
    assert "range guard" in log_file.read_text(encoding="utf-8")


def test_client_range_margin_and_gripper(tmp_path):
    inside = list(START)
    closed = inside[:5] + [0.0]  # below the gripper range, but the gripper is not checked
    assert fast(DummyRobot(closed), hold, execute=True, joint_limits=LIMITS).run(max_plans=1) == (
        "plan limit reached"
    )
    near = [-12.7, *inside[1:]]  # 1 deg beyond shoulder_pan's low end
    assert (
        fast(DummyRobot(near), hold, joint_limits=LIMITS, range_margin=0.5)
        .run(max_plans=1)
        .startswith("range guard rejected plan 1: step 0 shoulder_pan")
    )
    assert fast(DummyRobot(near), hold, joint_limits=LIMITS).run(max_plans=1) == "plan limit reached"


def test_cli_range_guard_flags(monkeypatch, tmp_path):
    seen = {}
    real_client = loop.Client

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_client(*args, **kwargs)

    path = limits_file(tmp_path)
    run_cli(monkeypatch, tmp_path, ["--fake-robot", "--joint-limits", str(path), "--range-margin", "5.05"])
    # The fake robot's start pose is outside LIMITS: the guard stops plan 1.
    header = read_jsonl(tmp_path / "client.jsonl")[0]
    assert header["options"]["range_guard"] is True and header["options"]["range_margin"] == 5.05
    entries = read_jsonl(tmp_path / "client.jsonl")
    assert entries[-1]["rejected"] == "range guard"
    (tmp_path / "client.jsonl").unlink()
    run_cli(
        monkeypatch, tmp_path, ["--fake-robot", "--joint-limits", str(path), "--no-range-guard"], client=spy
    )
    assert seen["joint_limits"] is None


# -- frame mismatch (D9) --------------------------------------------------------------------------------


def test_cli_refuses_so101_limits_with_a_server_that_does_not_convert(monkeypatch, tmp_path, capsys):
    path = limits_file(tmp_path, converted_from="so101_mapping.json")
    health = {"status": "ready", "model": "m", "joint_map": None, "n_obs_steps": 1, "n_action_steps": 32}

    def load_follower(path, port=None):
        pytest.fail("must refuse before loading the follower")

    monkeypatch.setattr(cli, "load_follower", load_follower)
    monkeypatch.setattr(cli, "require_ready", lambda url, timeout, **kw: health)
    argv = ["client.py", "--task", "t", "--config", "r.yaml", "--execute", "--joint-limits", str(path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "Not executing" in captured.err and "SO-101-converted" in captured.err
    assert "joint frame: robot frame (no conversion)" in captured.out


def test_cli_only_warns_about_the_joint_frame_without_execute(monkeypatch, tmp_path, capsys):
    path = limits_file(tmp_path, converted_from="so101_mapping.json")
    health = {"status": "ready", "model": "m", "joint_map": None, "n_obs_steps": 1, "n_action_steps": 32}
    run_cli(monkeypatch, tmp_path, ["--fake-robot", "--joint-limits", str(path)], health=health)
    assert "WARNING:" in capsys.readouterr().out


# -- full-plan checks (D4) ------------------------------------------------------------------------------


def step_plan(step: float):
    def predict(task, frames):
        state = frames[-1]["state"]
        commands = [list(state) for _ in range(32)]
        for i in range(16, 32):
            commands[i][0] = state[0] + step  # one step of `step` degrees in the middle of the chunk
        return {"commands": commands}

    return predict


def test_full_plan_checks_are_off_by_default_and_reject_step_jumps_when_on():
    assert fast(DummyRobot(), step_plan(12.0)).run(max_plans=1) == "plan limit reached"  # 12 < arm_jump 15
    reason = fast(DummyRobot(), step_plan(12.0), step_arm_jump=10.0).run(max_plans=1)
    assert reason == "jump guard rejected plan 1: step 15 -> 16 shoulder_pan: 0.0 -> 12.0 (step limit 10)"
    client = fast(DummyRobot(), step_plan(12.0), chunk_arm_span=45.0)
    assert client.plan_check_limits == {**loop.SRC_PLAN_CHECK_DEFAULTS, "chunk_arm_span": 45.0}
    assert client.run(max_plans=1).startswith("jump guard rejected plan 1: step 15 -> 16")
    assert fast(DummyRobot(), step_plan(12.0), step_arm_jump=0.0).run(max_plans=1) == "plan limit reached"


def test_full_plan_check_rejects_excessive_chunk_excursion():
    def creep(task, frames):  # 1.5 deg per command: passes every per-command limit
        state = frames[-1]["state"]
        return {"commands": [[state[0] + 1.5 * (i + 1), *state[1:]] for i in range(32)]}

    assert fast(DummyRobot(), creep).run(max_plans=1) == "plan limit reached"
    reason = fast(DummyRobot(), creep, chunk_arm_span=45.0).run(max_plans=1)
    assert reason.startswith("jump guard rejected plan 1: step 30 shoulder_pan")
    assert "chunk span limit 45" in reason


def test_cli_src_plan_checks_switches_on_all_four_limits(monkeypatch, tmp_path):
    seen = {}
    real_client = loop.Client

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_client(*args, **kwargs)

    run_cli(
        monkeypatch,
        tmp_path,
        ["--fake-robot", "--src-plan-checks", "--chunk-gripper-span", "100"],
        client=spy,
    )
    assert [seen[f] for f in cli.PLAN_CHECK_FIELDS] == [10.0, 25.0, 45.0, 100.0]
    header = read_jsonl(tmp_path / "client.jsonl")[0]
    assert header["options"]["plan_check_limits"]["chunk_gripper_span"] == 100.0


# -- scene size (D6) ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scene_size", "scene_hw"), [((640, 480), (480, 640)), ("native", (480, 640)), ((320, 240), (240, 320))]
)
def test_scene_size_uses_the_old_cv2_path_for_both_cameras(scene_size, scene_hw):
    robot = DummyRobot()
    robot.image = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    seen = []

    def predict(task, frames):
        seen.append(frames)
        return hold(task, frames)

    fast(robot, predict, scene_size=scene_size).run(max_plans=1)
    frame = seen[0][-1]
    assert decode(frame["image_scene"]).shape[:2] == scene_hw
    assert decode(frame["image_wrist"]).shape[:2] == (256, 256)
    size = None if scene_size == "native" else scene_size
    assert frame["image_scene"] == payload.encode_image_cv2(robot.image, 90, size)
    assert frame["image_wrist"] == payload.encode_image_cv2(robot.image, 90, (256, 256))


def test_scene_size_validation_and_cli_parsing():
    for bad in ((0, 480), (640,), "big", (640.0, 480.0)):
        with pytest.raises(ValueError):
            loop.Client(DummyRobot(), hold, "t", scene_size=bad)
    assert cli.parse_scene_size("640x480") == (640, 480)
    assert cli.parse_scene_size("Native") == "native"


# -- camera guard (D8) ----------------------------------------------------------------------------------


class CameraRobot(DummyRobot):
    """Noisy, different pictures per camera until `fail_at` observations, then `failure` takes over."""

    def __init__(self, failure: str = "", fail_at: int = 10):
        super().__init__()
        self.rng = np.random.default_rng(0)
        self.failure, self.fail_at, self.reads = failure, fail_at, 0
        self.views = {
            "scene": self.rng.integers(0, 200, (6, 8, 3)),
            "wrist": self.rng.integers(0, 200, (6, 8, 3)),
        }

    def picture(self, name: str) -> np.ndarray:
        view = np.kron(self.views[name], np.ones((80, 80, 1), dtype=int))
        return (view + self.rng.integers(0, 20, view.shape)).astype(np.uint8)

    def get_observation(self) -> dict:
        self.reads += 1
        failed = bool(self.failure) and self.reads > self.fail_at
        wrist = self.picture("scene" if failed and self.failure == "swapped" else "wrist")
        if failed and self.failure == "frozen":
            wrist = self.frozen
        self.frozen = wrist
        return {**super().get_observation(), "scene": self.picture("scene"), "wrist": wrist}


@pytest.mark.parametrize(
    ("failure", "words"),
    [("", "duration reached"), ("frozen", "wrist camera frozen"), ("swapped", "same picture")],
)
def test_client_camera_guard_stops_on_a_failed_camera(failure, words, tmp_path):
    robot = CameraRobot(failure)
    log_file = tmp_path / "client.jsonl"
    client = loop.Client(
        robot, hold, "Queens Kiss", execute=True, camera_guard=CameraGuard(), log_path=log_file
    )
    reason = client.run(1.5)
    assert words in reason
    if failure:
        assert reason.startswith("camera guard: ") and reason.endswith("check the camera's USB cable")
        assert len(robot.sent) < 25  # stopped inside the first plan, nothing sent afterwards
        sent = len(robot.sent)
        assert client.run(0.2) == reason  # a stopped guard never lets another command through
        assert len(robot.sent) == sent
        assert read_jsonl(log_file)[-1]["stopped"] == "camera guard"


# -- recording (D7) -------------------------------------------------------------------------------------


def test_client_records_camera_images_states_and_plans(tmp_path):
    robot = DummyRobot()
    calls = 0
    sent_frames = []

    def predict(task, frames):
        nonlocal calls
        calls += 1
        sent_frames.append(frames)
        if calls == 3:
            raise OSError("stop")
        pan = frames[-1]["state"][0]  # continue smoothly from the current pose
        return {"commands": [[pan + 0.5 * i, 0.0, 0.0, 0.0, 0.0, 50.0] for i in range(1, 33)], "seconds": 0.1}

    recorder = RunRecorder.create(tmp_path / "run", {"task": "pawn"}, "execute")
    record = recorder.directory
    c = fast(robot, predict, execute=True, recorder=recorder)
    assert c.run() == "server: stop"

    ticks = read_jsonl(record / "ticks.jsonl")
    # 1 initial tick, then 32 ticks while sending per executed plan (SRC also made the fresh-state
    # read a tick: 1 + 2 * 33; here that read is not part of the history, as before)
    assert len(ticks) == 1 + 2 * 32
    assert [t["tick"] for t in ticks] == list(range(1, len(ticks) + 1))
    assert {t["plan"] for t in ticks} == {0, 1, 2}
    for t in ticks:
        for camera in ("scene", "wrist"):
            image = (record / t[camera]).read_bytes()
            assert image[:2] == b"\xff\xd8"  # a JPEG, exactly what was sent to the server
    assert ticks[0]["scene_repeat"] is False and ticks[1]["scene_repeat"] is True  # constant grey image
    # exactly the JPEG of the request: the newest frame of plan 2's request is tick 33
    assert (record / ticks[32]["scene"]).read_bytes() == base64.b64decode(sent_frames[1][-1]["image_scene"])

    plans = read_jsonl(record / "plans.jsonl")
    assert [p.get("plan") for p in plans[:2]] == [1, 2]
    assert len(plans[0]["commands"]) == 32 and plans[0]["history_ticks"] == [1]
    assert len(plans[1]["history_ticks"]) == HISTORY
    assert plans[1]["history_ticks"][-1] == ticks[32]["tick"]
    assert plans[-1]["stopped"] == "server: stop"


def test_recording_keeps_the_request_payload_identical(tmp_path):
    plain, recorded = [], []
    for out, recorder in ((plain, None), (recorded, RunRecorder(tmp_path / "run"))):
        robot = DummyRobot()
        robot.image = np.random.default_rng(2).integers(0, 255, (48, 64, 3), dtype=np.uint8)
        fast(robot, lambda t, f, out=out: out.append(f) or hold(t, f), recorder=recorder).run(max_plans=2)
    assert plain == recorded


def test_recording_records_rejections_and_ctrl_c(tmp_path):
    recorder = RunRecorder(tmp_path / "a")
    robot = DummyRobot([-16.6, 65.2, -60.0, 9.4, -11.8, 46.9])
    fast(robot, hold, joint_limits=LIMITS, recorder=recorder).run(max_plans=1)
    plans = read_jsonl(tmp_path / "a" / "plans.jsonl")
    assert plans[1]["rejected"] == "range guard" and plans[1]["plan"] == 1
    assert plans[-1]["stopped"].startswith("range guard rejected plan 1")

    recorder = RunRecorder(tmp_path / "b")

    def interrupt(task, frames):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fast(DummyRobot(), interrupt, recorder=recorder).run()
    assert read_jsonl(tmp_path / "b" / "plans.jsonl")[-1]["stopped"] == "Ctrl+C"
    assert len(read_jsonl(tmp_path / "b" / "ticks.jsonl")) == 1  # flushed after Ctrl+C


# -- home (D3) ------------------------------------------------------------------------------------------


def test_cli_home_moves_to_start_pose_before_the_first_plan(monkeypatch, tmp_path):
    path = limits_file(tmp_path, start_pose=start_pose())
    seen = []

    def predict(task, frames):
        seen.append(frames)
        return hold(task, frames)

    record = tmp_path / "run"
    extra = ["--fake-robot", "--execute", "--home", "--joint-limits", str(path), "--record-dir", str(record)]
    run_cli(monkeypatch, tmp_path, extra, predict=predict)
    first = seen[0]
    assert len(first) == 1  # the home move is not part of the model history
    assert first[0]["state"] == pytest.approx(START) and first[0]["last_command"] == pytest.approx(START)
    plans = read_jsonl(record / "plans.jsonl")
    assert plans[0]["home"]["to"] == pytest.approx(START) and plans[0]["home"]["problem"] is None
    assert plans[1]["plan"] == 1
    assert not any("home" in e for e in read_jsonl(tmp_path / "client.jsonl"))  # not in the per-plan log


def test_cli_home_dry_run_only_prints(monkeypatch, tmp_path, capsys):
    path = limits_file(tmp_path, start_pose=start_pose())
    seen = []
    run_cli(
        monkeypatch,
        tmp_path,
        ["--fake-robot", "--home", "--joint-limits", str(path)],
        predict=lambda t, f: seen.append(f) or hold(t, f),
    )
    assert "Home skipped in dry-run" in capsys.readouterr().out
    assert seen[0][0]["state"] == [0.0, 0.0, 0.0, 0.0, 0.0, 50.0] and seen[0][0]["last_command"] is None


def test_cli_home_pose_outside_the_training_range_is_refused(monkeypatch, tmp_path, capsys):
    path = limits_file(tmp_path, start_pose=start_pose())
    extra = ["--fake-robot", "--home", "--home-pose", "0,0,0,0,0,50", "--joint-limits", str(path)]
    with pytest.raises(SystemExit) as exc_info:
        run_cli(monkeypatch, tmp_path, extra)
    assert exc_info.value.code == 2 and "outside the training range" in capsys.readouterr().err


def test_cli_home_problem_stops_before_the_first_plan(monkeypatch, tmp_path):
    class Blocked(DummyRobot):
        def send_action(self, action):
            self.sent.append([float(action[key]) for key in robots.KEYS])
            return action  # never moves

    robot = Blocked()
    path = limits_file(tmp_path, start_pose=start_pose())
    calls = []
    extra = ["--config", "r.yaml", "--execute", "--home", "--joint-limits", str(path), "--no-camera-guard"]
    with pytest.raises(SystemExit) as exc_info:
        run_cli(monkeypatch, tmp_path, extra, robot=robot, predict=lambda t, f: calls.append(f) or hold(t, f))
    assert exc_info.value.code == 1 and calls == []
    run_dir = next(p for p in (tmp_path / "default_runs").iterdir())
    plans = read_jsonl(run_dir / "plans.jsonl")
    assert "does not follow" in plans[0]["home"]["problem"]
    assert plans[-1]["stopped"] == plans[0]["home"]["problem"]


def test_cli_home_keeps_measured_state_checks_for_plan_1_with_the_anchor_guard(monkeypatch, tmp_path):
    """After --home, plan 1 must still be checked against the measured state (arm_jump/gripper_jump),
    not against the home command with the looser anchor limits (review finding)."""
    path = limits_file(tmp_path, start_pose=start_pose())
    clients = []

    class Spy(cli.Client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            clients.append(self)

    seen = []

    def predict(task, frames):
        seen.append((clients[0].anchor_guard, clients[0].last_sent))
        return hold(task, frames)

    extra = ["--fake-robot", "--execute", "--home", "--joint-limits", str(path), "--anchor-guard", "on"]
    run_cli(monkeypatch, tmp_path, extra, predict=predict, client=Spy)
    assert seen[0] == (True, None)
    assert clients[0].last_command == pytest.approx(START)  # the request still carries the home pose
