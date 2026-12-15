"""Cloud client loop against a fake follower and the mock server. No hardware, no network."""

import base64
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from serial import SerialException

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"cloud_{name}", ROOT / "cloud" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


client = load("client")


class Robot(client.FakeRobot):
    def __init__(self):
        super().__init__()
        self.sent = []

    def send_action(self, action):
        self.sent.append([action[key] for key in client.KEYS])
        return super().send_action(action)


def plan_towards(offset: float, calls: list | None = None):
    """Fake server: 32 commands that move every arm joint by `offset` degrees per plan."""

    def predict(task, frames):
        if calls is not None:
            calls.append(frames)
        state = frames[-1]["state"]
        return {
            "commands": [[v + offset * (i + 1) / 32 for v in state[:5]] + [state[5]] for i in range(32)],
            "seconds": 0.0,
        }

    return predict


def fast(robot, predict, **options):
    return client.Client(robot, predict, "pick up the block", fps=2000, **options)


def test_image_is_squashed_to_256_and_keeps_rgb_order():
    red = np.zeros((480, 640, 3), dtype=np.uint8)
    red[..., 0] = 255
    jpeg = np.frombuffer(base64.b64decode(client.encode_image(red)), dtype=np.uint8)
    decoded = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1]  # back to RGB
    assert decoded.shape == (256, 256, 3)
    assert decoded[..., 0].mean() > 240 and decoded[..., 2].mean() < 15


def test_resize_for_flux3_matches_flux3_packing_compose_canvas():
    import torch
    from lerobot.policies.flux3.f3 import packing

    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    resized = client.resize_for_flux3(rgb)
    assert resized.shape == (256, 256, 3) and resized.dtype == np.uint8

    # Exact reference from FLUX 3 Action training/inference (side_by_side, canvas_hw=(256, 512))
    cam_raw = torch.from_numpy(rgb).permute(2, 0, 1)[None, None]
    canvas_raw = packing.materialize_video(
        torch.cat([cam_raw, cam_raw], dim=0), None, "cpu", layout="side_by_side", canvas_hw=(256, 512)
    )
    cam_small = torch.from_numpy(resized).permute(2, 0, 1)[None, None]
    canvas_small = packing.materialize_video(
        torch.cat([cam_small, cam_small], dim=0), None, "cpu", layout="side_by_side", canvas_hw=(256, 512)
    )
    # Only uint8 rounding error (<= 0.5 gray level in [0, 255]) may separate the two canvases.
    max_pixel_diff = float(((canvas_raw - canvas_small).abs() * 127.5).max().item())
    assert max_pixel_diff <= 0.5 + 1e-4

    # Already-256x256 input passes through untouched.
    assert np.array_equal(client.resize_for_flux3(resized), resized)


def test_jump_guard_uses_separate_limits_for_arm_and_gripper():
    state = [0, 0, 0, 0, 0, 50]
    assert client.jump(state, [15, -15, 0, 0, 0, 80], 15, 30) is None
    assert client.jump(state, [0, 0, 15.1, 0, 0, 50], 15, 30).startswith("elbow_flex")
    assert client.jump(state, [0, 0, 0, 0, 0, 81], 15, 30).startswith("gripper")


def test_dry_run_never_sends_and_never_claims_a_command():
    robot, calls = Robot(), []
    assert fast(robot, plan_towards(3, calls)).run(duration=1.0) == "duration reached"  # room for two plans
    assert robot.sent == []
    assert len(calls) >= 2
    assert all(frame["last_command"] is None for frames in calls for frame in frames)


def test_execute_sends_32_commands_and_reports_them_as_history():
    robot, calls = Robot(), []
    predict = plan_towards(3, calls)

    def two_plans(task, frames):
        if len(calls) == 2:
            raise OSError("stop after two plans")
        return predict(task, frames)

    assert fast(robot, two_plans, execute=True).run() == "server: stop after two plans"
    assert len(robot.sent) == 64
    first, second = calls
    assert len(first) == 1 and first[0]["last_command"] is None  # episode start
    assert len(second) == 8  # the newest eight ticks, oldest first
    assert [frame["last_command"] for frame in second] == robot.sent[24:32]
    assert [frame["state"] for frame in second] == robot.sent[24:32]  # the fake arm reached each command


def test_jump_guard_stops_before_anything_is_sent():
    robot = Robot()
    reason = fast(robot, plan_towards(32 * 20), execute=True).run()  # first command is 20 degrees away
    assert reason.startswith("jump guard rejected plan 1: shoulder_pan")
    assert robot.sent == []


def test_late_jump_rejects_the_complete_plan_before_anything_is_sent():
    def predict(task, frames):
        commands = plan_towards(0)(task, frames)["commands"]
        commands[20][3] = 7
        return {"commands": commands}

    robot = Robot()
    reason = fast(robot, predict, execute=True, arm_jump=6).run()
    assert reason.startswith("jump guard rejected plan 1: wrist_flex")
    assert "command 21" in reason
    assert robot.sent == []


def test_gradual_travel_limit_and_single_plan_stop():
    robot = Robot()
    reason = fast(robot, plan_towards(15), execute=True, max_arm_travel=12).run()
    assert "travel from plan start" in reason
    assert robot.sent == []

    assert fast(robot, plan_towards(3), execute=True).run(max_plans=1) == "plan limit reached"
    assert len(robot.sent) == 32


def test_nonfinite_late_command_is_rejected_before_moving():
    def predict(task, frames):
        answer = plan_towards(0)(task, frames)
        answer["commands"][-1][-1] = float("nan")
        return answer

    robot = Robot()
    assert "invalid server plan: command 32" in fast(robot, predict, execute=True).run()
    assert robot.sent == []


def test_failed_fresh_follower_read_stops_and_logs_before_sending(tmp_path, monkeypatch):
    robot = Robot()
    first_read = robot.get_observation()
    reads = iter([first_read])

    def get_observation():
        if (observation := next(reads, None)) is None:
            raise SerialException("WriteFile failed")
        return observation

    monkeypatch.setattr(robot, "get_observation", get_observation)
    log = tmp_path / "client.jsonl"
    reason = fast(robot, plan_towards(3), execute=True, log_path=log).run()
    assert reason == "follower read failed before plan 1 (0 commands sent): WriteFile failed"
    assert robot.sent == []
    entry = json.loads(log.read_text())
    assert entry["phase"] == "pre_execute_read" and entry["sent_commands"] == 0
    assert entry["executed"] is False


@pytest.mark.parametrize("execute", [False, True])
def test_plan_is_rejected_when_state_changes_during_inference(tmp_path, execute):
    robot = Robot()
    log = tmp_path / "client.jsonl"

    def predict(task, frames):
        robot.state[0] = 30.0
        return {"commands": [robot.state.copy() for _ in range(32)]}

    reason = fast(robot, predict, execute=execute, log_path=log).run()
    assert "measured state changed during inference: shoulder_pan" in reason
    assert robot.sent == []
    entry = json.loads(log.read_text())
    assert entry["state"][0] == 0 and entry["pre_execute_state"][0] == 30
    assert entry["phase"] == "state_changed" and entry["sent_commands"] == 0


def test_server_timeout_stops_the_loop():
    def predict(task, frames):
        raise TimeoutError("timed out")

    assert fast(Robot(), predict, execute=True).run() == "server: timed out"


def test_unavailable_server_stops_before_loading_real_follower(monkeypatch, capsys):
    def unavailable(url, timeout):
        raise ConnectionRefusedError("test connection refused")

    def load_follower(path):
        pytest.fail("Server availability must be checked before loading the follower")

    monkeypatch.setattr(sys, "argv", ["client.py", "--task", "test", "--config", "robot.yaml", "--execute"])
    monkeypatch.setattr(client, "require_ready", unavailable)
    monkeypatch.setattr(client, "load_follower", load_follower)
    with pytest.raises(SystemExit, match="1"):
        client.main()
    assert "Check the SSH tunnel" in capsys.readouterr().err


def test_ctrl_c_propagates_so_main_can_disconnect():
    def predict(task, frames):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fast(Robot(), predict).run()


def test_chunk_runs_at_30_hz_and_is_logged(tmp_path):
    robot, log = Robot(), tmp_path / "client.jsonl"
    predict = plan_towards(3)
    calls = []

    def one_plan(task, frames):
        if calls:
            raise OSError("done")
        calls.append(frames)
        return predict(task, frames)

    start = time.perf_counter()
    client.Client(robot, one_plan, "pick up the block", execute=True, log_path=log).run()
    elapsed = time.perf_counter() - start
    assert 32 / 30 <= elapsed < 32 / 30 + 0.4
    entry = json.loads(log.read_text().splitlines()[0])
    assert entry["plan"] == 1 and entry["executed"] is True and len(entry["first"]) == 6


def test_example_config_builds_the_follower_without_hardware(tmp_path, calibration, monkeypatch):
    from lerobot_robot_nexarm.calibration import CalibrationError, save_calibration

    monkeypatch.chdir(tmp_path)  # calibration_dir in the example is relative
    config = ROOT / "examples" / "nexarm" / "inference.yaml"
    with pytest.raises(CalibrationError):
        client.load_follower(config)  # no calibration yet: refuse before connecting
    save_calibration(tmp_path / "calibration" / "follower" / "follower.json", calibration)
    robot = client.load_follower(config)
    assert set(robot.cameras) == {"scene", "wrist"} and not robot.is_connected


def test_payload_size_and_server_vs_network_latency_are_logged_and_printed(tmp_path, capsys):
    robot, log = Robot(), tmp_path / "client.jsonl"

    def slow_predict(task, frames):
        time.sleep(0.03)
        answer = plan_towards(0)(task, frames)
        answer["seconds"] = 0.01
        return answer

    reason = fast(robot, slow_predict, log_path=log).run(max_plans=2)
    assert reason == "plan limit reached"
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(entries) == 2
    assert entries[0]["n_frames"] == 1 and entries[1]["n_frames"] == 8
    assert entries[1]["payload_bytes"] > entries[0]["payload_bytes"] > 0
    for entry in entries:
        assert entry["server_s"] == pytest.approx(0.01)
        assert entry["latency_s"] >= 0.02
        assert entry["network_s"] == pytest.approx(max(0.0, entry["latency_s"] - entry["server_s"]))

    out = capsys.readouterr().out
    assert "server 0.01 s, network " in out
    assert "KB (1 frames)" in out and "KB (8 frames)" in out


def test_missing_server_seconds_still_logs_payload_and_omits_breakdown(tmp_path, capsys):
    robot, log = Robot(), tmp_path / "client.jsonl"

    def no_seconds_predict(task, frames):
        return {"commands": plan_towards(0)(task, frames)["commands"]}

    assert fast(robot, no_seconds_predict, log_path=log).run(max_plans=1) == "plan limit reached"
    entry = json.loads(log.read_text().splitlines()[0])
    assert entry["payload_bytes"] > 0 and entry["n_frames"] == 1
    assert entry["server_s"] is None and entry["network_s"] is None
    out = capsys.readouterr().out
    assert "server " not in out and "KB (1 frames)" in out


def test_timeout_logs_payload_size_and_prints_failure(tmp_path, capsys):
    robot, log = Robot(), tmp_path / "client.jsonl"

    def timeout_predict(task, frames):
        raise TimeoutError("timed out")

    assert fast(robot, timeout_predict, log_path=log).run() == "server: timed out"
    entry = json.loads(log.read_text().splitlines()[0])
    assert entry["payload_bytes"] > 0 and entry["n_frames"] == 1 and entry["error"] == "timed out"
    out = capsys.readouterr().out
    assert "request failed after" in out and "KB, 1 frames" in out


def test_cli_default_timeout_is_30_seconds(monkeypatch, tmp_path):
    recorded = {}

    def fake_http_predict(url, timeout):
        recorded["timeout"] = timeout
        return plan_towards(0)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "client.py",
            "--task",
            "test",
            "--fake-robot",
            "--max-plans",
            "1",
            "--log",
            str(tmp_path / "client.jsonl"),
        ],
    )
    monkeypatch.setattr(client, "http_predict", fake_http_predict)
    monkeypatch.setattr(client, "precise_sleep", lambda _: None)
    client.main()
    assert recorded["timeout"] == 30.0


def test_client_against_the_mock_server():
    pytest.importorskip("fastapi", reason="run with: uv run --with fastapi --with httpx pytest")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    server = load("server")
    api = TestClient(server.create_app(server.MockModel))
    while api.get("/health").json()["status"] == "loading":
        pass
    statuses = []

    def predict(task, frames):
        response = api.post("/predict", json={"task": task, "frames": frames})
        statuses.append(response.status_code)
        if len(statuses) == 3:
            raise OSError("stop after two plans")
        return response.json()

    robot = Robot()
    fast(robot, predict, execute=True).run()
    assert statuses == [200, 200, 200]  # also the eight-frame request with real commands is accepted
    assert robot.sent == [[0.0, 0.0, 0.0, 0.0, 0.0, 50.0]] * 64  # the mock repeats the state
