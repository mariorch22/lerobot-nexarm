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
    assert 25 <= entry["rate_hz"] <= 31
    assert "bus_rejected_replies" not in entry  # fake robot has no serial bus


def test_serial_bus_problems_are_logged_per_plan(tmp_path, capsys):
    class Bus:
        rejected_position_replies = 5  # already counted before this run

    class FlakyRobot(Robot):
        def __init__(self):
            super().__init__()
            self.bus = Bus()
            self.readback_timeouts = 1

        def send_action(self, action):
            if len(self.sent) == 3:
                self.bus.rejected_position_replies += 2
                self.readback_timeouts += 1
            return super().send_action(action)

    robot, log = FlakyRobot(), tmp_path / "client.jsonl"
    fast(robot, plan_towards(3), execute=True, log_path=log).run(max_plans=2)
    first, second = (json.loads(line) for line in log.read_text().splitlines())
    assert (first["bus_rejected_replies"], first["readback_timeouts"]) == (2, 1)
    assert (second["bus_rejected_replies"], second["readback_timeouts"]) == (0, 0)
    assert "plan 1: serial bus problems" in capsys.readouterr().out


def test_follower_exposes_serial_counters_without_connecting(tmp_path):
    from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig

    robot = NexArmFollower(NexArmFollowerConfig(port="COM_TEST", calibration_dir=tmp_path))
    assert robot.readback_timeouts == 0
    assert client.robot_io_counters(robot) == {"bus_rejected_replies": 0, "readback_timeouts": 0}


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


def test_encode_image_no_resize_preserves_native_aspect_and_rgb():
    green = np.zeros((480, 640, 3), dtype=np.uint8)
    green[..., 1] = 255
    jpeg = np.frombuffer(base64.b64decode(client.encode_image(green, resize=False)), dtype=np.uint8)
    decoded = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1]
    assert decoded.shape == (480, 640, 3)
    assert decoded[..., 1].mean() > 240 and decoded[..., 0].mean() < 15


def test_client_custom_history_and_plan_steps():
    robot, calls = Robot(), []

    def predict_n(n):
        def _fn(task, frames):
            calls.append(frames)
            assert len(frames) == 1
            decoded = cv2.imdecode(
                np.frombuffer(base64.b64decode(frames[0]["image_scene"]), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            assert decoded.shape == (480, 640, 3)
            return {"commands": [list(frames[-1]["state"])] * n, "seconds": 0.0}

        return _fn

    stop = fast(robot, predict_n(20), execute=True, history=1, plan_steps=20, resize_images=False).run(
        max_plans=2
    )
    assert stop == "plan limit reached"
    assert len(calls) == 2 and len(robot.sent) == 40

    bad = fast(robot, predict_n(32), history=1, plan_steps=20, resize_images=False).run(max_plans=1)
    assert bad == "invalid server plan: expected 20 commands"


def test_resolve_policy_settings_auto_negotiates_and_respects_overrides():
    pi05_health = {"status": "ready", "policy_type": "pi05", "n_obs_steps": 1, "n_action_steps": 20}
    assert client.resolve_policy_settings(pi05_health, history=None, plan_steps=None, resize_images=None) == (
        1,
        20,
        False,
    )

    flux_health = {"status": "ready", "policy_type": "flux3", "n_obs_steps": 8, "n_action_steps": 32}
    assert client.resolve_policy_settings(flux_health, history=None, plan_steps=None, resize_images=None) == (
        8,
        32,
        True,
    )

    assert client.resolve_policy_settings(None, history=None, plan_steps=None, resize_images=None) == (
        8,
        32,
        True,
    )
    assert client.resolve_policy_settings(pi05_health, history=4, plan_steps=16, resize_images=True) == (
        4,
        16,
        True,
    )


def test_http_predict_and_require_ready_send_bearer_token(monkeypatch):
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen = []

    class FakeResponse:
        def __init__(self, payload: dict):
            self._buf = io.BytesIO(json.dumps(payload).encode())

        def read(self, *args):
            return self._buf.read(*args)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        seen.append((req.full_url, dict(req.header_items())))
        return FakeResponse(
            {"status": "ready", "policy_type": "flux3", "n_obs_steps": 8, "n_action_steps": 32}
        )

    monkeypatch.setattr(client.urllib.request, "urlopen", fake_urlopen)
    health = client.require_ready("https://demo.modal.run", 10.0, auth_token="secret123")
    assert health["status"] == "ready"
    assert seen[0][1].get("Authorization") == "Bearer secret123"

    auth_seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            self.rfile.read(length)
            auth_seen.append(self.headers.get("Authorization"))
            body = json.dumps({"commands": [[0.0] * 6] * 32, "seconds": 0.1}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        predict = client.http_predict(f"http://127.0.0.1:{srv.server_port}", 5.0, auth_token="secret123")
        try:
            out = predict("move block", [{"image_scene": "a", "image_wrist": "b", "state": [0.0] * 6}])
            assert len(out["commands"]) == 32
        finally:
            predict.close()
    finally:
        srv.shutdown()
        srv.server_close()
    assert auth_seen == ["Bearer secret123"]


def test_cli_auto_negotiates_from_health_and_uses_env_auth_token(monkeypatch, tmp_path):
    captured = {}

    def fake_probe(url, timeout, *, auth_token=None):
        captured["probe"] = (url, timeout, auth_token)
        return {
            "status": "ready",
            "model": "pi05 (L20)",
            "policy_type": "pi05",
            "n_obs_steps": 1,
            "n_action_steps": 20,
        }

    def fake_http_predict(url, timeout, *, auth_token=None):
        captured["predict"] = (url, timeout, auth_token)

        def _fn(task, frames):
            captured["frames_len"] = len(frames)
            return {"commands": [list(frames[-1]["state"])] * 20, "seconds": 0.0}

        return _fn

    monkeypatch.setenv("NEXARM_API_TOKEN", "env-token-42")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "client.py",
            "--url",
            "https://demo.modal.run",
            "--task",
            "pick up pawn",
            "--fake-robot",
            "--max-plans",
            "1",
            "--log",
            str(tmp_path / "client.jsonl"),
        ],
    )
    monkeypatch.setattr(client, "probe_health", fake_probe)
    monkeypatch.setattr(client, "http_predict", fake_http_predict)
    monkeypatch.setattr(client, "precise_sleep", lambda _: None)
    client.main()

    assert captured["probe"] == ("https://demo.modal.run", 180.0, "env-token-42")
    assert captured["predict"] == ("https://demo.modal.run", 30.0, "env-token-42")
    assert captured["frames_len"] == 1
    raw_log = (tmp_path / "client.jsonl").read_text()
    assert "env-token-42" not in raw_log
    lines = [json.loads(line) for line in raw_log.splitlines()]
    assert lines[0]["type"] == "run_header"
    assert lines[0]["health"]["policy_type"] == "pi05"
    assert lines[0]["cli"]["url"] == "https://demo.modal.run"
    assert lines[0]["cli"]["history"] == 1
    assert lines[0]["cli"]["plan_steps"] == 20
    assert lines[1]["n_frames"] == 1 and len(lines[1]["first"]) == 6


def test_run_header_sanitizes_url_and_excludes_auth_token(monkeypatch, tmp_path):
    secret = "super-secret-token-xyz"
    monkeypatch.setenv("NEXARM_API_TOKEN", secret)
    monkeypatch.setattr(
        client,
        "probe_health",
        lambda url, timeout, **kw: {
            "status": "ready",
            "model": "L20 (clean108)",
            "policy_type": "flux3",
            "n_obs_steps": 8,
            "history_snapshots": 2,
            "image_indices": [0, 7],
            "n_action_steps": 32,
            "adapter_repo": "Mario12355/demo",
            "adapter_revision": "abc123",
            "base_revision": "base999",
        },
    )
    monkeypatch.setattr(
        client,
        "http_predict",
        lambda url, timeout, **kw: (
            lambda task, frames: {"commands": [list(frames[-1]["state"])] * 32, "seconds": 0.0}
        ),
    )
    monkeypatch.setattr(client, "precise_sleep", lambda _: None)
    log_path = tmp_path / "header.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "client.py",
            "--url",
            f"https://user:{secret}@example.com:8443/predict?token={secret}#frag",
            "--task",
            "pick up pawn",
            "--fake-robot",
            "--max-plans",
            "1",
            "--reduce-payload",
            "--prefetch-steps",
            "4",
            "--blend-steps",
            "2",
            "--stable-timeout",
            "7.5",
            "--stable-arm-tol",
            "1.5",
            "--stable-gripper-tol",
            "4.0",
            "--log",
            str(log_path),
        ],
    )
    client.main()
    raw = log_path.read_text(encoding="utf-8")
    assert secret not in raw
    assert "auth_token" not in raw
    header = json.loads(raw.splitlines()[0])
    assert header["type"] == "run_header"
    assert header["robot_mode"] == "fake"
    assert header["config_path"] is None
    assert header["health"]["adapter_repo"] == "Mario12355/demo"
    assert header["health"]["adapter_revision"] == "abc123"
    assert header["health"]["base_revision"] == "base999"
    assert header["cli"] == {
        "url": "https://example.com:8443/predict",
        "task": "pick up pawn",
        "execute": False,
        "plan_steps": 32,
        "history": 8,
        "resize_images": True,
        "reduce_payload": True,
        "prefetch_steps": 4,
        "blend_steps": 2,
        "arm_jump": 15.0,
        "gripper_jump": 30.0,
        "max_arm_travel": None,
        "so101_mapping": None,
        "so101_mapping_sha256": None,
        "stable_timeout": 7.5,
        "stable_arm_tol": 1.5,
        "stable_gripper_tol": 4.0,
        "anchor_guard": True,  # health reports flux3
        "anchor_state_arm_limit": 35.0,
        "anchor_state_gripper_limit": 70.0,
    }


def test_prefetch_overlaps_inference_skips_stale_steps_and_avoids_backward_jump(tmp_path):
    robot, calls = Robot(), []
    log = tmp_path / "prefetch.jsonl"

    def smooth_predict(task, frames):
        calls.append(frames)
        time.sleep(0.06)
        base = float(frames[-1]["state"][0])
        return {
            "commands": [[base + 0.5 * (i + 1), 0.0, 0.0, 0.0, 0.0, 50.0] for i in range(15)],
            "seconds": 0.06,
        }

    runner = client.Client(
        robot,
        smooth_predict,
        "pick up pawn",
        execute=True,
        fps=60.0,
        log_path=log,
        history=1,
        plan_steps=15,
        resize_images=False,
        prefetch_steps=7,
    )
    assert runner.run(max_plans=3) == "plan limit reached"
    assert len(calls) == 3  # no extra speculative call after max_plans
    assert len(robot.sent) == 15 + 8 + 8

    # Smooth monotonic trajectory with zero backward jump across chunk seams
    pan = [cmd[0] for cmd in robot.sent]
    assert all(b > a for a, b in zip(pan[:-1], pan[1:], strict=True)), pan

    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["skipped_steps"] for e in entries] == [0, 7, 7]
    assert entries[1]["wait_s"] < 0.04 and entries[2]["wait_s"] < 0.04


def test_prefetch_validation_and_jump_guard_still_blocks_bad_sliced_plan():
    robot = Robot()
    with pytest.raises(ValueError, match="prefetch_steps"):
        client.Client(robot, plan_towards(0), "x", plan_steps=15, prefetch_steps=15)
    with pytest.raises(ValueError, match="prefetch_steps"):
        client.Client(robot, plan_towards(0), "x", plan_steps=15, prefetch_steps=-1)

    call_n = 0

    def bad_second_plan(task, frames):
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            return {"commands": [[0.0, 0.0, 0.0, 0.0, 0.0, 50.0] for _ in range(15)]}
        # Command index 7 (after skip=7) jumps 40 degrees -> must be rejected by jump guard!
        cmds = [[0.0, 0.0, 0.0, 0.0, 0.0, 50.0] for _ in range(15)]
        cmds[7][0] = 40.0
        return {"commands": cmds}

    reason = client.Client(
        robot,
        bad_second_plan,
        "x",
        execute=True,
        fps=2000.0,
        arm_jump=15.0,
        history=1,
        plan_steps=15,
        prefetch_steps=7,
    ).run(max_plans=3)
    assert reason.startswith("jump guard rejected plan 2: shoulder_pan")
    assert len(robot.sent) == 15


def test_wait_stable_state_discards_stale_first_read():
    reads = 0

    class FlakyStartupRobot:
        def get_observation(self):
            nonlocal reads
            reads += 1
            pan = -56.7 if reads == 1 else -15.0
            return dict(zip(client.KEYS, [pan, 0.0, 0.0, 0.0, 0.0, 50.0], strict=True))

    settled = client.wait_stable_state(FlakyStartupRobot(), arm_jump=15.0, gripper_jump=30.0, delay_s=0.0)
    assert reads == 3
    assert settled == [-15.0, 0.0, 0.0, 0.0, 0.0, 50.0]


def test_wait_stable_state_raises_when_moving_and_succeeds_after_settling():
    step = 0

    class MovingRobot:
        def get_observation(self):
            nonlocal step
            step += 1
            return dict(zip(client.KEYS, [step * 10.0, 0.0, 0.0, 0.0, 0.0, 50.0], strict=True))

    with pytest.raises(RuntimeError, match="arm did not stabilize"):
        client.wait_stable_state(
            MovingRobot(), arm_jump=2.0, gripper_jump=5.0, timeout_s=0.5, delay_s=0.0, max_reads=5
        )

    reads = 0

    class SettlingRobot:
        def get_observation(self):
            nonlocal reads
            reads += 1
            pan = reads * 10.0 if reads <= 3 else 30.0
            return dict(zip(client.KEYS, [pan, 0.0, 0.0, 0.0, 0.0, 50.0], strict=True))

    settled = client.wait_stable_state(
        SettlingRobot(), arm_jump=2.0, gripper_jump=5.0, timeout_s=1.0, delay_s=0.0
    )
    assert reads == 4
    assert settled[0] == 30.0


def test_main_exits_1_and_logs_startup_unstable_without_calling_predict(monkeypatch, tmp_path):
    disconnected = []
    predict_calls = []
    read_n = 0

    class UnstableRobot:
        def connect(self):
            pass

        def disconnect(self):
            disconnected.append(True)

        def get_observation(self):
            nonlocal read_n
            read_n += 1
            return dict(zip(client.KEYS, [read_n * 25.0, 0.0, 0.0, 0.0, 0.0, 50.0], strict=True))

    def fake_http_predict(url, timeout, **kw):
        def _fn(task, frames):
            predict_calls.append(1)
            return {"commands": [[0.0] * 6] * 32, "seconds": 0.0}

        return _fn

    log_path = tmp_path / "unstable.jsonl"
    monkeypatch.setattr(
        client,
        "require_ready",
        lambda url, timeout, **kw: {"status": "ready", "n_obs_steps": 8, "n_action_steps": 32},
    )
    monkeypatch.setattr(client, "load_follower", lambda path: UnstableRobot())
    monkeypatch.setattr(client, "http_predict", fake_http_predict)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "client.py",
            "--task",
            "test",
            "--config",
            "robot.yaml",
            "--stable-timeout",
            "0.05",
            "--stable-arm-tol",
            "2.0",
            "--log",
            str(log_path),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        client.main()
    assert exc_info.value.code == 1
    assert predict_calls == []
    assert disconnected == [True]
    entries = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert entries[-1]["phase"] == "startup_unstable"
    assert entries[-1]["executed"] is False
    assert entries[-1]["sent_commands"] == 0


def test_blend_commands_ramps_smoothly_from_tail_to_new_plan():
    tail = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 4
    cmds = [[10.0, -5.0, 0.0, 0.0, 0.0, 100.0] for _ in range(6)]
    out = client.blend_commands(tail, cmds)
    assert [c[0] for c in out] == pytest.approx([2.0, 4.0, 6.0, 8.0, 10.0, 10.0])
    assert [c[1] for c in out] == pytest.approx([-1.0, -2.0, -3.0, -4.0, -5.0, -5.0])
    assert [c[5] for c in out] == pytest.approx([20.0, 40.0, 60.0, 80.0, 100.0, 100.0])


def test_prefetch_with_blend_steps_prevents_seam_jump_and_preserves_steady_state():
    def lagged_predict_factory():
        call_n = 0

        def _predict(task, frames):
            nonlocal call_n
            call_n += 1
            base = float(frames[-1]["state"][0])
            # Plan 1 accelerates rapidly (+3 deg/tick); Plan 2+ sees no velocity from 1 static
            # frame and holds/slowly drifts near `base`, causing a -18 deg jump at skip=6.
            step_delta = 3.0 if call_n == 1 else 0.0
            return {
                "commands": [[base + step_delta * (i + 1), 0.0, 0.0, 0.0, 0.0, 50.0] for i in range(24)],
                "seconds": 0.0,
            }

        return _predict

    # Without blend_steps, fast motion across skip=6 creates a -18 deg jump at seam -> rejected!
    rejected = client.Client(
        Robot(),
        lagged_predict_factory(),
        "fast",
        execute=True,
        fps=2000.0,
        arm_jump=15.0,
        history=1,
        plan_steps=24,
        resize_images=False,
        prefetch_steps=6,
        blend_steps=0,
    ).run(max_plans=2)
    assert rejected.startswith("jump guard rejected plan 2:")

    # With blend_steps=4, the 4 overlapping tail ticks ramp smoothly into the new chunk!
    robot = Robot()
    reason = client.Client(
        robot,
        lagged_predict_factory(),
        "fast",
        execute=True,
        fps=2000.0,
        arm_jump=15.0,
        history=1,
        plan_steps=24,
        resize_images=False,
        prefetch_steps=6,
        blend_steps=4,
    ).run(max_plans=3)
    assert reason == "plan limit reached"
    assert len(robot.sent) == 20 + 14 + 18
    pan = [cmd[0] for cmd in robot.sent]
    assert max(abs(b - a) for a, b in zip(pan[:-1], pan[1:], strict=True)) <= 15.0


def test_resolve_image_indices():
    assert client.resolve_image_indices({"image_indices": [7, 0, 7]}, 8) == [0, 7]
    assert client.resolve_image_indices({"history_snapshots": 2}, 8) == [0, 7]
    assert client.resolve_image_indices({"history_snapshots": 1}, 8) == [7]
    assert client.resolve_image_indices({"image_indices": [99]}, 8) is None
    assert client.resolve_image_indices(None, 8) is None


def test_reduce_payload_encodes_only_snapshots_lazily_and_keeps_all_states(monkeypatch):
    encode_calls = []
    real_encode = client.encode_image

    def counting_encode(rgb, quality=90, *, resize=True):
        encode_calls.append(int(rgb[0, 0, 0]))
        return real_encode(rgb, quality, resize=resize)

    monkeypatch.setattr(client, "encode_image", counting_encode)

    robot = Robot()
    runner = client.Client(
        robot,
        plan_towards(0),
        "test",
        history=8,
        plan_steps=32,
        reduce_payload=True,
        image_indices=[0, 7],
    )
    # Feed 8 distinct ticks: observe() must NOT JPEG-encode anything.
    for i in range(8):
        robot.state = [float(i), 0.0, 0.0, 0.0, 0.0, 50.0]
        robot.image = np.full((64, 64, 3), i * 20, dtype=np.uint8)
        runner.observe()
    assert encode_calls == []

    # Episode start (k=1): only index 0 encoded.
    encoded_1 = runner._build_request_frames(list(runner.frames)[:1])
    assert len(encoded_1) == 1 and "image_scene" in encoded_1[0] and "image_wrist" in encoded_1[0]
    assert len(encode_calls) == 2

    # Partial window (k=3, pad=5): indices 0 and 2 encoded.
    encode_calls.clear()
    encoded_3 = runner._build_request_frames(list(runner.frames)[:3])
    assert [i for i, f in enumerate(encoded_3) if "image_scene" in f] == [0, 2]
    assert [f["state"][0] for f in encoded_3] == [0.0, 1.0, 2.0]
    assert len(encode_calls) == 4

    # Full window (k=8): only indices 0 and 7 encoded (4 JPEG calls instead of 16), all 8 states preserved.
    encode_calls.clear()
    encoded_8 = runner._build_request_frames(list(runner.frames))
    assert [i for i, f in enumerate(encoded_8) if "image_scene" in f] == [0, 7]
    assert [i for i, f in enumerate(encoded_8) if "image_wrist" in f] == [0, 7]
    assert [f["state"][0] for f in encoded_8] == [float(i) for i in range(8)]
    assert len(encode_calls) == 4

    # Payload is dramatically smaller than full 8-frame encoding.
    full_runner = client.Client(
        robot, plan_towards(0), "test", history=8, plan_steps=32, reduce_payload=False
    )
    full_runner.frames = runner.frames
    encoded_full = full_runner._build_request_frames(list(full_runner.frames))
    assert all("image_scene" in f and "image_wrist" in f for f in encoded_full)
    full_size = len(client.encode_request_body("test", encoded_full))
    reduced_size = len(client.encode_request_body("test", encoded_8))
    assert reduced_size < full_size * 0.4


def test_http_predict_keep_alive_reconnect_timeout_and_http_error():
    import threading
    import urllib.error
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    lock = threading.Lock()
    client_addrs = []
    call_count = 0
    mode = {"action": "keepalive"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            nonlocal call_count
            length = int(self.headers["Content-Length"])
            self.rfile.read(length)
            with lock:
                call_count += 1
                n = call_count
                client_addrs.append(self.client_address)
                action = mode["action"]
            if action == "drop_without_header" and n == 1:
                body = json.dumps({"commands": [[1.0] * 6], "seconds": 0.0}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True
                return
            if action == "sleep":
                time.sleep(0.35)
                return
            if action == "unauth":
                body = json.dumps({"detail": "nope"}).encode()
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({"commands": [[float(n)] * 6], "seconds": 0.0}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    frame = [{"image_scene": "a", "image_wrist": "b", "state": [0.0] * 6}]
    try:
        # 1) 4 sequential calls reuse exactly 1 TCP connection.
        predict = client.http_predict(f"http://127.0.0.1:{srv.server_port}", timeout=0.15)
        try:
            for _ in range(4):
                predict("t", frame)
            assert len(set(client_addrs)) == 1

            # 2) Server closes connection unexpectedly -> next call reconnects transparently.
            client_addrs.clear()
            call_count = 0
            mode["action"] = "drop_without_header"
            assert predict("t", frame)["commands"][0][0] == 1.0
            mode["action"] = "keepalive"
            assert predict("t", frame)["commands"][0][0] == 2.0
            assert len(set(client_addrs)) == 2

            # 3) Timeout raises immediately (no retry), closes socket, next call works.
            call_count = 0
            mode["action"] = "sleep"
            with pytest.raises(TimeoutError):
                predict("t", frame)
            assert call_count == 1
            mode["action"] = "keepalive"
            assert predict("t", frame)["commands"][0][0] == 2.0

            # 4) Non-2xx raises HTTPError (OSError subclass) with status code.
            mode["action"] = "unauth"
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                predict("t", frame)
            assert exc_info.value.code == 401
        finally:
            predict.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_inference_yamls_match_record_camera_settings():
    import yaml

    root = Path(__file__).resolve().parents[1]
    fields = ("index_or_path", "width", "height", "fps", "fourcc")
    record = yaml.safe_load((root / "examples/nexarm/record.yaml").read_text(encoding="utf-8"))
    ref_cams = record["robot"]["cameras"]
    assert set(ref_cams) >= {"scene", "wrist"}

    candidates = [
        root / "examples/nexarm/inference.yaml",
        root / "examples/nexarm/inference_f3a_live.yaml",
    ]
    optional = root / "outputs/lab13/inference_act_lab13.yaml"
    if optional.is_file():
        candidates.append(optional)

    for path in candidates:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cams = cfg["robot"]["cameras"]
        for name in ("scene", "wrist"):
            assert name in cams, f"{path}: missing camera '{name}'"
            for field in fields:
                assert cams[name].get(field) == ref_cams[name].get(field), (
                    f"{path}: {name}.{field} ({cams[name].get(field)!r}) != "
                    f"record.yaml ({ref_cams[name].get(field)!r})"
                )


def test_eval_preset_locks_defaults_rejects_conflicts_and_requires_mapping(monkeypatch, tmp_path):
    mapping_path = tmp_path / "map.json"
    mapping_path.write_text("{}", encoding="utf-8")
    mapping_digest = client.mapping_sha256(mapping_path)
    monkeypatch.setattr(client, "EVAL_PRESET_MAPPING", mapping_path)
    monkeypatch.setattr(client, "load_so101_mapping", lambda path, **kw: None)
    monkeypatch.setattr(
        client,
        "probe_health",
        lambda url, timeout, **kw: {
            "status": "ready",
            "model": "mock",
            "policy_type": "flux3",
            "n_obs_steps": 8,
            "n_action_steps": 20,
            "so101_mapping_sha256": mapping_digest,
        },
    )
    monkeypatch.setattr(
        client,
        "http_predict",
        lambda url, timeout, **kw: (
            lambda task, frames: {"commands": [list(frames[-1]["state"])] * 32, "seconds": 0.0}
        ),
    )
    monkeypatch.setattr(client, "precise_sleep", lambda _: None)

    # 1) Happy path: locks preset values and logs eval_preset=True.
    log_path = tmp_path / "preset.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "client.py",
            "--eval-preset",
            "--task",
            "pick up pawn",
            "--fake-robot",
            "--max-plans",
            "1",
            "--log",
            str(log_path),
        ],
    )
    client.main()
    header = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert header["eval_preset"] is True
    assert header["cli"]["prefetch_steps"] == 0
    assert header["cli"]["blend_steps"] == 0
    assert header["cli"]["plan_steps"] == 32
    assert header["cli"]["arm_jump"] == 15.0
    assert header["cli"]["gripper_jump"] == 30.0
    assert header["cli"]["so101_mapping"] == str(mapping_path)

    # 2) Conflicting flag rejected.
    monkeypatch.setattr(
        sys,
        "argv",
        ["client.py", "--eval-preset", "--prefetch-steps", "4", "--task", "t", "--fake-robot"],
    )
    with pytest.raises(SystemExit) as exc_info:
        client.main()
    assert exc_info.value.code == 2

    # 3) Missing mapping rejected.
    missing = tmp_path / "does_not_exist.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["client.py", "--eval-preset", "--so101-mapping", str(missing), "--task", "t", "--fake-robot"],
    )
    with pytest.raises(SystemExit) as exc_info:
        client.main()
    assert exc_info.value.code == 2

    # 4) Without --fake-robot/--sim/--config, --eval-preset defaults to examples/nexarm/inference_f3a_live.yaml.
    loaded_configs: list[Path] = []

    class DummyRobot:
        def connect(self):
            pass

        def disconnect(self):
            pass

        def get_observation(self):
            return {
                **dict(zip(client.KEYS, [0.0, 0.0, 0.0, 0.0, 0.0, 50.0], strict=True)),
                "scene": np.zeros((48, 64, 3), dtype=np.uint8),
                "wrist": np.zeros((48, 64, 3), dtype=np.uint8),
            }

    monkeypatch.setattr(
        client,
        "require_ready",
        lambda url, timeout, **kw: {
            "status": "ready",
            "model": "mock",
            "policy_type": "flux3",
            "n_obs_steps": 8,
            "n_action_steps": 32,
            "so101_mapping_sha256": mapping_digest,
        },
    )
    monkeypatch.setattr(
        client,
        "load_follower",
        lambda path: loaded_configs.append(path) or DummyRobot(),
    )
    monkeypatch.setattr(client, "wait_stable_state", lambda *a, **kw: [0.0, 0.0, 0.0, 0.0, 0.0, 50.0])
    default_cfg_log = tmp_path / "preset_default_cfg.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "client.py",
            "--eval-preset",
            "--task",
            "pick up pawn",
            "--max-plans",
            "1",
            "--log",
            str(default_cfg_log),
        ],
    )
    client.main()
    assert loaded_configs == [Path("examples/nexarm/inference_f3a_live.yaml")]
    default_header = json.loads(default_cfg_log.read_text(encoding="utf-8").splitlines()[0])
    assert default_header["config_path"] == str(Path("examples/nexarm/inference_f3a_live.yaml"))
    assert default_header["cli"]["so101_mapping_sha256"] == mapping_digest


def test_mapping_sha256_guard_match_mismatch_and_eval_preset_required(monkeypatch, tmp_path):
    v1_map = tmp_path / "v1.json"
    v2_map = tmp_path / "v2.json"
    v1_map.write_text('{"gripper":{"k":1.0}}\n', encoding="utf-8")
    v2_map.write_text('{"gripper":{"k":0.4}}\n', encoding="utf-8")
    d1 = client.mapping_sha256(v1_map)
    d2 = client.mapping_sha256(v2_map)
    assert d1 != d2

    # Unit checks for helper.
    assert client.verify_mapping_compatibility({"so101_mapping_sha256": d2}, v2_map, eval_preset=True) == d2
    with pytest.raises(ValueError, match="mismatch"):
        client.verify_mapping_compatibility({"so101_mapping_sha256": d1}, v2_map, eval_preset=False)
    with pytest.raises(ValueError, match="no --so101-mapping"):
        client.verify_mapping_compatibility({"so101_mapping_sha256": d1}, None, eval_preset=False)
    with pytest.raises(ValueError, match="so101_mapping_sha256"):
        client.verify_mapping_compatibility({"status": "ready"}, v2_map, eval_preset=True)

    # CLI check: mismatch aborts with Exit 1 BEFORE robot.connect() / predict().
    connected = []
    predict_calls = []

    class GuardRobot:
        def connect(self):
            connected.append(True)

        def disconnect(self):
            pass

    monkeypatch.setattr(client, "load_follower", lambda path: GuardRobot())
    monkeypatch.setattr(client, "load_so101_mapping", lambda path, **kw: None)
    monkeypatch.setattr(
        client,
        "require_ready",
        lambda url, timeout, **kw: {
            "status": "ready",
            "policy_type": "flux3",
            "n_obs_steps": 8,
            "n_action_steps": 32,
            "so101_mapping_sha256": d1,
        },
    )
    monkeypatch.setattr(
        client,
        "http_predict",
        lambda url, timeout, **kw: lambda task, frames: predict_calls.append(1),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "client.py",
            "--task",
            "pick",
            "--config",
            "examples/nexarm/inference_f3a_live.yaml",
            "--so101-mapping",
            str(v2_map),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        client.main()
    assert exc_info.value.code == 1
    assert connected == []
    assert predict_calls == []


class LaggingRobot(Robot):
    """Follower whose measured elbow stays `lag` degrees behind the last command (like a real servo)."""

    def __init__(self, lag: float):
        super().__init__()
        self.lag = lag

    def send_action(self, action):
        sent = super().send_action(action)
        self.state[2] = float(action["elbow_flex.pos"]) - self.lag
        return sent


def anchored_plan(task, frames):
    """Delta-style fake policy: continue from the last sent command (else the state) by +0.5 deg/step."""
    anchor = frames[-1]["last_command"] or frames[-1]["state"]
    return {"commands": [[v + 0.5 * (i + 1) for v in anchor[:5]] + [anchor[5]] for i in range(32)]}


def test_lagging_follower_trips_the_state_anchored_guard_but_not_the_command_anchored_one():
    reason = fast(LaggingRobot(lag=20.0), anchored_plan, execute=True).run(max_plans=3)
    assert "elbow_flex" in reason and "(command 1)" in reason  # legacy: plan 2 rejected

    robot = LaggingRobot(lag=20.0)
    reason = fast(robot, anchored_plan, execute=True, anchor_guard=True).run(max_plans=3)
    assert reason == "plan limit reached"
    assert len(robot.sent) == 96
    assert all(b[0] - a[0] == pytest.approx(0.5) for a, b in zip(robot.sent, robot.sent[1:], strict=False))


def test_command_anchored_guard_still_rejects_real_problems(tmp_path):
    reason = fast(LaggingRobot(lag=50.0), anchored_plan, execute=True, anchor_guard=True).run(max_plans=3)
    assert "vs last sent command" in reason and "elbow_flex" in reason  # pose far from command

    calls = []

    def jumping_plan(task, frames):
        calls.append(1)
        plan = anchored_plan(task, frames)["commands"]
        if len(calls) == 2:
            plan = [[v + 20.0 for v in cmd[:5]] + [cmd[5]] for cmd in plan]
        return {"commands": plan}

    robot = Robot()
    reason = fast(robot, jumping_plan, execute=True, anchor_guard=True).run(max_plans=3)
    assert "shoulder_pan" in reason and "(command 1)" in reason and len(robot.sent) == 32

    def far_from_pose(task, frames):
        anchor = frames[-1]["last_command"] or frames[-1]["state"]
        return {"commands": [anchor[:5] + [anchor[5] + 75.0]] * 32}

    # A plan that continues the last command but ends up far from the measured pose is still refused.
    robot = Robot()
    loop = fast(robot, far_from_pose, execute=True, anchor_guard=True, gripper_jump=100.0)
    loop.last_sent, loop.last_command = list(robot.state), list(robot.state)
    assert "gripper" in (reason := loop.run(max_plans=1)) and "vs measured state" in reason
    assert robot.sent == []


def test_anchor_guard_is_inactive_in_dry_run_and_for_pi05_by_default():
    reason = fast(LaggingRobot(lag=20.0), anchored_plan, anchor_guard=True).run(max_plans=2)
    assert reason == "plan limit reached"  # dry-run never sends, so the legacy state guard applies
    assert client.resolve_anchor_guard("auto", {"policy_type": "flux3"}) is True
    assert client.resolve_anchor_guard("auto", {"policy_type": "pi05"}) is False
    assert client.resolve_anchor_guard("auto", None) is False
    assert client.resolve_anchor_guard("on", {"policy_type": "pi05"}) is True
    assert client.resolve_anchor_guard("off", {"policy_type": "flux3"}) is False
    assert client.Client(Robot(), anchored_plan, "t").anchor_guard is False


@pytest.mark.parametrize(("policy_type", "expected"), [("flux3", True), ("pi05", False)])
def test_cli_enables_anchor_guard_only_for_flux3(monkeypatch, tmp_path, policy_type, expected):
    health = {"status": "ready", "model": "m", "policy_type": policy_type}
    health.update(n_obs_steps=1, n_action_steps=32)
    seen = {}
    real_client = client.Client

    def spy(*args, **kwargs):
        seen["anchor_guard"] = kwargs["anchor_guard"]
        return real_client(*args, **kwargs)

    monkeypatch.setattr(client, "probe_health", lambda url, timeout, **kw: health)
    monkeypatch.setattr(client, "http_predict", lambda url, timeout, **kw: anchored_plan)
    monkeypatch.setattr(client, "Client", spy)
    monkeypatch.setattr(client, "precise_sleep", lambda _: None)
    log = tmp_path / "client.jsonl"
    argv = ["client.py", "--task", "t", "--fake-robot", "--max-plans", "1", "--log", str(log)]
    monkeypatch.setattr(sys, "argv", argv)
    client.main()
    assert seen["anchor_guard"] is expected
    header = json.loads(log.read_text().splitlines()[0])
    assert header["cli"]["anchor_guard"] is expected and header["cli"]["anchor_state_arm_limit"] == 35.0
