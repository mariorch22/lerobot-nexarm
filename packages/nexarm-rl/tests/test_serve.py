"""nexarm_rl.serve: warmup before ready, the Queens Kiss live page, and the nexarm_server extension points.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/tests/test_server.py: warmup and qk_live parts).
The Flux3/joint-frame parts of that file test nexarm_server, which has its own tests. No model weights,
no network: FastAPI's TestClient calls the app in-process.

    uv run --no-sync pytest packages/nexarm-rl/tests/test_serve.py -q
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from nexarm_rl import serve as server  # noqa: E402
from nexarm_rl.serve.live import QKLiveMonitor  # noqa: E402
from nexarm_server.app import create_app as create_server_app  # noqa: E402
from nexarm_server.images import decode_image  # noqa: E402
from nexarm_server.models import MockModel  # noqa: E402
from nexarm_server.schema import Frame  # noqa: E402

HOME = [-2.4, 52.0, -35.9, 13.4, 0.5, 41.4]  # robot frame


def wait_for(http: TestClient, status: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while (health := http.get("/health").json())["status"] != status:
        assert time.monotonic() < deadline, f"server stayed {health['status']}, expected {status}"
        time.sleep(0.01)
    return health


def test_warmup_request_looks_like_a_client_request():
    request = server.warmup_request("pawn", 8)
    assert request.task == "pawn" and len(request.frames) == 8
    assert decode_image(request.frames[0].image_scene).shape == (3, 256, 256)
    assert request.frames[0].last_command == request.frames[0].state  # an arm holding still


def test_server_is_ready_only_after_the_warmup_plans():
    release = threading.Event()
    seen = []

    class Slow(MockModel):
        name = "slow mock"
        n_obs_steps = 8

        def predict(self, request):
            seen.append(request)
            release.wait(5)
            return super().predict(request)

    with TestClient(server.create_app(Slow, warmup_runs=2, warmup_task="pawn")) as http:
        wait_for(http, "warmup")
        frame = {"image_scene": "x", "image_wrist": "y", "state": [0, 0, 0, 0, 0, 50]}
        refused = http.post("/predict", json={"task": "pawn", "frames": [frame]})
        assert refused.status_code == 503 and "warmup" in refused.json()["detail"]

        release.set()
        health = wait_for(http, "ready")
        assert health["model"] == "slow mock" and len(health["warmup_s"]) == 2
        assert [request.task for request in seen] == ["pawn", "pawn"]
        assert all(len(request.frames) == 8 for request in seen)

        answer = http.post("/predict", json={"task": "pawn", "frames": [frame]})
        assert answer.status_code == 200 and len(answer.json()["commands"]) == 32


def test_no_warmup_runs_means_ready_right_after_loading():
    with TestClient(server.create_app(MockModel, warmup_runs=0)) as http:
        health = wait_for(http, "ready")
        assert health["warmup_s"] == [] and health["joint_map"] is None and health["qk_live"] is None


def test_queens_kiss_live_keeps_the_measurement_frame_and_survives_a_blocked_prediction(monkeypatch):
    block = threading.Event()
    pending = threading.Event()
    resume = threading.Event()
    replies = []

    class Runner:
        started = False
        track, split, horizon, max_bursts, grid_max_px = 2, 96, 334, 8, 3.0

        def __init__(self, *args, on_measurement_frame, **kwargs):
            self.publish = on_measurement_frame

        def reset(self, state):
            self.started, self.stage, self.t = True, "measure", 110
            self.abort_reason = ""
            self.events = []

        def step(self, state, scene, wrist):
            pose = SimpleNamespace(
                detected=True,
                state="lying",
                confidence=0.95,
                presence=1.0,
                visibility=(1, 1, 1),
                uv=((50, 50), (60, 60), (70, 70)),
                grasp_xyz_m=None,
                angle_deg=None,
                position_uncertainty_mm=None,
                angle_uncertainty_deg=None,
                surface=None,
                valid=False,
                rejection_reason="calibration",
            )
            rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            self.publish(rgb, pose, 1, 1, 4, float("inf"), False)
            if pending.is_set():
                return [state]  # the next episode has a distinct ID
            if block.is_set():
                pending.set()
                assert resume.wait(5)
                self.stage = "abort"
                self.abort_reason = "no valid King measurement"
            return [state]

    # was sys.modules["qk_pipeline"]; QKPipelineModel imports the runner lazily from nexarm_rl.qk.pipeline
    monkeypatch.setitem(sys.modules, "nexarm_rl.qk.pipeline", SimpleNamespace(QKPipelineRunner=Runner))
    paths = [Path("test.pt")] * 4
    with TestClient(server.create_app(lambda: server.QKPipelineModel(*paths), warmup_runs=1)) as http:
        assert wait_for(http, "ready")["qk_live"] == "/qk/live"
        assert http.get("/qk/live").status_code == 200
        assert http.get("/qk/live/state").json() == {"status": "waiting"}
        request = server.warmup_request("Queens Kiss", 1).model_dump()
        block.set()
        worker = threading.Thread(target=lambda: replies.append(http.post("/predict", json=request)))
        worker.start()
        try:
            assert pending.wait(3)
            data = http.get("/qk/live/state").json()
            assert data["busy"] and data["stage"] == "measure"
            assert data["image"]["id"] == data["measurement"]["id"]
            assert data["measurement"]["uv"][1] == [60.0, 60.0]
            assert data["measurement"]["grid_px"] is None
            assert data["image"]["jpeg"]
        finally:
            resume.set()
            worker.join(5)
        assert replies[0].status_code == 200
        previous_id = data["image"]["id"]
        after = http.get("/qk/live/state", params={"frame_id": previous_id, "after": data["revision"]}).json()
        assert after["revision"] != data["revision"]
        assert after["stage"] == "abort" and not after["busy"]
        assert after["reason"] == "no valid King measurement"
        assert after["image"] == {"id": previous_id, "source": "measurement"}
        scene = http.get("/qk/live/state", params={"camera": "scene"}).json()
        assert scene["image"]["jpeg"] == request["frames"][0]["image_scene"]
        assert http.post("/predict", json=request).status_code == 200
        next_run = http.get("/qk/live/state").json()
        assert next_run["episode"] == data["episode"] + 1
        assert next_run["image"]["id"] != previous_id


def test_live_camera_and_policy_change_together():
    live = QKLiveMonitor()
    runner = SimpleNamespace(
        stage="model1",
        track=1,
        t=0,
        split=96,
        horizon=334,
        max_bursts=8,
        grid_max_px=3.0,
        abort_reason="",
        m1=SimpleNamespace(last_base_step=np.zeros(6), last_policy_action=np.ones(6)),
    )
    frame = Frame(image_scene="first", image_wrist="wrist", state=HOME)
    live.begin(1, runner, frame)
    runner.t += 1
    live.finish(runner, [HOME], 0.01, None)
    first = live.read("scene", "")
    assert first["step"] == 1
    assert first["image"]["jpeg"] == "first"

    live.begin(1, runner, frame.model_copy(update={"image_scene": "second"}))
    during = live.read("scene", first["image"]["id"])
    assert during["revision"] == first["revision"]
    assert "jpeg" not in during["image"]
    runner.t += 1
    runner.m1.last_policy_action = -np.ones(6)
    live.finish(runner, [HOME], 0.01, None)
    second = live.read("scene", first["image"]["id"], after=first["revision"])
    assert second["image"]["jpeg"] == "second" and second["step"] == 2
    assert second["action"]["output"] == [-1.0] * 6


def test_live_state_without_a_pipeline_model_is_unavailable():
    with TestClient(server.create_app(MockModel, warmup_runs=0)) as http:
        wait_for(http, "ready")
        assert http.get("/qk/live/state").json() == {"status": "unavailable"}


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_failing_warmup_reports_the_error():
    class Broken(MockModel):
        def predict(self, request):
            raise RuntimeError("inductor failed")

    with TestClient(server.create_app(Broken, warmup_runs=1)) as http:
        health = wait_for(http, "error")
        assert health["error"] == "RuntimeError: inductor failed"


def test_cli_needs_an_rl_policy(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["nexarm_rl.serve"])
    with pytest.raises(SystemExit):
        server.main()
    assert "needs --rl-policy or --qk-policy" in capsys.readouterr().err


def test_cli_rejects_rl_and_qk_policy_together(tmp_path, monkeypatch, capsys):
    path = tmp_path / "policy.pt"
    path.write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["nexarm_rl.serve", "--rl-policy", str(path), "--qk-policy", str(path)])
    with pytest.raises(SystemExit):
        server.main()
    assert "mutually exclusive" in capsys.readouterr().err


# --- nexarm_server.app.create_app extension points -------------------------------------------------------

PLAIN_HEALTH_KEYS = {
    "status",
    "model",
    "error",
    "policy_type",
    "n_obs_steps",
    "history_snapshots",
    "image_indices",
    "n_action_steps",
    "adapter_repo",
    "adapter_revision",
    "adapter_path",
    "base_revision",
    "merged_lora",
    "so101_mapping_sha256",
    "so101_mapping_path",
}


def test_server_app_without_extras_behaves_as_before():
    statuses = []

    class Spy(MockModel):
        def predict(self, request):
            statuses.append("predict")
            return super().predict(request)

    with TestClient(create_server_app(Spy, eager=True)) as http:
        health = http.get("/health").json()
        assert set(health) == PLAIN_HEALTH_KEYS and health["status"] == "ready"
        assert statuses == []  # no warmup plans without a warmup hook
        frame = {"image_scene": "x", "image_wrist": "y", "state": HOME}
        answer = http.post("/predict", json={"task": "pawn", "frames": [frame]})
        assert answer.status_code == 200 and answer.json()["commands"] == [HOME] * 32
        assert http.get("/qk/live").status_code == 404
        assert http.get("/qk/live/state").status_code == 404


def test_server_app_hooks_extend_health_and_routes():
    seen = {}

    def warmup(model):
        seen["warmed_up"] = model.name

    def extra_routes(app, server_state):
        @app.get("/extra")
        def extra():
            state = server_state()
            return {"status": state["status"], "model": state["model"].name, "error": state["error"]}

    app = create_server_app(
        MockModel,
        eager=True,
        warmup=warmup,
        extra_health=lambda model: {"extra": model.name if model else None},
        extra_routes=extra_routes,
    )
    with TestClient(app) as http:
        health = http.get("/health").json()
        assert health["status"] == "ready" and health["extra"] == "mock"
        assert PLAIN_HEALTH_KEYS < set(health)
        assert http.get("/extra").json() == {"status": "ready", "model": "mock", "error": None}
    assert seen == {"warmed_up": "mock"}
