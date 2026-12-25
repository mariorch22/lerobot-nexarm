"""nexarm_rl.serve advertises /health["client_history"] = 2 for its stateful RL / Queens Kiss models,
and nexarm_client negotiates two frames per plan from it, so only the first plan starts an episode.

No model weights, no network, no arm: the models are built without their runners (only the class
attributes /health reads), FastAPI's TestClient calls the app in-process, and the arm is a stub.

    uv run --no-sync pytest packages/nexarm-rl/tests/test_serve_client_history.py -q
"""

from __future__ import annotations

import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from nexarm_client import loop, negotiation  # noqa: E402
from nexarm_contract import JOINT_KEYS  # noqa: E402
from nexarm_rl import serve as server  # noqa: E402
from nexarm_rl.serve.models import QKPipelineModel, QKVisionModel, RLStateModel  # noqa: E402
from nexarm_server.models import MockModel  # noqa: E402

STATE = [0.0, 10.0, 20.0, 30.0, 0.0, 50.0]
STATEFUL = [RLStateModel, QKVisionModel, QKPipelineModel]


def wait_ready(http: TestClient, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while (health := http.get("/health").json())["status"] != "ready":
        assert health["status"] != "error", health["error"]
        assert time.monotonic() < deadline, f"server stayed {health['status']}"
        time.sleep(0.01)
    return health


def bare(model_cls, frame_counts: list[int] | None = None):
    """An instance without its runner (no weights); predict records the frames per request."""

    class Bare(model_cls):
        name = f"bare {model_cls.__name__}"

        def __init__(self):
            self.frame_counts = frame_counts if frame_counts is not None else []
            self.live = None

        def predict(self, request, **_):
            self.frame_counts.append(len(request.frames))
            state = request.frames[-1].state
            return [[state[0] + 0.5 * k, *state[1:]] for k in (1, 2, 3)]

    return Bare


@pytest.mark.parametrize("model_cls", STATEFUL, ids=lambda cls: cls.__name__)
def test_stateful_models_keep_n_obs_steps_1_and_ask_for_two_frames(model_cls):
    assert model_cls.n_obs_steps == 1  # the warmup plans rely on it to start an episode
    assert model_cls.client_history == 2


@pytest.mark.parametrize("model_cls", STATEFUL, ids=lambda cls: cls.__name__)
def test_health_reports_client_history_and_the_client_negotiates_two_frames(model_cls):
    with TestClient(server.create_app(bare(model_cls), warmup_runs=0)) as http:
        health = wait_ready(http)
    assert health["client_history"] == 2 and health["n_obs_steps"] == 1 and health["n_action_steps"] == 3
    history, plan_steps, _ = negotiation.resolve_policy_settings(
        health, history=None, plan_steps=None, resize_images=None
    )
    assert (history, plan_steps) == (2, 3)


def test_warmup_still_sends_one_frame():
    counts: list[int] = []
    with TestClient(server.create_app(bare(RLStateModel, counts), warmup_runs=2)) as http:
        wait_ready(http)
    assert counts == [1, 1]


def test_other_models_send_no_history_hint():
    with TestClient(server.create_app(MockModel, warmup_runs=0)) as http:
        health = wait_ready(http)
    assert health["client_history"] is None
    assert (
        negotiation.resolve_policy_settings(health, history=None, plan_steps=None, resize_images=None)[0]
        == health["n_obs_steps"]
    )


class StubArm:
    """Moves exactly to every command; grey images."""

    def __init__(self):
        self.state, self.sent = list(STATE), []
        self.grey = np.full((256, 256, 3), 128, dtype=np.uint8)

    def get_observation(self):
        return {**dict(zip(JOINT_KEYS, self.state, strict=True)), "scene": self.grey, "wrist": self.grey}

    def send_action(self, action):
        self.state = [action[key] for key in JOINT_KEYS]
        self.sent.append(self.state)
        return action


def test_only_the_first_client_plan_carries_a_single_frame():
    counts: list[int] = []
    with TestClient(server.create_app(bare(RLStateModel, counts), warmup_runs=0)) as http:
        health = wait_ready(http)
        history, plan_steps, resize = negotiation.resolve_policy_settings(
            health, history=None, plan_steps=None, resize_images=None
        )

        def predict(task, frames):
            answer = http.post("/predict", json={"task": task, "frames": frames})
            assert answer.status_code == 200, answer.text
            return answer.json()

        arm = StubArm()
        client = loop.Client(
            arm,
            predict,
            "move the white pawn from e2 to e4",
            execute=True,
            fps=1000.0,
            history=history,
            plan_steps=plan_steps,
            resize_images=resize,
        )
        client.run(max_plans=3)
    # A single frame starts an RL episode: only the first plan may carry one.
    assert counts == [1, 2, 2]
    assert len(arm.sent) == 9
