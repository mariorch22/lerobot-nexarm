"""History hint (/health client_history) and the joint-frame helpers in nexarm_client.negotiation.

server_health / describe_server / frame_mismatch are ported from marius788/BlackForestLabFluxAction3
(nexarm-f3a/tests/test_cloud_integration.py: test_client_describes_the_servers_joint_frame,
test_client_refuses_so101_limits_with_a_server_that_does_not_convert), adjusted only in imports and
call sites. No hardware; urlopen is mocked, so no network either.
"""

import io
import json
import urllib.error

import pytest

from nexarm_client import negotiation

RL_HEALTH = {"status": "ready", "n_obs_steps": 1, "n_action_steps": 3, "client_history": 2, "joint_map": None}


def settings(health, history=None):
    return negotiation.resolve_policy_settings(health, history=history, plan_steps=None, resize_images=None)


def test_client_history_raises_the_negotiated_history():
    assert settings(RL_HEALTH) == (2, 3, True)
    assert settings({**RL_HEALTH, "client_history": 4}) == (4, 3, True)


def test_client_history_never_lowers_n_obs_steps():
    flux = {"status": "ready", "policy_type": "flux3", "n_obs_steps": 8, "n_action_steps": 32}
    assert settings({**flux, "client_history": 2}) == (8, 32, True)
    # without n_obs_steps the fallback HISTORY (8) is the floor
    assert settings({"status": "ready", "client_history": 2})[0] == 8
    assert settings({"status": "ready", "client_history": 12})[0] == 12


def test_explicit_history_wins_over_client_history():
    assert settings(RL_HEALTH, history=1) == (1, 3, True)
    assert settings(RL_HEALTH, history=5) == (5, 3, True)


@pytest.mark.parametrize("hint", [None, 0, -2, 2.0, "2", True, [2]])
def test_servers_without_a_valid_client_history_negotiate_as_before(hint):
    health = {"status": "ready", "n_obs_steps": 1, "n_action_steps": 3}
    if hint is not None:
        health["client_history"] = hint
    assert settings(health) == (1, 3, True)


def test_resolve_policy_settings_without_health_is_unchanged():
    assert settings(None) == (8, 32, True)


def test_client_describes_the_servers_joint_frame():
    assert "robot frame" in negotiation.describe_server(
        {"status": "ready", "model": "mock", "joint_map": None}
    )
    frame = "so101_mapping.json (sign flipped: shoulder_lift, elbow_flex, gripper)"
    assert frame in negotiation.describe_server({"status": "ready", "model": "mock", "joint_map": frame})
    assert "unknown" in negotiation.describe_server({"status": "ready", "model": "mock"})  # old server.py
    assert "no answer" in negotiation.describe_server(None)
    assert negotiation.describe_server({"status": "ready", "model": "rl", "joint_map": None}) == (
        "Server: ready on rl; joint frame: robot frame (no conversion)"
    )


def test_client_refuses_so101_limits_with_a_server_that_does_not_convert(tmp_path):
    limits = tmp_path / "joint_limits.json"
    limits.write_text(json.dumps({"joints": {}, "converted_from": "SO-101 frame of the dataset via x"}))
    assert negotiation.frame_mismatch(limits, {"status": "ready", "joint_map": None})
    assert negotiation.frame_mismatch(limits, {"status": "ready"})  # old server.py: never converts
    frame = "so101_mapping.json (sign flipped: shoulder_lift, elbow_flex, gripper)"
    assert negotiation.frame_mismatch(limits, {"status": "ready", "joint_map": frame}) is None
    assert negotiation.frame_mismatch(limits, None) is None  # no answer: the first plan fails anyway
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"joints": {}}))
    assert negotiation.frame_mismatch(plain, {"status": "ready", "joint_map": None}) is None


def test_frame_mismatch_message_and_missing_file(tmp_path):
    limits = tmp_path / "joint_limits.json"
    limits.write_text(json.dumps({"joints": {}, "converted_from": "so101"}))
    reason = negotiation.frame_mismatch(str(limits), {"status": "ready", "joint_map": None})
    assert str(limits) in reason and "mirrored" in reason
    assert (
        negotiation.frame_mismatch(tmp_path / "missing.json", {"status": "ready", "joint_map": None}) is None
    )


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_server_health_returns_the_parsed_answer(monkeypatch):
    calls = []

    def fake_urlopen(url, timeout):
        calls.append((url, timeout))
        return _Response(json.dumps(RL_HEALTH).encode())

    monkeypatch.setattr(negotiation.urllib.request, "urlopen", fake_urlopen)
    assert negotiation.server_health("http://gpu:8000", timeout=2.5) == RL_HEALTH
    assert calls == [("http://gpu:8000/health", 2.5)]


@pytest.mark.parametrize(
    "outcome",
    [
        urllib.error.URLError("refused"),
        ConnectionResetError("reset"),
        TimeoutError("slow"),
        b"not json",
        b"[1, 2, 3]",
    ],
    ids=["url-error", "reset", "timeout", "bad-json", "not-a-dict"],
)
def test_server_health_is_none_when_the_server_does_not_answer_properly(monkeypatch, outcome):
    def fake_urlopen(url, timeout):
        if isinstance(outcome, Exception):
            raise outcome
        return _Response(outcome)

    monkeypatch.setattr(negotiation.urllib.request, "urlopen", fake_urlopen)
    assert negotiation.server_health("http://gpu:8000") is None
