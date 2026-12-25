"""Settings negotiated from the server's ``/health``: history, plan length, guards, mapping, joint frame."""

import http.client
import json
import urllib.request
from pathlib import Path

from nexarm_contract.mappings import mapping_sha256
from nexarm_contract.wire import HISTORY, PLAN_STEPS, snapshot_indices


def resolve_policy_settings(
    health: dict | None,
    *,
    history: int | None,
    plan_steps: int | None,
    resize_images: bool | None,
) -> tuple[int, int, bool]:
    """Negotiate ``(history, plan_steps, resize_images)`` from ``/health`` unless explicitly set.

    History: an explicit ``history`` wins. Otherwise it is ``/health["n_obs_steps"]`` (fallback
    ``HISTORY``), raised to ``/health["client_history"]`` when the server sends that int. Stateful
    policies (``nexarm_rl.serve`` RL / Queens Kiss models) report ``n_obs_steps = 1`` so that their
    warmup plan starts an episode, but they start a new episode on every single-frame request; with
    ``client_history = 2`` every plan after the first one carries two frames, as with the old
    client's ``--history 2``. Servers without the key negotiate exactly as before.
    """
    if history is not None:
        eff_history = history
    else:
        if isinstance(health, dict) and type(health.get("n_obs_steps")) is int and health["n_obs_steps"] >= 1:
            eff_history = health["n_obs_steps"]
        else:
            eff_history = HISTORY
        client_history = health.get("client_history") if isinstance(health, dict) else None
        if type(client_history) is int and client_history >= 1:
            eff_history = max(eff_history, client_history)

    if plan_steps is not None:
        eff_plan_steps = plan_steps
    elif (
        isinstance(health, dict)
        and type(health.get("n_action_steps")) is int
        and health["n_action_steps"] >= 1
    ):
        eff_plan_steps = health["n_action_steps"]
    else:
        eff_plan_steps = PLAN_STEPS

    if resize_images is not None:
        eff_resize = resize_images
    elif isinstance(health, dict) and health.get("policy_type"):
        eff_resize = health.get("policy_type") != "pi05"
    else:
        eff_resize = True

    return eff_history, eff_plan_steps, eff_resize


def resolve_anchor_guard(mode: str, health: dict | None) -> bool:
    """``auto`` enables command-anchored guards only for FLUX 3 Action (delta actions)."""
    if mode == "on":
        return True
    if mode == "off":
        return False
    return isinstance(health, dict) and health.get("policy_type") == "flux3"


def resolve_image_indices(health: dict | None, history: int) -> list[int] | None:
    """Extract validated snapshot image indices from ``/health`` for payload reduction."""
    if not isinstance(health, dict) or history < 1:
        return None
    raw = health.get("image_indices")
    if isinstance(raw, list) and raw and all(type(idx) is int and 0 <= idx < history for idx in raw):
        return sorted(set(raw))
    snapshots = health.get("history_snapshots")
    if type(snapshots) is int and snapshots >= 1:
        return sorted(set(snapshot_indices(history, snapshots)))
    return None


def verify_mapping_compatibility(
    health: dict | None,
    mapping_path: Path | None,
    *,
    eval_preset: bool = False,
) -> str | None:
    """Verify client ``--so101-mapping`` SHA-256 against server ``/health['so101_mapping_sha256']``.

    Returns the client's SHA-256 hex digest (or ``None`` if no mapping is configured).
    Raises ``ValueError`` on mismatch, missing mapping when required by server, or missing
    server digest under ``--eval-preset``.
    """
    expected_raw = health.get("so101_mapping_sha256") if isinstance(health, dict) else None
    expected = (
        expected_raw.strip().lower() if isinstance(expected_raw, str) and expected_raw.strip() else None
    )
    actual = (
        mapping_sha256(mapping_path) if mapping_path is not None and Path(mapping_path).is_file() else None
    )

    if eval_preset:
        if actual is None:
            raise ValueError("--eval-preset requires an existing --so101-mapping file")
        if expected is None:
            raise ValueError(
                "--eval-preset requires server /health['so101_mapping_sha256'] "
                "(start nexarm-server with --so101-mapping)"
            )
    if expected is not None:
        if actual is None:
            raise ValueError(
                f"server expects SO-101 mapping sha256={expected}, but client has no --so101-mapping file"
            )
        if actual != expected:
            raise ValueError(
                f"SO-101 mapping mismatch for {mapping_path}: "
                f"client sha256={actual} != server sha256={expected}"
            )
    return actual


def server_health(url: str, timeout: float = 5.0) -> dict | None:
    """The server's /health answer (status, model, joint frame), or None if it does not answer.

    Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py).
    """
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as response:
            answer = json.load(response)
    except (OSError, ValueError, http.client.HTTPException):
        return None
    return answer if isinstance(answer, dict) else None


def describe_server(health: dict | None) -> str:
    """One line with the server status, model and joint frame (``/health["joint_map"]``).

    Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py).
    """
    if health is None:
        return "Server: no answer on /health yet"
    if "joint_map" not in health:
        frame = "unknown (this server.py predates joint-frame support and never converts)"
    else:
        frame = health["joint_map"] or "robot frame (no conversion)"
    return f"Server: {health.get('status')} on {health.get('model')}; joint frame: {frame}"


def frame_mismatch(limits_path: Path, health: dict | None) -> str | None:
    """Joint limits made from an SO-101-converted dataset need a server that converts; else a reason.

    Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py).

    Returns None when there is no ``/health`` answer, the limits file does not exist, or the frames
    agree. With ``--execute`` the old client refused to run when this returned a reason.
    """
    limits_path = Path(limits_path)
    if health is None or not limits_path.is_file():
        return None
    converted = json.loads(limits_path.read_text(encoding="utf-8")).get("converted_from")
    if converted and not health.get("joint_map"):
        return (
            f"{limits_path} comes from an SO-101-converted dataset, but the server does not convert "
            "the joint frame, so the model would see shoulder_lift, elbow_flex and gripper mirrored. "
            "Serve the adapter trained on that dataset (galaxy.py up shows 'Joint frame: "
            "so101_mapping.json ...'), or use joint limits made from the dataset of the adapter you serve."
        )
    return None
