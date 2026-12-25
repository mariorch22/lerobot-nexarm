"""Settings negotiated from the server's ``/health``: history, plan length, guards, mapping check."""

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
    """Negotiate ``(history, plan_steps, resize_images)`` from ``/health`` unless explicitly set."""
    if history is not None:
        eff_history = history
    elif isinstance(health, dict) and type(health.get("n_obs_steps")) is int and health["n_obs_steps"] >= 1:
        eff_history = health["n_obs_steps"]
    else:
        eff_history = HISTORY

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
