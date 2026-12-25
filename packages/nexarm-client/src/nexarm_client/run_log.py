"""The per-run provenance header written as the first record of the client JSONL log."""

import time
from pathlib import Path

from .transport import sanitize_url


def build_run_header(
    *,
    health: dict | None,
    robot_mode: str,
    config_path: Path | None,
    cameras: dict[str, dict] | None,
    url: str,
    task: str,
    execute: bool,
    plan_steps: int,
    history: int,
    resize_images: bool,
    reduce_payload: bool,
    prefetch_steps: int,
    blend_steps: int,
    arm_jump: float,
    gripper_jump: float,
    max_arm_travel: float | None,
    so101_mapping: Path | None,
    stable_timeout: float,
    stable_arm_tol: float,
    stable_gripper_tol: float,
    eval_preset: bool = False,
    so101_mapping_sha256: str | None = None,
    anchor_guard: bool = False,
    anchor_state_arm_limit: float | None = None,
    anchor_state_gripper_limit: float | None = None,
    options: dict | None = None,
) -> dict:
    """Build the single per-run provenance record written to the client JSONL log.

    ``options`` holds the settings of the optional RL / Queens Kiss features (scene size, range guard,
    full-plan check, camera guard, recording, home, port). It is a separate key so that ``cli`` keeps
    exactly the fields it always had.
    """
    return {
        "type": "run_header",
        "time": time.time(),
        "eval_preset": bool(eval_preset),
        "health": health if isinstance(health, dict) else None,
        "robot_mode": robot_mode,
        "config_path": str(config_path) if config_path is not None else None,
        "cameras": cameras,
        "cli": {
            "url": sanitize_url(url),
            "task": task,
            "execute": bool(execute),
            "plan_steps": plan_steps,
            "history": history,
            "resize_images": bool(resize_images),
            "reduce_payload": bool(reduce_payload),
            "prefetch_steps": prefetch_steps,
            "blend_steps": blend_steps,
            "arm_jump": arm_jump,
            "gripper_jump": gripper_jump,
            "max_arm_travel": max_arm_travel,
            "so101_mapping": str(so101_mapping) if so101_mapping is not None else None,
            "so101_mapping_sha256": so101_mapping_sha256,
            "stable_timeout": stable_timeout,
            "stable_arm_tol": stable_arm_tol,
            "stable_gripper_tol": stable_gripper_tol,
            "anchor_guard": bool(anchor_guard),
            "anchor_state_arm_limit": anchor_state_arm_limit,
            "anchor_state_gripper_limit": anchor_state_gripper_limit,
        },
        "options": options,
    }
