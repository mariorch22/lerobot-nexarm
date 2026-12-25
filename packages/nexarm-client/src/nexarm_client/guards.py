"""Plan validation, the per-command jump guards and the training-range guard."""

import json
import math
from pathlib import Path

from nexarm_contract import JOINT_KEYS, JOINT_NAMES
from nexarm_contract.wire import PLAN_STEPS

# Command-anchored guards (delta policies such as FLUX 3 Action, see Client.anchor_guard).
# In clean_v2 the human command differs from the measured follower pose by up to p99 ~25 deg on
# arm joints and ~47 NexArm gripper points (blocked grasp), p99.9 33..48 deg / ~69 points.
ANCHOR_STATE_ARM_LIMIT = 35.0
ANCHOR_STATE_GRIPPER_LIMIT = 70.0


def jump(state: list[float], command: list[float], arm_limit: float, gripper_limit: float) -> str | None:
    """Describe the first joint whose command is too far from the measured state, if any."""
    for name, measured, target in zip(JOINT_NAMES, state, command, strict=True):
        limit = gripper_limit if name == "gripper" else arm_limit
        if abs(target - measured) > limit:
            return f"{name}: measured {measured:.1f}, commanded {target:.1f} (limit {limit:g})"
    return None


def check_plan(
    state: list[float],
    commands: list[list[float]],
    arm_jump: float,
    gripper_jump: float,
    step_arm_jump: float = 10.0,
    step_gripper_jump: float = 25.0,
    chunk_arm_span: float = 45.0,
    chunk_gripper_span: float = 60.0,
) -> str | None:
    """Validate the full 32-command chunk before sending any action to the arm.

    Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py).
    """
    if not commands:
        return "server returned empty commands"
    problem = jump(state, commands[0], arm_jump, gripper_jump)
    if problem:
        return problem
    if step_arm_jump > 0 or step_gripper_jump > 0:
        for idx, (prev, nxt) in enumerate(zip(commands, commands[1:], strict=False)):
            for name, a, b in zip(JOINT_NAMES, prev, nxt, strict=True):
                limit = step_gripper_jump if name == "gripper" else step_arm_jump
                if limit > 0 and abs(b - a) > limit:
                    return f"step {idx} -> {idx + 1} {name}: {a:.1f} -> {b:.1f} (step limit {limit:g})"
    if chunk_arm_span > 0 or chunk_gripper_span > 0:
        for idx, cmd in enumerate(commands):
            for name, measured, target in zip(JOINT_NAMES, state, cmd, strict=True):
                limit = chunk_gripper_span if name == "gripper" else chunk_arm_span
                if limit > 0 and abs(target - measured) > limit:
                    return (
                        f"step {idx} {name}: measured {measured:.1f}, target {target:.1f} "
                        f"(chunk span limit {limit:g})"
                    )
    return None


def load_joint_limits(path: Path) -> dict[str, tuple[float, float]]:
    """Joint ranges of the training data as written by cloud/make_joint_limits.py.

    Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py).

    The file holds ``{"joints": {name: [low, high], ...}, ...}`` (arm joints in degrees, gripper 0..100;
    optional keys such as ``start_pose`` and ``converted_from`` are ignored here). A missing file raises
    ``FileNotFoundError``; a file that is not valid JSON, has no ``joints`` mapping or holds a range that
    is not two finite numbers raises ``ValueError``. Non-finite bounds are refused because a NaN bound
    would silently disable the range guard for that joint.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from exc
    joints = data.get("joints") if isinstance(data, dict) else None
    if not isinstance(joints, dict) or not joints:
        raise ValueError(f"{path}: expected a non-empty 'joints' mapping {{name: [low, high]}}")
    limits: dict[str, tuple[float, float]] = {}
    for name, bounds in joints.items():
        try:
            low, high = bounds
            low, high = float(low), float(high)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: joint {name!r} must be [low, high], got {bounds!r}") from exc
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError(f"{path}: joint {name!r} has a non-finite range {bounds!r}")
        limits[name] = (low, high)
    return limits


def out_of_range(
    commands: list[list[float]], limits: dict[str, tuple[float, float]], margin: float
) -> str | None:
    """Describe the first arm command outside the training range plus margin, if any.

    Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py).

    The jump guards only limit how fast the arm moves; a plan can still creep, a few degrees per
    plan, into poses the model never saw and where it may hit itself. The gripper is not checked:
    closing it fully is harmless and the plugin clips it to the calibrated range.
    """
    for step, command in enumerate(commands):
        for name, target in zip(JOINT_NAMES, command, strict=True):
            if name == "gripper" or name not in limits:
                continue
            low, high = limits[name]
            if target < low - margin or target > high + margin:
                return (
                    f"step {step} {name}: target {target:.1f} outside training range "
                    f"{low:.1f}..{high:.1f} (+-{margin:g})"
                )
    return None


def plan_commands(answer: dict, expected_steps: int = PLAN_STEPS) -> list[list[float]]:
    commands = answer.get("commands") if isinstance(answer, dict) else None
    if not isinstance(commands, list) or len(commands) != expected_steps:
        raise ValueError(f"expected {expected_steps} commands")
    for step, command in enumerate(commands, start=1):
        if not isinstance(command, list) or len(command) != len(JOINT_KEYS):
            raise ValueError(f"command {step} must contain {len(JOINT_KEYS)} joint values")
        if not all(type(value) in (float, int) and math.isfinite(value) for value in command):
            raise ValueError(f"command {step} contains non-finite or non-numeric joint values")
    return commands


def blend_commands(tail: list[list[float]], commands: list[list[float]]) -> list[list[float]]:
    """Smoothly ramp across ``len(tail)`` overlapping steps from ``tail`` into ``commands``."""
    k = min(len(tail), len(commands))
    if k <= 0:
        return commands
    blended = [list(cmd) for cmd in commands]
    for i in range(k):
        alpha = (i + 1) / (k + 1)
        blended[i] = [
            (1.0 - alpha) * old + alpha * new for old, new in zip(tail[i], commands[i], strict=True)
        ]
    return blended
