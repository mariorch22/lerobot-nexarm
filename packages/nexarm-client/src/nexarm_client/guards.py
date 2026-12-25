"""Plan validation and the per-command jump guards."""

import math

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
