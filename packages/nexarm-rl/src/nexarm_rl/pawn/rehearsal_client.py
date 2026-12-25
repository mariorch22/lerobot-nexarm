"""Thin adapter between check_deployment and nexarm_client for the parts SRC cloud/client.py had.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py, only the helpers
rl/check_deployment.py used).

rl/check_deployment.py imported the old cloud/client.py as a module. nexarm_client covers the control
loop (nexarm_client.loop.Client), the HTTP transport and the full-plan check (guards.check_plan), but
not the joint-limits helpers, the /health description, the joint-frame check and the range guard.
Those are copied here unchanged, and RehearsalClient adds the old plan checks (check_plan with the
step and chunk-span limits, then the range guard) on top of nexarm_client's own guards, so the dress
rehearsal rejects the same plans as the old client did.
"""

from __future__ import annotations

import http.client
import json
import urllib.request
from pathlib import Path

from nexarm_client.guards import check_plan
from nexarm_client.loop import Client
from nexarm_client.transport import http_predict
from nexarm_contract import JOINT_KEYS, JOINT_NAMES

__all__ = [
    "JOINT_KEYS",
    "JOINT_NAMES",
    "RehearsalClient",
    "describe_server",
    "frame_mismatch",
    "http_predict",
    "load_joint_limits",
    "load_start_pose",
    "out_of_range",
    "server_health",
]


def load_joint_limits(path: Path) -> dict[str, tuple[float, float]]:
    """Joint ranges of the training data as written by cloud/make_joint_limits.py."""
    joints = json.loads(path.read_text(encoding="utf-8"))["joints"]
    return {name: (float(low), float(high)) for name, (low, high) in joints.items()}


def load_start_pose(path: Path) -> list[float] | None:
    """The training start pose written by cloud/make_joint_limits.py, in JOINT_NAMES order, if present."""
    pose = json.loads(path.read_text(encoding="utf-8")).get("start_pose")
    if not pose:
        return None
    return [float(pose[name]) for name in JOINT_NAMES]


def out_of_range(
    commands: list[list[float]], limits: dict[str, tuple[float, float]], margin: float
) -> str | None:
    """Describe the first arm command outside the training range plus margin, if any.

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


def server_health(url: str, timeout: float = 5.0) -> dict | None:
    """The server's /health answer (status, model, joint frame), or None if it does not answer."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as response:
            answer = json.load(response)
    except (OSError, ValueError, http.client.HTTPException):
        return None
    return answer if isinstance(answer, dict) else None


def describe_server(health: dict | None) -> str:
    if health is None:
        return "Server: no answer on /health yet"
    if "joint_map" not in health:
        frame = "unknown (this server.py predates joint-frame support and never converts)"
    else:
        frame = health["joint_map"] or "robot frame (no conversion)"
    return f"Server: {health.get('status')} on {health.get('model')}; joint frame: {frame}"


def frame_mismatch(limits_path: Path, health: dict | None) -> str | None:
    """Joint limits made from an SO-101-converted dataset need a server that converts; else a reason."""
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


class RehearsalClient(Client):
    """nexarm_client's Client plus the old client's full-plan check and range guard.

    The old defaults are kept: step limits 10 deg / 25 points, chunk span 45 deg / 60 points,
    range margin 5 deg. nexarm_client's own checks (first-command and per-command jump guards,
    the fresh-state check before executing) run first.
    """

    def __init__(
        self,
        robot,
        predict,
        task: str,
        *,
        joint_limits: dict[str, tuple[float, float]] | None = None,
        range_margin: float = 5.0,
        step_arm_jump: float = 10.0,
        step_gripper_jump: float = 25.0,
        chunk_arm_span: float = 45.0,
        chunk_gripper_span: float = 60.0,
        **kwargs,
    ):
        super().__init__(robot, self._any_length(predict), task, **kwargs)
        self.joint_limits, self.range_margin = joint_limits, range_margin
        self.step_arm_jump, self.step_gripper_jump = step_arm_jump, step_gripper_jump
        self.chunk_arm_span, self.chunk_gripper_span = chunk_arm_span, chunk_gripper_span

    def _any_length(self, predict):
        """Accept plans of any non-empty length, as the old client did.

        nexarm_client expects exactly plan_steps (32, FLUX) commands per answer; the RL server answers
        with one 10 Hz step = 3 commands. The plan length is taken from each answer, so plan_commands
        still validates every command, and check_plan rejects an empty plan.
        """

        def wrapped(task: str, frames: list[dict]) -> dict:
            answer = predict(task, frames)
            commands = answer.get("commands") if isinstance(answer, dict) else None
            if isinstance(commands, list) and commands:
                self.plan_steps = len(commands)
            return answer

        return wrapped

    def plan_problem(self, state: list[float], commands: list[list[float]]) -> str | None:
        problem = super().plan_problem(state, commands)
        if problem:
            return problem
        problem = check_plan(
            state,
            commands,
            self.arm_jump,
            self.gripper_jump,
            self.step_arm_jump,
            self.step_gripper_jump,
            self.chunk_arm_span,
            self.chunk_gripper_span,
        )
        if problem:
            return problem
        if self.joint_limits:
            problem = out_of_range(commands, self.joint_limits, self.range_margin)
            if problem:
                return f"range guard: {problem}"
        return None
