"""Thin adapter between check_deployment and nexarm_client for the parts SRC cloud/client.py had.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py, only the helpers
rl/check_deployment.py used).

rl/check_deployment.py imported the old cloud/client.py as a module. The helpers it used now live in
nexarm_client (guards.load_joint_limits / out_of_range, negotiation.server_health / describe_server /
frame_mismatch, homing.load_start_pose) and are re-exported here under their old names.
RehearsalClient adds the old plan checks (check_plan with the step and chunk-span limits, then the
range guard) on top of nexarm_client's own guards, so the dress rehearsal rejects the same plans as
the old client did.
"""

from __future__ import annotations

from nexarm_client.guards import check_plan, load_joint_limits, out_of_range
from nexarm_client.homing import load_start_pose
from nexarm_client.loop import Client
from nexarm_client.negotiation import describe_server, frame_mismatch, server_health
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
