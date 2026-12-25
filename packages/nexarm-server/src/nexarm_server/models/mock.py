"""Models without weights: repeat the measured state, or a slow sweep for the simulator."""

import time

from ..schema import PredictRequest


class MockModel:
    name = "mock"
    policy_type = "mock"
    n_obs_steps = 1
    history_snapshots = 1
    image_indices = [0]
    adapter_repo = None
    adapter_revision = None
    adapter_path = None
    base_revision = None
    merged_lora = False

    def __init__(self, n_action_steps: int = 32):
        self.n_action_steps = n_action_steps

    def predict(self, request: PredictRequest) -> list[list[float]]:
        return [list(request.frames[-1].state)] * self.n_action_steps


class SweepModel(MockModel):
    """Mock with a visible test motion for the simulated arm. Never use it with the real arm.

    It moves slowly from the measured state towards one of two poses and switches the
    pose every five seconds.
    """

    name = "mock sweep"
    poses = ([35.0, 10.0, 35.0, 70.0, 0.0, 100.0], [-35.0, -10.0, 10.0, 45.0, 0.0, 0.0])
    step = [0.5, 0.5, 0.5, 0.5, 0.5, 3.0]  # per tick: 15 degrees per second, gripper 90 per second

    def predict(self, request: PredictRequest) -> list[list[float]]:
        target = self.poses[int(time.monotonic() / 5) % 2]
        position = list(request.frames[-1].state)
        commands = []
        for _ in range(self.n_action_steps):
            position = [
                p + max(-s, min(s, t - p)) for p, t, s in zip(position, target, self.step, strict=True)
            ]
            commands.append(position)
        return commands
