"""The dress-rehearsal client (check_deployment) must reject the plans the old cloud/client.py rejected.

No server and no arm: predict and the robot are stubs.
"""

import json

from nexarm_rl.pawn import rehearsal_client as rc
from nexarm_rl.pawn.check_deployment import CLIENT_LIMITS

STATE = [0.0, 10.0, 20.0, 30.0, 0.0, 50.0]


def make_client(**kwargs):
    return rc.RehearsalClient(
        object(), lambda task, frames: {}, "move the white pawn from e2 to e4", **kwargs
    )


def test_smooth_plan_inside_the_range_passes():
    client = make_client(joint_limits={"shoulder_pan": (-90.0, 90.0)})
    plan = [[0.1 * i, 10.0, 20.0, 30.0, 0.0, 50.0] for i in range(32)]
    assert client.plan_problem(STATE, plan) is None


def test_old_step_limit_is_stricter_than_the_per_command_jump_guard():
    client = make_client()
    plan = [STATE, [12.0, *STATE[1:]]]  # 12 deg between commands: below arm_jump 15, above the step limit 10
    assert "step limit 10" in client.plan_problem(STATE, plan)


def test_chunk_span_and_range_guard():
    client = make_client()
    plan = [[float(5 * i), *STATE[1:]] for i in range(11)]  # creeps 5 deg per command up to 50 deg
    assert "chunk span limit 45" in client.plan_problem(STATE, plan)
    client = make_client(joint_limits={"shoulder_pan": (-5.0, 5.0)})
    plan = [[float(i), *STATE[1:]] for i in range(12)]
    assert "outside training range" in client.plan_problem(STATE, plan)
    assert rc.out_of_range([[0.0, 0, 0, 0, 0, 500.0]], {"gripper": (0.0, 1.0)}, 0.0) is None


def test_joint_limit_helpers_read_the_shipped_rl_limits():
    limits = rc.load_joint_limits(CLIENT_LIMITS)
    assert set(limits) <= set(rc.JOINT_NAMES)
    pose = rc.load_start_pose(CLIENT_LIMITS)
    assert pose is None or len(pose) == 6
    assert rc.frame_mismatch(CLIENT_LIMITS, {"joint_map": None}) is None
    assert "converted_from" not in json.loads(CLIENT_LIMITS.read_text(encoding="utf-8"))


def test_describe_server():
    assert rc.describe_server(None) == "Server: no answer on /health yet"
    text = rc.describe_server({"status": "ready", "model": "rl residual policy", "joint_map": None})
    assert text.endswith("joint frame: robot frame (no conversion)")


def test_frame_mismatch_for_converted_limits(tmp_path):
    path = tmp_path / "limits.json"
    path.write_text(json.dumps({"converted_from": "so101", "joints": {}}), encoding="utf-8")
    assert "SO-101-converted" in rc.frame_mismatch(path, {"joint_map": None})
    assert rc.frame_mismatch(path, {"joint_map": "so101_mapping.json"}) is None


class StubArm:
    """Moves exactly to every command; grey images like check_deployment.TwinArm."""

    def __init__(self):
        import numpy as np

        self.state, self.sent = list(STATE), []
        self.grey = np.full((256, 256, 3), 128, dtype=np.uint8)

    def get_observation(self):
        return {**dict(zip(rc.JOINT_KEYS, self.state, strict=True)), "scene": self.grey, "wrist": self.grey}

    def send_action(self, action):
        self.state = [action[key] for key in rc.JOINT_KEYS]
        self.sent.append(self.state)
        return action


def test_three_command_rl_plans_are_executed():
    arm = StubArm()

    def predict(task, frames):
        last = frames[-1]["state"]
        return {"commands": [[last[0] + 0.5 * k, *last[1:]] for k in (1, 2, 3)]}

    client = rc.RehearsalClient(arm, predict, "move the white pawn from e2 to e4", execute=True)
    client.run(max_plans=2)
    assert len(arm.sent) == 6 and arm.sent[-1][0] == 3.0
