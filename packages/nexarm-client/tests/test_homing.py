"""Homing before the first plan (nexarm_client.homing). No hardware: a fake robot that follows commands.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/tests/test_cloud_integration.py):
test_home_path_*, test_parse_and_load_start_pose and test_client_home_*, adjusted to the function API.
"""

import json

import numpy as np
import pytest

from nexarm_client import guards, homing
from nexarm_contract import JOINT_NAMES

START = [-3.6, 20.66, -12.4, 64.7, -4.92, 36.94]  # start_pose of V1SchachBauer_clean
REST = [-4.6, 106.5, -86.2, -46.9, -15.1, 38.2]  # folded rest pose of the real run on 2026-12-10
FAST = {"arm_speed": 1500.0, "gripper_speed": 3000.0, "settle": 0.0}  # ~120 ticks at the tests' 1000 Hz


class DummyRobot:
    def __init__(self, state: list[float] | None = None):
        self.state = list(state or [0.0, 0.0, 0.0, 0.0, 0.0, 50.0])
        self.sent: list[list[float]] = []

    def get_observation(self) -> dict:
        return dict(zip(homing.KEYS, self.state, strict=True))

    def send_action(self, action: dict) -> dict:
        cmd = [float(action[key]) for key in homing.KEYS]
        self.sent.append(cmd)
        self.state = list(cmd)
        return action


def run_home(robot, target=START, execute=True, **kwargs):
    entries = []
    result = homing.home(robot, target, execute=execute, fps=1000.0, record=entries.append, **kwargs)
    assert len(entries) == 1 and entries[0] is result.entry  # recorded exactly once
    return result


def test_home_path_is_slow_smooth_and_ends_exactly_on_target():
    path = homing.home_path(REST, START, arm_speed=15.0, gripper_speed=30.0, fps=30.0)
    assert path[-1] == START
    # wrist_flex has the longest way (111.6 deg): half-cosine at 15 deg/s peak -> 111.6 / 15 * pi / 2 s
    assert len(path) == pytest.approx(111.6 / 15.0 * np.pi / 2 * 30, abs=1)
    steps = np.diff(np.array([REST, *path]), axis=0)
    assert np.abs(steps[:, :5]).max() * 30 <= 15.0 + 1e-6  # no arm joint faster than 15 deg/s
    assert np.abs(steps[:, 5]).max() * 30 <= 30.0 + 1e-6
    assert np.abs(steps[0]).max() < np.abs(steps[len(steps) // 2]).max() / 10  # starts gently
    assert homing.home_path(START, START) == [START]  # already there: one command that holds


def test_home_path_rejects_non_positive_speeds():
    with pytest.raises(ValueError):
        homing.home_path(REST, START, arm_speed=0.0)
    with pytest.raises(ValueError):
        homing.home_path(REST, START, gripper_speed=-1.0)


def test_parse_and_load_start_pose(tmp_path):
    assert homing.parse_pose("-3.6, 20.7,-12.4,64.7,-4.9,36.9") == [-3.6, 20.7, -12.4, 64.7, -4.9, 36.9]
    with pytest.raises(ValueError):
        homing.parse_pose("1,2,3")
    limits = tmp_path / "joint_limits.json"
    limits.write_text('{"joints": {}}', encoding="utf-8")
    assert homing.load_start_pose(limits) is None
    pose = dict(zip(JOINT_NAMES, START, strict=True))
    limits.write_text(
        json.dumps({"joints": {}, "start_pose": dict(reversed(pose.items()))}), encoding="utf-8"
    )
    assert homing.load_start_pose(limits) == START  # JOINT_NAMES order, whatever the file order


def test_resolve_home_pose_prefers_explicit_pose_then_start_pose(tmp_path):
    limits = tmp_path / "joint_limits.json"
    pose = dict(zip(JOINT_NAMES, START, strict=True))
    limits.write_text(json.dumps({"joints": {}, "start_pose": pose}), encoding="utf-8")
    assert homing.resolve_home_pose(None, limits) == START
    assert homing.resolve_home_pose("1,2,3,4,5,6", limits) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    with pytest.raises(ValueError, match="--home-pose"):
        homing.resolve_home_pose("1,2,3", limits)
    with pytest.raises(ValueError, match="non-finite"):
        homing.resolve_home_pose("nan,2,3,4,5,6", None)


def test_resolve_home_pose_needs_a_pose(tmp_path):
    with pytest.raises(ValueError, match="--home needs start_pose"):
        homing.resolve_home_pose(None, None)
    with pytest.raises(ValueError, match="--home needs start_pose"):
        homing.resolve_home_pose(None, tmp_path / "missing.json")
    limits = tmp_path / "joint_limits.json"
    limits.write_text('{"joints": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="--home needs start_pose"):
        homing.resolve_home_pose(None, limits)


@pytest.mark.skipif(not hasattr(guards, "out_of_range"), reason="guards.out_of_range (gap 2) not merged yet")
def test_resolve_home_pose_must_lie_inside_the_training_range():
    limits = {name: (-10.0, 70.0) for name in JOINT_NAMES if name != "gripper"}
    assert homing.resolve_home_pose("1,2,3,4,5,99", None, limits) == [1.0, 2.0, 3.0, 4.0, 5.0, 99.0]
    with pytest.raises(ValueError, match="outside the training range: step 0 elbow_flex"):
        homing.resolve_home_pose("1,2,71,4,5,6", None, limits)  # margin 0: 71 > 70


def test_client_home_moves_outside_the_model_history():
    robot = DummyRobot(REST)
    result = run_home(robot, **FAST)
    assert result.problem is None
    assert robot.sent[-1] == START and len(robot.sent) > 100
    assert result.last_command == START  # the first frames of the run show the arm holding this command
    entry = result.entry
    assert entry["reached"] == START and entry["problem"] is None and entry["executed"] is True
    assert entry["from"] == REST and entry["to"] == START
    json.dumps(entry)  # recordable as a plans.jsonl line


def test_client_home_dry_run_only_prints(capsys):
    robot = DummyRobot(REST)
    result = run_home(robot, execute=False)
    assert result.problem is None and result.last_command is None
    assert robot.sent == []
    assert result.entry["executed"] is False
    out = capsys.readouterr().out
    assert "largest move wrist_flex +111.6 deg" in out and "skipped in dry-run" in out


def test_client_home_stops_and_holds_when_the_arm_is_blocked():
    class Blocked(DummyRobot):
        def send_action(self, action: dict) -> dict:
            result = super().send_action(action)
            self.state[1] = max(self.state[1], 80.0)  # shoulder_lift cannot get below 80 deg
            return result

    robot = Blocked(REST)
    result = run_home(robot, **FAST)
    assert result.problem is not None and "does not follow: shoulder_lift: measured 80.0" in result.problem
    assert robot.sent[-1][1] == 80.0  # last command: hold where the arm really is, stop pushing
    assert robot.sent[-1] == result.last_command
    assert result.entry["problem"] == result.problem
    full = homing.home_path(REST, START, FAST["arm_speed"], FAST["gripper_speed"], 1000.0)
    assert len(robot.sent) < 0.6 * len(full)  # stopped early (about halfway) instead of finishing the path


def test_client_home_ignores_a_single_garbled_reply():
    class GarbledOnce(DummyRobot):
        reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            observation = super().get_observation()
            if self.reads == 50:
                observation["shoulder_pan.pos"] = 95.0
            return observation

    robot = GarbledOnce(REST)
    assert run_home(robot, **FAST).problem is None
    assert robot.sent[-1] == START and all(abs(command[0]) < 10 for command in robot.sent)


def test_client_home_starts_from_agreeing_reads_not_a_garbled_first_reply():
    # Seen on the real arm (2026-12-17): the first reply after connect read shoulder_pan -87.0 and
    # gripper 100 while the arm stood near REST; the home path started there and jerked the arm.
    garbled = [-87.0, -33.7, -14.8, -6.4, 3.1, 100.0]

    class GarbledFirstRead(DummyRobot):
        reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            observation = super().get_observation()
            if self.reads == 1:
                observation.update(zip(homing.KEYS, garbled, strict=True))
            return observation

    robot = GarbledFirstRead(REST)
    assert run_home(robot, **FAST).problem is None
    first = robot.sent[0]
    assert all(abs(a - b) < 2.0 for a, b in zip(first, REST, strict=True))  # starts where the arm is
    assert robot.sent[-1] == START


def test_client_home_does_not_move_when_reads_never_agree():
    class Noisy(DummyRobot):
        reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            observation = super().get_observation()
            observation["shoulder_pan.pos"] = 40.0 * (self.reads % 2)  # 0, 40, 0, 40, ...
            return observation

    robot = Noisy(REST)
    result = run_home(robot, **FAST)
    assert result.problem is not None and result.problem.startswith("home not started: no stable position")
    assert robot.sent == [] and result.last_command is None
    assert result.entry == {"to": START, "executed": False, "problem": result.problem}


def test_client_home_waits_out_rejected_replies_after_connect(monkeypatch):
    monkeypatch.setattr(homing.time, "sleep", lambda seconds: None)

    class SilentAtFirst(DummyRobot):
        reads = 0

        def get_observation(self) -> dict:
            self.reads += 1
            if self.reads <= 5:  # the bus rejected every reply: read_positions raises
                raise TimeoutError("No position reply from NexArm")
            return super().get_observation()

    robot = SilentAtFirst(REST)
    assert run_home(robot, **FAST).problem is None
    assert robot.sent[-1] == START


def test_client_home_reports_missing_servo_power(monkeypatch):
    monkeypatch.setattr(homing.time, "sleep", lambda seconds: None)

    class NoServoPower(DummyRobot):
        def get_observation(self) -> dict:
            raise TimeoutError("No position reply from NexArm")

    robot = NoServoPower(REST)
    result = run_home(robot, **FAST)
    assert result.problem is not None and "servo power" in result.problem
    assert robot.sent == []


def test_client_home_reports_pose_not_reached():
    class Sagging(DummyRobot):
        def get_observation(self) -> dict:
            observation = super().get_observation()
            observation["shoulder_lift.pos"] -= 9.0  # gravity: 9 deg below the command, within the lag limit
            return observation

    result = run_home(Sagging(REST), **FAST)
    assert result.problem == "home not reached: shoulder_lift at 11.7, target 20.7 (tolerance 8)"


def test_stable_state_needs_agreeing_reads():
    robot = DummyRobot(REST)
    assert homing.stable_state(robot) == REST
    noisy_reads = iter([[0.0] * 6, [40.0] * 6] * 30)

    class Noisy(DummyRobot):
        def get_observation(self) -> dict:
            return dict(zip(homing.KEYS, next(noisy_reads), strict=True))

    assert homing.stable_state(Noisy(), attempts=10) is None
