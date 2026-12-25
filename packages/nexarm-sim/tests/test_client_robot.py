"""Simulated follower as nexarm-client uses it (``--sim``). Needs the external arm model, else skipped.

Moved from packages/nexarm-client/tests/test_sim.py when nexarm_client/sim.py was replaced by
nexarm_sim.robot.
"""

import pytest

from nexarm_sim import paths

pytest.importorskip("mujoco", reason="needs mujoco")
SCENE = paths.arm_scene()
if not SCENE.is_file():
    pytest.skip(
        "arm model not cloned into third_party/ or $NEXARM_ARM_MODEL (see packages/nexarm-sim/README.md)",
        allow_module_level=True,
    )

from nexarm_sim import robot as sim  # noqa: E402


def test_simulated_arm_follows_commands_and_clips_them():
    robot = sim.MujocoRobot(SCENE)  # the call nexarm_client.cli makes for --sim SCENE
    robot.connect()
    try:
        observation = robot.get_observation()
        assert observation["scene"].shape == observation["wrist"].shape == (480, 640, 3)
        assert [observation[key] for key in sim.KEYS] == pytest.approx(sim.START, abs=1.0)

        target = [20.0, -10.0, -30.0, 40.0, 10.0, 50.0]
        for step in range(60):  # two seconds, like two thirds of a plan and its successor
            command = [s + (t - s) * (step + 1) / 60 for s, t in zip(sim.START, target, strict=True)]
            robot.send_action(dict(zip(sim.KEYS, command, strict=True)))
        for _ in range(15):
            robot.send_action(dict(zip(sim.KEYS, target, strict=True)))
        reached = robot.get_observation()
        assert [reached[key] for key in sim.KEYS] == pytest.approx(target, abs=3.0)

        sent = robot.send_action(dict(zip(sim.KEYS, [999.0, 0, 0, 0, 0, 150.0], strict=True)))
        # Clipped at the model's 135 degree pan limit, reported in our frame (calibrated OFFSET added).
        assert sent["shoulder_pan.pos"] == pytest.approx(135.0 + sim.OFFSET[0])
        assert sent["gripper.pos"] == pytest.approx(100.0)
    finally:
        robot.disconnect()
