"""The sim web dashboard (nexarm_client.sim_web) and the full-plan guard it uses.

The studio demo test comes from marius788/BlackForestLabFluxAction3 (nexarm-f3a/tests/test_sim_record.py).
"""

import numpy as np
import pytest

from nexarm_client.guards import check_plan

pytest.importorskip("fastapi")
pytest.importorskip("mujoco")
paths = pytest.importorskip("nexarm_sim.paths", reason="install the [sim] extra (nexarm-sim)")

CHESS_SCENE = paths.CHESS_SCENE
DETAIL = paths.CAMERA_DETAIL_CONFIG


def test_check_plan_flags_first_jump_step_jump_and_chunk_span():
    state = [0.0] * 6
    assert check_plan(state, [], 5, 10) == "server returned empty commands"
    assert check_plan(state, [[0.0] * 6] * 3, 5, 10) is None
    assert check_plan(state, [[6.0, 0, 0, 0, 0, 0]], 5, 10).startswith("shoulder_pan: measured 0.0")
    steps = [[0.0] * 6, [0.0, 11.0, 0, 0, 0, 0]]
    assert check_plan(state, steps, 5, 10) == "step 0 -> 1 shoulder_lift: 0.0 -> 11.0 (step limit 10)"
    ramp = [[float(i * 5), 0, 0, 0, 0, 0] for i in range(11)]
    assert check_plan(state, ramp, 5, 10) == (
        "step 10 shoulder_pan: measured 0.0, target 50.0 (chunk span limit 45)"
    )
    assert check_plan(state, ramp, 5, 10, chunk_arm_span=0) is None


@pytest.mark.skipif(
    not paths.mjcf_dir().is_dir(), reason="arm model not in third_party/ or $NEXARM_ARM_MODEL"
)
@pytest.mark.parametrize("preset", [None, DETAIL])
def test_v2_studio_demo_grasps_and_releases_without_moving_neighbors(preset):
    from nexarm_client.sim_web import make_demo_stack_chunk
    from nexarm_sim import record as sim_record
    from nexarm_sim.camera import load_config
    from nexarm_sim.robot import MujocoRobot
    from nexarm_sim.validation.check_pawn_replays import screen_move

    robot = MujocoRobot(
        CHESS_SCENE,
        config_path=sim_record.DEFAULT_CONFIG,
        camera_config=load_config(preset, dataset="nexarm_chess_v2_so101"),
    )
    robot.reset()

    def commands():
        phase = 0
        for _ in range(20):
            state = np.round(robot.from_sim(robot.data.qpos[robot.qpos]), 3).tolist()
            chunk, phase = make_demo_stack_chunk(state, phase, v2=True)
            yield from np.asarray(chunk)
            if phase == 0:
                return
        pytest.fail("Studio demo did not finish")

    result = screen_move(robot, "move the white pawn from e2 to e4", commands())
    assert result["passed"], result
