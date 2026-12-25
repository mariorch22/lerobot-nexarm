"""Checks for the workspace port itself: package data and the cross-module wiring that replaced tools/."""

import json

import numpy as np

from nexarm_vision import CONFIGS_DIR
from nexarm_vision.geometry import SceneCamera, params


def test_board_camera_profiles_ship_as_package_data():
    profiles = sorted(CONFIGS_DIR.glob("scene_*.json"))
    assert len(profiles) == 9
    assert (
        CONFIGS_DIR / "scene_20261221_1825_empty.json"
    ).is_file()  # default of capture_king / extract_run_frames
    for path in profiles:
        assert isinstance(json.loads(path.read_text(encoding="utf8")), dict)


def test_opencv_provider_uses_king_measure_mask_and_scene_probe_candidates():
    from nexarm_vision.inference import OpenCVPoseProvider
    from nexarm_vision.scene_probe import candidates

    reference = np.full((480, 640, 3), 170, np.uint8)
    provider = OpenCVPoseProvider(reference, SceneCamera(params()))
    assert provider.candidates is candidates
    assert provider.mask.shape == (480, 640) and provider.mask.any()


def test_king_measure_keeps_only_the_simulator_free_part():
    from nexarm_vision import king_measure

    assert not hasattr(king_measure, "FK") and not hasattr(king_measure, "measure")
    for name in (
        "SceneCamera",
        "board_polygon_mask",
        "board_corners_world",
        "fit_camera",
        "king_region",
        "plane_pca",
        "axis_angle",
        "angle_diff",
        "load_episodes",
        "scene_frames",
        "latest_empty_board",
    ):
        assert callable(getattr(king_measure, name))
    assert king_measure.KING_AXIS_Z == 0.013 and king_measure.START_S == 0.5
