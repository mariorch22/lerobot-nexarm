"""Training-range guard (guards.load_joint_limits / guards.out_of_range) and the old client's image path
(payload.encode_image_cv2). No hardware, no network.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/tests/test_cloud_integration.py:
test_out_of_range_checks_every_step_but_not_the_gripper), adjusted only in imports and call sites.
"""

import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from nexarm_client import guards, payload

REPO = Path(__file__).resolve().parents[3]
LIMITS = {"shoulder_pan": (-11.7, 1.6), "shoulder_lift": (-31.6, 36.0), "elbow_flex": (-56.3, 22.2),
          "wrist_flex": (8.8, 86.2), "wrist_roll": (-9.5, 6.1), "gripper": (23.1, 99.8)}  # fmt: skip
SHIPPED_LIMITS = [
    REPO / "packages/nexarm-rl/src/nexarm_rl/pawn/assets/joint_limits_rl.json",
    REPO / "packages/nexarm-rl/src/nexarm_rl/qk/assets/joint_limits_qk.json",
]


def test_out_of_range_checks_every_step_but_not_the_gripper():
    inside = [-3.6, 20.7, -12.4, 64.7, -4.9, 36.9]
    assert guards.out_of_range([inside] * 32, LIMITS, 5.0) is None
    closed = inside[:5] + [0.0]  # fully closed gripper is below the training range but harmless
    assert guards.out_of_range([closed] * 32, LIMITS, 5.0) is None
    # Plan 27 of the real run on 2026-12-10 bent the elbow to -62.2 shortly before the arm hit itself.
    creeping = [inside[:2] + [-56.0 - 0.2 * step] + inside[3:] for step in range(32)]
    problem = guards.out_of_range(creeping, LIMITS, 5.0)
    assert problem is not None and problem.startswith("step 27 elbow_flex: target -61.4")
    assert guards.out_of_range(creeping, LIMITS, 10.0) is None


def test_out_of_range_margin_is_inclusive_and_checks_both_ends():
    pose = [-3.6, 20.7, -12.4, 64.7, -4.9, 36.9]
    at_edge = [list(pose) for _ in range(3)]
    at_edge[1][1] = 36.0 + 5.0  # exactly high + margin: still allowed
    assert guards.out_of_range(at_edge, LIMITS, 5.0) is None
    over = [list(pose) for _ in range(3)]
    over[2][0] = 1.6 + 5.01
    assert guards.out_of_range(over, LIMITS, 5.0).startswith("step 2 shoulder_pan: target 6.6")
    under = [list(pose)]
    under[0][3] = 8.8 - 5.01
    assert "wrist_flex" in guards.out_of_range(under, LIMITS, 5.0)
    # The QK launcher uses a margin of 5.05; the message keeps it readable.
    over[2][0] = 1.6 + 5.06
    assert "(+-5.05)" in guards.out_of_range(over, LIMITS, 5.05)


def test_out_of_range_skips_joints_missing_from_the_limits():
    pose = [100.0, 20.7, -12.4, 64.7, -4.9, 36.9]  # shoulder_pan far outside, but not in the limits
    partial = {name: rng for name, rng in LIMITS.items() if name != "shoulder_pan"}
    assert guards.out_of_range([pose], partial, 5.0) is None
    assert guards.out_of_range([], LIMITS, 5.0) is None


def test_load_joint_limits_reads_joints_as_float_pairs(tmp_path):
    path = tmp_path / "joint_limits.json"
    path.write_text(
        json.dumps(
            {
                "joints": {"shoulder_pan": [-11.7, 1.6], "gripper": [23, 99.8]},
                "start_pose": {"shoulder_pan": 0.0},
                "converted_from": None,
            }
        ),
        encoding="utf-8",
    )
    limits = guards.load_joint_limits(path)
    assert limits == {"shoulder_pan": (-11.7, 1.6), "gripper": (23.0, 99.8)}
    assert all(type(v) is float for rng in limits.values() for v in rng)
    assert guards.load_joint_limits(str(path)) == limits  # str paths work too


@pytest.mark.parametrize("path", SHIPPED_LIMITS, ids=lambda p: p.name)
def test_load_joint_limits_reads_the_shipped_rl_and_qk_files(path):
    if not path.is_file():
        pytest.skip(f"{path} not present")
    limits = guards.load_joint_limits(path)
    assert {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"} <= set(limits)
    assert all(low <= high for low, high in limits.values())


def test_load_joint_limits_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        guards.load_joint_limits(tmp_path / "nope.json")


@pytest.mark.parametrize(
    "content",
    [
        "not json {",
        json.dumps([1, 2]),
        json.dumps({"start_pose": {}}),
        json.dumps({"joints": {}}),
        json.dumps({"joints": {"shoulder_pan": [1.0]}}),
        json.dumps({"joints": {"shoulder_pan": "wide"}}),
        json.dumps({"joints": {"shoulder_pan": [0.0, "x"]}}),
        '{"joints": {"shoulder_pan": [NaN, 1.0]}}',
        '{"joints": {"shoulder_pan": [0.0, Infinity]}}',
    ],
)
def test_load_joint_limits_invalid_file_is_a_value_error(tmp_path, content):
    path = tmp_path / "joint_limits.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="joint_limits.json"):
        guards.load_joint_limits(path)


def _decode(encoded: str) -> np.ndarray:
    jpeg = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1]  # back to RGB


def _old_client_encode(rgb, quality=90, size=(256, 256)):
    """The old cloud/client.py encode_image, inline, as the reference."""
    small = (
        rgb
        if size is None or tuple(rgb.shape[1::-1]) == tuple(size)
        else cv2.resize(rgb, tuple(size), interpolation=cv2.INTER_AREA)
    )
    ok, jpeg = cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return base64.b64encode(jpeg.tobytes()).decode()


def test_encode_image_cv2_is_the_old_client_path():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    assert payload.encode_image_cv2(rgb, 90) == _old_client_encode(rgb, 90)
    assert _decode(payload.encode_image_cv2(rgb, 90)).shape == (256, 256, 3)
    # size is (width, height) like cv2; None keeps the native resolution
    assert _decode(payload.encode_image_cv2(rgb, 80, (320, 240))).shape == (240, 320, 3)
    assert payload.encode_image_cv2(rgb, 80, (320, 240)) == _old_client_encode(rgb, 80, (320, 240))
    assert _decode(payload.encode_image_cv2(rgb, 90, None)).shape == (480, 640, 3)
    assert payload.encode_image_cv2(rgb, 90, None) == _old_client_encode(rgb, 90, None)
    # an image already at the target size is not resized
    square = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    assert payload.encode_image_cv2(square, 90) == _old_client_encode(square, 90)


def test_encode_image_cv2_uses_inter_area_not_the_flux3_resize():
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[::2, ::2] = 255  # high-frequency pattern: the two resizers disagree on it
    cv2_path = _decode(payload.encode_image_cv2(rgb, 100))
    flux_path = _decode(payload.encode_image(rgb, 100))
    assert cv2_path.shape == flux_path.shape == (256, 256, 3)
    area = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(float)
    assert math.isclose(cv2_path.astype(float).mean(), area.mean(), abs_tol=2.0)


def test_sim_web_uses_the_shared_encoder():
    pytest.importorskip("fastapi")
    pytest.importorskip("mujoco")
    from nexarm_client import sim_web

    assert sim_web.encode_image_cv2 is payload.encode_image_cv2
    assert not hasattr(sim_web, "encode_image")
