"""Vision glue of Queens Kiss (synthetic frames, handover, live trials), the RL-dependent vision tests.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/vision/tests/test_geometry.py and
vision/tests/test_vision.py: test_rendered_projection, test_measurement_never_falls_back,
test_live_batch_counts_rejections_separately).
The simulator-free vision tests live in packages/nexarm-vision/tests.
"""

import pytest

from nexarm_sim import paths


def test_rendered_projection(tmp_path):
    import json

    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    pytest.importorskip("mujoco")
    if not paths.mjcf_dir().is_dir():
        pytest.skip(
            "arm model not cloned into third_party/ or $NEXARM_ARM_MODEL (see packages/nexarm-sim/README.md)"
        )
    from nexarm_rl.qk.synthetic import generate
    from nexarm_vision.geometry import SceneCamera

    generate(tmp_path / "samples", 4, 47)
    rows = [json.loads(x) for x in (tmp_path / "samples/frames.jsonl").read_text().splitlines()]
    for i, row in enumerate(rows):
        mask = cv2.imread(str(tmp_path / "samples" / row["mask"]), 0)
        if i == 2:
            assert not mask.any() and row["uv"] is None
            continue
        uv = SceneCamera(row["camera"]).project(row["xyz"])
        np.testing.assert_allclose(uv, row["uv"])
        x, y = np.rint(uv[1]).astype(int)
        assert mask[y, x] and row["visible"][1]
        if i in [0, 3]:
            h = row["xyz"][1][2] - (0.022 if i == 0 else 0.0)
            assert abs(h - 0.0117) < 0.001


def test_measurement_never_falls_back():
    pytest.importorskip("torch")
    from nexarm_rl.qk.handover import FramesProvider, MatchedBase

    b = object.__new__(MatchedBase)
    b.measured = None
    b.king_true = lambda: pytest.fail("unexpected ground truth")
    assert not b._king()[0].any()
    from types import SimpleNamespace

    assert FramesProvider(SimpleNamespace(), []).measure(b) is None
    assert b.abort_reason == "missing_frames"


def test_live_batch_counts_rejections_separately():
    from nexarm_rl.qk.live_trials import summary

    rows = [
        {"phase1": True, "measured": True, "lifted": True, "success": False, "abort": ""},
        {"phase1": True, "measured": False, "success": False, "abort": "uncertain"},
        {"phase1": False, "measured": False, "success": False, "abort": "phase1_failed"},
    ]
    assert summary(rows) == {
        "trials": 3,
        "phase1": 2,
        "released": 1,
        "lifted": 1,
        "success": 0,
        "rejections": {"uncertain": 1, "phase1_failed": 1},
    }
