"""Board-camera geometry: fisheye lens, surfaces.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/vision/tests/test_geometry.py).
test_rendered_projection needs vision/synthetic.py (RL environment) and lives in nexarm-rl (qk).
"""

import numpy as np

from nexarm_vision.geometry import BOARD, GRID, SceneCamera, angle_error, params, support


def test_lens():
    camera = SceneCamera(params())
    uv = camera.project(GRID)
    np.testing.assert_allclose(camera.backproject(uv, BOARD["surface_z"]), GRID, atol=1e-9)
    assert angle_error(179, 1) == 2
    assert angle_error(-1, 179) == 0
    from nexarm_sim.camera import CameraModel

    isp = CameraModel(params())
    # Independent check against inverse remap used by the production renderer.
    x, y = np.rint(uv).astype(int).T
    pts = (camera.backproject(np.c_[x, y], 0.022) - camera.pos) @ camera.R
    pin = pts[:, :2] / (-pts[:, 2:]) * [isp.f_pin, -isp.f_pin]
    pin += [isp.src_w / 2 - 0.5, isp.src_h / 2 - 0.5]
    np.testing.assert_allclose(np.c_[isp.map_x[y, x], isp.map_y[y, x]], pin, atol=0.002)


def test_surfaces():
    from nexarm_vision.geometry import HEIGHT

    cam = SceneCamera(params())
    for x, name, z in ((0.06, "board", 0.022), (0.215, "table", 0)):
        xyz = np.c_[np.full(3, x), [-0.22, -0.242, -0.275], HEIGHT + z]
        actual, pts = support(cam, cam.project(xyz))
        assert actual == name
        np.testing.assert_allclose(pts, xyz, atol=1e-9)
