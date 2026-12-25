"""Board-camera OpenCV estimate of the lying King vs. the grasp point of real phase-2 episodes.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/tools/qk_king_measure.py).

    python -m nexarm_rl.qk.tools.king_measure "F:/queens kiss/nexarm_king_toss_20261217_173148"

Per episode of a LeRobot v3 king-toss recording ("Pick up the fallen black king and toss it into the red box."):
  1. reference = last scene frame (King in the box, arm off the board); target = median of the first 0.5 s
     (King lying still, arm at home);
  2. OpenCV: dark contours that appeared (nexarm_vision.scene_probe.candidates), shaft centre and image axis;
  3. pixel -> robot frame with the calibrated fisheye model of the simulator's scene camera (geometry of
     rl/qk_env.FastFisheye84). The shaft point is intersected with the plane of the lying King's body axis
     (board surface + KING_AXIS_Z), not with the board plane: the camera looks down at an angle;
  4. ground truth: forward kinematics of the measured joints when the gripper closes on the King (the
     grasp of the toss, nexarm_rl.qk.tools.extract_tosses.toss_pair: an open -> closed edge, not the closed
     rest pose at the start of a recording), pinch site of the MuJoCo model; the jaws close across the King, so the King's
     axis is perpendicular to the jaw opening axis;
  5. error: pinch <-> estimated shaft point, split into across the axis (what the open jaws must absorb)
     and along the axis (also contains where the operator chose to grasp), and the axis angle error.
Camera check: the 7 x 7 inner board corners found in the reference frame vs. the projected simulator
corners (px residual of the camera model, independent of the King).

Writes outputs/qk_vision/king_measure_<dataset>/ (summary.json, summary.md, one overlay PNG per episode).

Split for the workspace: this module holds only the simulator-free part (camera model, data loading,
board geometry, King region / axis helpers) that nexarm_vision needs. The forward kinematics (FK, built
on the Queens Kiss environment), ``measure`` and the CLI need the RL environment and live in
``nexarm_rl.qk.tools.king_measure``, which imports the functions below from here.
"""

from __future__ import annotations

import glob
import math
from pathlib import Path

import cv2
import numpy as np

KING_AXIS_Z = 0.013  # m above the board surface (rl/qk_expert.py Z_STAIRS comment)
START_S = 0.5  # target = median of the first START_S seconds


class SceneCamera:
    """Fisheye model of config 'scene' (pos, xyaxes, fisheye_hfov_deg, distortion_k1, principal_point)."""

    def __init__(self, cam: dict):
        self.pos = np.asarray(cam["pos"], dtype=float)
        xa = np.asarray(cam["xyaxes"], dtype=float)
        x = xa[:3] / np.linalg.norm(xa[:3])
        y = xa[3:] - x * float(x @ xa[3:])
        y /= np.linalg.norm(y)
        self.R = np.stack([x, y, np.cross(x, y)], axis=1)  # columns: camera axes in the world
        self.k1 = float(cam.get("distortion_k1", 0.0))
        half = math.radians(float(cam.get("fisheye_hfov_deg", 96.0))) / 2.0
        self.f = 320.0 / (half * (1.0 + self.k1 * half**2))
        self.cx, self.cy = (float(v) for v in cam.get("principal_point", [320.0, 240.0]))

    def project(self, pts) -> np.ndarray:
        d = (np.atleast_2d(np.asarray(pts, dtype=float)) - self.pos) @ self.R
        rho = np.hypot(d[:, 0], d[:, 1])
        theta = np.arctan2(rho, -d[:, 2])
        r = self.f * theta * (1.0 + self.k1 * theta**2)
        s = np.where(rho > 1e-12, r / np.maximum(rho, 1e-12), 0.0)
        return np.column_stack([self.cx - 0.5 + d[:, 0] * s, self.cy - 0.5 - d[:, 1] * s])

    def backproject(self, uv, z_plane: float) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        dx, dy = uv[:, 0] + 0.5 - self.cx, uv[:, 1] + 0.5 - self.cy
        r = np.hypot(dx, dy)
        theta = r / self.f
        for _ in range(8):
            theta -= (self.f * theta * (1 + self.k1 * theta**2) - r) / (self.f * (1 + 3 * self.k1 * theta**2))
        s = np.where(r > 1e-9, np.sin(theta) / np.maximum(r, 1e-9), 0.0)
        dcam = np.column_stack([dx * s, -dy * s, -np.cos(theta)])
        dw = dcam @ self.R.T
        t = (z_plane - self.pos[2]) / dw[:, 2]
        return self.pos + dw * t[:, None]


# ------------------------------------------------------------------------------------------ data
def load_episodes(root: Path):
    import pandas as pd

    data = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    meta = pd.read_parquet(glob.glob(str(root / "meta" / "episodes" / "*" / "*.parquet"))[0])
    start = dict(zip(meta.episode_index, meta["videos/observation.images.scene/from_timestamp"]))
    eps = {}
    for ep, g in data.groupby("episode_index"):
        eps[int(ep)] = {
            "action": np.stack(g["action"].to_numpy()).astype(float),
            "state": np.stack(g["observation.state"].to_numpy()).astype(float),
            "video_t0": float(start[ep]),
        }
    return eps


def scene_frames(root: Path, eps: dict, fps: float = 30.0) -> None:
    """Decode the scene video once; store the first START_S seconds and the last frame per episode."""
    import av

    want = {}
    for ep, e in eps.items():
        n = len(e["action"])
        for k in list(range(int(START_S * fps))) + [n - 1]:
            want[round((e["video_t0"] + k / fps) * fps)] = (ep, k)
        e["frames"] = {}
    path = glob.glob(str(root / "videos" / "observation.images.scene" / "*" / "*.mp4"))[0]
    with av.open(path) as c:
        s = c.streams.video[0]
        for f in c.decode(s):
            idx = round(float(f.pts * s.time_base) * fps)
            if idx in want:
                ep, k = want.pop(idx)
                eps[ep]["frames"][k] = f.to_ndarray(format="rgb24")
            if not want:
                break


# ------------------------------------------------------------------------------------------ geometry
def board_corners_world(board: dict) -> np.ndarray:
    p = float(board["pitch_xy"][0]) if "pitch_xy" in board else float(board["square_size"])
    cx, cy = board["center_xy"]
    g = (np.arange(7) - 3.0) * p  # inner corners; the set is symmetric under the 180 deg yaw
    xx, yy = np.meshgrid(g, g)
    return np.column_stack([cx + xx.ravel(), cy + yy.ravel(), np.full(49, board["surface_z"])])


def board_check(gray_ref: np.ndarray, cam: SceneCamera, corners_w: np.ndarray) -> dict:
    """Camera check on the episode's own frame: pull each projected inner corner to the nearest image
    corner (cv2.cornerSubPix) and report how far it moved. Corners hidden by pieces give outliers,
    hence the median. A camera that is off by more than ~5 px does not converge and shows large values."""
    proj = cam.project(corners_w).astype(np.float32).reshape(-1, 1, 2)
    refined = cv2.cornerSubPix(
        gray_ref,
        proj.copy(),
        (6, 6),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01),
    )
    shift = np.linalg.norm((refined - proj)[:, 0], axis=1)
    return {
        "found": True,
        "median_px": round(float(np.median(shift)), 2),
        "p75_px": round(float(np.percentile(shift, 75)), 2),
    }


def fit_camera(corners_px: np.ndarray, cam0: SceneCamera, corners_w: np.ndarray) -> tuple[SceneCamera, dict]:
    """Camera pose from the 49 inner board corners; intrinsics (fisheye f, k1, principal point) stay.

    The fisheye pixels are turned into ideal pinhole coordinates and solved with cv2.solvePnP. The 7 x 7
    corner grid looks the same after a quarter turn of the board, so all 8 index orientations are fitted
    and the best-fitting one closest to the simulator's camera position is kept.
    """
    dx, dy = corners_px[:, 0] + 0.5 - cam0.cx, corners_px[:, 1] + 0.5 - cam0.cy
    r = np.hypot(dx, dy)
    theta = r / cam0.f
    for _ in range(8):
        theta -= (cam0.f * theta * (1 + cam0.k1 * theta**2) - r) / (cam0.f * (1 + 3 * cam0.k1 * theta**2))
    t = np.where(r > 1e-9, np.tan(theta) / np.maximum(r, 1e-9), 0.0)
    norm = np.column_stack([dx * t, dy * t]).astype(np.float64)
    grid = np.arange(49).reshape(7, 7)
    best = None
    for k in range(4):
        for flip in (False, True):
            g = np.rot90(grid, k)
            g = g.T if flip else g
            obj = corners_w[g.ravel()].astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj, norm, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            Rcv = cv2.Rodrigues(rvec)[0]
            centre = (-Rcv.T @ tvec).ravel()
            cam = SceneCamera(
                {
                    "pos": centre.tolist(),
                    "xyaxes": [*Rcv[0], *(-Rcv[1])],
                    "distortion_k1": cam0.k1,
                    "principal_point": [cam0.cx, cam0.cy],
                }
            )
            cam.f = cam0.f
            res = np.linalg.norm(cam.project(obj) - corners_px, axis=1)
            key = (round(float(np.median(res)), 1), float(np.linalg.norm(centre - cam0.pos)))
            if centre[2] > corners_w[0, 2] and (best is None or key < best[0]):
                best = (key, cam, res)
    if best is None:
        raise ValueError("camera pose fit failed")
    (_, shift), cam, res = best
    return cam, {
        "residual_px_median": round(float(np.median(res)), 2),
        "residual_px_max": round(float(res.max()), 2),
        "pos_m": np.round(cam.pos, 4).tolist(),
        "shift_from_sim_mm": round(shift * 1000, 1),
    }


def latest_empty_board() -> Path | None:
    photos = sorted((Path("outputs") / "qk_vision").glob("*/*_leer_*/0000.png"))
    return photos[-1] if photos else None


def board_polygon_mask(shape, cam: SceneCamera, board: dict) -> np.ndarray:
    p = float(board["pitch_xy"][0])
    cx, cy = board["center_xy"]
    edge = np.linspace(-4 * p, 4 * p, 17)
    outline = np.concatenate(
        [
            np.column_stack([edge, np.full(17, -4 * p)]),
            np.column_stack([np.full(17, 4 * p), edge]),
            np.column_stack([edge[::-1], np.full(17, 4 * p)]),
            np.column_stack([np.full(17, -4 * p), edge[::-1]]),
        ]
    )
    pts = cam.project(
        np.column_stack([cx + outline[:, 0], cy + outline[:, 1], np.full(len(outline), board["surface_z"])])
    )
    return cv2.fillPoly(np.zeros(shape, np.uint8), [pts.astype(np.int32)], 255)


def king_region(ref: np.ndarray, cur: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Pixels (x, y) of the largest new dark region; same thresholds as qk_scene_probe.candidates."""
    current = cv2.medianBlur(cur, 5)
    change = cv2.subtract(cv2.medianBlur(ref, 5), current)
    dark = ((change > 8) & (current <= 38) & (mask != 0)).astype(np.uint8)
    shapes = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(shapes)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(labels == k)
    return np.column_stack([xs, ys]).astype(float)


def plane_pca(cam: SceneCamera, pixels: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Centre, long axis and elongation of a pixel region after back-projection onto the plane z."""
    w = cam.backproject(pixels, z)[:, :2]
    c = w.mean(axis=0)
    val, vec = np.linalg.eigh(np.cov((w - c).T))
    return c, vec[:, 1], float(np.sqrt(val[1] / max(val[0], 1e-12)))


def axis_angle(v) -> float:
    return math.degrees(math.atan2(v[1], v[0])) % 180.0


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)
