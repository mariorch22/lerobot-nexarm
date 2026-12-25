"""Board-camera OpenCV estimate of the lying King vs. the grasp point of real phase-2 episodes.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/tools/qk_king_measure.py).

Only the simulator-dependent part lives here (FK, measure, main); the camera geometry, board check and
image helpers are in nexarm_vision.king_measure, which must not import the RL environment.

    python -m nexarm_rl.qk.tools.king_measure "F:/queens kiss/nexarm_king_toss_20261217_173148"

Per episode of a LeRobot v3 king-toss recording ("Pick up the fallen black king and toss it into the red box."):
  1. reference = last scene frame (King in the box, arm off the board); target = median of the first 0.5 s
     (King lying still, arm at home);
  2. OpenCV: dark contours that appeared (tools/qk_scene_probe.candidates), shaft centre and image axis;
  3. pixel -> robot frame with the calibrated fisheye model of the simulator's scene camera (geometry of
     rl/qk_env.FastFisheye84). The shaft point is intersected with the plane of the lying King's body axis
     (board surface + KING_AXIS_Z), not with the board plane: the camera looks down at an angle;
  4. ground truth: forward kinematics of the measured joints when the gripper closes on the King (the
     grasp of the toss, tools/extract_qk_tosses.toss_pair: an open -> closed edge, not the closed rest
     pose at the start of a recording), pinch site of the MuJoCo model; the jaws close across the King, so the King's
     axis is perpendicular to the jaw opening axis;
  5. error: pinch <-> estimated shaft point, split into across the axis (what the open jaws must absorb)
     and along the axis (also contains where the operator chose to grasp), and the axis angle error.
Camera check: the 7 x 7 inner board corners found in the reference frame vs. the projected simulator
corners (px residual of the camera model, independent of the King).

Writes outputs/qk_vision/king_measure_<dataset>/ (summary.json, summary.md, one overlay PNG per episode).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from nexarm_vision.king_measure import (
    KING_AXIS_Z,
    SceneCamera,
    angle_diff,
    axis_angle,
    board_check,
    board_corners_world,
    board_polygon_mask,
    fit_camera,
    king_region,
    latest_empty_board,
    load_episodes,
    plane_pca,
    scene_frames,
)


class FK:
    """Pinch site and jaw axis of the V3 MuJoCo model for measured joint degrees."""

    def __init__(self):
        import mujoco

        from nexarm_rl.qk.env import QueensKissEnv

        self.mj = mujoco
        self.env = QueensKissEnv(randomize=False, render_images=False, seed=0)

    def __call__(self, degrees):
        e = self.env
        e._set_arm(np.asarray(degrees, dtype=float))
        self.mj.mj_kinematics(e.robot.model, e.robot.data)
        pinch = e.robot.data.site_xpos[e._pinch].copy()
        jaw = e.robot.data.xmat[e._link6].reshape(3, 3)[:, 0].copy()  # jaw opening axis (qk_env.solve_arm_ik)
        return pinch, jaw


# ------------------------------------------------------------------------------------------ main
def measure(root: Path, out: Path, board_photo: Path | None) -> dict:
    from nexarm_rl.qk.tools.extract_tosses import grasp_release_pairs, toss_pair
    from nexarm_vision.scene_probe import candidates

    fk = FK()
    cfg = fk.env.robot.camera_cfg
    board = cfg["board"]
    cam_sim = SceneCamera(cfg["scene"])
    corners_w = board_corners_world(board)
    cam, fit = cam_sim, {"source": "simulator scene camera (not fitted)"}
    if board_photo is not None:
        gray = cv2.cvtColor(
            cv2.imdecode(np.frombuffer(board_photo.read_bytes(), np.uint8), cv2.IMREAD_COLOR),
            cv2.COLOR_BGR2GRAY,
        )
        ok, found = cv2.findChessboardCornersSB(gray, (7, 7), flags=cv2.CALIB_CB_EXHAUSTIVE)
        if ok:
            cam, fit = fit_camera(found[:, 0].astype(float), cam_sim, corners_w)
            fit["source"] = str(board_photo)
            sim_res = np.linalg.norm(cam_sim.project(corners_w)[:, None] - found[:, 0][None], axis=2).min(
                axis=1
            )
            fit["sim_camera_residual_px_median"] = round(float(np.median(sim_res)), 1)
        else:
            fit["source"] = f"board not found in {board_photo}, simulator camera used"
    print("camera:", json.dumps(fit), flush=True)
    eps = load_episodes(root)
    scene_frames(root, eps)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep, e in sorted(eps.items()):
        frames = e["frames"]
        n = len(e["action"])
        if n - 1 not in frames or not frames:
            rows.append({"ep": ep, "error": "frames missing"})
            continue
        ref_rgb = frames[n - 1]
        start = np.median(np.stack([frames[k] for k in sorted(frames) if k < n - 1]), axis=0).astype(np.uint8)
        ref, cur = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY), cv2.cvtColor(start, cv2.COLOR_RGB2GRAY)
        check = board_check(ref, cam, corners_w)
        check["sim_camera_median_px"] = board_check(ref, cam_sim, corners_w)["median_px"]
        mask = board_polygon_mask(ref.shape, cam, board)
        found = candidates(ref, cur, mask)
        found = sorted(found, key=lambda c: -c["size_px"][0] * c["size_px"][1])
        row = {
            "ep": ep,
            "board_check": {k: v for k, v in check.items() if k != "corners_px"},
            "contours": len(found),
        }
        # ground truth when the jaws close on the King for the toss (else the last grasp of the episode)
        pair = toss_pair(e["action"]) or (grasp_release_pairs(e["action"]) or [None])[-1]
        i0 = int(pair[0]) if pair else None
        if i0 is not None:
            pinch, jaw = fk(e["state"][i0, :5].tolist() + [e["state"][i0, 5]])
            king_axis_true = np.array([-jaw[1], jaw[0]])
            row.update(
                t_close_s=round(i0 / 30.0, 2),
                grasp_xyz_mm=np.round(pinch * 1000, 1).tolist(),
                grasp_height_mm=round((pinch[2] - board["surface_z"]) * 1000, 1),
                true_axis_deg=round(axis_angle(king_axis_true), 1),
            )
        if found and found[0]["shaft_guess_px"] is not None:
            c = found[0]
            uv = np.asarray(c["shaft_guess_px"], dtype=float)
            a = math.radians(c["image_angle_deg"])
            d = np.array([math.cos(a), math.sin(a)]) * 12.0
            z = board["surface_z"] + KING_AXIS_Z
            p0, p1, p2 = cam.backproject(np.stack([uv, uv - d, uv + d]), z)
            ax = (p2 - p1)[:2] / np.linalg.norm((p2 - p1)[:2])
            row.update(
                shaft_px=uv.round(1).tolist(),
                image_angle_deg=c["image_angle_deg"],
                near_edge=c["near_edge"],
                est_xyz_mm=np.round(p0 * 1000, 1).tolist(),
                est_axis_deg=round(axis_angle(ax), 1),
                est_on_board_plane_mm=np.round(cam.backproject(uv, board["surface_z"])[0] * 1000, 1).tolist(),
            )
            region = king_region(ref, cur, mask)
            if region is not None and len(region) >= 20:
                _, pax, elong = plane_pca(cam, region, z)
                row.update(pca_axis_deg=round(axis_angle(pax), 1), pca_elongation=round(elong, 2))
                if i0 is not None:
                    row["pca_axis_err_deg"] = round(angle_diff(axis_angle(pax), row["true_axis_deg"]), 1)
            if i0 is not None:
                diff = pinch[:2] - p0[:2]
                row.update(
                    err_mm=round(float(np.linalg.norm(diff)) * 1000, 1),
                    err_across_mm=round(abs(float(diff @ np.array([-ax[1], ax[0]]))) * 1000, 1),
                    err_along_mm=round(abs(float(diff @ ax)) * 1000, 1),
                    err_axis_deg=round(angle_diff(axis_angle(ax), row["true_axis_deg"]), 1),
                    err_axis_signed_deg=round(
                        (row["true_axis_deg"] - axis_angle(ax) + 90.0) % 180.0 - 90.0, 1
                    ),
                    err_xy_mm=np.round(diff * 1000, 1).tolist(),
                )
        rows.append(row)
        # overlay: green = OpenCV, red = grasp point (FK) projected, blue = simulator board corners
        img = cv2.cvtColor(start, cv2.COLOR_RGB2BGR)
        for q in cam.project(corners_w):
            cv2.circle(img, tuple(int(v) for v in q.round()), 2, (255, 80, 0), -1)
        if "shaft_px" in row:
            uv = np.asarray(row["shaft_px"])
            a = math.radians(row["image_angle_deg"])
            d = np.array([math.cos(a), math.sin(a)]) * 25
            cv2.line(img, tuple((uv - d).astype(int)), tuple((uv + d).astype(int)), (0, 220, 0), 2)
            cv2.circle(img, tuple(uv.astype(int)), 4, (0, 220, 0), -1)
        if i0 is not None:
            q = cam.project(pinch)[0]
            cv2.drawMarker(img, tuple(q.round().astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(
            img,
            f"ep{ep} err {row.get('err_mm', '-')} mm across {row.get('err_across_mm', '-')} "
            f"axis {row.get('err_axis_deg', '-')} deg",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
        cv2.imwrite(str(out / f"ep{ep:02d}.png"), img)

    ok = [r for r in rows if "err_mm" in r]
    checks = [r["board_check"]["median_px"] for r in rows if r.get("board_check", {}).get("found")]
    checks_sim = [
        r["board_check"]["sim_camera_median_px"] for r in rows if r.get("board_check", {}).get("found")
    ]

    def stat(key):
        v = np.array([r[key] for r in ok], dtype=float)
        return (
            {
                "median": round(float(np.median(v)), 1),
                "p90": round(float(np.percentile(v, 90)), 1),
                "max": round(float(v.max()), 1),
            }
            if len(v)
            else None
        )

    bias = None
    if ok:
        xy = np.array([r["err_xy_mm"] for r in ok])
        sa = np.array([r["err_axis_signed_deg"] for r in ok])
        bias = {
            "xy_mean_mm": np.round(xy.mean(axis=0), 1).tolist(),
            "xy_std_mm": np.round(xy.std(axis=0), 1).tolist(),
            "axis_mean_deg": round(float(sa.mean()), 1),
            "axis_std_deg": round(float(sa.std()), 1),
        }
    summary = {
        "dataset": str(root),
        "camera": fit,
        "bias_grasp_minus_estimate": bias,
        "episodes": len(rows),
        "measured": len(ok),
        "board_corner_residual_px_median": round(float(np.median(checks)), 2) if checks else None,
        "board_corner_residual_px_median_sim_camera": round(float(np.median(checks_sim)), 2)
        if checks_sim
        else None,
        "err_mm": stat("err_mm"),
        "err_across_mm": stat("err_across_mm"),
        "err_along_mm": stat("err_along_mm"),
        "err_axis_deg": stat("err_axis_deg"),
        "pca_axis_err_deg": stat("pca_axis_err_deg"),
        "grasp_height_mm": stat("grasp_height_mm") if ok else None,
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    lines = [
        "| ep | contours | board px | err mm | across mm | along mm | axis err deg | grasp height mm | close s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        bc = r.get("board_check", {})
        lines.append(
            f"| {r['ep']} | {r.get('contours', '-')} | {bc.get('median_px', '-') if bc.get('found') else 'n/a'} | "
            f"{r.get('err_mm', '-')} | {r.get('err_across_mm', '-')} | {r.get('err_along_mm', '-')} | "
            f"{r.get('err_axis_deg', '-')} | {r.get('grasp_height_mm', '-')} | {r.get('t_close_s', '-')} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--board-photo", type=Path, help="empty-board photo for the camera pose (default: latest *_leer_*)"
    )
    ap.add_argument(
        "--sim-camera", action="store_true", help="use the simulator's scene camera pose unchanged"
    )
    args = ap.parse_args()
    out = args.out or Path("outputs") / "qk_vision" / f"king_measure_{args.dataset.name}"
    photo = None if args.sim_camera else (args.board_photo or latest_empty_board())
    s = measure(args.dataset, out, photo)
    print(json.dumps({k: v for k, v in s.items() if k != "rows"}, indent=1))
    print((out / "summary.md").read_text(encoding="utf-8"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
