"""Live scene camera alignment helper (50/50 blend vs training reference frame).

Opens ONLY the scene camera configured in ``examples/nexarm/inference.yaml`` (no robot /
serial connection), blends it 50/50 with the first scene frame of training episode 0 from
``data/nexarm_queenskiss_v1_so101``, and overlays the board-centre offset
``(dx, dy, rotation, scale)`` updated ~2x per second.

Press ``q`` (or close the window) to quit.
"""

from __future__ import annotations

import argparse
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import draccus
import numpy as np
import pandas as pd
from draccus.cfgparsing import load_config
from lerobot.cameras import make_cameras_from_configs
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401 (registers opencv camera)
from lerobot.robots import RobotConfig
from PIL import Image, ImageTk

import lerobot_robot_nexarm  # noqa: F401 (registers nexarm_follower RobotConfig)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "examples" / "nexarm" / "inference.yaml"
DEFAULT_DATASET = REPO_ROOT.parent / "data" / "nexarm_queenskiss_v1_so101"
DEFAULT_EPISODE = 0
DEFAULT_CAMERA = "scene"

# Board ROI and reference centre in 640x480 scene coordinates (excludes arm base and red box).
BOARD_ROI = (205, 480, 95, 470)  # y0, y1, x0, x1
BOARD_CENTER = np.array([285.0, 355.0, 1.0], dtype=np.float64)

# Alignment tolerances ("green" thresholds).
MAX_SHIFT_PX = 5.0
MAX_ROT_DEG = 2.0
MAX_SCALE_ERR = 0.02
GUIDANCE_SHIFT_PX = 3.0
GUIDANCE_ROT_DEG = 1.0


@dataclass
class OffsetEstimate:
    dx: float
    dy: float
    rot_deg_cw: float
    scale: float
    method: str
    inliers: int
    ecc_cc: float | None = None

    @property
    def aligned(self) -> bool:
        return (
            abs(self.dx) < MAX_SHIFT_PX
            and abs(self.dy) < MAX_SHIFT_PX
            and abs(self.rot_deg_cw) < MAX_ROT_DEG
            and abs(self.scale - 1.0) < MAX_SCALE_ERR
        )


def load_reference_frame(dataset_dir: Path, episode_index: int, camera_name: str) -> np.ndarray:
    """Decode the exact first RGB frame of ``episode_index`` for ``camera_name``."""
    ep_files = sorted((dataset_dir / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"No episode parquet files found under {dataset_dir / 'meta' / 'episodes'}")
    episodes = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True)
    matches = episodes.loc[episodes["episode_index"] == episode_index]
    if matches.empty:
        raise ValueError(f"Episode {episode_index} not found in {dataset_dir}")
    row = matches.iloc[0]

    key = f"observation.images.{camera_name}"
    chunk_idx = int(row[f"videos/{key}/chunk_index"])
    file_idx = int(row[f"videos/{key}/file_index"])
    from_ts = float(row[f"videos/{key}/from_timestamp"])
    video_path = dataset_dir / "videos" / key / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(f"Reference video not found: {video_path}")

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        if from_ts > 0:
            target_pts = int(round(from_ts / float(stream.time_base)))
            container.seek(target_pts, stream=stream, any_frame=False, backward=True)
        best_frame: np.ndarray | None = None
        best_diff = float("inf")
        for frame in container.decode(stream):
            ts = float(frame.pts * stream.time_base)
            diff = abs(ts - from_ts)
            if diff < best_diff:
                best_diff = diff
                best_frame = frame.to_ndarray(format="rgb24")
            if ts >= from_ts - 1e-4:
                break
    if best_frame is None:
        raise RuntimeError(f"Failed to decode frame at t={from_ts:.4f}s from {video_path}")
    return best_frame


def load_scene_camera_config(config_path: Path, camera_name: str):
    """Extract only ``robot.cameras[camera_name]`` from a LeRobot YAML. Opens no robot."""
    with config_path.open(encoding="utf-8") as stream:
        robot_cfg = draccus.decode(RobotConfig, load_config(stream, file=config_path)["robot"])
    if camera_name not in robot_cfg.cameras:
        raise ValueError(
            f"{config_path}: robot.cameras has no {camera_name!r} entry (found {sorted(robot_cfg.cameras)})"
        )
    return robot_cfg.cameras[camera_name]


class BoardOffsetEstimator:
    """Fast SIFT+RANSAC + half-res ECC Affine offset estimator (reference -> live)."""

    def __init__(
        self,
        ref_rgb: np.ndarray,
        board_roi: tuple[int, int, int, int] = BOARD_ROI,
        board_center: np.ndarray = BOARD_CENTER,
    ):
        self.h, self.w = ref_rgb.shape[:2]
        self.ref_gray = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
        self.board_roi = board_roi
        self.board_center = np.asarray(board_center, dtype=np.float64)

        y0, y1, x0, x1 = self.board_roi
        self.mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.mask[y0:y1, x0:x1] = 255

        self.ref_half = cv2.resize(self.ref_gray, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA)
        self.mask_half = cv2.resize(self.mask, (self.w // 2, self.h // 2), interpolation=cv2.INTER_NEAREST)

        self.sift = cv2.SIFT_create(nfeatures=2000)
        self.bf = cv2.BFMatcher()
        self.ref_kp, self.ref_des = self.sift.detectAndCompute(self.ref_gray, self.mask)
        if self.ref_des is None or len(self.ref_kp) < 20:
            raise RuntimeError("Could not extract sufficient SIFT features from reference board ROI.")

    def estimate(self, live_rgb: np.ndarray) -> OffsetEstimate | None:
        live_gray = cv2.cvtColor(live_rgb, cv2.COLOR_RGB2GRAY)
        live_kp, live_des = self.sift.detectAndCompute(live_gray, self.mask)
        if live_des is None or len(live_kp) < 10:
            return None

        raw_matches = self.bf.knnMatch(self.ref_des, live_des, k=2)
        good = [
            m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance
        ]
        if len(good) < 8:
            return None

        pts_ref = np.float32([self.ref_kp[m.queryIdx].pt for m in good])
        pts_live = np.float32([live_kp[m.trainIdx].pt for m in good])

        m_sim, inl_sim = cv2.estimateAffinePartial2D(
            pts_ref, pts_live, method=cv2.RANSAC, ransacReprojThreshold=2.5
        )
        if m_sim is None or inl_sim is None or int(inl_sim.sum()) < 6:
            return None

        inliers = int(inl_sim.sum())
        m_aff, inl_aff = cv2.estimateAffine2D(pts_ref, pts_live, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        m_init = m_aff if (m_aff is not None and inl_aff is not None and int(inl_aff.sum()) >= 8) else m_sim

        # Refine with fast half-resolution ECC Affine initialized from SIFT.
        warp_half = m_init.astype(np.float32).copy()
        warp_half[:, 2] *= 0.5
        live_half = cv2.resize(live_gray, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)

        ecc_cc: float | None = None
        m_final = m_sim.astype(np.float64)
        method = "SIFT"
        try:
            cc, warp_ecc = cv2.findTransformECC(
                self.ref_half, live_half, warp_half, cv2.MOTION_AFFINE, criteria, self.mask_half, 5
            )
            if np.isfinite(cc) and cc >= 0.65:
                m_ecc = warp_ecc.astype(np.float64)
                m_ecc[:, 2] *= 2.0
                # Guard against degenerate ECC drift away from SIFT.
                d_ecc = (m_ecc @ self.board_center) - self.board_center[:2]
                d_sim = (m_sim @ self.board_center) - self.board_center[:2]
                if float(np.linalg.norm(d_ecc - d_sim)) < 20.0:
                    m_final = m_ecc
                    ecc_cc = float(cc)
                    method = "SIFT+ECC"
        except cv2.error:
            pass

        shift = (m_final @ self.board_center) - self.board_center[:2]
        sx = float(np.hypot(m_final[0, 0], m_final[1, 0]))
        sy = float(np.hypot(m_final[0, 1], m_final[1, 1]))
        scale = float(np.sqrt(max(sx * sy, 1e-9)))
        rot_deg_cw = float(np.degrees(np.arctan2(m_final[1, 0], m_final[0, 0])))

        return OffsetEstimate(
            dx=float(shift[0]),
            dy=float(shift[1]),
            rot_deg_cw=rot_deg_cw,
            scale=scale,
            method=method,
            inliers=inliers,
            ecc_cc=ecc_cc,
        )


def camera_guidance(est: OffsetEstimate | None) -> str:
    """Return human-readable physical camera adjustment directions."""
    if est is None:
        return "No match on board (check occlusion / framing)"
    if est.aligned:
        return "ALIGNED (|dx|,|dy| < 5 px, |rot| < 2 deg, scale within 2%)"

    hints: list[str] = []
    # Image content shifted DOWN (+dy) -> tilt camera DOWN to move image content UP.
    if est.dy >= GUIDANCE_SHIFT_PX:
        hints.append(f"Tilt DOWN ({abs(est.dy):.0f}px)")
    elif est.dy <= -GUIDANCE_SHIFT_PX:
        hints.append(f"Tilt UP ({abs(est.dy):.0f}px)")

    # Image content shifted LEFT (-dx) -> pan camera LEFT to move image content RIGHT.
    if est.dx <= -GUIDANCE_SHIFT_PX:
        hints.append(f"Pan LEFT ({abs(est.dx):.0f}px)")
    elif est.dx >= GUIDANCE_SHIFT_PX:
        hints.append(f"Pan RIGHT ({abs(est.dx):.0f}px)")

    # Scale > 1 means board looks too big in live -> move camera BACK / farther away.
    scale_pct = (est.scale - 1.0) * 100.0
    if scale_pct >= MAX_SCALE_ERR * 100.0:
        hints.append(f"Move BACK ({scale_pct:+.1f}%)")
    elif scale_pct <= -MAX_SCALE_ERR * 100.0:
        hints.append(f"Move CLOSER ({scale_pct:+.1f}%)")

    # Content rotated CW (+rot) -> roll camera CW to rotate image content CCW.
    if est.rot_deg_cw >= GUIDANCE_ROT_DEG:
        hints.append(f"Roll CW ({est.rot_deg_cw:+.1f}deg)")
    elif est.rot_deg_cw <= -GUIDANCE_ROT_DEG:
        hints.append(f"Roll CCW ({est.rot_deg_cw:+.1f}deg)")

    return " | ".join(hints) if hints else "Fine-tune slightly"


def draw_overlay(
    blend_bgr: np.ndarray,
    est: OffsetEstimate | None,
    episode_index: int,
    board_center: np.ndarray = BOARD_CENTER,
) -> np.ndarray:
    """Draw semi-transparent HUD with offset metrics and pan/tilt guidance."""
    out = blend_bgr.copy()
    h, w = out.shape[:2]

    # Top banner
    banner = out.copy()
    cv2.rectangle(banner, (0, 0), (w, 58), (0, 0, 0), -1)
    cv2.rectangle(banner, (0, h - 22), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(banner, 0.65, out, 0.35, 0, out)

    if est is None:
        color = (0, 0, 255)  # Red (BGR)
        line1 = "Offset: NO MATCH (keep board visible)"
    else:
        color = (0, 220, 0) if est.aligned else (0, 0, 255)
        scale_pct = (est.scale - 1.0) * 100.0
        status = "OK" if est.aligned else "ADJUST"
        line1 = (
            f"dx={est.dx:+5.1f}px  dy={est.dy:+5.1f}px  "
            f"rot={est.rot_deg_cw:+4.1f}deg  scale={est.scale:.3f} ({scale_pct:+4.1f}%)  [{status}]"
        )

    line2 = camera_guidance(est)
    cv2.putText(out, line1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    cv2.putText(out, line2, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    footer = f"50/50 blend: LIVE vs train ep{episode_index} | press 'q' to quit"
    cv2.putText(out, footer, (8, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    # Mark board centre reference crosshair
    cx, cy = int(round(board_center[0])), int(round(board_center[1]))
    cv2.drawMarker(out, (cx, cy), color, markerType=cv2.MARKER_CROSS, markerSize=14, thickness=1)
    return out


def _parse_roi(spec: str | None) -> tuple[int, int, int, int]:
    if spec is None:
        return BOARD_ROI
    parts = [int(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--roi must be y0,y1,x0,x1, got {spec!r}")
    y0, y1, x0, x1 = parts
    if not (0 <= y0 < y1 and 0 <= x0 < x1):
        raise ValueError(f"invalid --roi bounds: {spec!r}")
    return (y0, y1, x0, x1)


def _parse_center(spec: str | None) -> np.ndarray:
    if spec is None:
        return BOARD_CENTER
    parts = [float(p.strip()) for p in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--center must be x,y, got {spec!r}")
    return np.array([parts[0], parts[1], 1.0], dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="LeRobot YAML with robot.cameras")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to reference dataset (default: ../data/nexarm_queenskiss_v1_so101)",
    )
    parser.add_argument(
        "--episode", type=int, default=DEFAULT_EPISODE, help="Training episode index (default: 0)"
    )
    parser.add_argument("--camera", default=DEFAULT_CAMERA, help="Camera key in config (default: scene)")
    parser.add_argument(
        "--roi", default=None, help=f"Board ROI y0,y1,x0,x1 (default: {','.join(map(str, BOARD_ROI))})"
    )
    parser.add_argument(
        "--center",
        default=None,
        help=f"Board center x,y (default: {int(BOARD_CENTER[0])},{int(BOARD_CENTER[1])})",
    )
    parser.add_argument(
        "--interval", type=float, default=0.5, help="Seconds between offset updates (default: 0.5)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    board_roi = _parse_roi(args.roi)
    board_center = _parse_center(args.center)
    print(f"Loading reference frame: episode {args.episode} ({args.camera}) from {args.dataset}", flush=True)
    ref_rgb = load_reference_frame(args.dataset, args.episode, args.camera)
    ref_bgr = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR)
    estimator = BoardOffsetEstimator(ref_rgb, board_roi=board_roi, board_center=board_center)

    cam_cfg = load_scene_camera_config(args.config, args.camera)
    print(f"Opening {args.camera} camera from {args.config}: {cam_cfg}", flush=True)
    cam = make_cameras_from_configs({args.camera: cam_cfg})[args.camera]

    window_name = f"NexArm Scene Camera Alignment (50/50 vs ep{args.episode})"
    display_size = (960, 720)
    cam.connect()
    try:
        root = tk.Tk()
        root.title(window_name)
        label = tk.Label(root)
        label.pack()

        state: dict[str, object] = {"last_update": 0.0, "est": None, "photo": None, "running": True}

        def quit_app(_event=None) -> None:
            state["running"] = False
            root.quit()

        root.bind("<KeyPress-q>", quit_app)
        root.bind("<KeyPress-Q>", quit_app)
        root.bind("<Escape>", quit_app)
        root.protocol("WM_DELETE_WINDOW", quit_app)

        def tick() -> None:
            if not state["running"]:
                return
            try:
                live_rgb = cam.read_latest()
            except (TimeoutError, RuntimeError):
                live_rgb = cam.async_read(timeout_ms=2000)

            now = time.perf_counter()
            if now - float(state["last_update"]) >= args.interval:
                est = estimator.estimate(live_rgb)
                state["est"] = est
                state["last_update"] = now
                guidance = camera_guidance(est)
                if est is None:
                    print(f"[NO MATCH] {guidance}", flush=True)
                else:
                    tag = "OK" if est.aligned else "ADJUST"
                    cc_str = f" cc={est.ecc_cc:.2f}" if est.ecc_cc is not None else ""
                    print(
                        f"[{tag:6s}] dx={est.dx:+5.1f}px dy={est.dy:+5.1f}px "
                        f"rot={est.rot_deg_cw:+4.1f}deg scale={est.scale:.3f} "
                        f"({(est.scale - 1.0) * 100:+4.1f}%) [{est.method}{cc_str}] -> {guidance}",
                        flush=True,
                    )

            live_bgr = cv2.cvtColor(live_rgb, cv2.COLOR_RGB2BGR)
            blend_bgr = cv2.addWeighted(live_bgr, 0.5, ref_bgr, 0.5, 0)
            display_bgr = draw_overlay(blend_bgr, state["est"], args.episode, board_center=board_center)
            display_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(display_rgb).resize(display_size, Image.Resampling.BILINEAR)
            photo = ImageTk.PhotoImage(image=img)
            state["photo"] = photo  # keep reference alive for Tk
            label.configure(image=photo)
            root.after(15, tick)

        root.after(0, tick)
        root.mainloop()
        root.destroy()
    finally:
        cam.disconnect()


if __name__ == "__main__":
    main()
