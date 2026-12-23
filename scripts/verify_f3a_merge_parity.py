"""GPU parity and timing check: unmerged vs ``--merge-lora`` FLUX 3 Action.

Run on a GPU machine with FLUX 3 Action weights and a LoRA adapter (e.g. Uni-Server):

    python scripts/verify_f3a_merge_parity.py \
        --policy-dir /data/raachmario/models/flux-3-action-so101 \
        --encoders-dir /data/raachmario/models/flux-3-action-base \
        --adapter /data/raachmario/adapters/queenskiss_clean108_step8500/pretrained_model
"""

import argparse
import base64
import io
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(ROOT / "cloud"))


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def _make_synthetic_frames(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        scene = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        wrist = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        state = [float(i * 1.5 - 5.0), -10.0 + i, 20.0, 35.0, 0.0, 30.0 + i * 5.0]
        last_cmd = None if i == 0 else [v - 0.5 for v in state]
        frames.append(
            {
                "image_scene": _encode_jpeg_b64(scene),
                "image_wrist": _encode_jpeg_b64(wrist),
                "state": state,
                "last_command": last_cmd,
            }
        )
    return frames


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _time_model(model, req, *, torch, seed: int, warmup: int, runs: int) -> tuple[np.ndarray, list[float]]:
    def _once() -> np.ndarray:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return np.asarray(model.predict(req), dtype=np.float64)

    for _ in range(warmup):
        _once()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    out = None
    timings: list[float] = []
    for _ in range(runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = _once()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - t0)
    assert out is not None
    return out, timings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--policy-dir", type=Path, default=None, help="Base flux-3-action-so101 directory")
    parser.add_argument("--encoders-dir", type=Path, default=None, help="Base flux-3-action-base directory")
    parser.add_argument("--adapter", type=Path, required=True, help="LoRA adapter directory")
    parser.add_argument("--text-encoder-on-cpu", action="store_true")
    parser.add_argument("--task", default="pick up the piece")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--tol", type=float, default=1e-2, help="max allowed abs diff (default 1e-2)")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")

    import server
    import torch

    unmerged = server.Flux3Model(
        adapter=args.adapter,
        text_encoder_on_cpu=args.text_encoder_on_cpu,
        policy_dir=args.policy_dir,
        encoders_dir=args.encoders_dir,
        merge_lora=False,
    )
    frame_dicts = _make_synthetic_frames(unmerged.n_obs_steps, args.seed)
    req = server.PredictRequest(task=args.task, frames=[server.Frame(**f) for f in frame_dicts])

    out_unmerged, t_unmerged = _time_model(
        unmerged, req, torch=torch, seed=args.seed, warmup=args.warmup, runs=args.runs
    )
    del unmerged
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged = server.Flux3Model(
        adapter=args.adapter,
        text_encoder_on_cpu=args.text_encoder_on_cpu,
        policy_dir=args.policy_dir,
        encoders_dir=args.encoders_dir,
        merge_lora=True,
    )
    out_merged, t_merged = _time_model(
        merged, req, torch=torch, seed=args.seed, warmup=args.warmup, runs=args.runs
    )

    diff = np.abs(out_unmerged - out_merged)
    max_abs_diff = float(diff.max())
    mean_abs_diff = float(diff.mean())
    print(f"unmerged_median_s={statistics.median(t_unmerged):.4f}")
    print(f"unmerged_p90_s={_percentile(t_unmerged, 90.0):.4f}")
    print(f"merged_median_s={statistics.median(t_merged):.4f}")
    print(f"merged_p90_s={_percentile(t_merged, 90.0):.4f}")
    print(f"max_abs_diff={max_abs_diff:.8e}")
    print(f"mean_abs_diff={mean_abs_diff:.8e}")
    print(f"tol={args.tol:.8e}")
    return 0 if max_abs_diff <= args.tol else 1


if __name__ == "__main__":
    raise SystemExit(main())
