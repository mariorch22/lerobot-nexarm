"""GPU parity check: full 8-frame vs snapshot-only reduced payloads for FLUX 3 Action.

Run on a GPU machine with FLUX 3 Action weights (e.g. Uni-Server):

    python scripts/verify_f3a_payload_parity.py \
        --policy-dir /data/raachmario/models/flux-3-action-so101 \
        --encoders-dir /data/raachmario/models/flux-3-action-base \
        --adapter /data/raachmario/adapters/queenskiss_clean108_step8500/pretrained_model
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(ROOT / "cloud"))


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 90) -> str:
    import io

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--policy-dir", type=Path, default=None, help="Base flux-3-action-so101 directory")
    parser.add_argument("--encoders-dir", type=Path, default=None, help="Base flux-3-action-base directory")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--text-encoder-on-cpu", action="store_true")
    parser.add_argument("--task", default="pick up the piece")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import server
    import torch

    model = server.Flux3Model(
        adapter=args.adapter,
        text_encoder_on_cpu=args.text_encoder_on_cpu,
        policy_dir=args.policy_dir,
        encoders_dir=args.encoders_dir,
    )
    print(
        f"Loaded {model.name}: n_obs_steps={model.n_obs_steps}, "
        f"history_snapshots={model.history_snapshots}, image_indices={model.image_indices}",
        flush=True,
    )

    full_dicts = _make_synthetic_frames(model.n_obs_steps, args.seed)
    keep = set(model.image_indices)
    reduced_dicts = [
        {
            "state": f["state"],
            "last_command": f["last_command"],
            **({"image_scene": f["image_scene"], "image_wrist": f["image_wrist"]} if i in keep else {}),
        }
        for i, f in enumerate(full_dicts)
    ]

    full_bytes = len(json.dumps({"task": args.task, "frames": full_dicts}).encode())
    reduced_bytes = len(json.dumps({"task": args.task, "frames": reduced_dicts}).encode())
    reduction_pct = (1.0 - reduced_bytes / full_bytes) * 100.0 if full_bytes else 0.0

    full_req = server.PredictRequest(task=args.task, frames=[server.Frame(**f) for f in full_dicts])
    reduced_req = server.PredictRequest(task=args.task, frames=[server.Frame(**f) for f in reduced_dicts])

    def _run(req):
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        return np.asarray(model.predict(req), dtype=np.float64)

    out_full = _run(full_req)
    out_reduced = _run(reduced_req)
    diff = np.abs(out_full - out_reduced)
    max_abs_diff = float(diff.max())
    mean_abs_diff = float(diff.mean())

    print(f"full_payload_bytes={full_bytes}")
    print(f"reduced_payload_bytes={reduced_bytes}")
    print(f"payload_reduction_pct={reduction_pct:.2f}")
    print(f"max_abs_diff={max_abs_diff:.8e}")
    print(f"mean_abs_diff={mean_abs_diff:.8e}")
    return 0 if max_abs_diff == 0.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
