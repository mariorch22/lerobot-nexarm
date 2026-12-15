"""Convert a raw NexArm LeRobot v3.0 dataset into SO-101 joint coordinates.

Reads ``calib/nexarm_to_so101.json`` and applies the forward mapping
``q_so101 = s * k * q_nexarm + o`` to both ``observation.state`` and ``action``,
recomputing exact per-episode and global statistics while leaving the raw
source dataset completely untouched.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

STAT_QUANTILES = (("q01", 0.01), ("q10", 0.10), ("q50", 0.50), ("q90", 0.90), ("q99", 0.99))
DEFAULT_MAPPING_PATH = Path(__file__).resolve().parents[1] / "calib" / "nexarm_to_so101.json"


def _load_mapping(mapping_path: Path, calibration_path: Path | None = None):
    try:
        from lerobot_robot_nexarm.so101_mapping import load_so101_mapping
    except ModuleNotFoundError:
        # Allow running offline in minimal environments (e.g. WSL without upstream `lerobot`).
        module_path = (
            Path(__file__).resolve().parents[1] / "src" / "lerobot_robot_nexarm" / "so101_mapping.py"
        )
        spec = importlib.util.spec_from_file_location("lerobot_robot_nexarm_so101_mapping", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        load_so101_mapping = module.load_so101_mapping
    return load_so101_mapping(mapping_path, calibration_path=calibration_path)


def _linear_quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_vector_stats(rows: list[list[float]]) -> dict[str, Any]:
    """Compute LeRobot v3.0 per-dimension stats (min/max/mean/std/count/quantiles) for 6D vectors."""
    if not rows:
        raise ValueError("Cannot compute stats for empty row sequence.")
    n = len(rows)
    dim = len(rows[0])
    cols = [sorted(float(r[j]) for r in rows) for j in range(dim)]
    means = [sum(float(r[j]) for r in rows) / n for j in range(dim)]
    stds = [math.sqrt(sum((float(r[j]) - means[j]) ** 2 for r in rows) / n) for j in range(dim)]
    out: dict[str, Any] = {
        "min": [c[0] for c in cols],
        "max": [c[-1] for c in cols],
        "mean": means,
        "std": stds,
        "count": [n],
    }
    for name, q in STAT_QUANTILES:
        out[name] = [_linear_quantile(c, q) for c in cols]
    return out


def _link_or_copy(src: Path, dst: Path, video_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if video_mode == "copy":
        shutil.copy2(src, dst)
    elif video_mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    elif video_mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        raise ValueError(f"Unsupported video_mode={video_mode!r}; use 'hardlink', 'copy', or 'symlink'.")


def convert_dataset(
    input_dir: Path,
    output_dir: Path,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    *,
    calibration_path: Path | None = None,
    video_mode: str = "hardlink",
) -> dict[str, Any]:
    """Convert ``input_dir`` (LeRobot v3.0) to SO-101 joint space in ``output_dir``."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    mapping_path = Path(mapping_path)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input dataset directory not found: {input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "Output directory must be distinct from input directory (raw dataset stays untouched)."
        )
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    mapping = _load_mapping(mapping_path, calibration_path=calibration_path)
    output_dir.mkdir(parents=True, exist_ok=False)

    per_ep_vectors: dict[str, dict[int, list[list[float]]]] = {"action": {}, "observation.state": {}}
    global_vectors: dict[str, list[list[float]]] = {"action": [], "observation.state": []}

    # 1. Transform data parquet files
    data_files = sorted((input_dir / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files found under {input_dir / 'data'}")

    for src_pq in data_files:
        rel = src_pq.relative_to(input_dir)
        dst_pq = output_dir / rel
        dst_pq.parent.mkdir(parents=True, exist_ok=True)

        table = pq.read_table(src_pq)
        ep_indices = table["episode_index"].to_pylist()
        columns: dict[str, pa.Array | pa.ChunkedArray] = {}
        for field in table.schema:
            name = field.name
            if name in ("action", "observation.state"):
                raw_rows = table[name].to_pylist()
                converted = [mapping.forward_vector(row) for row in raw_rows]
                global_vectors[name].extend(converted)
                for ep, row in zip(ep_indices, converted, strict=True):
                    per_ep_vectors[name].setdefault(int(ep), []).append(row)
                columns[name] = pa.array(converted, type=field.type)
            else:
                columns[name] = table[name]

        new_table = pa.table(columns, schema=table.schema)
        pq.write_table(new_table, dst_pq)

    # 2. Update per-episode stats in meta/episodes/**/*.parquet
    ep_files = sorted((input_dir / "meta" / "episodes").rglob("*.parquet"))
    for src_ep_pq in ep_files:
        rel = src_ep_pq.relative_to(input_dir)
        dst_ep_pq = output_dir / rel
        dst_ep_pq.parent.mkdir(parents=True, exist_ok=True)

        ep_table = pq.read_table(src_ep_pq)
        ep_ids = [int(e) for e in ep_table["episode_index"].to_pylist()]
        ep_stats_cache = {
            col: {ep: compute_vector_stats(per_ep_vectors[col][ep]) for ep in ep_ids}
            for col in ("action", "observation.state")
        }

        ep_cols: dict[str, pa.Array | pa.ChunkedArray] = {}
        for field in ep_table.schema:
            fname = field.name
            matched = False
            for col in ("action", "observation.state"):
                prefix = f"stats/{col}/"
                if fname.startswith(prefix):
                    stat_key = fname[len(prefix) :]
                    values = [ep_stats_cache[col][ep][stat_key] for ep in ep_ids]
                    ep_cols[fname] = pa.array(values, type=field.type)
                    matched = True
                    break
            if not matched:
                ep_cols[fname] = ep_table[fname]

        pq.write_table(pa.table(ep_cols, schema=ep_table.schema), dst_ep_pq)

    # 3. Copy meta/info.json & meta/tasks.parquet, update meta/stats.json
    shutil.copy2(input_dir / "meta" / "info.json", output_dir / "meta" / "info.json")
    if (input_dir / "meta" / "tasks.parquet").is_file():
        shutil.copy2(input_dir / "meta" / "tasks.parquet", output_dir / "meta" / "tasks.parquet")

    stats = json.loads((input_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    for col in ("action", "observation.state"):
        stats[col] = compute_vector_stats(global_vectors[col])
    (output_dir / "meta" / "stats.json").write_text(json.dumps(stats, indent=4) + "\n", encoding="utf-8")

    # 4. Link or copy videos
    src_videos = input_dir / "videos"
    if src_videos.is_dir():
        for src_vid in sorted(src_videos.rglob("*")):
            if src_vid.is_file():
                _link_or_copy(src_vid, output_dir / src_vid.relative_to(input_dir), video_mode)

    # 5. Record mapping provenance in output meta/
    mapping_meta = json.loads(mapping_path.read_text(encoding="utf-8"))
    (output_dir / "meta" / "so101_mapping.json").write_text(
        json.dumps(mapping_meta, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "frames": len(global_vectors["observation.state"]),
        "episodes": len(per_ep_vectors["observation.state"]),
        "observation.state": stats["observation.state"],
        "action": stats["action"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw NexArm LeRobot v3.0 dataset dir")
    parser.add_argument("--output", type=Path, required=True, help="Converted SO-101 dataset dir")
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING_PATH, help="Mapping JSON path")
    parser.add_argument(
        "--calibration", type=Path, default=None, help="Optional host follower calibration JSON"
    )
    parser.add_argument("--video-mode", choices=("hardlink", "copy", "symlink"), default="hardlink")
    args = parser.parse_args()

    summary = convert_dataset(
        args.input,
        args.output,
        args.mapping,
        calibration_path=args.calibration,
        video_mode=args.video_mode,
    )
    print(f"Converted {summary['episodes']} episodes ({summary['frames']} frames) -> {summary['output_dir']}")
    print("observation.state q01:", [round(x, 2) for x in summary["observation.state"]["q01"]])
    print("observation.state q99:", [round(x, 2) for x in summary["observation.state"]["q99"]])


if __name__ == "__main__":
    main()
