"""Validate a built ``nexarm_queenskiss_clean_v2_so101`` dataset against ``clean108``."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

BASE_ACTION_GRIPPER_Q99 = 40.733001708984375
BASE_STATE_GRIPPER_Q99 = 40.32400131225586
BASE_STATE_GRIPPER_Q01 = 0.44999998807907104


def validate_metadata_and_parquet(src_dir: Path, dst_dir: Path) -> dict[str, Any]:
    """Check counts, indices, timestamps, trim table, task string, and gripper quantiles."""
    src_info = json.loads((src_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    dst_info = json.loads((dst_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    dst_stats = json.loads((dst_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    mapping_meta = json.loads((dst_dir / "meta" / "so101_mapping.json").read_text(encoding="utf-8"))

    src_dt = pq.read_table(src_dir / "data" / "chunk-000" / "file-000.parquet")
    dst_dt = pq.read_table(dst_dir / "data" / "chunk-000" / "file-000.parquet")
    dst_ep = pq.read_table(dst_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    dst_tasks = pq.read_table(dst_dir / "meta" / "tasks.parquet")

    assert dst_info["total_episodes"] == src_info["total_episodes"], "episode count mismatch"
    assert dst_info["total_frames"] == dst_dt.num_rows, "info.total_frames != data rows"
    assert dst_ep.num_rows == dst_info["total_episodes"], "episodes parquet row count mismatch"

    indices = np.asarray(dst_dt["index"].to_pylist(), dtype=np.int64)
    assert np.array_equal(indices, np.arange(dst_dt.num_rows, dtype=np.int64)), "non-contiguous index"

    fps = float(dst_info["fps"])
    running = 0
    for i in range(dst_ep.num_rows):
        length = int(dst_ep["length"][i].as_py())
        from_i = int(dst_ep["dataset_from_index"][i].as_py())
        to_i = int(dst_ep["dataset_to_index"][i].as_py())
        assert from_i == running and to_i == running + length, f"ep {i} index range mismatch"
        ep_slice = dst_dt.slice(from_i, length)
        fidx = np.asarray(ep_slice["frame_index"].to_pylist(), dtype=np.int64)
        eidx = np.asarray(ep_slice["episode_index"].to_pylist(), dtype=np.int64)
        ts = np.asarray(ep_slice["timestamp"].to_pylist(), dtype=np.float64)
        assert np.array_equal(fidx, np.arange(length, dtype=np.int64)), f"ep {i} frame_index mismatch"
        assert np.all(eidx == i), f"ep {i} episode_index mismatch"
        assert np.allclose(ts, fidx / fps, atol=1e-4), f"ep {i} timestamp mismatch"
        assert float(dst_ep["stats/index/min"][i].as_py()[0]) == float(from_i)
        assert float(dst_ep["stats/index/max"][i].as_py()[0]) == float(to_i - 1)
        assert float(dst_ep["stats/episode_index/min"][i].as_py()[0]) == float(i)
        assert float(dst_ep["stats/episode_index/max"][i].as_py()[0]) == float(i)
        running += length

    src_actions = np.asarray(src_dt["action"].to_pylist(), dtype=np.float64)
    src_states = np.asarray(src_dt["observation.state"].to_pylist(), dtype=np.float64)
    dst_actions = np.asarray(dst_dt["action"].to_pylist(), dtype=np.float64)
    dst_states = np.asarray(dst_dt["observation.state"].to_pylist(), dtype=np.float64)

    trims = mapping_meta["episodes_trim"]
    max_a0_s0 = max(r["max_abs_a0_s0_deg"] for r in trims)
    a0_s0_ge3 = [r["episode_index"] for r in trims if r["max_abs_a0_s0_deg"] >= 3.0]

    return {
        "total_episodes": dst_info["total_episodes"],
        "total_frames_before": src_dt.num_rows,
        "total_frames_after": dst_dt.num_rows,
        "total_trimmed": src_dt.num_rows - dst_dt.num_rows,
        "trimmed_pct": 100.0 * (src_dt.num_rows - dst_dt.num_rows) / src_dt.num_rows,
        "min_ep_len": min(r["frames_after"] for r in trims),
        "max_a0_s0_deg": max_a0_s0,
        "episodes_a0_s0_ge3": a0_s0_ge3,
        "tasks": dst_tasks.to_pydict(),
        "gripper_action_before": {
            "q01_q50_q99": [float(x) for x in np.quantile(src_actions[:, 5], [0.01, 0.5, 0.99])],
            "pct_gt_base_q99": float(np.mean(src_actions[:, 5] > BASE_ACTION_GRIPPER_Q99) * 100.0),
        },
        "gripper_action_after": {
            "q01_q50_q99": [float(x) for x in np.quantile(dst_actions[:, 5], [0.01, 0.5, 0.99])],
            "pct_gt_base_q99": float(np.mean(dst_actions[:, 5] > BASE_ACTION_GRIPPER_Q99) * 100.0),
            "stats_q01_q50_q99": [
                float(dst_stats["action"]["q01"][5]),
                float(dst_stats["action"]["q50"][5]),
                float(dst_stats["action"]["q99"][5]),
            ],
        },
        "gripper_state_after": {
            "q01_q50_q99": [float(x) for x in np.quantile(dst_states[:, 5], [0.01, 0.5, 0.99])],
            "pct_gt_base_q99": float(np.mean(dst_states[:, 5] > BASE_STATE_GRIPPER_Q99) * 100.0),
            "stats_q01_q50_q99": [
                float(dst_stats["observation.state"]["q01"][5]),
                float(dst_stats["observation.state"]["q50"][5]),
                float(dst_stats["observation.state"]["q99"][5]),
            ],
        },
        "recommended_steps_2p5_ep_bs8": int(math.ceil(2.5 * dst_dt.num_rows / 8)),
        "mapping_sha256": mapping_meta["mapping_sha256"],
        "episodes_trim": trims,
    }


def validate_videos_and_dataloader(
    src_dir: Path, dst_dir: Path, trims: list[dict[str, Any]], *, num_episodes_check: int = 5, num_batches: int = 3
) -> dict[str, Any]:
    """Load both datasets with ``LeRobotDataset``, verify frame parity, and run F3A dataloader."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.flux3.configuration_flux3 import Flux3Config

    cfg = Flux3Config()
    src_ds = LeRobotDataset(repo_id="local/clean108", root=src_dir, video_backend="pyav")
    dst_ds = LeRobotDataset(repo_id="local/clean_v2", root=dst_dir, video_backend="pyav")

    # Check 5 evenly spaced episodes, 3 frames each (start, mid, end).
    ep_indices = np.unique(np.linspace(0, len(trims) - 1, min(num_episodes_check, len(trims)), dtype=int))
    max_abs_diff = 0.0
    checked_pairs: list[dict[str, Any]] = []
    dst_ep_tbl = dst_ds.meta.episodes
    src_ep_tbl = src_ds.meta.episodes
    for ep_i in [int(x) for x in ep_indices]:
        rec = trims[ep_i]
        dst_from = int(dst_ep_tbl[ep_i]["dataset_from_index"])
        src_from = int(src_ep_tbl[ep_i]["dataset_from_index"])
        rel_pts = sorted({0, rec["frames_after"] // 2, rec["frames_after"] - 1})
        for rel in rel_pts:
            dst_item = dst_ds[dst_from + rel]
            src_item = src_ds[src_from + rec["start"] + rel]
            diffs = {}
            for cam in ("observation.images.scene", "observation.images.wrist"):
                d = float((dst_item[cam].float() - src_item[cam].float()).abs().max().item())
                diffs[cam] = d
                max_abs_diff = max(max_abs_diff, d)
            checked_pairs.append({"ep": ep_i, "rel_frame": rel, "src_rel_frame": rec["start"] + rel, **diffs})

    # F3A delta_indices dataloader dry-run.
    delta_ts = {
        "observation.images.scene": [i / float(dst_ds.fps) for i in cfg.image_observation_delta_indices],
        "observation.images.wrist": [i / float(dst_ds.fps) for i in cfg.image_observation_delta_indices],
        "observation.state": [i / float(dst_ds.fps) for i in cfg.state_observation_delta_indices],
        "action": [i / float(dst_ds.fps) for i in cfg.action_delta_indices],
    }
    f3a_ds = LeRobotDataset(
        repo_id="local/clean_v2", root=dst_dir, delta_timestamps=delta_ts, video_backend="pyav"
    )
    loader = torch.utils.data.DataLoader(f3a_ds, batch_size=2, shuffle=False)
    batch_shapes: dict[str, list[int]] = {}
    for b_idx, batch in enumerate(loader):
        if b_idx == 0:
            batch_shapes = {
                k: list(v.shape) for k, v in batch.items() if isinstance(v, torch.Tensor)
            }
        if b_idx + 1 >= num_batches:
            break

    return {
        "image_alignment_max_abs_diff": max_abs_diff,
        "image_alignment_samples": checked_pairs,
        "f3a_dataloader_batches_checked": num_batches,
        "f3a_batch_shapes": batch_shapes,
    }


def render_report(meta: dict[str, Any], video: dict[str, Any] | None) -> str:
    lines = [
        "# Validation Report: `nexarm_queenskiss_clean_v2_so101`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Episodes | `{meta['total_episodes']}` (all kept) |",
        f"| Frames (before → after) | `{meta['total_frames_before']}` → `{meta['total_frames_after']}` |",
        f"| Trimmed | `{meta['total_trimmed']}` (`{meta['trimmed_pct']:.2f} %`) |",
        f"| Min episode length after trim | `{meta['min_ep_len']}` frames |",
        f"| Max `|a0 - s0|` across arm joints | `{meta['max_a0_s0_deg']:.3f}°` (episodes >= 3°: `{meta['episodes_a0_s0_ge3']}`) |",
        f"| Mapping v2 SHA-256 | `{meta['mapping_sha256']}` |",
        f"| Recommended steps `ceil(2.5 * N / 8)` | `{meta['recommended_steps_2p5_ep_bs8']}` |",
        "",
        "## Gripper Quantiles vs FLUX 3 Action Base",
        "",
        "| Stream | q01 | q50 | q99 | % > base q99 |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| `action` before (`clean108`, `k=1.0`) | "
            f"{meta['gripper_action_before']['q01_q50_q99'][0]:.3f} | "
            f"{meta['gripper_action_before']['q01_q50_q99'][1]:.3f} | "
            f"{meta['gripper_action_before']['q01_q50_q99'][2]:.3f} | "
            f"{meta['gripper_action_before']['pct_gt_base_q99']:.2f} % |"
        ),
        (
            f"| `action` after (`clean_v2`, `k=0.4`) | "
            f"{meta['gripper_action_after']['q01_q50_q99'][0]:.3f} | "
            f"{meta['gripper_action_after']['q01_q50_q99'][1]:.3f} | "
            f"{meta['gripper_action_after']['q01_q50_q99'][2]:.3f} | "
            f"{meta['gripper_action_after']['pct_gt_base_q99']:.2f} % |"
        ),
        (
            f"| `observation.state` after (`clean_v2`, `k=0.4`) | "
            f"{meta['gripper_state_after']['q01_q50_q99'][0]:.3f} | "
            f"{meta['gripper_state_after']['q01_q50_q99'][1]:.3f} | "
            f"{meta['gripper_state_after']['q01_q50_q99'][2]:.3f} | "
            f"{meta['gripper_state_after']['pct_gt_base_q99']:.2f} % |"
        ),
        "",
        f"Base quantiles (fixed under `conditioning='history'`): `action q99 = {BASE_ACTION_GRIPPER_Q99:.3f}`, `state q01 = {BASE_STATE_GRIPPER_Q01:.3f}`, `state q99 = {BASE_STATE_GRIPPER_Q99:.3f}`.",
        "",
        "## Video Alignment & F3A DataLoader Check",
        "",
    ]
    if video is None:
        lines.append("- **PENDING** (run without `--skip-videos` after downloading the 1.6 GB MP4s).")
    else:
        lines.extend(
            [
                f"- `max_abs_diff` across sampled frames: **`{video['image_alignment_max_abs_diff']:.6e}`**",
                f"- F3A DataLoader batches checked: **`{video['f3a_dataloader_batches_checked']}`**",
                f"- Batch shapes: `{json.dumps(video['f3a_batch_shapes'])}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Per-Episode Trim Summary",
            "",
            "| ep | before | after | trim_front | trim_back | t0 | t_m | max `|a0-s0|` (°) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in meta["episodes_trim"]:
        lines.append(
            f"| {r['episode_index']} | {r['frames_before']} | {r['frames_after']} | "
            f"{r['trim_front']} | {r['trim_back']} | {r['t0']} | {r['t_m']} | {r['max_abs_a0_s0_deg']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--dst-dir", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--skip-videos", action="store_true", default=False)
    args = parser.parse_args(argv)

    meta = validate_metadata_and_parquet(args.src_dir, args.dst_dir)
    video = None if args.skip_videos else validate_videos_and_dataloader(args.src_dir, args.dst_dir, meta["episodes_trim"])
    report = render_report(meta, video)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(report, encoding="utf-8")
    else:
        print(report)
    return 0 if not meta["episodes_a0_s0_ge3"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
