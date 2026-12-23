"""Build ``nexarm_queenskiss_clean_v2_so101`` from read-only ``nexarm_queenskiss_clean108_so101``.

Transformations (source dataset is NEVER modified):
1. Scale gripper (index 5) in ``observation.state`` and ``action`` by ``0.4`` (matches
   ``calib/nexarm_to_so101_v2.json``: ``q_so101 = 0.4 * (100 - q_nexarm)``).
2. Trim episode start:
   ``t0`` = first frame with ``max_arm |action - state| < 3.0 deg``
   ``t_m`` = first frame >= ``t0`` where any arm joint deviates ``> 1.0 deg`` from ``state[t0]``
   ``start = max(t0, t_m - 15)``
3. Trim episode end:
   last frame with motion (arm ``> 0.25 deg`` or gripper ``> 0.5 pts`` vs previous frame, in
   ``state`` OR ``action``) + at most 15 trailing frames.
4. Rewrite task string to the Queens Kiss white-queen wording.
5. Keep all episodes; do NOT smooth or interpolate any joint.
6. Re-index ``index``, ``frame_index``, ``timestamp``, episode metadata, and adjust video
   ``from_timestamp`` / ``to_timestamp`` WITHOUT re-encoding videos (LeRobot v3.0 shifts query
   timestamps by ``videos/{key}/from_timestamp``).
7. Recompute per-episode and global stats using the pinned LeRobot commit's
   ``compute_stats.get_feature_stats`` and ``aggregate_stats`` (including image stats sampled
   from each trimmed episode's video window).
8. Write ``meta/so101_mapping.json`` with mapping v2 content, SHA-256, source provenance,
   transformations, and per-episode trim log.
9. Write ``README.md`` dataset card warning about the incompatible gripper scale vs ``clean108``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_REPO_DEFAULT = "Mario12355/nexarm_queenskiss_clean108_so101"
SOURCE_REV_DEFAULT = "4237bbc32ec71dcb5ed6310d0e52c28c33b8a8f6"
TARGET_REPO_DEFAULT = "Mario12355/nexarm_queenskiss_clean_v2_so101"
NEW_TASK = (
    "Queens Kiss - Pick up the white queen, knock over the black king with it, "
    "then pick up the king and toss it into the box."
)
DEFAULT_MAPPING_V2 = Path(__file__).resolve().parents[1] / "calib" / "nexarm_to_so101_v2.json"

GRIPPER_SCALE = 0.4
ARM_START_SYNC_TOL_DEG = 3.0
ARM_MOVE_FROM_T0_DEG = 1.0
START_LEAD_FRAMES = 15
ARM_MOTION_STEP_DEG = 0.25
GRIPPER_MOTION_STEP_PTS = 0.5
END_TAIL_FRAMES = 15
BASE_ACTION_GRIPPER_Q99 = 40.733001708984375
BASE_STATE_GRIPPER_Q99 = 40.32400131225586


def file_sha256_lf(path: Path) -> str:
    """SHA-256 hex digest with CRLF normalized to LF (matches ``sha256sum`` on Linux)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def compute_episode_trim(
    actions: np.ndarray,
    states: np.ndarray,
    *,
    arm_sync_tol_deg: float = ARM_START_SYNC_TOL_DEG,
    arm_move_from_t0_deg: float = ARM_MOVE_FROM_T0_DEG,
    start_lead_frames: int = START_LEAD_FRAMES,
    arm_motion_step_deg: float = ARM_MOTION_STEP_DEG,
    gripper_motion_step_pts: float = GRIPPER_MOTION_STEP_PTS,
    end_tail_frames: int = END_TAIL_FRAMES,
) -> dict[str, Any]:
    """Compute half-open trim interval ``[start, end)`` and diagnostic fields for one episode."""
    n = len(actions)
    if n != len(states) or n == 0:
        raise ValueError(
            f"Episode actions ({len(actions)}) and states ({len(states)}) must be equal and non-empty"
        )

    # Start trim: t0 = first synced frame; t_m = first arm deviation > 1 deg from state[t0].
    diff_as = np.max(np.abs(actions[:, :5] - states[:, :5]), axis=1)
    t0_hits = np.flatnonzero(diff_as < arm_sync_tol_deg)
    t0 = int(t0_hits[0]) if len(t0_hits) > 0 else 0
    dev = np.max(np.abs(states[t0:, :5] - states[t0, :5]), axis=1)
    tm_hits = np.flatnonzero(dev > arm_move_from_t0_deg)
    t_m = (t0 + int(tm_hits[0])) if len(tm_hits) > 0 else t0
    start = max(t0, t_m - start_lead_frames)

    # End trim: last frame with arm > 0.25 deg OR gripper > 0.5 pts vs previous frame + max 15 frames.
    if n > 1:
        d_arm_s = np.max(np.abs(np.diff(states[:, :5], axis=0)), axis=1)
        d_arm_a = np.max(np.abs(np.diff(actions[:, :5], axis=0)), axis=1)
        d_grp_s = np.abs(np.diff(states[:, 5]))
        d_grp_a = np.abs(np.diff(actions[:, 5]))
        moving = (
            (d_arm_s > arm_motion_step_deg)
            | (d_arm_a > arm_motion_step_deg)
            | (d_grp_s > gripper_motion_step_pts)
            | (d_grp_a > gripper_motion_step_pts)
        )
        mv_hits = np.flatnonzero(moving)
        last_mv = (int(mv_hits[-1]) + 1) if len(mv_hits) > 0 else (n - 1)
    else:
        last_mv = 0
    end = min(n, last_mv + 1 + end_tail_frames)

    if end <= start:
        raise ValueError(f"Trim removed entire episode (n={n}, start={start}, end={end})")

    return {
        "frames_before": n,
        "frames_after": end - start,
        "start": start,
        "end": end,
        "trim_front": start,
        "trim_back": n - end,
        "t0": t0,
        "t_m": t_m,
        "found_t0": bool(len(t0_hits) > 0),
        "found_tm": bool(len(tm_hits) > 0),
        "last_motion_frame": last_mv,
        "max_abs_a0_s0_deg": float(np.max(np.abs(actions[start, :5] - states[start, :5]))),
    }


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
        raise ValueError(f"Unsupported video_mode={video_mode!r}; use 'hardlink', 'copy', or 'symlink'")


def _sample_video_episode_stats(
    video_path: Path,
    from_ts: float,
    to_ts: float,
    num_frames: int,
    *,
    fps: float,
    get_feature_stats,
    estimate_num_samples,
    auto_downsample_height_width,
) -> dict[str, np.ndarray]:
    """Decode sampled frames inside ``[from_ts, to_ts)`` and compute LeRobot image stats.

    Mirrors ``lerobot.datasets.compute_stats.compute_episode_stats`` / ``sample_images``:
    downsamples RGB frames as ``uint8`` via ``auto_downsample_height_width``, computes
    per-channel stats with ``axis=(0, 2, 3), keepdims=True``, sets ``count`` to
    ``num_frames``, divides non-count stats by ``255.0``, and squeezes axis 0 to shape
    ``(3, 1, 1)``.
    """
    import av

    n_samples = max(2, min(num_frames, int(estimate_num_samples(num_frames))))
    rel_indices = np.unique(np.linspace(0, max(0, num_frames - 1), n_samples, dtype=int))
    target_times = [from_ts + (int(idx) / fps) for idx in rel_indices]

    frames: list[np.ndarray] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        for ts in target_times:
            seek_pts = max(0, int(round(ts / tb)))
            container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
            picked = None
            for frame in container.decode(stream):
                fts = float(frame.pts * tb) if frame.pts is not None else ts
                picked = frame
                if fts >= ts - (0.5 / fps):
                    break
            if picked is None:
                continue
            arr = picked.to_ndarray(format="rgb24").transpose(2, 0, 1)
            frames.append(auto_downsample_height_width(arr))
    if not frames:
        raise RuntimeError(f"Could not decode any frames from {video_path} [{from_ts}, {to_ts})")
    batch = np.stack(frames, axis=0)
    stats = get_feature_stats(batch, axis=(0, 2, 3), keepdims=True)
    stats["count"] = np.array([num_frames], dtype=np.int64)
    return {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in stats.items()}


def _stats_to_jsonable(stats: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for feat, fstats in stats.items():
        out[feat] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fstats.items()}
    return out


def _flatten_episode_stats(ep_stats: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for feat, fstats in ep_stats.items():
        for k, v in fstats.items():
            if k == "count":
                flat[f"stats/{feat}/{k}"] = [int(x) for x in np.asarray(v).reshape(-1)]
            else:
                flat[f"stats/{feat}/{k}"] = np.asarray(v, dtype=np.float64).tolist()
    return flat


def _render_dataset_card(
    *,
    target_repo: str,
    source_repo: str,
    source_rev: str,
    mapping_sha256: str,
    total_episodes: int,
    total_before: int,
    total_after: int,
    gripper_q01_q50_q99_before: list[float],
    gripper_q01_q50_q99_after: list[float],
) -> str:
    trimmed = total_before - total_after
    pct = 100.0 * trimmed / total_before if total_before else 0.0
    return f"""---
license: other
task_categories:
- robotics
tags:
- lerobot
- nexarm
- so101
- flux3
---

# {target_repo}

> **WARNING — Incompatible gripper scale vs `clean108`!**
> This dataset scales the gripper channel (`observation.state[..., 5]` and `action[..., 5]`) by
> **`0.4`** so values lie in `[0, 40]` matching FLUX 3 Action's fixed SO-101 base quantiles
> (`action q99 = {BASE_ACTION_GRIPPER_Q99:.3f}`, `state q99 = {BASE_STATE_GRIPPER_Q99:.3f}`).
> **Live inference MUST use `calib/nexarm_to_so101_v2.json`** (`sha256: {mapping_sha256}`).
> Do **NOT** use `calib/nexarm_to_so101.json` (used by baseline `clean108` checkpoints) with models
> trained on this dataset, and do **NOT** use `nexarm_to_so101_v2.json` with baseline checkpoints.

## Provenance

- **Source dataset (read-only, unmodified):** `{source_repo}` @ `{source_rev}`
- **Episodes:** {total_episodes} (all kept)
- **Frames:** {total_before} -> {total_after} ({trimmed} trimmed, {pct:.2f}%)
- **Task string:** `{NEW_TASK}`
- **Videos:** unchanged AV1 MP4 streams (no re-encoding); trimmed via `videos/*/from_timestamp` and `to_timestamp`.

## Transformations

1. **Gripper scale (`observation.state`, `action`):** `new = 0.4 * old` (`q_so101 = 0.4 * (100 - q_nexarm)`).
   - `action` gripper `q01 / q50 / q99`: `{[round(x, 3) for x in gripper_q01_q50_q99_before]}` -> `{[round(x, 3) for x in gripper_q01_q50_q99_after]}`.
2. **Start trim per episode:** `t0` = first frame with `max_arm |action - state| < 3.0 deg`; `t_m` = first frame >= `t0` where any arm joint deviates `> 1.0 deg` from `state[t0]`; `start = max(t0, t_m - 15)`.
3. **End trim per episode:** last frame with motion (arm `> 0.25 deg` or gripper `> 0.5 pts` vs previous frame, in `state` OR `action`) + max `15` frames.
4. **No smoothing/interpolation:** `shoulder_lift` and all arm joints are kept verbatim.
5. **Metadata:** `index`, `frame_index`, `timestamp`, `episode_index`, `task_index`, `meta/stats.json`, per-episode stats, and `meta/so101_mapping.json` rewritten cleanly.
"""


def build_clean_v2(
    input_dir: Path,
    output_dir: Path,
    *,
    mapping_v2_path: Path = DEFAULT_MAPPING_V2,
    source_repo: str = SOURCE_REPO_DEFAULT,
    source_rev: str = SOURCE_REV_DEFAULT,
    target_repo: str = TARGET_REPO_DEFAULT,
    video_mode: str = "hardlink",
    skip_image_stats: bool = False,
) -> dict[str, Any]:
    """Build ``clean_v2`` in ``output_dir`` from read-only ``input_dir``."""
    from lerobot.datasets.compute_stats import (
        aggregate_stats,
        auto_downsample_height_width,
        estimate_num_samples,
        get_feature_stats,
    )

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    mapping_v2_path = Path(mapping_v2_path)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input dataset directory not found: {input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Output directory must be distinct from input directory")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    if not mapping_v2_path.is_file():
        raise FileNotFoundError(f"Mapping v2 file not found: {mapping_v2_path}")

    info = json.loads((input_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])
    video_keys = sorted(k for k, v in info["features"].items() if v.get("dtype") == "video")
    old_stats = json.loads((input_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    mapping_v2_data = json.loads(mapping_v2_path.read_text(encoding="utf-8"))
    mapping_v2_sha = file_sha256_lf(mapping_v2_path)

    # Read source parquet tables (single-file or multi-file chunked layout).
    ep_files = sorted((input_dir / "meta" / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"No episode parquet files under {input_dir / 'meta' / 'episodes'}")
    ep_tbl = pa.concat_tables([pq.read_table(p) for p in ep_files])

    data_cache: dict[tuple[int, int], pa.Table] = {}

    def _get_data_table(chunk_idx: int, file_idx: int) -> pa.Table:
        key = (chunk_idx, file_idx)
        if key not in data_cache:
            path = input_dir / info["data_path"].format(chunk_index=chunk_idx, file_index=file_idx)
            data_cache[key] = pq.read_table(path)
        return data_cache[key]

    # Build global flat arrays per data file offset.
    n_episodes = ep_tbl.num_rows
    new_actions_all: list[np.ndarray] = []
    new_states_all: list[np.ndarray] = []
    new_timestamps_all: list[np.ndarray] = []
    new_frame_idx_all: list[np.ndarray] = []
    new_ep_idx_all: list[np.ndarray] = []
    new_global_idx_all: list[np.ndarray] = []
    new_task_idx_all: list[np.ndarray] = []

    raw_gripper_actions_before: list[np.ndarray] = []
    ep_meta_rows: list[dict[str, Any]] = []
    ep_stats_list: list[dict[str, dict[str, np.ndarray]]] = []
    trim_records: list[dict[str, Any]] = []

    running_index = 0
    total_before = 0

    output_dir.mkdir(parents=True, exist_ok=False)
    for ep_i in range(n_episodes):
        ep_row = {col: ep_tbl[col][ep_i].as_py() for col in ep_tbl.column_names}
        ep_index = int(ep_row["episode_index"])
        d_chunk = int(ep_row["data/chunk_index"])
        d_file = int(ep_row["data/file_index"])
        d_tbl = _get_data_table(d_chunk, d_file)

        # Match rows for this episode from dataset_from_index / dataset_to_index.
        ds_from = int(ep_row["dataset_from_index"])
        ds_to = int(ep_row["dataset_to_index"])
        sub = d_tbl.slice(ds_from, ds_to - ds_from)
        # Verify slice corresponds to the expected episode index.
        ep_ids = np.asarray(sub["episode_index"].to_pylist(), dtype=np.int64)
        if not np.all(ep_ids == ep_index):
            raise ValueError(f"Episode {ep_index} slice mismatch in data parquet ({ds_from}:{ds_to})")

        actions_old = np.asarray(sub["action"].to_pylist(), dtype=np.float32)
        states_old = np.asarray(sub["observation.state"].to_pylist(), dtype=np.float32)
        raw_gripper_actions_before.append(actions_old[:, 5].astype(np.float64))
        total_before += len(actions_old)

        trim = compute_episode_trim(actions_old.astype(np.float64), states_old.astype(np.float64))
        s_idx, e_idx = trim["start"], trim["end"]
        new_len = e_idx - s_idx

        actions_new = actions_old[s_idx:e_idx].copy()
        states_new = states_old[s_idx:e_idx].copy()
        actions_new[:, 5] = (actions_new[:, 5].astype(np.float64) * GRIPPER_SCALE).astype(np.float32)
        states_new[:, 5] = (states_new[:, 5].astype(np.float64) * GRIPPER_SCALE).astype(np.float32)

        frame_idx = np.arange(new_len, dtype=np.int64)
        timestamps = (frame_idx.astype(np.float64) / fps).astype(np.float32)
        ep_idx_col = np.full(new_len, ep_index, dtype=np.int64)
        global_idx = np.arange(running_index, running_index + new_len, dtype=np.int64)
        task_idx_col = np.zeros(new_len, dtype=np.int64)

        new_actions_all.append(actions_new)
        new_states_all.append(states_new)
        new_timestamps_all.append(timestamps)
        new_frame_idx_all.append(frame_idx)
        new_ep_idx_all.append(ep_idx_col)
        new_global_idx_all.append(global_idx)
        new_task_idx_all.append(task_idx_col)

        ep_stats: dict[str, dict[str, np.ndarray]] = {
            "action": get_feature_stats(actions_new.astype(np.float64), axis=0, keepdims=False),
            "observation.state": get_feature_stats(states_new.astype(np.float64), axis=0, keepdims=False),
            "timestamp": get_feature_stats(timestamps.astype(np.float64), axis=0, keepdims=True),
            "frame_index": get_feature_stats(frame_idx.astype(np.float64), axis=0, keepdims=True),
            "episode_index": get_feature_stats(ep_idx_col.astype(np.float64), axis=0, keepdims=True),
            "index": get_feature_stats(global_idx.astype(np.float64), axis=0, keepdims=True),
            "task_index": get_feature_stats(task_idx_col.astype(np.float64), axis=0, keepdims=True),
        }

        meta_row: dict[str, Any] = {
            "episode_index": ep_index,
            "tasks": [NEW_TASK],
            "length": new_len,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": running_index,
            "dataset_to_index": running_index + new_len,
        }

        for vkey in video_keys:
            v_chunk = int(ep_row[f"videos/{vkey}/chunk_index"])
            v_file = int(ep_row[f"videos/{vkey}/file_index"])
            old_from_ts = float(ep_row[f"videos/{vkey}/from_timestamp"])
            new_from_ts = old_from_ts + (s_idx / fps)
            new_to_ts = old_from_ts + (e_idx / fps)
            meta_row[f"videos/{vkey}/chunk_index"] = v_chunk
            meta_row[f"videos/{vkey}/file_index"] = v_file
            meta_row[f"videos/{vkey}/from_timestamp"] = new_from_ts
            meta_row[f"videos/{vkey}/to_timestamp"] = new_to_ts

            src_vid = input_dir / info["video_path"].format(
                video_key=vkey, chunk_index=v_chunk, file_index=v_file
            )
            if not skip_image_stats and src_vid.is_file():
                ep_stats[vkey] = _sample_video_episode_stats(
                    src_vid,
                    new_from_ts,
                    new_to_ts,
                    new_len,
                    fps=fps,
                    get_feature_stats=get_feature_stats,
                    estimate_num_samples=estimate_num_samples,
                    auto_downsample_height_width=auto_downsample_height_width,
                )
            else:
                ep_stats[vkey] = {
                    k: np.asarray(ep_row[f"stats/{vkey}/{k}"], dtype=np.int64 if k == "count" else np.float64)
                    for k in old_stats[vkey]
                }

        meta_row.update(_flatten_episode_stats(ep_stats))
        meta_row["meta/episodes/chunk_index"] = 0
        meta_row["meta/episodes/file_index"] = 0
        ep_meta_rows.append(meta_row)
        ep_stats_list.append(ep_stats)
        trim_records.append({"episode_index": ep_index, **trim})
        running_index += new_len
        if not skip_image_stats and ((ep_i + 1) % 10 == 0 or (ep_i + 1) == n_episodes):
            print(f"[build_clean_v2] processed {ep_i + 1}/{n_episodes} episodes", file=sys.stderr, flush=True)

    total_after = running_index

    # Hardlink/copy video files without re-encoding.
    linked_videos: set[tuple[str, int, int]] = set()
    for row in ep_meta_rows:
        for vkey in video_keys:
            key = (vkey, int(row[f"videos/{vkey}/chunk_index"]), int(row[f"videos/{vkey}/file_index"]))
            if key in linked_videos:
                continue
            linked_videos.add(key)
            rel = info["video_path"].format(video_key=vkey, chunk_index=key[1], file_index=key[2])
            src_vid = input_dir / rel
            if skip_image_stats and not src_vid.is_file():
                continue
            _link_or_copy(src_vid, output_dir / rel, video_mode)

    # Write data/chunk-000/file-000.parquet.
    data_out = output_dir / "data" / "chunk-000" / "file-000.parquet"
    data_out.parent.mkdir(parents=True, exist_ok=True)
    data_table = pa.table(
        {
            "action": pa.array(np.concatenate(new_actions_all, axis=0).tolist(), type=pa.list_(pa.float32())),
            "observation.state": pa.array(
                np.concatenate(new_states_all, axis=0).tolist(), type=pa.list_(pa.float32())
            ),
            "timestamp": pa.array(np.concatenate(new_timestamps_all, axis=0), type=pa.float32()),
            "frame_index": pa.array(np.concatenate(new_frame_idx_all, axis=0), type=pa.int64()),
            "episode_index": pa.array(np.concatenate(new_ep_idx_all, axis=0), type=pa.int64()),
            "index": pa.array(np.concatenate(new_global_idx_all, axis=0), type=pa.int64()),
            "task_index": pa.array(np.concatenate(new_task_idx_all, axis=0), type=pa.int64()),
        }
    )
    pq.write_table(data_table, data_out)

    # Write meta/episodes/chunk-000/file-000.parquet matching source schema column order.
    ep_out = output_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_out.parent.mkdir(parents=True, exist_ok=True)
    ep_table = pa.Table.from_pylist(ep_meta_rows, schema=ep_tbl.schema.remove_metadata())
    pq.write_table(ep_table, ep_out)

    # Write meta/tasks.parquet with updated task string.
    import pandas as pd

    tasks_df = pd.DataFrame({"task_index": [0]}, index=pd.Index([NEW_TASK], name="task"))
    tasks_df.to_parquet(output_dir / "meta" / "tasks.parquet")

    # Aggregate global stats with pinned LeRobot commit's aggregate_stats().
    global_stats = aggregate_stats(ep_stats_list)
    # Recompute exact global vector stats for action & observation.state so quantiles are exact.
    all_actions_cat = np.concatenate(new_actions_all, axis=0).astype(np.float64)
    all_states_cat = np.concatenate(new_states_all, axis=0).astype(np.float64)
    global_stats["action"] = get_feature_stats(all_actions_cat, axis=0, keepdims=False)
    global_stats["observation.state"] = get_feature_stats(all_states_cat, axis=0, keepdims=False)
    (output_dir / "meta" / "stats.json").write_text(
        json.dumps(_stats_to_jsonable(global_stats), indent=2) + "\n", encoding="utf-8"
    )

    # Write meta/info.json.
    new_info = dict(info)
    new_info["total_episodes"] = n_episodes
    new_info["total_frames"] = total_after
    new_info["total_tasks"] = 1
    new_info["splits"] = {"train": f"0:{n_episodes}"}
    (output_dir / "meta" / "info.json").write_text(json.dumps(new_info, indent=4) + "\n", encoding="utf-8")

    # Write meta/so101_mapping.json with mapping v2, SHA-256, provenance, and per-episode trims.
    raw_grp_all = np.concatenate(raw_gripper_actions_before)
    q_before = [float(x) for x in np.quantile(raw_grp_all, [0.01, 0.50, 0.99])]
    q_after = [float(x) for x in np.quantile(all_actions_cat[:, 5], [0.01, 0.50, 0.99])]
    mapping_record = {
        "mapping_file": "calib/nexarm_to_so101_v2.json",
        "mapping_sha256": mapping_v2_sha,
        "mapping": mapping_v2_data,
        "source_dataset": {"repo_id": source_repo, "revision": source_rev},
        "target_dataset": target_repo,
        "transformations": {
            "gripper_scale": GRIPPER_SCALE,
            "start_trim": {
                "arm_sync_tol_deg": ARM_START_SYNC_TOL_DEG,
                "arm_move_from_t0_deg": ARM_MOVE_FROM_T0_DEG,
                "lead_frames": START_LEAD_FRAMES,
            },
            "end_trim": {
                "arm_motion_step_deg": ARM_MOTION_STEP_DEG,
                "gripper_motion_step_pts": GRIPPER_MOTION_STEP_PTS,
                "tail_frames": END_TAIL_FRAMES,
            },
            "task_string": NEW_TASK,
            "video_reencoded": False,
            "video_trim_method": "videos/{key}/from_timestamp and to_timestamp adjusted",
            "image_stats_recomputed": not skip_image_stats,
        },
        "summary": {
            "total_episodes": n_episodes,
            "total_frames_before": total_before,
            "total_frames_after": total_after,
            "total_trimmed": total_before - total_after,
            "trimmed_pct": 100.0 * (total_before - total_after) / total_before if total_before else 0.0,
            "gripper_action_q01_q50_q99_before": q_before,
            "gripper_action_q01_q50_q99_after": q_after,
        },
        "episodes_trim": trim_records,
    }
    (output_dir / "meta" / "so101_mapping.json").write_text(
        json.dumps(mapping_record, indent=2) + "\n", encoding="utf-8"
    )

    # Write README.md dataset card.
    card = _render_dataset_card(
        target_repo=target_repo,
        source_repo=source_repo,
        source_rev=source_rev,
        mapping_sha256=mapping_v2_sha,
        total_episodes=n_episodes,
        total_before=total_before,
        total_after=total_after,
        gripper_q01_q50_q99_before=q_before,
        gripper_q01_q50_q99_after=q_after,
    )
    (output_dir / "README.md").write_text(card, encoding="utf-8")
    return mapping_record["summary"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True, help="Read-only clean108 dataset directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory for clean_v2")
    parser.add_argument("--mapping-v2", type=Path, default=DEFAULT_MAPPING_V2)
    parser.add_argument("--source-repo", default=SOURCE_REPO_DEFAULT)
    parser.add_argument("--source-rev", default=SOURCE_REV_DEFAULT)
    parser.add_argument("--target-repo", default=TARGET_REPO_DEFAULT)
    parser.add_argument("--video-mode", choices=("hardlink", "copy", "symlink"), default="hardlink")
    parser.add_argument(
        "--skip-image-stats",
        action="store_true",
        default=False,
        help="reuse source image stats (for parquet-only dry runs without MP4s)",
    )
    args = parser.parse_args(argv)
    summary = build_clean_v2(
        args.input_dir,
        args.output_dir,
        mapping_v2_path=args.mapping_v2,
        source_repo=args.source_repo,
        source_rev=args.source_rev,
        target_repo=args.target_repo,
        video_mode=args.video_mode,
        skip_image_stats=args.skip_image_stats,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
