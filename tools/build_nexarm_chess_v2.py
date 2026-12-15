"""Assemble clean 90-episode ``nexarm_chess_v2`` (LeRobot v3.0) with Lab13 first.

Places ``Lab13`` (from ``v1``) first in episode order so the per-task held-out
evaluation split (last 20% per task) lands strictly on today's 2026-12-10 setup,
and trims video shards frame-accurately whenever episodes are excluded so zero
unreferenced frames remain.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

CANONICAL_TASKS = (
    "move the white pawn from d2 to d4",
    "move the white pawn from e2 to e4",
    "move the white pawn from f2 to f4",
)
DEFAULT_V1_SNAPSHOT = Path(
    "/home/mario/.cache/huggingface/hub/datasets--Mario12355--nexarm_chess_v1/snapshots/"
    "2d4ca09ee11ac0f4f11682cf17085943816c1f70"
)
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def _load_converter():
    path = Path(__file__).resolve().parent / "convert_dataset_to_so101.py"
    spec = importlib.util.spec_from_file_location("convert_dataset_to_so101_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_conv = _load_converter()
compute_vector_stats = _conv.compute_vector_stats


@dataclass(frozen=True)
class SourceDataset:
    path: Path
    include_episodes: tuple[int, ...] | None = None
    exclude_episodes: tuple[int, ...] = ()


def default_sources(v1_dir: Path, data_root: Path) -> list[SourceDataset]:
    """Approved 90-episode uniform composition: Lab13 first, then 2026-12-10 runs."""
    return [
        # Lab13 (19 eps, f2->f4) FIRST so eval stays on today's 2026-12-10 runs
        SourceDataset(v1_dir, include_episodes=tuple(range(12, 31))),
        # Today's 5 runs (71 clean eps: ep 93 / 175043 src=5 excluded for 12.9s parked start)
        SourceDataset(data_root / "nexarm_chess_e2e4_20261210_164223", exclude_episodes=(0, 2, 11)),
        SourceDataset(data_root / "nexarm_chess_e2e4_20261210_165906"),
        SourceDataset(data_root / "nexarm_chess_d2d4_20261210_171638"),
        SourceDataset(data_root / "nexarm_chess_d2d4_20261210_173318"),
        SourceDataset(data_root / "nexarm_chess_f2f4_20261210_175043", exclude_episodes=(5,)),
    ]


def compute_scalar_stats(vals: list[float]) -> dict[str, Any]:
    return compute_vector_stats([[v] for v in vals])


def pool_image_stats(ep_rows: list[dict[str, Any]], cam: str) -> dict[str, Any]:
    prefix = f"stats/observation.images.{cam}/"
    counts = [int(r[prefix + "count"][0]) for r in ep_rows]
    total = sum(counts)
    out: dict[str, Any] = {"min": [], "max": [], "mean": [], "std": [], "count": [total]}
    qnames = ("q01", "q10", "q50", "q90", "q99")
    for q in qnames:
        out[q] = []
    for ch in range(3):
        mins = [r[prefix + "min"][ch][0][0] for r in ep_rows]
        maxs = [r[prefix + "max"][ch][0][0] for r in ep_rows]
        means = [r[prefix + "mean"][ch][0][0] for r in ep_rows]
        stds = [r[prefix + "std"][ch][0][0] for r in ep_rows]
        g_mean = sum(c * m for c, m in zip(counts, means, strict=True)) / total
        g_var = (
            sum(c * (s * s + (m - g_mean) ** 2) for c, m, s in zip(counts, means, stds, strict=True)) / total
        )
        out["min"].append([[min(mins)]])
        out["max"].append([[max(maxs)]])
        out["mean"].append([[g_mean]])
        out["std"].append([[math.sqrt(max(0.0, g_var))]])
        for q in qnames:
            qvals = [r[prefix + q][ch][0][0] for r in ep_rows]
            out[q].append([[sum(c * v for c, v in zip(counts, qvals, strict=True)) / total]])
    return out


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _probe_frame_count(mp4: Path) -> int:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(res.stdout.strip())


def _trim_concat_av1(src_mp4: Path, dst_mp4: Path, intervals: list[tuple[int, int]]) -> None:
    """Slice ``intervals`` (``[start_frame, end_frame)``) and re-encode losslessly-matched AV1."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Merge adjacent contiguous intervals for simpler filter graph
    merged: list[tuple[int, int]] = []
    for s, e in intervals:
        if merged and merged[-1][1] == s:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    parts = []
    labels = []
    for idx, (s, e) in enumerate(merged):
        parts.append(f"[0:v]trim=start_frame={s}:end_frame={e},setpts=PTS-STARTPTS[v{idx}]")
        labels.append(f"[v{idx}]")
    if len(merged) == 1:
        fc = f"[0:v]trim=start_frame={merged[0][0]}:end_frame={merged[0][1]},setpts=PTS-STARTPTS[out]"
    else:
        fc = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(merged)}:v=1:a=0[out]"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src_mp4),
            "-filter_complex",
            fc,
            "-map",
            "[out]",
            "-c:v",
            "libsvtav1",
            "-preset",
            "10",
            "-crf",
            "30",
            "-g",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "30",
            "-an",
            str(dst_mp4),
        ],
        check=True,
    )


def _keep_episode(src: SourceDataset, ep_idx: int) -> bool:
    if src.include_episodes is not None and ep_idx not in src.include_episodes:
        return False
    return ep_idx not in src.exclude_episodes


def build_dataset(sources: list[SourceDataset], output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    task_to_index = {task: idx for idx, task in enumerate(CANONICAL_TASKS)}
    data_schema: pa.Schema | None = None
    ep_schema: pa.Schema | None = None
    tasks_schema: pa.Schema | None = None
    template_info: dict[str, Any] | None = None

    merged_data_cols: dict[str, list[Any]] = {}
    merged_ep_rows: list[dict[str, Any]] = []

    next_ep_idx = 0
    next_frame_idx = 0
    next_video_file_idx = {"scene": 0, "wrist": 0}

    for src in sources:
        if not src.path.is_dir():
            raise FileNotFoundError(f"Source dataset missing: {src.path}")

        src_info = json.loads((src.path / "meta" / "info.json").read_text(encoding="utf-8"))
        # Prefer newer info template when available
        template_info = src_info

        src_tasks_tbl = pq.read_table(src.path / "meta" / "tasks.parquet")
        if tasks_schema is None:
            tasks_schema = src_tasks_tbl.schema
        src_idx_to_task = {
            int(ti): str(tk)
            for ti, tk in zip(
                src_tasks_tbl["task_index"].to_pylist(), src_tasks_tbl["task"].to_pylist(), strict=True
            )
        }

        ep_tbl = pq.read_table(src.path / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        ep_schema = ep_tbl.schema
        ep_rows_raw = ep_tbl.to_pylist()
        kept_rows = [r for r in ep_rows_raw if _keep_episode(src, int(r["episode_index"]))]
        if not kept_rows:
            raise ValueError(f"No episodes kept from {src.path}")

        # Prepare video shards: hardlink/copy if full contiguous shard, else frame-accurate trim
        cam_file_map: dict[str, dict[tuple[int, int], int]] = {"scene": {}, "wrist": {}}
        ep_new_ts: dict[tuple[str, int], tuple[float, float]] = {}

        for cam in ("scene", "wrist"):
            key_c = f"videos/observation.images.{cam}/chunk_index"
            key_f = f"videos/observation.images.{cam}/file_index"
            key_from = f"videos/observation.images.{cam}/from_timestamp"
            key_to = f"videos/observation.images.{cam}/to_timestamp"

            by_shard: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for r in kept_rows:
                by_shard.setdefault((int(r[key_c]), int(r[key_f])), []).append(r)

            for (ch, fi), shard_eps in sorted(by_shard.items()):
                new_fi = next_video_file_idx[cam]
                next_video_file_idx[cam] += 1
                cam_file_map[cam][(ch, fi)] = new_fi
                src_mp4 = src.path / f"videos/observation.images.{cam}/chunk-{ch:03d}/file-{fi:03d}.mp4"
                dst_mp4 = output_dir / f"videos/observation.images.{cam}/chunk-000/file-{new_fi:03d}.mp4"

                intervals = [
                    (round(float(r[key_from]) * 30.0), round(float(r[key_to]) * 30.0)) for r in shard_eps
                ]
                total_src_frames = _probe_frame_count(src_mp4)
                contiguous_from_zero = (
                    intervals[0][0] == 0
                    and all(intervals[k][0] == intervals[k - 1][1] for k in range(1, len(intervals)))
                    and intervals[-1][1] == total_src_frames
                )

                if contiguous_from_zero:
                    _link_or_copy(src_mp4, dst_mp4)
                    for r in shard_eps:
                        ep_new_ts[(cam, int(r["episode_index"]))] = (float(r[key_from]), float(r[key_to]))
                else:
                    kept_frames = sum(e - s for s, e in intervals)
                    print(
                        f"Trimming {cam} {src.path.name} shard ({ch},{fi}) -> file-{new_fi:03d}.mp4 "
                        f"({len(shard_eps)} eps, {kept_frames}/{total_src_frames} frames)",
                        flush=True,
                    )
                    _trim_concat_av1(src_mp4, dst_mp4, intervals)
                    trimmed_frames = _probe_frame_count(dst_mp4)
                    expected_frames = sum(e - s for s, e in intervals)
                    if trimmed_frames != expected_frames:
                        raise RuntimeError(
                            f"Trimmed {dst_mp4} has {trimmed_frames} frames, expected {expected_frames}"
                        )
                    cum = 0
                    for r, (s, e) in zip(shard_eps, intervals, strict=True):
                        dur_f = e - s
                        assert dur_f == int(r["length"]), (cam, r["episode_index"], dur_f, r["length"])
                        ep_new_ts[(cam, int(r["episode_index"]))] = (cum / 30.0, (cum + dur_f) / 30.0)
                        cum += dur_f

        data_tbl = pq.read_table(src.path / "data" / "chunk-000" / "file-000.parquet")
        if data_schema is None:
            data_schema = data_tbl.schema
            merged_data_cols = {field.name: [] for field in data_schema}

        data_rows = data_tbl.to_pylist()
        by_src_ep: dict[int, list[dict[str, Any]]] = {}
        for row in data_rows:
            src_ep = int(row["episode_index"])
            if _keep_episode(src, src_ep):
                by_src_ep.setdefault(src_ep, []).append(row)

        for ep_meta in kept_rows:
            src_ep = int(ep_meta["episode_index"])
            rows = by_src_ep[src_ep]
            n_frames = len(rows)
            assert n_frames == int(ep_meta["length"]), (src.path, src_ep, n_frames, ep_meta["length"])

            new_ep = next_ep_idx
            next_ep_idx += 1
            from_idx = next_frame_idx
            to_idx = next_frame_idx + n_frames
            next_frame_idx = to_idx

            ep_actions = []
            ep_states = []
            ep_ts = []
            ep_fis = []
            ep_tidxs = []
            ep_idxs = []

            for k_row, r in enumerate(rows):
                tname = src_idx_to_task[int(r["task_index"])]
                if tname not in task_to_index:
                    raise ValueError(f"Unexpected task {tname!r} in {src.path}")
                new_tidx = task_to_index[tname]
                gidx = from_idx + k_row

                merged_data_cols["action"].append(r["action"])
                merged_data_cols["observation.state"].append(r["observation.state"])
                merged_data_cols["timestamp"].append(r["timestamp"])
                merged_data_cols["frame_index"].append(int(r["frame_index"]))
                merged_data_cols["episode_index"].append(new_ep)
                merged_data_cols["index"].append(gidx)
                merged_data_cols["task_index"].append(new_tidx)

                ep_actions.append(r["action"])
                ep_states.append(r["observation.state"])
                ep_ts.append(float(r["timestamp"]))
                ep_fis.append(float(r["frame_index"]))
                ep_tidxs.append(float(new_tidx))
                ep_idxs.append(float(gidx))

            ep_out = dict(ep_meta)
            ep_out["episode_index"] = new_ep
            ep_out["data/chunk_index"] = 0
            ep_out["data/file_index"] = 0
            ep_out["meta/episodes/chunk_index"] = 0
            ep_out["meta/episodes/file_index"] = 0
            ep_out["dataset_from_index"] = from_idx
            ep_out["dataset_to_index"] = to_idx
            for cam in ("scene", "wrist"):
                old_pair = (
                    int(ep_meta[f"videos/observation.images.{cam}/chunk_index"]),
                    int(ep_meta[f"videos/observation.images.{cam}/file_index"]),
                )
                new_from, new_to = ep_new_ts[(cam, src_ep)]
                ep_out[f"videos/observation.images.{cam}/chunk_index"] = 0
                ep_out[f"videos/observation.images.{cam}/file_index"] = cam_file_map[cam][old_pair]
                ep_out[f"videos/observation.images.{cam}/from_timestamp"] = new_from
                ep_out[f"videos/observation.images.{cam}/to_timestamp"] = new_to

            for col_name, stats_dict in (
                ("action", compute_vector_stats(ep_actions)),
                ("observation.state", compute_vector_stats(ep_states)),
                ("timestamp", compute_scalar_stats(ep_ts)),
                ("frame_index", compute_scalar_stats(ep_fis)),
                ("episode_index", compute_scalar_stats([float(new_ep)] * n_frames)),
                ("index", compute_scalar_stats(ep_idxs)),
                ("task_index", compute_scalar_stats(ep_tidxs)),
            ):
                for sk, sv in stats_dict.items():
                    ep_out[f"stats/{col_name}/{sk}"] = sv

            merged_ep_rows.append(ep_out)

    assert (
        data_schema is not None
        and ep_schema is not None
        and tasks_schema is not None
        and template_info is not None
    )

    data_out = output_dir / "data" / "chunk-000" / "file-000.parquet"
    data_out.parent.mkdir(parents=True, exist_ok=True)
    pa_data = pa.table(
        {f.name: pa.array(merged_data_cols[f.name], type=f.type) for f in data_schema},
        schema=data_schema,
    )
    pq.write_table(pa_data, data_out)

    ep_out_path = output_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_out_path.parent.mkdir(parents=True, exist_ok=True)
    pa_ep = pa.table(
        {f.name: pa.array([r[f.name] for r in merged_ep_rows], type=f.type) for f in ep_schema},
        schema=ep_schema,
    )
    pq.write_table(pa_ep, ep_out_path)

    pa_tasks = pa.table(
        {
            "task_index": pa.array(list(range(len(CANONICAL_TASKS))), type=pa.int64()),
            "task": pa.array(list(CANONICAL_TASKS), type=pa.string()),
        },
        schema=tasks_schema,
    )
    pq.write_table(pa_tasks, output_dir / "meta" / "tasks.parquet")

    global_stats = {
        "action": compute_vector_stats(merged_data_cols["action"]),
        "observation.state": compute_vector_stats(merged_data_cols["observation.state"]),
        "episode_index": compute_scalar_stats([float(x) for x in merged_data_cols["episode_index"]]),
        "timestamp": compute_scalar_stats([float(x) for x in merged_data_cols["timestamp"]]),
        "observation.images.scene": pool_image_stats(merged_ep_rows, "scene"),
        "observation.images.wrist": pool_image_stats(merged_ep_rows, "wrist"),
        "frame_index": compute_scalar_stats([float(x) for x in merged_data_cols["frame_index"]]),
        "task_index": compute_scalar_stats([float(x) for x in merged_data_cols["task_index"]]),
        "index": compute_scalar_stats([float(x) for x in merged_data_cols["index"]]),
    }
    (output_dir / "meta" / "stats.json").write_text(
        json.dumps(global_stats, indent=4) + "\n", encoding="utf-8"
    )

    info = dict(template_info)
    info["total_episodes"] = next_ep_idx
    info["total_frames"] = next_frame_idx
    info["total_tasks"] = len(CANONICAL_TASKS)
    info["splits"] = {"train": f"0:{next_ep_idx}"}
    (output_dir / "meta" / "info.json").write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")

    return {"episodes": next_ep_idx, "frames": next_frame_idx, "output_dir": str(output_dir)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-dir", type=Path, default=DEFAULT_V1_SNAPSHOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "nexarm_chess_v2")
    args = parser.parse_args()

    res = build_dataset(default_sources(args.v1_dir, args.data_root), args.output)
    print(f"Built {res['episodes']} episodes ({res['frames']} frames) -> {res['output_dir']}")


if __name__ == "__main__":
    main()
