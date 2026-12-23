"""Unit tests for tools/build_clean_v2.py and tools/validate_clean_v2.py (no MP4s/GPU needed)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tool_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_compute_episode_trim_exact_boundaries():
    build = _load("build_clean_v2")
    n = 100
    states = np.zeros((n, 6), dtype=np.float64)
    actions = np.zeros((n, 6), dtype=np.float64)
    # Frames 0..4 unsynced (|a - s| = 5 deg > 3 deg) -> t0 = 5.
    actions[:5, 0] = 5.0
    # Arm first deviates > 1 deg from state[t0] at frame 40 -> t_m = 40, start = max(5, 25) = 25.
    states[40:70, 1] = np.linspace(1.5, 20.0, 30)
    actions[40:70, 1] = states[40:70, 1]
    states[70:, 1] = 20.0
    actions[70:, 1] = 20.0
    # Gripper moves slightly at frame 75 (delta = 1.0 > 0.5) -> last_mv = 75, end = min(100, 75+1+15)=91.
    states[75:, 5] = 1.0
    actions[75:, 5] = 1.0

    trim = build.compute_episode_trim(actions, states)
    assert trim["t0"] == 5
    assert trim["t_m"] == 40
    assert trim["start"] == 25
    assert trim["last_motion_frame"] == 75
    assert trim["end"] == 91
    assert trim["trim_front"] == 25
    assert trim["trim_back"] == 9
    assert trim["max_abs_a0_s0_deg"] == 0.0


def test_build_and_validate_clean_v2_synthetic(tmp_path):
    pytest.importorskip("lerobot")
    build = _load("build_clean_v2")
    validate = _load("validate_clean_v2")
    from lerobot.datasets.compute_stats import get_feature_stats

    src = tmp_path / "src_clean108"
    dst = tmp_path / "dst_clean_v2"
    (src / "data" / "chunk-000").mkdir(parents=True)
    (src / "meta" / "episodes" / "chunk-000").mkdir(parents=True)

    fps = 30
    ep_lens = [80, 90]
    actions_all, states_all, ts_all, fi_all, ei_all, idx_all, ti_all = [], [], [], [], [], [], []
    ep_rows = []
    running = 0
    v_ts = 0.0
    for ep_i, length in enumerate(ep_lens):
        s = np.zeros((length, 6), dtype=np.float32)
        a = np.zeros((length, 6), dtype=np.float32)
        # Keep frames 0..10 synced & idle, move arm from 30..50, gripper from 0..100.
        s[30:50, 1] = np.linspace(2.0, 15.0, 20, dtype=np.float32)  # shoulder_lift
        a[30:50, 1] = s[30:50, 1]
        s[50:, 1] = 15.0
        a[50:, 1] = 15.0
        s[:, 5] = 80.0
        a[:, 5] = 100.0
        fi = np.arange(length, dtype=np.int64)
        ts = (fi / fps).astype(np.float32)
        ei = np.full(length, ep_i, dtype=np.int64)
        idx = np.arange(running, running + length, dtype=np.int64)
        ti = np.zeros(length, dtype=np.int64)
        actions_all.append(a)
        states_all.append(s)
        ts_all.append(ts)
        fi_all.append(fi)
        ei_all.append(ei)
        idx_all.append(idx)
        ti_all.append(ti)

        img_stat = {
            "min": [[[0.0]], [[0.0]], [[0.0]]],
            "max": [[[1.0]], [[1.0]], [[1.0]]],
            "mean": [[[0.5]], [[0.5]], [[0.5]]],
            "std": [[[0.1]], [[0.1]], [[0.1]]],
            "count": [length],
            "q01": [[[0.0]], [[0.0]], [[0.0]]],
            "q10": [[[0.1]], [[0.1]], [[0.1]]],
            "q50": [[[0.5]], [[0.5]], [[0.5]]],
            "q90": [[[0.9]], [[0.9]], [[0.9]]],
            "q99": [[[1.0]], [[1.0]], [[1.0]]],
        }
        row = {
            "episode_index": ep_i,
            "tasks": ["old task"],
            "length": length,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": running,
            "dataset_to_index": running + length,
            "videos/observation.images.scene/chunk_index": 0,
            "videos/observation.images.scene/file_index": 0,
            "videos/observation.images.scene/from_timestamp": v_ts,
            "videos/observation.images.scene/to_timestamp": v_ts + length / fps,
            "videos/observation.images.wrist/chunk_index": 0,
            "videos/observation.images.wrist/file_index": 0,
            "videos/observation.images.wrist/from_timestamp": v_ts,
            "videos/observation.images.wrist/to_timestamp": v_ts + length / fps,
        }
        for k, arr, ax, kd in (
            ("action", a.astype(np.float64), 0, False),
            ("observation.state", s.astype(np.float64), 0, False),
            ("timestamp", ts.astype(np.float64), 0, True),
            ("frame_index", fi.astype(np.float64), 0, True),
            ("episode_index", ei.astype(np.float64), 0, True),
            ("index", idx.astype(np.float64), 0, True),
            ("task_index", ti.astype(np.float64), 0, True),
        ):
            st = get_feature_stats(arr, axis=ax, keepdims=kd)
            for sk, sv in st.items():
                row[f"stats/{k}/{sk}"] = (
                    [int(x) for x in np.asarray(sv).reshape(-1)]
                    if sk == "count"
                    else np.asarray(sv, dtype=np.float64).tolist()
                )
        for vkey in ("observation.images.scene", "observation.images.wrist"):
            for sk, sv in img_stat.items():
                row[f"stats/{vkey}/{sk}"] = sv
        row["meta/episodes/chunk_index"] = 0
        row["meta/episodes/file_index"] = 0
        ep_rows.append(row)
        running += length
        v_ts += length / fps

    pq.write_table(
        pa.table(
            {
                "action": pa.array(np.concatenate(actions_all).tolist(), type=pa.list_(pa.float32())),
                "observation.state": pa.array(
                    np.concatenate(states_all).tolist(), type=pa.list_(pa.float32())
                ),
                "timestamp": pa.array(np.concatenate(ts_all), type=pa.float32()),
                "frame_index": pa.array(np.concatenate(fi_all), type=pa.int64()),
                "episode_index": pa.array(np.concatenate(ei_all), type=pa.int64()),
                "index": pa.array(np.concatenate(idx_all), type=pa.int64()),
                "task_index": pa.array(np.concatenate(ti_all), type=pa.int64()),
            }
        ),
        src / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(ep_rows), src / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )
    pd.DataFrame({"task_index": [0]}, index=pd.Index(["old task"], name="task")).to_parquet(
        src / "meta" / "tasks.parquet"
    )
    stats_json = {
        "observation.images.scene": img_stat,
        "observation.images.wrist": img_stat,
    }
    (src / "meta" / "stats.json").write_text(json.dumps(stats_json), encoding="utf-8")
    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "features": {
            "action": {"dtype": "float32", "shape": [6]},
            "observation.state": {"dtype": "float32", "shape": [6]},
            "observation.images.scene": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.images.wrist": {"dtype": "video", "shape": [480, 640, 3]},
        },
        "total_episodes": 2,
        "total_frames": running,
        "total_tasks": 1,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "splits": {"train": "0:2"},
    }
    (src / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    summary = build.build_clean_v2(src, dst, skip_image_stats=True)
    assert summary["total_episodes"] == 2
    assert summary["total_frames_after"] < summary["total_frames_before"]

    # Validate metadata/parquet invariants.
    report = validate.validate_metadata_and_parquet(src, dst)
    assert report["episodes_a0_s0_ge3"] == []
    assert report["gripper_action_after"]["q01_q50_q99"] == pytest.approx([40.0, 40.0, 40.0])
    assert report["gripper_state_after"]["q01_q50_q99"] == pytest.approx([32.0, 32.0, 32.0])

    # Check video from_timestamp shifted by trim_front / fps.
    dst_ep = pq.read_table(dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert dst_ep["videos/observation.images.scene/from_timestamp"][0].as_py() == pytest.approx(15 / fps)
    assert dst_ep["videos/observation.images.scene/from_timestamp"][1].as_py() == pytest.approx(
        (80 + 15) / fps
    )

    # Check task string, mapping metadata, and dataset card warning.
    dst_tasks = pq.read_table(dst / "meta" / "tasks.parquet")
    assert dst_tasks["task"].to_pylist() == [build.NEW_TASK]
    card = (dst / "README.md").read_text(encoding="utf-8")
    assert "calib/nexarm_to_so101_v2.json" in card
    assert "clean108" in card
    mm = json.loads((dst / "meta" / "so101_mapping.json").read_text(encoding="utf-8"))
    assert mm["mapping_sha256"] == build.file_sha256_lf(ROOT / "calib" / "nexarm_to_so101_v2.json")
    assert len(mm["episodes_trim"]) == 2
