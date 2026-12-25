"""Tests for nexarm_client.review_run on a run folder written by nexarm_client.recording (no hardware)."""

from __future__ import annotations

import numpy as np
import pytest

from nexarm_client import review_run
from nexarm_client.payload import encode_image
from nexarm_client.recording import RunRecorder


def make_run(tmp_path, *, native_scene: bool = False):
    recorder = RunRecorder.create(tmp_path / "run", {"task": "pawn"}, "fake")
    grey = np.full((480, 640, 3), 128, dtype=np.uint8)
    scene = encode_image(grey, 90, resize=not native_scene)
    wrist = encode_image(grey, 90)
    dark = np.full((480, 640, 3), 30, dtype=np.uint8)
    other = encode_image(dark, 90)
    other_scene = encode_image(dark, 90, resize=not native_scene)
    recorder.add_home_move({"from": [0.0] * 6, "to": [1.0] * 6, "seconds": 1.5, "executed": False})
    recorder.add_tick({"scene": scene, "wrist": wrist}, [0.0] * 5 + [50.0], None)
    recorder.flush()
    recorder.add_plan(
        1,
        task="pawn",
        executed=True,
        latency_s=0.25,
        server_s=0.2,
        history_ticks=[1],
        state=[0.0] * 5 + [50.0],
        commands=[[1.0, 0.0, 0.0, 0.0, 0.0, 50.0], [2.0, 0.0, 0.0, 0.0, 0.0, 50.0]],
    )
    recorder.set_plan(1)
    recorder.add_tick({"scene": scene, "wrist": other}, [1.0] * 5 + [50.0], [1.0, 0.0, 0.0, 0.0, 0.0, 50.0])
    recorder.add_tick(
        {"scene": other_scene, "wrist": other}, [2.0] * 5 + [50.0], [2.0, 0.0, 0.0, 0.0, 0.0, 50.0]
    )
    recorder.flush()
    recorder.add_rejection(2, "jump guard", "step 1 shoulder_pan: jump 30.0")
    recorder.stop("jump guard rejected plan 2")
    return recorder.directory


def test_summarise_reports_latency_frozen_images_home_rejection_and_stop(tmp_path):
    run = make_run(tmp_path)
    ticks = review_run.load_jsonl(run / "ticks.jsonl")
    plans = review_run.load_jsonl(run / "plans.jsonl")
    text = review_run.summarise(ticks, plans)
    lines = text.splitlines()
    assert lines[0] == "3 ticks, 1 plans"
    assert lines[1] == "scene: 1 of 3 images repeated (33 %)"  # tick 2 repeats tick 1's scene
    assert lines[2] == "wrist: 1 of 3 images repeated (33 %)"  # tick 3 repeats tick 2's wrist
    assert "   1    0.25s      2             1             1  [1.0, 0.0, 0.0, 0.0, 0.0, 50.0]" in lines
    assert (
        "home: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] -> [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 1.5 s, dry-run, not moved"
        in lines
    )
    assert "plan 2 rejected by jump guard: step 1 shoulder_pan: jump 30.0" in lines
    assert lines[-1] == "stopped: jump guard rejected plan 2"


def test_summarise_home_without_a_stable_start(tmp_path):
    plans = [
        {"time": 1.0, "home": {"to": [1.0] * 6, "executed": False, "problem": "home not started: no stable"}}
    ]
    text = review_run.summarise([], plans)
    assert "home: -> [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], home not started: no stable" in text


def test_load_jsonl_of_a_missing_file_is_empty(tmp_path):
    assert review_run.load_jsonl(tmp_path / "nope.jsonl") == []


@pytest.mark.parametrize("native_scene", [False, True])
def test_main_writes_summary_and_video(tmp_path, capsys, native_scene):
    run = make_run(tmp_path, native_scene=native_scene)
    review_run.main([str(run)])
    out = capsys.readouterr().out
    assert "3 ticks, 1 plans" in out
    assert (run / "summary.txt").read_text(encoding="utf-8").startswith("3 ticks, 1 plans")
    assert "(3 frames," in out
    assert (run / "review.mp4").stat().st_size > 0


def test_main_no_video(tmp_path):
    run = make_run(tmp_path)
    review_run.main([str(run), "--no-video"])
    assert not (run / "review.mp4").exists()


def test_main_refuses_a_folder_without_ticks(tmp_path):
    with pytest.raises(SystemExit, match="no ticks.jsonl"):
        review_run.main([str(tmp_path)])
