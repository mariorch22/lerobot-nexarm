"""Tests for nexarm_client.recording (run recording, no hardware).

The recorder tests follow marius788/BlackForestLabFluxAction3 (nexarm-f3a/tests/test_cloud_integration.py:
test_client_records_camera_images_states_and_plans, test_free_record_dir_never_reuses_a_recorded_run),
driven here by a small loop that calls the recorder the way the SRC client did.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np

from nexarm_client.payload import encode_image
from nexarm_client.recording import RunRecorder, default_record_dir, free_record_dir

HISTORY = 8


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_free_record_dir_never_reuses_a_recorded_run(tmp_path):
    wanted = tmp_path / "run"
    assert free_record_dir(wanted) == wanted
    assert free_record_dir(wanted) == wanted  # still empty, nothing to lose
    (wanted / "run.json").write_text("{}", encoding="utf-8")
    second = free_record_dir(wanted)
    assert second == tmp_path / "run_2"
    (second / "ticks").mkdir()
    assert free_record_dir(wanted) == tmp_path / "run_3"
    assert (wanted / "run.json").read_text(encoding="utf-8") == "{}"


def test_free_record_dir_skips_a_file_with_the_wanted_name(tmp_path):
    (tmp_path / "run").write_text("not a folder", encoding="utf-8")
    assert free_record_dir(tmp_path / "run") == tmp_path / "run_2"


def test_default_record_dir_names_time_and_mode():
    now = time.mktime((2026, 12, 10, 16, 15, 12, 0, 0, -1))
    assert default_record_dir("execute", now=now) == Path("outputs/runs/20261210_161512_execute")
    assert default_record_dir("sim", Path("x"), now=now) == Path("x/20261210_161512_sim")


def test_create_writes_run_json_with_settings_and_the_directory_really_used(tmp_path):
    wanted = tmp_path / "run"
    (wanted).mkdir()
    (wanted / "old.txt").write_text("earlier run", encoding="utf-8")
    settings = {
        "task": "pawn",
        "url": "https://user:secret@host.example:8443/predict?token=abc",
        "config": Path("deploy/lab/inference.yaml"),
        "record_dir": wanted,
        "scene_size": (640, 480),
        "execute": True,
    }
    recorder = RunRecorder.create(wanted, settings, "execute")
    assert recorder.directory == tmp_path / "run_2"
    assert (recorder.directory / "ticks").is_dir()
    run = json.loads((recorder.directory / "run.json").read_text(encoding="utf-8"))
    assert run["mode"] == "execute" and run["task"] == "pawn" and run["execute"] is True
    assert run["record_dir"] == str(tmp_path / "run_2")
    assert run["config"] == str(Path("deploy/lab/inference.yaml"))
    assert run["scene_size"] == [640, 480]
    assert "secret" not in run["url"] and "token" not in run["url"]
    assert time.strptime(run["started"], "%Y-%m-%d %H:%M:%S")
    assert settings["record_dir"] == wanted  # the caller's dict is not changed


class DummyRobot:
    def __init__(self):
        self.state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
        self.image = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.sent: list[list[float]] = []

    def send_action(self, command: list[float]) -> list[float]:
        self.sent.append(list(command))
        self.state = list(command)
        return list(command)


def run_like_src_client(robot, predict, recorder: RunRecorder) -> str:
    """The SRC Client.run/_run control flow, reduced to the calls into the recorder."""
    frames: list[dict] = []
    frame_ticks: list[int] = []
    last_command = None

    def observe():
        frame = {
            "image_scene": encode_image(robot.image, 90),
            "image_wrist": encode_image(robot.image, 90),
            "state": list(robot.state),
            "last_command": last_command,
        }
        frames.append(frame)
        del frames[:-HISTORY]
        tick = recorder.add_tick(
            {"scene": frame["image_scene"], "wrist": frame["image_wrist"]}, frame["state"], last_command
        )
        frame_ticks.append(tick)
        del frame_ticks[:-HISTORY]
        return frame["state"]

    def _run():
        nonlocal last_command
        state = observe()
        plan = 0
        while True:
            recorder.flush()  # the arm is not moving now
            seen = list(frame_ticks)
            try:
                answer = predict("pawn", list(frames))
            except OSError as exc:
                return f"server: {exc}"
            plan += 1
            commands = answer["commands"]
            recorder.add_plan(
                plan,
                task="pawn",
                executed=True,
                latency_s=0.01,
                server_s=answer.get("seconds"),
                history_ticks=seen,
                state=state,
                commands=commands,
            )
            recorder.set_plan(plan)
            observe()  # fresh state check read
            for command in commands:
                last_command = robot.send_action(command)
                assert recorder.pending > 0  # nothing is written while the arm moves
                state = observe()

    try:
        reason = _run()
    finally:
        recorder.flush()
    recorder.stop(reason)
    return reason


def test_recorder_records_camera_images_states_and_plans(tmp_path):
    robot = DummyRobot()
    calls = 0

    def predict(task, frames):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("stop")
        pan = frames[-1]["state"][0]  # continue smoothly from the current pose
        return {"commands": [[pan + 0.5 * i, 0.0, 0.0, 0.0, 0.0, 50.0] for i in range(1, 33)], "seconds": 0.1}

    record = tmp_path / "run"
    recorder = RunRecorder(record)
    assert run_like_src_client(robot, predict, recorder) == "server: stop"

    ticks = read_jsonl(record / "ticks.jsonl")
    # 1 initial tick, then per executed plan 1 fresh-state tick and 32 ticks while sending
    assert len(ticks) == 1 + 2 * 33
    assert [t["tick"] for t in ticks] == list(range(1, len(ticks) + 1))
    assert {t["plan"] for t in ticks} == {0, 1, 2}
    for t in ticks:
        for camera in ("scene", "wrist"):
            image = (record / t[camera]).read_bytes()
            assert image[:2] == b"\xff\xd8"  # a JPEG, exactly what was sent to the server
    assert ticks[0]["scene_repeat"] is False and ticks[1]["scene_repeat"] is True  # constant grey image
    assert ticks[0]["last_command"] is None and ticks[-1]["last_command"] == robot.sent[-1]
    assert ticks[-1]["state"] == robot.state

    plans = read_jsonl(record / "plans.jsonl")
    assert [p.get("plan") for p in plans[:2]] == [1, 2]
    assert len(plans[0]["commands"]) == 32 and plans[0]["history_ticks"] == [1]
    assert len(plans[1]["history_ticks"]) == HISTORY
    assert plans[1]["history_ticks"][-1] == ticks[33]["tick"]
    assert plans[-1]["stopped"] == "server: stop"


def test_tick_images_are_exactly_the_jpegs_sent(tmp_path):
    recorder = RunRecorder(tmp_path)
    scene = encode_image(np.zeros((480, 640, 3), dtype=np.uint8), 90)
    wrist_bytes = base64.b64decode(encode_image(np.full((480, 640, 3), 200, dtype=np.uint8), 90))
    recorder.add_tick({"scene": scene, "wrist": wrist_bytes}, [1, 2, 3, 4, 5, 6], None)
    recorder.flush()
    (row,) = read_jsonl(tmp_path / "ticks.jsonl")
    assert row["scene"] == "ticks/000001_scene.jpg" and row["wrist"] == "ticks/000001_wrist.jpg"
    assert (tmp_path / row["scene"]).read_bytes() == base64.b64decode(scene)
    assert (tmp_path / row["wrist"]).read_bytes() == wrist_bytes
    assert row["state"] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_ticks_are_buffered_until_flush(tmp_path):
    recorder = RunRecorder(tmp_path)
    jpeg = encode_image(np.zeros((8, 8, 3), dtype=np.uint8), 90, resize=False)
    for _ in range(3):
        recorder.add_tick({"scene": jpeg, "wrist": jpeg}, [0.0] * 6, None)
    assert recorder.pending == 3
    assert not (tmp_path / "ticks.jsonl").exists()
    assert list((tmp_path / "ticks").iterdir()) == []
    recorder.flush()
    assert recorder.pending == 0
    assert len(read_jsonl(tmp_path / "ticks.jsonl")) == 3
    recorder.flush()  # nothing pending: no change
    assert len(read_jsonl(tmp_path / "ticks.jsonl")) == 3
    # Repeat detection continues across flushes.
    recorder.add_tick({"scene": jpeg, "wrist": jpeg}, [0.0] * 6, None)
    recorder.flush()
    assert read_jsonl(tmp_path / "ticks.jsonl")[-1]["scene_repeat"] is True


def test_missing_image_is_recorded_as_none(tmp_path):
    recorder = RunRecorder(tmp_path)
    jpeg = encode_image(np.zeros((8, 8, 3), dtype=np.uint8), 90, resize=False)
    recorder.add_tick({"scene": jpeg, "wrist": None}, [0.0] * 6, None)
    recorder.add_tick({"scene": jpeg, "wrist": None}, [0.0] * 6, None)
    recorder.flush()
    rows = read_jsonl(tmp_path / "ticks.jsonl")
    assert rows[0]["wrist"] is None and rows[1]["wrist_repeat"] is False
    assert sorted(p.name for p in (tmp_path / "ticks").iterdir()) == ["000001_scene.jpg", "000002_scene.jpg"]


def test_rejections_home_moves_and_stop_reason_go_to_plans_jsonl(tmp_path):
    clock = iter(range(100, 200))
    recorder = RunRecorder(tmp_path, clock=lambda: float(next(clock)))
    recorder.add_home_move(
        {"from": [0.0] * 6, "to": [1.0] * 6, "seconds": 2.0, "executed": True, "problem": None}
    )
    recorder.add_plan(
        1,
        task="pawn",
        executed=False,
        latency_s=0.5,
        server_s=0.4,
        history_ticks=[],
        state=[0.0] * 6,
        commands=[[0.0] * 6],
    )
    recorder.add_rejection(1, "range guard", "step 1 elbow_flex: target -70.0", fresh=[0.0] * 6)
    jpeg = encode_image(np.zeros((8, 8, 3), dtype=np.uint8), 90, resize=False)
    recorder.add_tick({"scene": jpeg, "wrist": jpeg}, [0.0] * 6, None)
    recorder.stop("range guard rejected plan 1")
    recorder.stop("Ctrl+C")  # a second stop is ignored
    plans = read_jsonl(tmp_path / "plans.jsonl")
    assert plans[0] == {
        "time": 100.0,
        "home": {"from": [0.0] * 6, "to": [1.0] * 6, "seconds": 2.0, "executed": True, "problem": None},
    }
    assert plans[1]["plan"] == 1 and plans[1]["executed"] is False and plans[1]["server_s"] == 0.4
    assert plans[2] == {
        "time": 102.0,
        "plan": 1,
        "rejected": "range guard",
        "problem": "step 1 elbow_flex: target -70.0",
        "fresh": [0.0] * 6,
    }
    assert plans[3]["stopped"] == "range guard rejected plan 1"
    assert len(plans) == 4
    assert recorder.stopped == "range guard rejected plan 1"
    assert len(read_jsonl(tmp_path / "ticks.jsonl")) == 1  # stop() flushes
