"""Run recording: camera images, arm states, full plans and the stop reason of one client run.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py: ``Client.observe``,
``Client.flush_recording``, ``Client.record_plan``, ``Client.run``, ``free_record_dir`` and the
run.json part of ``main``).

Layout of a run directory (read by ``nexarm-review-run``, ``nexarm_rl.qk.tools.extract_tosses`` and
``nexarm_vision.tools.extract_run_frames``)::

    run.json             started, mode and the CLI settings of the run
    ticks.jsonl          one line per tick: tick, time, plan, state, last_command,
                         <camera> (relative JPEG path) and <camera>_repeat
    ticks/000001_scene.jpg, ticks/000001_wrist.jpg, ...
                         exactly the JPEGs sent to the server for that tick
    plans.jsonl          full plans, rejections, home moves and the final ``stopped`` reason

Ticks are buffered in memory while the arm moves and only written by :meth:`RunRecorder.flush`,
which the client calls while waiting for the server, so disk writes cannot delay the 30 Hz loop.

Typical use from ``loop.Client``::

    recorder = RunRecorder.create(default_record_dir(mode), settings=vars(args), mode=mode)
    tick = recorder.add_tick({"scene": jpeg_scene, "wrist": jpeg_wrist}, state, last_command)
    recorder.flush()                       # before every request to the server
    recorder.add_plan(1, task=..., executed=..., latency_s=..., server_s=...,
                      history_ticks=[...], state=state, commands=commands)
    recorder.add_rejection(1, "jump guard", problem)
    recorder.set_plan(1)                   # ticks from here on belong to plan 1
    recorder.add_home_move({"from": ..., "to": ..., "seconds": ..., "executed": ...})
    recorder.stop("duration reached")      # flushes and writes the stop reason
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .transport import sanitize_url

DEFAULT_RUNS_DIR = Path("outputs/runs")


def free_record_dir(path: Path) -> Path:
    """Create and return path, or path_2, path_3, ... if it already holds files.

    Tick images are numbered from 1 in every run, so reusing a directory would overwrite the
    images of the earlier run.
    """
    path = Path(path)
    candidate, number = path, 1
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        number += 1
        candidate = path.with_name(f"{path.name}_{number}")
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def default_record_dir(mode: str, base: Path = DEFAULT_RUNS_DIR, now: float | None = None) -> Path:
    """``outputs/runs/<YYYYmmdd_HHMMSS>_<mode>`` (mode e.g. execute, dryrun, fake, sim)."""
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    return Path(base) / f"{stamp}_{mode}"


def _jsonable_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Paths become strings, URLs lose credentials/query (tokens never reach disk), the rest via str()."""
    out: dict[str, Any] = {}
    for key, value in settings.items():
        if isinstance(value, Path):
            value = str(value)
        elif isinstance(value, str) and "url" in key.lower():
            value = sanitize_url(value)
        out[key] = value
    # Round-trip so that tuples, sets and other objects are frozen into plain JSON values now.
    return json.loads(json.dumps(out, default=str))


def _jpeg_bytes(image: bytes | str | None) -> bytes | None:
    """Accept raw JPEG bytes or the base64 string that goes into the /predict request."""
    if image is None:
        return None
    if isinstance(image, str):
        return base64.b64decode(image)
    return bytes(image)


class RunRecorder:
    """Writes one run directory. Not thread safe; the client loop is single threaded.

    ``plan`` is the number of the plan whose commands are being sent (0 before the first plan);
    every tick added is tagged with it. Tick numbers start at 1.
    """

    def __init__(self, directory: Path, *, clock: Callable[[], float] = time.time):
        self.directory = Path(directory)
        self.clock = clock
        self.tick = 0
        self.plan = 0
        self.stopped: str | None = None
        self._pending: list[dict] = []
        self._previous_images: dict[str, bytes | None] = {}
        (self.directory / "ticks").mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(
        cls,
        wanted: Path,
        settings: Mapping[str, Any],
        mode: str,
        *,
        clock: Callable[[], float] = time.time,
        settings_key: str = "record_dir",
    ) -> RunRecorder:
        """Pick a free directory (never reusing a recorded run), create it and write run.json.

        ``settings[settings_key]`` is replaced by the directory really used, so that run.json names
        it. Compare ``recorder.directory`` with ``wanted`` to tell the user about a changed folder.
        """
        recorder = cls(free_record_dir(Path(wanted)), clock=clock)
        recorder.start({**settings, settings_key: recorder.directory}, mode)
        return recorder

    # -- run settings ---------------------------------------------------------------------------

    def start(self, settings: Mapping[str, Any], mode: str) -> None:
        """Write run.json: start time, mode (execute/dryrun/fake/sim) and the run settings."""
        started = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.clock()))
        payload = {"started": started, "mode": mode, **_jsonable_settings(settings)}
        (self.directory / "run.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # -- ticks ----------------------------------------------------------------------------------

    def set_plan(self, plan: int) -> None:
        """Ticks added from now on belong to ``plan`` (call it once a plan passed all checks)."""
        self.plan = int(plan)

    def add_tick(
        self,
        images_jpeg: Mapping[str, bytes | str | None],
        state: Sequence[float],
        last_command: Sequence[float] | None,
    ) -> int:
        """Buffer one tick in memory (no disk access) and return its tick number.

        ``images_jpeg`` maps camera name (``scene``, ``wrist``) to the JPEG sent to the server,
        as bytes or as the base64 string of the request. ``last_command`` is what was really sent
        to the arm (None in dry-run or before the first command).
        """
        self.tick += 1
        self._pending.append(
            {
                "tick": self.tick,
                "time": self.clock(),
                "plan": self.plan,
                "state": [float(v) for v in state],
                "last_command": None if last_command is None else [float(v) for v in last_command],
                "images": dict(images_jpeg),
            }
        )
        return self.tick

    @property
    def pending(self) -> int:
        """Number of buffered ticks not yet written."""
        return len(self._pending)

    def flush(self) -> None:
        """Write buffered ticks: one JPEG per camera and one line in ticks.jsonl.

        Call it only while the arm is not moving (waiting for the server, after the run).
        """
        if not self._pending:
            return
        with (self.directory / "ticks.jsonl").open("a", encoding="utf-8") as lines:
            for entry in self._pending:
                row = {key: entry[key] for key in ("tick", "time", "plan", "state", "last_command")}
                for camera, image in entry["images"].items():
                    data = _jpeg_bytes(image)
                    if data is None:
                        row[camera] = None
                    else:
                        name = f"ticks/{entry['tick']:06d}_{camera}.jpg"
                        (self.directory / name).write_bytes(data)
                        row[camera] = name
                    # A repeated image means the camera delivered no new frame for this tick.
                    row[f"{camera}_repeat"] = data is not None and self._previous_images.get(camera) == data
                    self._previous_images[camera] = data
                lines.write(json.dumps(row) + "\n")
        self._pending.clear()

    # -- plans.jsonl ----------------------------------------------------------------------------

    def _write_plan_line(self, entry: dict) -> None:
        with (self.directory / "plans.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, default=str) + "\n")

    def add_plan(
        self,
        plan: int,
        *,
        task: str,
        executed: bool,
        latency_s: float,
        server_s: float | None,
        history_ticks: Sequence[int],
        state: Sequence[float],
        commands: Sequence[Sequence[float]],
        **extra: Any,
    ) -> None:
        """Record a full plan as received, before any check (SRC field names)."""
        self._write_plan_line(
            {
                "time": self.clock(),
                "plan": plan,
                "task": task,
                "executed": executed,
                "latency_s": latency_s,
                "server_s": server_s,
                "history_ticks": list(history_ticks),
                "state": list(state),
                "commands": [list(c) for c in commands],
                **extra,
            }
        )

    def add_rejection(self, plan: int, rejected: str, problem: str, **extra: Any) -> None:
        """Record why a plan was rejected (``rejected`` = guard name, e.g. ``"jump guard"``)."""
        self._write_plan_line(
            {"time": self.clock(), "plan": plan, "rejected": rejected, "problem": problem, **extra}
        )

    def add_home_move(self, entry: Mapping[str, Any]) -> None:
        """Record a home move (``from``, ``to``, ``seconds``, ``executed``, ``reached``, ``problem``)."""
        self._write_plan_line({"time": self.clock(), "home": dict(entry)})

    def stop(self, reason: str) -> None:
        """Flush buffered ticks and record the stop reason. Later calls are ignored."""
        self.flush()
        if self.stopped is not None:
            return
        self.stopped = reason
        self._write_plan_line({"time": self.clock(), "stopped": reason})
