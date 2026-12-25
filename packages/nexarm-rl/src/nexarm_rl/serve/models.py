"""RL policies behind the ``/predict`` interface of ``nexarm_server`` (robot frame, laptop CPU).

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/server.py, RLStateModel, QKVisionModel,
QKPipelineModel).

Unlike the stateless image models of ``nexarm_server.models`` these keep episode state between requests.
torch, cv2 and the rl code are imported only when a model is built.
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image

from nexarm_server.schema import PredictRequest


def decode_image_uint8(encoded: str) -> np.ndarray:
    """base64 JPEG -> uint8 HWC RGB (for the 84x84 vision policies of nexarm_rl.qk)."""
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB"), dtype=np.uint8)


def _frame_images(frame) -> tuple[np.ndarray, np.ndarray]:
    """Scene and wrist image of a frame. The old server schema required both; nexarm_server's schema
    allows omitting them on history frames, so a missing image is a ValueError (answered with 422)."""
    for field in ("image_scene", "image_wrist"):
        if getattr(frame, field) is None:
            raise ValueError(f"the Queens Kiss policies need {field} on the newest frame")
    return decode_image_uint8(frame.image_scene), decode_image_uint8(frame.image_wrist)


class RLStateModel:
    """State-based pawn policy from nexarm_rl.pawn (BC, SAC or residual SAC), robot frame, CPU.

    It reads only the measured joints of the newest frame; the camera images are not used. Unlike
    the image models it keeps episode state between requests, as the simulator it was trained in did:
    step counter, commanded pose and, for a residual policy, the real demonstration its base
    controller follows. A request with a single frame (the client's first plan) or with a new task
    starts a new episode. Every plan is one 10 Hz policy step as three 30 Hz commands; after the
    training episode length the plan holds the last command.
    """

    n_obs_steps = 1  # the warmup plans then start an episode, like the client's first plan
    n_action_steps = 3
    # /health "client_history": nexarm_client sends at least this many frames, so only its first plan
    # (one frame) starts an episode; the old client's --history 2 did the same. Keep n_obs_steps at 1.
    client_history = 2

    def __init__(self, policy_path: Path):
        from nexarm_rl.pawn.runtime import (
            PolicyRunner,  # torch and the rl code are only needed for this model
        )

        self.runner = PolicyRunner(policy_path)
        policy = f"{Path(policy_path).resolve().parent.name}/{Path(policy_path).name}"
        self.name = f"rl {self.runner.kind} policy {policy} (cpu)"
        self.task: str | None = None

    def predict(self, request: PredictRequest) -> list[list[float]]:
        state = request.frames[-1].state
        if len(request.frames) == 1 or request.task != self.task:
            try:
                self.runner.reset(request.task, state)
            except ValueError as exc:  # a task the policy does not know
                self.task = None
                raise HTTPException(422, str(exc)) from exc
            self.task = request.task
            print(f"rl episode: {self.runner.move}, start {[round(v, 1) for v in state]}", flush=True)
        return self.runner.step(state)


class QKVisionModel:
    """Queens Kiss vision policy from nexarm_rl.qk.train (Vision-BC, Vision-SAC or residual), CPU.

    Reads the newest frame only: scene + wrist image (resize_real_frame_84 -> (6, 84, 84) uint8) and the
    measured joints. Keeps episode state between requests like RLStateModel: a request with a single
    frame (the client's first plan) or with a new task starts a new episode. Every plan is one 10 Hz
    policy step as three 30 Hz commands; after the episode (qk_task.json horizon) the plan holds the last
    command.
    """

    n_obs_steps = 1
    n_action_steps = 3
    client_history = 2  # see RLStateModel

    def __init__(self, policy_path: Path, push_steps=None):
        from nexarm_rl.qk.runtime import QKVisionPolicyRunner  # torch, cv2 and rl code only for this model

        self.runner = QKVisionPolicyRunner(policy_path, push_steps=push_steps)
        policy = f"{Path(policy_path).resolve().parent.name}/{Path(policy_path).name}"
        self.name = f"qk {self.runner.kind} policy {policy} (cpu)"
        self.task: str | None = None

    def predict(self, request: PredictRequest) -> list[list[float]]:
        frame = request.frames[-1]
        if len(request.frames) == 1 or request.task != self.task:
            self.runner.reset(frame.state)
            self.task = request.task
            track = f", base track {self.runner.ctrl.track}" if self.runner.ctrl is not None else ""
            print(f"qk episode: start {[round(v, 1) for v in frame.state]}{track}", flush=True)
        try:
            return self.runner.step(frame.state, *_frame_images(frame))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


class QKPipelineModel:
    """Queens Kiss in three stages (nexarm_rl.qk.pipeline): model 1 (--qk-policy) -> board-camera King
    measurement (Multi48, --qk-vision-weights / --qk-calibration) -> model 2 (--qk-model2).

    Needs the scene camera at native 640x480 (client --scene-size 640x480). Episode state as in
    QKVisionModel: a request with a single frame or a new task starts a new episode. Every stage
    event is printed and appended to outputs/qk_pipeline_events.jsonl.

    ``predict`` feeds the live page by default (``monitor=True``): nexarm_server's /predict calls
    ``model.predict(request)``, while the warmup plans of nexarm_rl.serve pass ``monitor=False``. The old
    server did the same the other way round (default False, /predict passed True).
    """

    n_obs_steps = 1
    n_action_steps = 3
    client_history = 2  # see RLStateModel

    def __init__(
        self,
        model1: Path,
        model2: Path,
        weights: Path,
        calibration: Path,
        wait_steps: int = 12,
        grid_max_px: float = 3.0,
        max_bursts: int = 8,
        log_path: Path | None = None,
        park=None,
        push_steps=None,
        place_shift=None,
    ):
        from nexarm_rl.qk.pipeline import QKPipelineRunner

        from .live import QKLiveMonitor

        self.live = QKLiveMonitor()
        self.runner = QKPipelineRunner(
            model1,
            model2,
            weights,
            calibration,
            wait_steps=wait_steps,
            max_bursts=max_bursts,
            grid_max_px=grid_max_px,
            park=park,
            push_steps=push_steps,
            on_measurement_frame=self.live.measurement_frame,
            place_shift_mm=place_shift,
        )
        push_text = "off" if push_steps is None else f"{push_steps[0]}-{push_steps[1]}"
        park_text = "off" if park is None else ",".join(f"{v:.1f}" for v in park)
        self.name = (
            f"qk pipeline: model 1 {Path(model1).parent.name}/{Path(model1).name}, "
            f"vision {Path(weights).name}, model 2 {Path(model2).parent.name}/{Path(model2).name}, "
            f"park {park_text}, low push {push_text}, "
            f"place shift {'off' if place_shift is None else place_shift} mm (cpu)"
        )
        self.task: str | None = None
        self.log_path = log_path
        self.episode = 0
        self._logged = 0

    def predict(self, request: PredictRequest, *, monitor: bool = True) -> list[list[float]]:
        frame = request.frames[-1]
        # The client's first plan carries a single frame (with --history 2 every later one carries two).
        if len(request.frames) == 1 or request.task != self.task or not self.runner.started:
            self._new_episode(request.task, frame.state)
        if monitor:
            self.live.begin(self.episode, self.runner, frame)
        started = time.perf_counter()
        commands, error = None, None
        try:
            commands = self.runner.step(frame.state, *_frame_images(frame))
        except Exception as exc:
            error = str(exc)
            if isinstance(exc, ValueError):
                raise HTTPException(422, error) from exc
            raise
        finally:
            if monitor:
                self.live.finish(self.runner, commands, time.perf_counter() - started, error)
            self._flush_events()
        return commands

    def _new_episode(self, task: str, state) -> None:
        self.runner.reset(state)
        self.task = task
        self.episode += 1
        self._logged = 0
        print(f"qk pipeline episode {self.episode}: start {[round(v, 1) for v in state]}", flush=True)

    def _flush_events(self) -> None:
        events = self.runner.events[self._logged :]
        self._logged = len(self.runner.events)
        if self.log_path is None or not events:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            for event in events:
                stream.write(json.dumps({"time": time.time(), "episode": self.episode, **event}) + "\n")
