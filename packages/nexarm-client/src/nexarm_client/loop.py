"""The control loop: observe, request a plan, check it, execute it at 30 Hz, repeat.

Optional parts for the RL / Queens Kiss policies (all off unless given, so F3A / Pi0.5 runs are
unchanged): ``scene_size`` (the old client's cv2 image path), ``joint_limits`` (range guard),
``step_*`` / ``chunk_*`` (the old client's full-plan check), ``camera_guard`` and ``recorder``
(run recording). Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py, Client).
"""

import collections
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from lerobot.utils.robot_utils import precise_sleep

from nexarm_contract.so101_mapping import SO101Mapping
from nexarm_contract.wire import HISTORY, PLAN_STEPS

from .camera_guard import CameraGuard, stop_reason
from .guards import (
    ANCHOR_STATE_ARM_LIMIT,
    ANCHOR_STATE_GRIPPER_LIMIT,
    blend_commands,
    check_plan,
    jump,
    out_of_range,
    plan_commands,
)
from .payload import encode_image, encode_image_cv2, encode_request_body
from .recording import RunRecorder
from .robots import KEYS, robot_io_counters
from .transport import parse_server_seconds

SCENE_NATIVE = "native"  # scene_size value: send the scene image at camera resolution
WRIST_SIZE = (256, 256)  # with scene_size the wrist image is always squashed to this (width, height)
# Defaults of the old client's full-plan check (guards.check_plan), used for unset limits.
SRC_PLAN_CHECK_DEFAULTS = {
    "step_arm_jump": 10.0,
    "step_gripper_jump": 25.0,
    "chunk_arm_span": 45.0,
    "chunk_gripper_span": 60.0,
}


def _validate_scene_size(scene_size) -> tuple[int, int] | str | None:
    if scene_size is None or scene_size == SCENE_NATIVE:
        return scene_size
    if (
        isinstance(scene_size, tuple | list)
        and len(scene_size) == 2
        and all(type(v) is int and v > 0 for v in scene_size)
    ):
        return (scene_size[0], scene_size[1])
    raise ValueError(f"scene_size must be None, '{SCENE_NATIVE}' or (width, height), got {scene_size!r}")


class Client:
    def __init__(
        self,
        robot,
        predict,
        task: str,
        *,
        execute: bool = False,
        fps: float = 30.0,
        arm_jump: float = 15.0,
        gripper_jump: float = 30.0,
        max_arm_travel: float | None = None,
        jpeg_quality: int = 90,
        log_path: Path | None = None,
        mapping: SO101Mapping | None = None,
        history: int = HISTORY,
        plan_steps: int = PLAN_STEPS,
        resize_images: bool = True,
        prefetch_steps: int = 0,
        blend_steps: int = 0,
        reduce_payload: bool = False,
        image_indices: list[int] | None = None,
        anchor_guard: bool = False,
        anchor_state_arm_limit: float = ANCHOR_STATE_ARM_LIMIT,
        anchor_state_gripper_limit: float = ANCHOR_STATE_GRIPPER_LIMIT,
        scene_size: tuple[int, int] | str | None = None,
        joint_limits: dict[str, tuple[float, float]] | None = None,
        range_margin: float = 5.0,
        step_arm_jump: float | None = None,
        step_gripper_jump: float | None = None,
        chunk_arm_span: float | None = None,
        chunk_gripper_span: float | None = None,
        camera_guard: CameraGuard | None = None,
        recorder: RunRecorder | None = None,
    ):
        """Arguments after ``anchor_state_gripper_limit`` are off by default:

        - ``scene_size``: None keeps the default image path (``resize_images``, ``resize_for_flux3``).
          ``"native"`` or ``(width, height)`` switches BOTH cameras to the old client's path
          (``payload.encode_image_cv2``, cv2.INTER_AREA): the scene at that size or native, the wrist
          squashed to 256x256. ``resize_images`` is then ignored.
        - ``joint_limits`` / ``range_margin``: reject a plan whose arm commands leave the training
          range by more than the margin (``guards.out_of_range``, gripper not checked).
        - ``step_*`` / ``chunk_*``: if any is set, every plan also goes through ``guards.check_plan``
          with the old client's defaults (10 / 25 / 45 / 60) for the unset ones; 0 disables one limit.
        - ``camera_guard``: stop the run, sending nothing more, once the guard reports a failed camera.
        - ``recorder``: record every tick's JPEGs (encoded at observe time), full plans, rejections and
          the stop reason (``recording.RunRecorder``).
        """
        if (
            mapping is not None
            and getattr(getattr(robot, "config", None), "so101_mapping_path", None) is not None
        ):
            raise ValueError(
                "SO-101 mapping is enabled on both robot and Client; configure it in only one place."
            )
        if history < 1:
            raise ValueError(f"history must be >= 1, got {history}")
        if plan_steps < 1:
            raise ValueError(f"plan_steps must be >= 1, got {plan_steps}")
        if prefetch_steps < 0 or prefetch_steps >= plan_steps:
            raise ValueError(f"prefetch_steps must be in 0..{plan_steps - 1}, got {prefetch_steps}")
        if blend_steps < 0 or prefetch_steps + blend_steps >= plan_steps:
            raise ValueError(
                f"prefetch_steps + blend_steps must be in 0..{plan_steps - 1}, "
                f"got {prefetch_steps} + {blend_steps}"
            )
        validated_indices: list[int] | None = None
        if image_indices is not None:
            if not image_indices or not all(type(idx) is int and 0 <= idx < history for idx in image_indices):
                raise ValueError(
                    f"image_indices must be non-empty ints in 0..{history - 1}, got {image_indices}"
                )
            validated_indices = sorted(set(image_indices))
        self.robot, self.predict, self.task, self.execute = robot, predict, task, execute
        self.fps, self.arm_jump, self.gripper_jump, self.jpeg_quality = (
            fps,
            arm_jump,
            gripper_jump,
            jpeg_quality,
        )
        self.log_path = log_path
        self.max_arm_travel = max_arm_travel
        self.mapping = mapping
        self.history = history
        self.plan_steps = plan_steps
        self.resize_images = resize_images
        self.prefetch_steps = prefetch_steps
        self.blend_steps = blend_steps
        self.reduce_payload = bool(reduce_payload)
        self.image_indices = validated_indices
        self.frames = collections.deque(maxlen=history)  # the newest ticks, oldest first
        self.last_command = None  # what was really sent to the arm; stays None in dry-run
        # Command-anchored guards: once a command was sent, check the next plan's start and the
        # pose after inference against that command instead of against the lagging measured pose.
        # Off for absolute policies (Pi0.5); the CLI switches it on for FLUX 3 Action (delta).
        self.anchor_guard = bool(anchor_guard)
        self.anchor_state_arm_limit = anchor_state_arm_limit
        self.anchor_state_gripper_limit = anchor_state_gripper_limit
        self.last_sent = None  # last command sent, NexArm units; None until the first send
        self.scene_size = _validate_scene_size(scene_size)
        if range_margin is None or not math.isfinite(range_margin) or range_margin < 0:
            raise ValueError(f"range_margin must be finite and >= 0, got {range_margin}")
        self.joint_limits = joint_limits
        self.range_margin = range_margin
        given_limits = {
            "step_arm_jump": step_arm_jump,
            "step_gripper_jump": step_gripper_jump,
            "chunk_arm_span": chunk_arm_span,
            "chunk_gripper_span": chunk_gripper_span,
        }
        for name, value in given_limits.items():
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        # None: the full-plan check is off (default). Otherwise the four check_plan limits.
        self.plan_check_limits: dict[str, float] | None = (
            {
                name: SRC_PLAN_CHECK_DEFAULTS[name] if value is None else float(value)
                for name, value in given_limits.items()
            }
            if any(value is not None for value in given_limits.values())
            else None
        )
        self.camera_guard = camera_guard
        self.camera_problem: str | None = None  # set by observe(), ends the run
        self.recorder = recorder

    def observe(self) -> list[float]:
        """Read the arm and both cameras and remember this tick for the next plan.

        Raw RGB arrays are stored here; resize and JPEG encoding happen lazily in
        ``_build_request_frames`` right before sending a ``/predict`` request.
        With a ``recorder`` both images are encoded here, once per tick, so that the recording holds
        exactly the JPEGs a later request sends. With a ``camera_guard`` the raw images are checked.
        """
        observation = self.robot.get_observation()
        state_nexarm = [float(observation[key]) for key in KEYS]
        model_state = self.mapping.forward_vector(state_nexarm) if self.mapping is not None else state_nexarm
        if self.camera_guard is not None and self.camera_problem is None:
            images = {name: np.asarray(observation[name]) for name in ("scene", "wrist")}
            self.camera_problem = self.camera_guard.update(images, time.perf_counter())
        frame = {
            "image_scene_rgb": np.asarray(observation["scene"]).copy(),
            "image_wrist_rgb": np.asarray(observation["wrist"]).copy(),
            "state": model_state,
            "last_command": self.last_command,
        }
        if self.recorder is not None:
            frame["image_scene"] = self._encode(frame["image_scene_rgb"], "scene")
            frame["image_wrist"] = self._encode(frame["image_wrist_rgb"], "wrist")
            frame["tick"] = self.recorder.add_tick(
                {"scene": frame["image_scene"], "wrist": frame["image_wrist"]},
                model_state,
                self.last_command,
            )
        self.frames.append(frame)
        return state_nexarm

    def _encode(self, rgb: np.ndarray, camera: str) -> str:
        """Base64 JPEG of one camera image as it goes into a request."""
        if self.scene_size is None:
            return encode_image(rgb, self.jpeg_quality, resize=self.resize_images)
        # The old client's path: scene at scene_size (or native), wrist always squashed to 256x256.
        if camera == "scene":
            size = None if self.scene_size == SCENE_NATIVE else self.scene_size
        else:
            size = WRIST_SIZE
        return encode_image_cv2(rgb, self.jpeg_quality, size)

    def _build_request_frames(self, raw_frames: list[dict]) -> list[dict]:
        """JPEG-encode raw observation ticks, sending only snapshot images when enabled."""
        n = len(raw_frames)
        if self.reduce_payload and self.image_indices is not None and n > 0:
            # Mirror server pad_frames(): padded[j] comes from raw_frames[max(0, j - (history - n))].
            pad = max(0, self.history - n)
            keep_images = {max(0, idx - pad) for idx in self.image_indices}
        else:
            keep_images = set(range(n))

        encoded: list[dict] = []
        for idx, frame in enumerate(raw_frames):
            item = {"state": frame["state"], "last_command": frame["last_command"]}
            if idx in keep_images:
                for camera in ("scene", "wrist"):
                    cached = frame.get(f"image_{camera}")  # encoded at observe time when recording
                    item[f"image_{camera}"] = (
                        cached if cached is not None else self._encode(frame[f"image_{camera}_rgb"], camera)
                    )
            encoded.append(item)
        return encoded

    def log(self, **entry):
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")

    def _anchor(self) -> list[float] | None:
        return self.last_sent if self.anchor_guard and self.last_sent is not None else None

    def plan_problem(self, state: list[float], commands: list[list[float]]) -> str | None:
        if not all(math.isfinite(value) for value in state):
            return "measured state contains non-finite joint values"
        anchor = self._anchor()
        previous = state
        if anchor is not None and commands:
            # The plan continues the command stream; the follower legitimately lags behind it.
            if problem := jump(
                state, commands[0], self.anchor_state_arm_limit, self.anchor_state_gripper_limit
            ):
                return f"{problem} (command 1 vs measured state)"
            previous = anchor
        for step, command in enumerate(commands, start=1):
            if problem := jump(previous, command, self.arm_jump, self.gripper_jump):
                return f"{problem} (command {step})"
            if self.max_arm_travel is not None:
                if problem := jump(state, command, self.max_arm_travel, math.inf):
                    return f"{problem} (travel from plan start, command {step})"
            previous = command
        return None

    def extra_plan_problem(self, state: list[float], commands: list[list[float]]) -> tuple[str, str] | None:
        """The optional checks after ``plan_problem``: ``(guard name, problem)`` or None.

        Full-plan check (only when step/chunk limits were given), then the range guard (only with
        ``joint_limits``), in the old client's order. ``commands`` are in the robot frame.
        """
        if self.plan_check_limits is not None:
            problem = check_plan(state, commands, self.arm_jump, self.gripper_jump, **self.plan_check_limits)
            if problem:
                return "jump guard", problem
        if self.joint_limits:
            problem = out_of_range(commands, self.joint_limits, self.range_margin)
            if problem:
                return "range guard", problem
        return None

    def _camera_stop(self, plan: int) -> str:
        """No further command is sent, so the servos hold the last one."""
        self.log(time=time.time(), plan=plan, stopped="camera guard", problem=self.camera_problem)
        return stop_reason(self.camera_problem)

    def _history_ticks(self, raw_frames: list[dict]) -> list[int]:
        return [frame["tick"] for frame in raw_frames if "tick" in frame]

    def run(self, duration: float | None = None, *, max_plans: int | None = None) -> str:
        """Plan and execute until something stops the loop; return the reason.

        With a recorder the buffered ticks are flushed and the stop reason is recorded also after
        Ctrl+C or an exception (which is re-raised).
        """
        try:
            reason = self._run(duration, max_plans=max_plans)
        except BaseException as exc:
            if self.recorder is not None:
                self.recorder.stop("Ctrl+C" if isinstance(exc, KeyboardInterrupt) else f"error: {exc!r}")
            raise
        if self.recorder is not None:
            self.recorder.stop(reason)
        return reason

    def _run(self, duration: float | None, *, max_plans: int | None) -> str:
        end = None if duration is None else time.perf_counter() + duration
        state = self.observe()
        plan = 0

        def _call_predict(task: str, frames: list[dict]) -> tuple[dict, float]:
            t0 = time.perf_counter()
            return self.predict(task, frames), time.perf_counter() - t0

        executor = ThreadPoolExecutor(max_workers=1) if self.prefetch_steps > 0 else None
        pending: dict | None = None
        overlap_tail: list[list[float]] = []
        try:
            while end is None or time.perf_counter() < end:
                if self.camera_problem:
                    return self._camera_stop(plan)
                if self.recorder is not None:
                    self.recorder.flush()  # the arm is not moving now; disk writes cannot delay commands
                plan += 1
                if pending is not None:
                    req = pending
                    pending = None
                    frames = req["frames"]
                    payload_bytes = req["payload_bytes"]
                    skip = req["executed_since_submit"]
                    history_ticks = req["history_ticks"]
                else:
                    req = None
                    raw_frames = list(self.frames)
                    history_ticks = self._history_ticks(raw_frames)
                    frames = self._build_request_frames(raw_frames)
                    payload_bytes = len(encode_request_body(self.task, frames))
                    skip = 0

                entry = {
                    "time": time.time(),
                    "plan": plan,
                    "task": self.task,
                    "state": state,
                    "n_frames": len(frames),
                    "payload_bytes": payload_bytes,
                }
                start = time.perf_counter()
                try:
                    if req is not None:
                        answer, latency = req["future"].result()
                        wait_s = time.perf_counter() - start
                    else:
                        answer, latency = _call_predict(self.task, frames)
                        wait_s = latency
                    commands_model = plan_commands(answer, expected_steps=self.plan_steps)
                    if skip > 0:
                        if skip >= len(commands_model):
                            raise ValueError(
                                f"prefetch skip {skip} exhausted plan of length {self.plan_steps}"
                            )
                        commands_model = commands_model[skip:]
                except OSError as exc:  # timeout, connection refused, HTTP error
                    latency = time.perf_counter() - start
                    self.log(**entry, executed=False, latency_s=latency, error=str(exc))
                    print(
                        f"plan {plan}: request failed after {latency:.2f} s "
                        f"({payload_bytes / 1024:.1f} KB, {len(frames)} frames): {exc}",
                        flush=True,
                    )
                    return f"server: {exc}"
                except (ValueError, OverflowError) as exc:
                    latency = time.perf_counter() - start
                    self.log(**entry, executed=False, latency_s=latency, error=str(exc))
                    if self.recorder is not None:
                        self.recorder.add_rejection(plan, "invalid server plan", str(exc))
                    return f"invalid server plan: {exc}"
                server_s = parse_server_seconds(answer)
                network_s = max(0.0, latency - server_s) if server_s is not None else None
                if self.recorder is not None:
                    # The full plan as received (model frame, before prefetch skip and blending).
                    self.recorder.add_plan(
                        plan,
                        task=self.task,
                        executed=self.execute,
                        latency_s=latency,
                        server_s=server_s,
                        history_ticks=history_ticks,
                        state=state,
                        commands=answer["commands"],
                        **({"skipped_steps": skip} if self.prefetch_steps > 0 else {}),
                    )
                if self.mapping is not None:
                    entry.update(first_so101=commands_model[0], last_so101=commands_model[-1])
                    commands = [self.mapping.inverse_vector(cmd, clamp=True) for cmd in commands_model]
                else:
                    commands = commands_model
                if overlap_tail:
                    commands = blend_commands(overlap_tail, commands)
                    overlap_tail = []
                entry.update(
                    latency_s=latency,
                    server_s=server_s,
                    network_s=network_s,
                    first=commands[0],
                    last=commands[-1],
                )
                if self.prefetch_steps > 0:
                    entry.update(wait_s=wait_s, skipped_steps=skip)
                if end is not None and time.perf_counter() >= end:
                    self.log(**entry, executed=False, sent_commands=0)
                    return "duration reached"
                try:
                    observation = self.robot.get_observation()
                except OSError as exc:
                    self.log(
                        **entry, executed=False, sent_commands=0, phase="pre_execute_read", error=str(exc)
                    )
                    return f"follower read failed before plan {plan} (0 commands sent): {exc}"
                fresh_state = [float(observation[key]) for key in KEYS]
                entry["pre_execute_state"] = fresh_state
                anchor = self._anchor()
                if anchor is not None:
                    # During inference the follower keeps converging to the last command.
                    drift = jump(
                        anchor, fresh_state, self.anchor_state_arm_limit, self.anchor_state_gripper_limit
                    )
                    drift = f"{drift} (vs last sent command)" if drift else None
                else:
                    drift = jump(state, fresh_state, self.arm_jump, self.gripper_jump)
                if drift:
                    self.log(**entry, executed=False, sent_commands=0, phase="state_changed", error=drift)
                    if self.recorder is not None:
                        self.recorder.add_rejection(plan, "fresh state check", drift, fresh=fresh_state)
                    return f"plan {plan} rejected: measured state changed during inference: {drift}"
                state = fresh_state
                problem = self.plan_problem(state, commands)
                if problem:
                    self.log(**entry, executed=False, sent_commands=0, error=problem)
                    if self.recorder is not None:
                        self.recorder.add_rejection(plan, "jump guard", problem)
                    return f"jump guard rejected plan {plan}: {problem}"
                if rejection := self.extra_plan_problem(state, commands):
                    guard, problem = rejection
                    self.log(**entry, executed=False, sent_commands=0, rejected=guard, error=problem)
                    if self.recorder is not None:
                        self.recorder.add_rejection(plan, guard, problem)
                    return f"{guard} rejected plan {plan}: {problem}"
                if self.recorder is not None:
                    self.recorder.set_plan(plan)  # ticks from here on belong to this plan
                if self.camera_problem:
                    return self._camera_stop(plan)

                reserve = (
                    self.blend_steps
                    if (
                        self.blend_steps > 0
                        and len(commands) > self.blend_steps
                        and (max_plans is None or plan < max_plans)
                    )
                    else 0
                )
                exec_commands = commands[:-reserve] if reserve > 0 else commands
                next_tail = commands[-reserve:] if reserve > 0 else []

                can_prefetch = (
                    executor is not None
                    and len(exec_commands) > 1
                    and (max_plans is None or plan < max_plans)
                )
                if can_prefetch:
                    lookahead = min(self.prefetch_steps, len(exec_commands) - 1)
                    prefetch_trigger = len(exec_commands) - 1 - lookahead
                else:
                    prefetch_trigger = None

                io_before = robot_io_counters(self.robot)
                chunk_start = time.perf_counter()
                done = 0
                for step, command in enumerate(exec_commands):
                    if end is not None and time.perf_counter() >= end:
                        break
                    done += 1
                    if self.execute:
                        # The plugin clips to the calibrated range and returns what it really sent.
                        sent = self.robot.send_action(dict(zip(KEYS, command, strict=True)))
                        sent_nexarm = [float(sent[key]) for key in KEYS]
                        self.last_sent = sent_nexarm
                        self.last_command = (
                            self.mapping.forward_vector(sent_nexarm)
                            if self.mapping is not None
                            else sent_nexarm
                        )
                    precise_sleep(max(0.0, chunk_start + (step + 1) / self.fps - time.perf_counter()))
                    state = self.observe()
                    if self.camera_problem:
                        break  # send nothing more; the stop follows after this plan is logged
                    if pending is not None:
                        pending["executed_since_submit"] += 1
                    elif prefetch_trigger is not None and step == prefetch_trigger:
                        next_raw = list(self.frames)
                        next_frames = self._build_request_frames(next_raw)
                        next_payload_bytes = len(encode_request_body(self.task, next_frames))
                        future = executor.submit(_call_predict, self.task, next_frames)
                        pending = {
                            "future": future,
                            "frames": next_frames,
                            "payload_bytes": next_payload_bytes,
                            "executed_since_submit": 0,
                            "history_ticks": self._history_ticks(next_raw),
                        }
                overlap_tail = next_tail if done == len(exec_commands) else []
                sent_count = done if self.execute else 0
                rate = done / max(time.perf_counter() - chunk_start, 1e-9)
                io_after = robot_io_counters(self.robot)
                io_delta = {key: io_after[key] - io_before.get(key, 0) for key in io_after}
                self.log(**entry, executed=sent_count > 0, sent_commands=sent_count, rate_hz=rate, **io_delta)
                mode = "sent" if self.execute else "dry-run"
                timing = (
                    f"{latency:.2f} s (server {server_s:.2f} s, network {network_s:.2f} s)"
                    if server_s is not None and network_s is not None
                    else f"{latency:.2f} s"
                )
                prefetch_note = f", wait {wait_s:.2f} s, skip {skip}" if skip > 0 else ""
                print(
                    f"plan {plan}: {timing}{prefetch_note}, {payload_bytes / 1024:.1f} KB ({len(frames)} frames), "
                    f"{mode} at {rate:.1f} Hz, first {[round(v, 1) for v in commands[0]]}",
                    flush=True,
                )
                if any(io_delta.values()):
                    print(f"plan {plan}: serial bus problems during execution: {io_delta}", flush=True)
                if self.camera_problem:
                    return self._camera_stop(plan)
                if max_plans is not None and plan >= max_plans and done == len(exec_commands):
                    return "plan limit reached"
            return "duration reached"
        finally:
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
