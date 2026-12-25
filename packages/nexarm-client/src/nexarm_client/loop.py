"""The control loop: observe, request a plan, check it, execute it at 30 Hz, repeat."""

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

from .guards import ANCHOR_STATE_ARM_LIMIT, ANCHOR_STATE_GRIPPER_LIMIT, blend_commands, jump, plan_commands
from .payload import encode_image, encode_request_body
from .robots import KEYS, robot_io_counters
from .transport import parse_server_seconds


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
    ):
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

    def observe(self) -> list[float]:
        """Read the arm and both cameras and remember this tick for the next plan.

        Raw RGB arrays are stored here; resize and JPEG encoding happen lazily in
        ``_build_request_frames`` right before sending a ``/predict`` request.
        """
        observation = self.robot.get_observation()
        state_nexarm = [float(observation[key]) for key in KEYS]
        model_state = self.mapping.forward_vector(state_nexarm) if self.mapping is not None else state_nexarm
        self.frames.append(
            {
                "image_scene_rgb": np.asarray(observation["scene"]).copy(),
                "image_wrist_rgb": np.asarray(observation["wrist"]).copy(),
                "state": model_state,
                "last_command": self.last_command,
            }
        )
        return state_nexarm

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
                item["image_scene"] = encode_image(
                    frame["image_scene_rgb"], self.jpeg_quality, resize=self.resize_images
                )
                item["image_wrist"] = encode_image(
                    frame["image_wrist_rgb"], self.jpeg_quality, resize=self.resize_images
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

    def run(self, duration: float | None = None, *, max_plans: int | None = None) -> str:
        """Plan and execute until something stops the loop; return the reason."""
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
                plan += 1
                if pending is not None:
                    req = pending
                    pending = None
                    frames = req["frames"]
                    payload_bytes = req["payload_bytes"]
                    skip = req["executed_since_submit"]
                else:
                    req = None
                    frames = self._build_request_frames(list(self.frames))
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
                    return f"invalid server plan: {exc}"
                server_s = parse_server_seconds(answer)
                network_s = max(0.0, latency - server_s) if server_s is not None else None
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
                    return f"plan {plan} rejected: measured state changed during inference: {drift}"
                state = fresh_state
                problem = self.plan_problem(state, commands)
                if problem:
                    self.log(**entry, executed=False, sent_commands=0, error=problem)
                    return f"jump guard rejected plan {plan}: {problem}"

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
                    if pending is not None:
                        pending["executed_since_submit"] += 1
                    elif prefetch_trigger is not None and step == prefetch_trigger:
                        next_frames = self._build_request_frames(list(self.frames))
                        next_payload_bytes = len(encode_request_body(self.task, next_frames))
                        future = executor.submit(_call_predict, self.task, next_frames)
                        pending = {
                            "future": future,
                            "frames": next_frames,
                            "payload_bytes": next_payload_bytes,
                            "executed_since_submit": 0,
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
                if max_plans is not None and plan >= max_plans and done == len(exec_commands):
                    return "plan limit reached"
            return "duration reached"
        finally:
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
