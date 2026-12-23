"""Control the NexArm with FLUX 3 Action running behind cloud/server.py. Runs on the laptop.

    uv run python cloud/client.py --task "put the blue block into the bowl" --fake-robot
    uv run python cloud/client.py --task "..." --config examples/nexarm/inference.yaml
    uv run python cloud/client.py --task "..." --config examples/nexarm/inference.yaml --execute

Without --execute nothing is sent to the arm: plans are only requested, checked and logged.
--fake-robot needs no arm and no cameras; it tests the server and the tunnel end to end.
--sim SCENE.xml drives a simulated NexArm in MuJoCo instead (see cloud/sim.py).

Loop: observe -> ask the server for 32 commands -> check the plan -> send it at 30 Hz
while recording every tick -> repeat with the last 8 ticks as history. While the server is
planning, no command is sent and the arm holds its position.

Guards: every command may move a joint at most --arm-jump / --gripper-jump from the previous one.
For FLUX 3 Action (delta actions, /health policy_type flux3) --anchor-guard auto checks a plan's
first command and the pose after inference against the last sent command, because the follower
lags behind its commands (up to ~25 deg at p99 in clean_v2); Pi0.5 keeps the measured-pose checks.

Use --eval-preset for reproducible live evaluations (locks prefetch_steps=0, blend_steps=0,
plan_steps=32, arm_jump=15.0, gripper_jump=30.0, defaults --config to
examples/nexarm/inference_f3a_live.yaml when no robot mode is given, and requires
--so101-mapping defaulting to calib/nexarm_to_so101.json).
"""

import argparse
import base64
import collections
import hashlib
import http.client
import io
import json
import math
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from lerobot.utils.robot_utils import precise_sleep

from lerobot_robot_nexarm.bus import JOINT_NAMES
from lerobot_robot_nexarm.so101_mapping import SO101Mapping, load_so101_mapping

KEYS = [f"{name}.pos" for name in JOINT_NAMES]  # arm joints in degrees, gripper 0..100
HISTORY = 8  # consecutive control ticks the SO-101 checkpoint is conditioned on (n_obs_steps)
PLAN_STEPS = 32
IMAGE_HW = (256, 256)  # per-camera cell in Flux3Config(camera_layout="side_by_side", canvas_hw=(256, 512))
DEFAULT_TIMEOUT = 30.0
# Command-anchored guards (delta policies such as FLUX 3 Action, see Client.anchor_guard).
# In clean_v2 the human command differs from the measured follower pose by up to p99 ~25 deg on
# arm joints and ~47 NexArm gripper points (blocked grasp), p99.9 33..48 deg / ~69 points.
ANCHOR_STATE_ARM_LIMIT = 35.0
ANCHOR_STATE_GRIPPER_LIMIT = 70.0
EVAL_PRESET_CONFIG = Path("examples/nexarm/inference_f3a_live.yaml")
EVAL_PRESET_MAPPING = Path("calib/nexarm_to_so101.json")
EVAL_PRESET_VALUES = {
    "prefetch_steps": 0,
    "blend_steps": 0,
    "plan_steps": 32,
    "arm_jump": 15.0,
    "gripper_jump": 30.0,
}


def resize_for_flux3(rgb: np.ndarray, size: tuple[int, int] = IMAGE_HW) -> np.ndarray:
    """Resize RGB uint8 image identically to FLUX 3 Action's ``side_by_side`` canvas composer.

    Matches ``lerobot.policies.flux3.f3.packing.compose_canvas`` (no crop; full-frame
    ``F.interpolate(..., size=size, mode="bilinear", align_corners=False, antialias=True)``
    on float32 ``[0, 1]``).
    """
    if rgb.shape[:2] == size:
        return np.ascontiguousarray(rgb)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    resized = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False, antialias=True)
    return resized[0].permute(1, 2, 0).mul_(255.0).round_().clamp_(0, 255).to(torch.uint8).numpy()


def encode_image(rgb: np.ndarray, quality: int = 90, *, resize: bool = True) -> str:
    """Encode RGB image as base64 JPEG, optionally downscaling to 256x256 for FLUX 3 Action."""
    img = resize_for_flux3(rgb, IMAGE_HW) if resize else np.ascontiguousarray(rgb)
    ok, jpeg = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])  # OpenCV wants BGR
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(jpeg.tobytes()).decode()


def encode_request_body(task: str, frames: list[dict]) -> bytes:
    """Serialize a ``/predict`` payload as UTF-8 JSON bytes."""
    return json.dumps({"task": task, "frames": frames}).encode()


def _parse_server_seconds(answer: dict) -> float | None:
    value = answer.get("seconds") if isinstance(answer, dict) else None
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    ):
        return float(value)
    return None


def jump(state: list[float], command: list[float], arm_limit: float, gripper_limit: float) -> str | None:
    """Describe the first joint whose command is too far from the measured state, if any."""
    for name, measured, target in zip(JOINT_NAMES, state, command, strict=True):
        limit = gripper_limit if name == "gripper" else arm_limit
        if abs(target - measured) > limit:
            return f"{name}: measured {measured:.1f}, commanded {target:.1f} (limit {limit:g})"
    return None


def robot_io_counters(robot) -> dict[str, int]:
    """Cumulative serial-bus problem counters of the follower; empty for fake/sim robots."""
    counters = {}
    rejected = getattr(getattr(robot, "bus", None), "rejected_position_replies", None)
    if type(rejected) is int:
        counters["bus_rejected_replies"] = rejected
    timeouts = getattr(robot, "readback_timeouts", None)
    if type(timeouts) is int:
        counters["readback_timeouts"] = timeouts
    return counters


def plan_commands(answer: dict, expected_steps: int = PLAN_STEPS) -> list[list[float]]:
    commands = answer.get("commands") if isinstance(answer, dict) else None
    if not isinstance(commands, list) or len(commands) != expected_steps:
        raise ValueError(f"expected {expected_steps} commands")
    for step, command in enumerate(commands, start=1):
        if not isinstance(command, list) or len(command) != len(KEYS):
            raise ValueError(f"command {step} must contain {len(KEYS)} joint values")
        if not all(type(value) in (float, int) and math.isfinite(value) for value in command):
            raise ValueError(f"command {step} contains non-finite or non-numeric joint values")
    return commands


def blend_commands(tail: list[list[float]], commands: list[list[float]]) -> list[list[float]]:
    """Smoothly ramp across ``len(tail)`` overlapping steps from ``tail`` into ``commands``."""
    k = min(len(tail), len(commands))
    if k <= 0:
        return commands
    blended = [list(cmd) for cmd in commands]
    for i in range(k):
        alpha = (i + 1) / (k + 1)
        blended[i] = [
            (1.0 - alpha) * old + alpha * new for old, new in zip(tail[i], commands[i], strict=True)
        ]
    return blended


def _auth_headers(auth_token: str | None) -> dict[str, str]:
    token = (auth_token or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def require_ready(url: str, timeout: float, *, auth_token: str | None = None) -> dict:
    request = urllib.request.Request(f"{url}/health", headers=_auth_headers(auth_token))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        health = json.load(response)
    if not isinstance(health, dict) or health.get("status") != "ready":
        raise ValueError(f"{url}/health did not report ready")
    return health


def probe_health(url: str, timeout: float, *, auth_token: str | None = None) -> dict | None:
    """Query ``GET /health`` without failing if the server is offline or still loading."""
    try:
        return require_ready(url, timeout, auth_token=auth_token)
    except (OSError, ValueError):
        return None


def resolve_policy_settings(
    health: dict | None,
    *,
    history: int | None,
    plan_steps: int | None,
    resize_images: bool | None,
) -> tuple[int, int, bool]:
    """Negotiate ``(history, plan_steps, resize_images)`` from ``/health`` unless explicitly set."""
    if history is not None:
        eff_history = history
    elif isinstance(health, dict) and type(health.get("n_obs_steps")) is int and health["n_obs_steps"] >= 1:
        eff_history = health["n_obs_steps"]
    else:
        eff_history = HISTORY

    if plan_steps is not None:
        eff_plan_steps = plan_steps
    elif (
        isinstance(health, dict)
        and type(health.get("n_action_steps")) is int
        and health["n_action_steps"] >= 1
    ):
        eff_plan_steps = health["n_action_steps"]
    else:
        eff_plan_steps = PLAN_STEPS

    if resize_images is not None:
        eff_resize = resize_images
    elif isinstance(health, dict) and health.get("policy_type"):
        eff_resize = health.get("policy_type") != "pi05"
    else:
        eff_resize = True

    return eff_history, eff_plan_steps, eff_resize


def resolve_anchor_guard(mode: str, health: dict | None) -> bool:
    """``auto`` enables command-anchored guards only for FLUX 3 Action (delta actions)."""
    if mode == "on":
        return True
    if mode == "off":
        return False
    return isinstance(health, dict) and health.get("policy_type") == "flux3"


def resolve_image_indices(health: dict | None, history: int) -> list[int] | None:
    """Extract validated snapshot image indices from ``/health`` for payload reduction."""
    if not isinstance(health, dict) or history < 1:
        return None
    raw = health.get("image_indices")
    if isinstance(raw, list) and raw and all(type(idx) is int and 0 <= idx < history for idx in raw):
        return sorted(set(raw))
    snapshots = health.get("history_snapshots")
    if type(snapshots) is int and snapshots >= 1:
        if snapshots == 1:
            return [history - 1]
        return sorted({round(j * (history - 1) / (snapshots - 1)) for j in range(snapshots)})
    return None


_RECONNECT_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    http.client.BadStatusLine,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
)


class PersistentHTTPClient:
    """Thread-safe HTTP/1.1 keep-alive JSON client built on stdlib ``http.client``."""

    def __init__(self, url: str, timeout: float):
        parsed = urllib.parse.urlsplit(url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"unsupported server URL: {url!r}")
        self.url = url.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout
        self._ssl_context = ssl.create_default_context() if self.scheme == "https" else None
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()

    def _new_connection(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout, context=self._ssl_context
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _close_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def post_json(self, path: str, body: bytes, headers: dict[str, str]) -> dict:
        target = f"{self.base_path}{path}"
        req_headers = {"Connection": "keep-alive", **headers}
        with self._lock:
            for attempt in range(2):
                reused = self._conn is not None
                if not reused:
                    self._conn = self._new_connection()
                conn = self._conn
                try:
                    conn.request("POST", target, body=body, headers=req_headers)
                    response = conn.getresponse()
                    raw = response.read()  # drain completely so the socket can be reused
                except TimeoutError:
                    self._close_locked()
                    raise
                except _RECONNECT_ERRORS:
                    self._close_locked()
                    if attempt == 0 and reused:
                        continue
                    raise
                except OSError:
                    self._close_locked()
                    raise

                conn_header = (response.getheader("Connection") or "").lower()
                if response.will_close or "close" in conn_header:
                    self._close_locked()
                if not (200 <= response.status < 300):
                    raise urllib.error.HTTPError(
                        f"{self.url}{path}",
                        response.status,
                        response.reason,
                        response.headers,
                        io.BytesIO(raw),
                    )
                return json.loads(raw)
        raise RuntimeError("unreachable")


def http_predict(url: str, timeout: float, *, auth_token: str | None = None):
    """Return predict(task, frames) -> response dict using a persistent HTTP/1.1 connection."""
    conn = PersistentHTTPClient(url, timeout)
    headers = {"Content-Type": "application/json", **_auth_headers(auth_token)}

    def predict(task: str, frames: list[dict]) -> dict:
        body = encode_request_body(task, frames)
        return conn.post_json("/predict", body, headers)

    predict.close = conn.close  # type: ignore[attr-defined]
    return predict


class FakeRobot:
    """Stands in for the follower: grey images, and it 'moves' exactly to every command."""

    def __init__(self):
        self.state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
        self.image = np.full((480, 640, 3), 128, dtype=np.uint8)

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_observation(self) -> dict:
        return {**dict(zip(KEYS, self.state, strict=True)), "scene": self.image, "wrist": self.image}

    def send_action(self, action: dict) -> dict:
        self.state = [float(action[key]) for key in KEYS]
        return action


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
                server_s = _parse_server_seconds(answer)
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


def load_follower(config_path: Path):
    """Build the follower from the `robot` section of a LeRobot YAML. Opens no hardware yet."""
    import draccus
    from draccus.cfgparsing import load_config
    from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401 (registers the camera type)
    from lerobot.robots import RobotConfig

    from lerobot_robot_nexarm import NexArmFollower
    from lerobot_robot_nexarm.calibration import load_calibration

    with config_path.open(encoding="utf-8") as stream:
        config = draccus.decode(RobotConfig, load_config(stream, file=config_path)["robot"])
    missing = {"scene", "wrist"} - set(config.cameras)
    if missing:
        raise ValueError(f"{config_path}: robot.cameras must define 'scene' and 'wrist', missing {missing}")
    robot = NexArmFollower(config)
    # Fail here with a clear message; connect() would otherwise start the calibration dialog.
    load_calibration(robot.calibration_fpath)
    return robot


def mapping_sha256(path: Path) -> str:
    """SHA-256 of a mapping JSON file with CRLF normalized to LF (matches sha256sum on Linux)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_mapping_compatibility(
    health: dict | None,
    mapping_path: Path | None,
    *,
    eval_preset: bool = False,
) -> str | None:
    """Verify client ``--so101-mapping`` SHA-256 against server ``/health['so101_mapping_sha256']``.

    Returns the client's SHA-256 hex digest (or ``None`` if no mapping is configured).
    Raises ``ValueError`` on mismatch, missing mapping when required by server, or missing
    server digest under ``--eval-preset``.
    """
    expected_raw = health.get("so101_mapping_sha256") if isinstance(health, dict) else None
    expected = (
        expected_raw.strip().lower() if isinstance(expected_raw, str) and expected_raw.strip() else None
    )
    actual = (
        mapping_sha256(mapping_path) if mapping_path is not None and Path(mapping_path).is_file() else None
    )

    if eval_preset:
        if actual is None:
            raise ValueError("--eval-preset requires an existing --so101-mapping file")
        if expected is None:
            raise ValueError(
                "--eval-preset requires server /health['so101_mapping_sha256'] "
                "(start cloud/server.py with --so101-mapping)"
            )
    if expected is not None:
        if actual is None:
            raise ValueError(
                f"server expects SO-101 mapping sha256={expected}, but client has no --so101-mapping file"
            )
        if actual != expected:
            raise ValueError(
                f"SO-101 mapping mismatch for {mapping_path}: "
                f"client sha256={actual} != server sha256={expected}"
            )
    return actual


def sanitize_url(url: str) -> str:
    """Strip userinfo, query string, and fragment from a URL so tokens never reach logs."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _extract_cameras(robot) -> dict[str, dict] | None:
    cameras = getattr(getattr(robot, "config", None), "cameras", None)
    if not isinstance(cameras, dict):
        return None
    out: dict[str, dict] = {}
    for name, cam in cameras.items():
        entry = {}
        for field in ("index_or_path", "width", "height", "fps", "fourcc"):
            if hasattr(cam, field):
                value = getattr(cam, field)
                entry[field] = str(value) if isinstance(value, Path) else value
        out[name] = entry
    return out


def build_run_header(
    *,
    health: dict | None,
    robot_mode: str,
    config_path: Path | None,
    cameras: dict[str, dict] | None,
    url: str,
    task: str,
    execute: bool,
    plan_steps: int,
    history: int,
    resize_images: bool,
    reduce_payload: bool,
    prefetch_steps: int,
    blend_steps: int,
    arm_jump: float,
    gripper_jump: float,
    max_arm_travel: float | None,
    so101_mapping: Path | None,
    stable_timeout: float,
    stable_arm_tol: float,
    stable_gripper_tol: float,
    eval_preset: bool = False,
    so101_mapping_sha256: str | None = None,
    anchor_guard: bool = False,
    anchor_state_arm_limit: float | None = None,
    anchor_state_gripper_limit: float | None = None,
) -> dict:
    """Build the single per-run provenance record written to the client JSONL log."""
    return {
        "type": "run_header",
        "time": time.time(),
        "eval_preset": bool(eval_preset),
        "health": health if isinstance(health, dict) else None,
        "robot_mode": robot_mode,
        "config_path": str(config_path) if config_path is not None else None,
        "cameras": cameras,
        "cli": {
            "url": sanitize_url(url),
            "task": task,
            "execute": bool(execute),
            "plan_steps": plan_steps,
            "history": history,
            "resize_images": bool(resize_images),
            "reduce_payload": bool(reduce_payload),
            "prefetch_steps": prefetch_steps,
            "blend_steps": blend_steps,
            "arm_jump": arm_jump,
            "gripper_jump": gripper_jump,
            "max_arm_travel": max_arm_travel,
            "so101_mapping": str(so101_mapping) if so101_mapping is not None else None,
            "so101_mapping_sha256": so101_mapping_sha256,
            "stable_timeout": stable_timeout,
            "stable_arm_tol": stable_arm_tol,
            "stable_gripper_tol": stable_gripper_tol,
            "anchor_guard": bool(anchor_guard),
            "anchor_state_arm_limit": anchor_state_arm_limit,
            "anchor_state_gripper_limit": anchor_state_gripper_limit,
        },
    }


def wait_stable_state(
    robot,
    arm_jump: float = 2.0,
    gripper_jump: float = 5.0,
    *,
    timeout_s: float = 5.0,
    delay_s: float = 0.05,
    max_reads: int | None = None,
) -> list[float]:
    """Discard stale startup reads until two consecutive observations agree within tolerance.

    Returns the settled state vector or raises ``RuntimeError`` if the arm does not come to rest
    before ``timeout_s`` (or ``max_reads`` if given).
    """
    if timeout_s <= 0 or not math.isfinite(timeout_s):
        raise ValueError(f"timeout_s must be positive and finite, got {timeout_s}")
    if max_reads is not None and max_reads < 2:
        raise ValueError(f"max_reads must be >= 2, got {max_reads}")

    start = time.monotonic()
    deadline = start + timeout_s
    previous: list[float] | None = None
    last_reason = "only one read completed"
    reads = 0

    while True:
        obs = robot.get_observation()
        current = [float(obs[key]) for key in KEYS]
        reads += 1
        if not all(math.isfinite(v) for v in current):
            last_reason = "non-finite joint values"
            previous = None
        elif previous is not None:
            reason = jump(previous, current, arm_jump, gripper_jump)
            if reason is None:
                return current
            last_reason = reason
            previous = current
        else:
            previous = current

        if (max_reads is not None and reads >= max_reads) or time.monotonic() >= deadline:
            elapsed = time.monotonic() - start
            raise RuntimeError(
                f"arm did not stabilize within {elapsed:.2f} s ({reads} reads; "
                f"tol arm={arm_jump:g} deg, gripper={gripper_jump:g}; last delta: {last_reason})"
            )
        if delay_s > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                continue
            time.sleep(min(delay_s, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--task", required=True, help="English instruction for the model")
    parser.add_argument("--config", type=Path, help="LeRobot YAML with the robot section")
    parser.add_argument("--fake-robot", action="store_true", help="no arm, no cameras")
    parser.add_argument("--sim", type=Path, help="MuJoCo scene.xml of the NexArm model (see cloud/sim.py)")
    parser.add_argument("--video", type=Path, help="with --sim: save scene and wrist view as MP4")
    parser.add_argument("--execute", action="store_true", help="really send commands to the arm")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--duration", type=float, default=30.0, help="seconds (default 30)")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"seconds to wait for a plan (default {DEFAULT_TIMEOUT:g})",
    )
    parser.add_argument("--arm-jump", type=float, default=None, help="degrees per command (default 15)")
    parser.add_argument("--gripper-jump", type=float, default=None, help="points per command (default 30)")
    parser.add_argument("--max-arm-travel", type=float, help="maximum degrees per joint from plan start")
    parser.add_argument("--max-plans", type=int, help="stop after this many plans")
    parser.add_argument("--log", type=Path, default=Path("outputs/cloud_client.jsonl"))
    parser.add_argument(
        "--so101-mapping",
        type=Path,
        default=None,
        help=(
            "JSON mapping file (e.g. calib/nexarm_to_so101.json) to convert "
            "NexArm state <-> SO-101 policy commands"
        ),
    )
    parser.add_argument(
        "--auth-token",
        default=None,
        help="Bearer token for protected HTTPS servers (default: NEXARM_API_TOKEN env var)",
    )
    parser.add_argument(
        "--no-resize",
        dest="resize_images",
        action="store_false",
        default=None,
        help="send native camera resolution without 256x256 squashing (auto-detected from /health)",
    )
    parser.add_argument(
        "--resize",
        dest="resize_images",
        action="store_true",
        default=None,
        help="force 256x256 squashing regardless of server policy_type",
    )
    parser.add_argument(
        "--history",
        type=int,
        default=None,
        help=f"history ticks per request (auto from /health, fallback {HISTORY})",
    )
    parser.add_argument(
        "--plan-steps",
        type=int,
        default=None,
        help=f"expected commands per server plan (auto from /health, fallback {PLAN_STEPS})",
    )
    parser.add_argument(
        "--prefetch-steps",
        type=int,
        default=None,
        help="request next plan N steps before chunk end to remove stop-and-go (0=off; e.g. 6 for 24 steps)",
    )
    parser.add_argument(
        "--blend-steps",
        type=int,
        default=None,
        help="smoothly blend N overlap steps between consecutive plans (0=off; e.g. 4 with --prefetch-steps 6)",
    )
    parser.add_argument(
        "--eval-preset",
        action="store_true",
        default=False,
        help=(
            "lock standardized eval settings: prefetch=0, blend=0, plan_steps=32, "
            "arm_jump=15, gripper_jump=30, config=examples/nexarm/inference_f3a_live.yaml "
            "(if no robot mode given), mapping=calib/nexarm_to_so101.json"
        ),
    )
    parser.add_argument(
        "--reduce-payload",
        action="store_true",
        default=False,
        help="send images only for /health['image_indices'] (opt-in; verify GPU parity script first)",
    )
    parser.add_argument(
        "--stable-timeout",
        type=float,
        default=5.0,
        help="seconds to wait for the real arm to settle before plan 1 (default 5)",
    )
    parser.add_argument(
        "--stable-arm-tol",
        type=float,
        default=2.0,
        help="max degrees between consecutive startup reads to consider the arm at rest (default 2)",
    )
    parser.add_argument(
        "--stable-gripper-tol",
        type=float,
        default=5.0,
        help="max gripper points between consecutive startup reads to consider the gripper at rest (default 5)",
    )
    parser.add_argument(
        "--anchor-guard",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "check a plan's first command and the pose after inference against the last sent command "
            "(auto: on for FLUX 3 Action, off for Pi0.5)"
        ),
    )
    parser.add_argument(
        "--anchor-state-arm-limit",
        type=float,
        default=ANCHOR_STATE_ARM_LIMIT,
        help=(
            "with the anchor guard: max degrees between command and measured pose "
            f"(default {ANCHOR_STATE_ARM_LIMIT:g})"
        ),
    )
    parser.add_argument(
        "--anchor-state-gripper-limit",
        type=float,
        default=ANCHOR_STATE_GRIPPER_LIMIT,
        help=(
            "with the anchor guard: max gripper points between command and measured pose "
            f"(default {ANCHOR_STATE_GRIPPER_LIMIT:g})"
        ),
    )
    args = parser.parse_args()
    if args.eval_preset and args.config is None and not args.fake_robot and args.sim is None:
        args.config = EVAL_PRESET_CONFIG
    if (args.config is not None) + args.fake_robot + (args.sim is not None) != 1:
        parser.error("give exactly one of --config, --fake-robot or --sim")
    if args.eval_preset:
        for field, expected in EVAL_PRESET_VALUES.items():
            given = getattr(args, field)
            if given is not None and given != expected:
                parser.error(
                    f"--eval-preset conflicts with --{field.replace('_', '-')}={given} (requires {expected})"
                )
            setattr(args, field, expected)
        if args.so101_mapping is None:
            args.so101_mapping = EVAL_PRESET_MAPPING
        if not args.so101_mapping.is_file():
            parser.error(f"--eval-preset requires an existing mapping file: {args.so101_mapping}")
    else:
        if args.arm_jump is None:
            args.arm_jump = 15.0
        if args.gripper_jump is None:
            args.gripper_jump = 30.0
        if args.prefetch_steps is None:
            args.prefetch_steps = 0
        if args.blend_steps is None:
            args.blend_steps = 0
    if args.history is not None and args.history < 1:
        parser.error("--history must be >= 1")
    if args.plan_steps is not None and args.plan_steps < 1:
        parser.error("--plan-steps must be >= 1")
    if args.prefetch_steps < 0:
        parser.error("--prefetch-steps must be >= 0")
    if args.blend_steps < 0:
        parser.error("--blend-steps must be >= 0")
    for arg in (
        "duration",
        "timeout",
        "arm_jump",
        "gripper_jump",
        "max_arm_travel",
        "max_plans",
        "stable_timeout",
        "stable_arm_tol",
        "stable_gripper_tol",
        "anchor_state_arm_limit",
        "anchor_state_gripper_limit",
    ):
        value = getattr(args, arg)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{arg.replace('_', '-')} must be positive and finite")
    url = args.url.rstrip("/")
    auth_token = (
        args.auth_token if args.auth_token is not None else os.environ.get("NEXARM_API_TOKEN", "")
    ).strip() or None
    auth_kw = {"auth_token": auth_token} if auth_token else {}
    is_remote_https = url.startswith("https://")
    health_timeout = max(args.timeout, 180.0) if is_remote_https else min(args.timeout, 10.0)
    if args.config:
        if is_remote_https:
            print(f"Waiting for server at {url}/health (cold start may take 60-120 s)...", flush=True)
        try:
            health = require_ready(url, health_timeout, **auth_kw)
        except (OSError, ValueError) as exc:
            if is_remote_https:
                parser.exit(
                    1, f"Server unavailable at {url}. Check the deployment URL and auth token: {exc}\n"
                )
            parser.exit(1, f"Server unavailable at {url}. Check the SSH tunnel: {exc}\n")
    else:
        probe_timeout = health_timeout if is_remote_https else min(args.timeout, 1.0)
        health = probe_health(url, probe_timeout, **auth_kw)

    try:
        client_mapping_sha256 = verify_mapping_compatibility(
            health, args.so101_mapping, eval_preset=args.eval_preset
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Stopped before plan 1: {exc}\n")

    history, plan_steps, resize_images = resolve_policy_settings(
        health,
        history=args.history,
        plan_steps=args.plan_steps,
        resize_images=args.resize_images,
    )
    image_indices = resolve_image_indices(health, history)
    anchor_guard = resolve_anchor_guard(args.anchor_guard, health)
    if args.reduce_payload and image_indices is None:
        print(
            "Warning: --reduce-payload requested, but /health reported no image_indices; sending all images.",
            flush=True,
        )
    if args.prefetch_steps + args.blend_steps >= plan_steps:
        parser.error(
            f"--prefetch-steps + --blend-steps ({args.prefetch_steps + args.blend_steps}) "
            f"must be < plan_steps ({plan_steps})"
        )
    if isinstance(health, dict):
        print(
            f"Server ready: {health.get('model')} "
            f"(policy={health.get('policy_type')}, history={history}, "
            f"plan_steps={plan_steps}, resize={resize_images}, anchor_guard={anchor_guard})",
            flush=True,
        )

    if args.sim:
        from sim import MujocoRobot  # needs mujoco: uv run --with mujoco python cloud/client.py ...

        robot = MujocoRobot(args.sim, args.video)
    else:
        robot = FakeRobot() if args.fake_robot else load_follower(args.config)
    mapping = None
    if args.so101_mapping is not None:
        raw_cal = getattr(robot, "calibration_fpath", None)
        cal_path = raw_cal if isinstance(raw_cal, Path) and raw_cal.is_file() else None
        use_degrees = getattr(getattr(robot, "config", None), "use_degrees", True)
        mapping = load_so101_mapping(args.so101_mapping, calibration_path=cal_path, use_degrees=use_degrees)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    predict_fn = http_predict(url, args.timeout, **auth_kw)
    client = Client(
        robot,
        predict_fn,
        args.task,
        execute=args.execute,
        arm_jump=args.arm_jump,
        gripper_jump=args.gripper_jump,
        max_arm_travel=args.max_arm_travel,
        log_path=args.log,
        mapping=mapping,
        history=history,
        plan_steps=plan_steps,
        resize_images=resize_images,
        prefetch_steps=args.prefetch_steps,
        blend_steps=args.blend_steps,
        reduce_payload=args.reduce_payload,
        image_indices=image_indices,
        anchor_guard=anchor_guard,
        anchor_state_arm_limit=args.anchor_state_arm_limit,
        anchor_state_gripper_limit=args.anchor_state_gripper_limit,
    )
    robot_mode = "real" if args.config is not None else ("sim" if args.sim is not None else "fake")
    client.log(
        **build_run_header(
            health=health,
            robot_mode=robot_mode,
            config_path=args.config,
            cameras=_extract_cameras(robot),
            url=url,
            task=args.task,
            execute=args.execute,
            plan_steps=plan_steps,
            history=history,
            resize_images=resize_images,
            reduce_payload=args.reduce_payload,
            prefetch_steps=args.prefetch_steps,
            blend_steps=args.blend_steps,
            arm_jump=args.arm_jump,
            gripper_jump=args.gripper_jump,
            max_arm_travel=args.max_arm_travel,
            so101_mapping=args.so101_mapping,
            stable_timeout=args.stable_timeout,
            stable_arm_tol=args.stable_arm_tol,
            stable_gripper_tol=args.stable_gripper_tol,
            eval_preset=args.eval_preset,
            so101_mapping_sha256=client_mapping_sha256,
            anchor_guard=anchor_guard,
            anchor_state_arm_limit=args.anchor_state_arm_limit,
            anchor_state_gripper_limit=args.anchor_state_gripper_limit,
        )
    )
    print(
        "EXECUTE: commands are sent to the arm." if args.execute else "Dry-run: nothing is sent to the arm."
    )
    robot.connect()  # the real follower switches torque on and holds its position, also in dry-run
    try:
        if args.config is not None:
            try:
                wait_stable_state(
                    robot,
                    args.stable_arm_tol,
                    args.stable_gripper_tol,
                    timeout_s=args.stable_timeout,
                )
            except RuntimeError as exc:
                client.log(
                    time=time.time(),
                    phase="startup_unstable",
                    executed=False,
                    sent_commands=0,
                    error=str(exc),
                )
                print(f"Stopped: {exc}", flush=True)
                raise SystemExit(1) from exc
        print("Stopped:", client.run(args.duration, max_plans=args.max_plans))
    except KeyboardInterrupt:
        print("Stopped: Ctrl+C")
    finally:
        if close_predict := getattr(predict_fn, "close", None):
            close_predict()
        robot.disconnect()  # the arm keeps holding its position (disable_torque_on_disconnect: false)


if __name__ == "__main__":
    main()
