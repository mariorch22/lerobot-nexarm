"""Robot backends of the client loop (real follower, fake robot) and their helpers."""

import math
import time
from pathlib import Path

import numpy as np

from nexarm_contract import JOINT_KEYS

from .guards import jump

KEYS = list(JOINT_KEYS)  # arm joints in degrees, gripper 0..100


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


def load_follower(config_path: Path, port: str | None = None):
    """Build the follower from the `robot` section of a LeRobot YAML. Opens no hardware yet.

    ``port`` (``--port``) overrides ``robot.port`` of the YAML, e.g. ``COM10``.
    """
    import draccus
    from draccus.cfgparsing import load_config
    from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401 (registers the camera type)
    from lerobot.robots import RobotConfig

    from lerobot_robot_nexarm import NexArmFollower
    from lerobot_robot_nexarm.calibration import load_calibration

    with config_path.open(encoding="utf-8") as stream:
        config = draccus.decode(RobotConfig, load_config(stream, file=config_path)["robot"])
    if port:
        config.port = port
    missing = {"scene", "wrist"} - set(config.cameras)
    if missing:
        raise ValueError(f"{config_path}: robot.cameras must define 'scene' and 'wrist', missing {missing}")
    robot = NexArmFollower(config)
    # Fail here with a clear message; connect() would otherwise start the calibration dialog.
    load_calibration(robot.calibration_fpath)
    return robot


def extract_cameras(robot) -> dict[str, dict] | None:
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
