"""Drive the arm slowly to a start pose before the first plan (``--home``).

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py): ``load_start_pose``,
``parse_pose``, ``home_path``, ``Client.stable_state`` and ``Client.home``, plus the ``--home`` checks of
its ``main()`` as :func:`resolve_home_pose`.

Everything here works in the robot frame (the frame of ``robot.get_observation()`` /
``robot.send_action()`` and of the joint-limits file): arm joints in degrees, gripper 0..100.

The move talks to the robot directly. It is neither part of the model's history nor of the per-plan
log of :class:`nexarm_client.loop.Client`; the caller passes ``record`` to write the home entry to the
run recording and hands ``HomeResult.last_command`` to the client so that the first frames of the run
show the arm holding the home pose.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from lerobot.utils.robot_utils import precise_sleep

from nexarm_contract import JOINT_KEYS, JOINT_NAMES

from .guards import jump

KEYS = list(JOINT_KEYS)

# SRC defaults (cloud/client.py, Client and the --home-* flags).
HOME_ARM_SPEED = 15.0  # peak degrees per second of the half-cosine profile
HOME_GRIPPER_SPEED = 30.0  # peak percent points per second
HOME_SETTLE_S = 1.0
HOME_ARM_TOLERANCE = 8.0  # how close the arm must end up to the target
HOME_GRIPPER_TOLERANCE = 15.0
HOME_ARM_JUMP = 15.0  # per-tick follow check (SRC used the client's --arm-jump / --gripper-jump)
HOME_GRIPPER_JUMP = 30.0


@dataclass
class HomeResult:
    """Outcome of :func:`home`.

    ``problem`` is None on success (and in dry-run). ``last_command`` is the last command really sent
    to the arm (None when nothing was sent); hand it to ``Client.last_command``. ``entry`` is the home
    record as SRC wrote it to plans.jsonl under the key ``home``.
    """

    problem: str | None
    last_command: list[float] | None
    entry: dict = field(default_factory=dict)


def load_start_pose(path: Path) -> list[float] | None:
    """The training start pose written by make_joint_limits, in JOINT_NAMES order, if present."""
    pose = json.loads(Path(path).read_text(encoding="utf-8")).get("start_pose")
    if not pose:
        return None
    return [float(pose[name]) for name in JOINT_NAMES]


def parse_pose(text: str) -> list[float]:
    """'a,b,c,d,e,f' -> six floats in JOINT_NAMES order (arm joints in degrees, gripper 0..100)."""
    values = [float(value) for value in text.replace(" ", "").split(",") if value]
    if len(values) != len(JOINT_NAMES):
        raise ValueError(f"expected {len(JOINT_NAMES)} comma-separated values ({', '.join(JOINT_NAMES)})")
    return values


def _out_of_range(pose: list[float], limits: dict[str, tuple[float, float]]) -> str | None:
    # guards.out_of_range (gap 2) with margin 0; imported lazily so this module does not depend on
    # the import order of the guards module.
    from .guards import out_of_range

    return out_of_range([pose], limits, 0.0)


def resolve_home_pose(
    pose_text: str | None,
    joint_limits_path: Path | None,
    joint_limits: dict[str, tuple[float, float]] | None = None,
) -> list[float]:
    """The pose ``--home`` drives to, with SRC's checks; raises ValueError with a user-facing message.

    ``--home-pose`` wins over ``start_pose`` of the joint-limits file. When ``joint_limits`` are given
    the pose must lie inside the training range (margin 0, gripper not checked).
    """
    pose = None
    if pose_text:
        try:
            pose = parse_pose(pose_text)
        except ValueError as exc:
            raise ValueError(f"--home-pose: {exc}") from exc
    elif joint_limits_path is not None and Path(joint_limits_path).is_file():
        pose = load_start_pose(Path(joint_limits_path))
    if pose is None:
        where = joint_limits_path if joint_limits_path is not None else "the --joint-limits file"
        raise ValueError(
            f"--home needs start_pose in {where} (create it with make_joint_limits from the dataset) "
            "or --home-pose"
        )
    if not all(math.isfinite(value) for value in pose):
        raise ValueError("the home pose contains non-finite values")
    if joint_limits:
        problem = _out_of_range(pose, joint_limits)
        if problem:
            raise ValueError(f"the home pose lies outside the training range: {problem}")
    return pose


def home_path(
    start: list[float],
    target: list[float],
    arm_speed: float = HOME_ARM_SPEED,
    gripper_speed: float = HOME_GRIPPER_SPEED,
    fps: float = 30.0,
) -> list[list[float]]:
    """Commands at `fps` that move every joint from start to target and arrive together.

    The profile is a half cosine: it starts and ends at rest, and its peak speed (pi/2 times the mean)
    stays at or below arm_speed (degrees per second) and gripper_speed (percent points per second).
    The last command is exactly the target.
    """
    if arm_speed <= 0 or gripper_speed <= 0 or fps <= 0:
        raise ValueError("arm_speed, gripper_speed and fps must be positive")
    duration = 0.0
    for name, a, b in zip(JOINT_NAMES, start, target, strict=True):
        speed = gripper_speed if name == "gripper" else arm_speed
        duration = max(duration, abs(b - a) / speed * math.pi / 2)
    steps = max(1, math.ceil(duration * fps))
    path = []
    for step in range(1, steps + 1):
        weight = (1 - math.cos(math.pi * step / steps)) / 2
        path.append([a + (b - a) * weight for a, b in zip(start, target, strict=True)])
    path[-1] = list(target)
    return path


def read_state(robot) -> list[float]:
    observation = robot.get_observation()
    return [float(observation[key]) for key in KEYS]


def stable_state(
    robot, reads: int = 3, tolerance: float = 2.0, attempts: int = 40, pause: float = 0.05
) -> list[float] | None:
    """The arm's position once `reads` consecutive reads agree within `tolerance`, else None.

    Right after connect the follower sometimes returns a garbled position reply whose values all
    lie in range (2026-12-10, and on 2026-12-17 as the start of a home move: shoulder_pan -87.0
    while the arm stood at 2.4). A single read cannot tell such a reply from the real pose.
    Replies the bus rejects outright (TimeoutError) are waited out for up to attempts * pause;
    without servo power every reply is rejected.
    """
    run: list[list[float]] = []
    for _ in range(attempts):
        try:
            current = read_state(robot)
        except TimeoutError:
            run = []
            time.sleep(pause)
            continue
        if run and jump(current, run[-1], tolerance, tolerance) is not None:
            run = []
        run.append(current)
        if len(run) >= reads:
            return current
    return None


def home(
    robot,
    target: list[float],
    *,
    execute: bool,
    fps: float = 30.0,
    arm_speed: float = HOME_ARM_SPEED,
    gripper_speed: float = HOME_GRIPPER_SPEED,
    settle: float = HOME_SETTLE_S,
    arm_tolerance: float = HOME_ARM_TOLERANCE,
    gripper_tolerance: float = HOME_GRIPPER_TOLERANCE,
    arm_jump: float = HOME_ARM_JUMP,
    gripper_jump: float = HOME_GRIPPER_JUMP,
    record: Callable[[dict], None] | None = None,
) -> HomeResult:
    """Drive slowly to `target` before the first plan; ``HomeResult.problem`` says what went wrong.

    Every tick checks that the arm follows (lag within arm_jump / gripper_jump). If it does not, for
    example because it is blocked, the arm is told to hold where it is and the move stops. A single
    garbled position reply must neither stop nor steer the arm, so a lag counts only when a second
    read confirms it. The path starts from a pose that several consecutive reads agree on; if they
    never agree the arm is not moved. In dry-run (``execute=False``) the move is only printed.

    ``record(entry)`` is called once with the home entry (SRC: ``plans.jsonl`` line ``{"home": entry}``
    and the JSONL log); the caller adds the time stamp and decides where it goes.
    """
    target = [float(value) for value in target]

    def finish(problem: str | None, last_command: list[float] | None, entry: dict) -> HomeResult:
        if record is not None:
            record(entry)
        return HomeResult(problem, last_command, entry)

    start = stable_state(robot)
    if start is None:
        problem = (
            "home not started: no stable position from the arm "
            "(all replies garbled or disagreeing; is the servo power on?)"
        )
        return finish(problem, None, {"to": target, "executed": False, "problem": problem})
    path = home_path(start, target, arm_speed, gripper_speed, fps)
    seconds = len(path) / fps
    widest = max(
        (name for name in JOINT_NAMES if name != "gripper"),
        key=lambda name: abs(target[JOINT_NAMES.index(name)] - start[JOINT_NAMES.index(name)]),
    )
    index = JOINT_NAMES.index(widest)
    print(
        f"Home: {[round(v, 1) for v in start]} -> {[round(v, 1) for v in target]}, "
        f"{seconds:.1f} s (largest move {widest} {target[index] - start[index]:+.1f} deg)",
        flush=True,
    )
    entry = {"from": start, "to": target, "seconds": seconds, "executed": execute}
    if not execute:
        print("Home skipped in dry-run: the arm is not moved.", flush=True)
        return finish(None, None, entry)

    problem = None
    last_command: list[float] | None = None
    begin = time.perf_counter()
    for step, command in enumerate(path):
        sent = robot.send_action(dict(zip(KEYS, command, strict=True)))
        last_command = [float(sent[key]) for key in KEYS]
        precise_sleep(max(0.0, begin + (step + 1) / fps - time.perf_counter()))
        measured = read_state(robot)
        if jump(measured, last_command, arm_jump, gripper_jump) is None:
            continue
        again = read_state(robot)
        lag = jump(again, last_command, arm_jump, gripper_jump)
        if lag is None:
            continue  # the first reply was garbled
        if jump(again, measured, 2.0, 2.0) is None:  # two agreeing reads: the arm really is there
            held = robot.send_action(dict(zip(KEYS, again, strict=True)))
            last_command = [float(held[key]) for key in KEYS]
        problem = f"home stopped at step {step + 1} of {len(path)}, the arm does not follow: {lag}"
        break
    if problem is None:
        precise_sleep(settle)
        reached = read_state(robot)
        entry["reached"] = reached
        for name, value, goal in zip(JOINT_NAMES, reached, target, strict=True):
            tolerance = gripper_tolerance if name == "gripper" else arm_tolerance
            if abs(value - goal) > tolerance:
                problem = (
                    f"home not reached: {name} at {value:.1f}, target {goal:.1f} (tolerance {tolerance:g})"
                )
                break
        else:
            print(f"Home reached: {[round(v, 1) for v in reached]}", flush=True)
    entry["problem"] = problem
    return finish(problem, last_command, entry)
