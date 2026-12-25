"""Forward and inverse joint-convention mapping between NexArm and SO-101.

Mapping per joint:
    q_so101 = s * k * q_nexarm + o
    q_nexarm = (q_so101 - o) / (s * k)

Reads parameters and calibration limits from a mapping JSON (see ``nexarm_contract.mappings``) and
optionally tightens arm joint limits from the host NexArm calibration JSON.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .joints import JOINT_NAMES
from .mappings import MAPPINGS, resolve_mapping

DEGREES_PER_TICK = 360.0 / 4095.0
DEFAULT_MAPPING_PATH = MAPPINGS["v1"]


def _require_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name}: value must be finite, got {value!r}.")
    return val


@dataclass(frozen=True)
class JointTransform:
    """Affine per-joint transform ``q_so101 = s * k * q_nexarm + o`` with NexArm bounds."""

    name: str
    s: int
    k: float
    o: float
    nexarm_min: float
    nexarm_max: float

    def __post_init__(self) -> None:
        if self.name not in JOINT_NAMES:
            raise ValueError(f"Unknown joint name: {self.name!r}")
        if self.s not in (-1, 1):
            raise ValueError(f"{self.name}: sign s must be -1 or +1, got {self.s!r}")
        if not math.isfinite(self.k) or self.k <= 0:
            raise ValueError(f"{self.name}: scale k must be positive and finite, got {self.k!r}")
        if not math.isfinite(self.o):
            raise ValueError(f"{self.name}: offset o must be finite, got {self.o!r}")
        if not (math.isfinite(self.nexarm_min) and math.isfinite(self.nexarm_max)):
            raise ValueError(f"{self.name}: nexarm_limits must be finite.")
        if self.nexarm_min >= self.nexarm_max:
            raise ValueError(
                f"{self.name}: nexarm_min ({self.nexarm_min}) must be < nexarm_max ({self.nexarm_max})."
            )
        if self.name == "gripper" and not (0.0 <= self.nexarm_min < self.nexarm_max <= 100.0):
            raise ValueError(
                f"gripper: limits must lie in [0, 100], got [{self.nexarm_min}, {self.nexarm_max}]."
            )

    def forward(self, q_nexarm: float) -> float:
        """Convert a NexArm joint reading into SO-101 coordinates."""
        q = _require_finite(self.name, q_nexarm)
        return self.s * self.k * q + self.o

    def inverse(self, q_so101: float, *, clamp: bool = True) -> float:
        """Convert an SO-101 joint target back into NexArm coordinates."""
        q_target = _require_finite(self.name, q_so101)
        q_nexarm = (q_target - self.o) / (self.s * self.k)
        if not clamp:
            return q_nexarm
        lo, hi = (0.0, 100.0) if self.name == "gripper" else (self.nexarm_min, self.nexarm_max)
        return min(hi, max(lo, q_nexarm))


class SO101Mapping:
    """Six-joint mapping loaded from ``nexarm_to_so101.json``."""

    def __init__(
        self,
        transforms: Mapping[str, JointTransform],
        *,
        source_path: Path | None = None,
        target_revision: str | None = None,
    ) -> None:
        if tuple(transforms.keys()) != JOINT_NAMES and set(transforms.keys()) != set(JOINT_NAMES):
            raise ValueError(f"Mapping must contain exactly joints {JOINT_NAMES}, got {tuple(transforms)}.")
        self.transforms: dict[str, JointTransform] = {name: transforms[name] for name in JOINT_NAMES}
        self.source_path = source_path
        self.target_revision = target_revision

    def forward_value(self, name: str, q_nexarm: float) -> float:
        return self.transforms[name].forward(q_nexarm)

    def inverse_value(self, name: str, q_so101: float, *, clamp: bool = True) -> float:
        return self.transforms[name].inverse(q_so101, clamp=clamp)

    def forward_vector(self, values: Sequence[float]) -> list[float]:
        if len(values) != len(JOINT_NAMES):
            raise ValueError(f"Expected {len(JOINT_NAMES)} joint values, got {len(values)}.")
        return [self.transforms[name].forward(v) for name, v in zip(JOINT_NAMES, values, strict=True)]

    def inverse_vector(self, values: Sequence[float], *, clamp: bool = True) -> list[float]:
        if len(values) != len(JOINT_NAMES):
            raise ValueError(f"Expected {len(JOINT_NAMES)} joint values, got {len(values)}.")
        return [
            self.transforms[name].inverse(v, clamp=clamp) for name, v in zip(JOINT_NAMES, values, strict=True)
        ]

    def forward_dict(self, values: Mapping[str, float]) -> dict[str, float]:
        expected_keys = {f"{name}.pos" for name in JOINT_NAMES}
        missing = expected_keys - values.keys()
        if missing:
            raise ValueError(f"Missing joint position keys: {sorted(missing)}")
        out = dict(values)
        for name in JOINT_NAMES:
            key = f"{name}.pos"
            out[key] = self.transforms[name].forward(values[key])
        return out

    def inverse_dict(self, values: Mapping[str, float], *, clamp: bool = True) -> dict[str, float]:
        expected_keys = {f"{name}.pos" for name in JOINT_NAMES}
        missing = expected_keys - values.keys()
        if missing:
            raise ValueError(f"Missing joint position keys: {sorted(missing)}")
        out = dict(values)
        for name in JOINT_NAMES:
            key = f"{name}.pos"
            out[key] = self.transforms[name].inverse(values[key], clamp=clamp)
        return out

    def with_limits(self, limits: Mapping[str, tuple[float, float]]) -> SO101Mapping:
        updated = {}
        for name in JOINT_NAMES:
            transform = self.transforms[name]
            if name in limits:
                lo, hi = limits[name]
                if name == "gripper":
                    lo, hi = 0.0, 100.0
                transform = replace(transform, nexarm_min=float(lo), nexarm_max=float(hi))
            updated[name] = transform
        return SO101Mapping(updated, source_path=self.source_path, target_revision=self.target_revision)

    def with_calibration_file(self, calibration_path: Path, *, use_degrees: bool = True) -> SO101Mapping:
        limits = calibration_limits_from_file(calibration_path, use_degrees=use_degrees)
        return self.with_limits(limits)


def calibration_limits_from_file(
    calibration_path: Path, *, use_degrees: bool = True
) -> dict[str, tuple[float, float]]:
    """Compute calibrated NexArm ``(min, max)`` limits per joint without requiring ``lerobot``."""
    raw = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    if set(raw.keys()) != set(JOINT_NAMES):
        raise ValueError(f"Calibration {calibration_path} must contain joints {JOINT_NAMES}.")
    limits: dict[str, tuple[float, float]] = {}
    for name in JOINT_NAMES:
        entry = raw[name]
        if name == "gripper":
            limits[name] = (0.0, 100.0)
            continue
        if not use_degrees:
            limits[name] = (-100.0, 100.0)
            continue
        sign = -1 if entry["drive_mode"] else 1
        a = sign * (entry["range_min"] - entry["homing_offset"]) * DEGREES_PER_TICK
        b = sign * (entry["range_max"] - entry["homing_offset"]) * DEGREES_PER_TICK
        limits[name] = (min(a, b), max(a, b))
    return limits


def load_so101_mapping(
    path: str | Path = DEFAULT_MAPPING_PATH,
    *,
    calibration_path: Path | None = None,
    use_degrees: bool = True,
) -> SO101Mapping:
    """Load an ``SO101Mapping`` from JSON and optionally override limits from follower calibration.

    ``path`` may also be a bundled mapping name (``v1`` or ``v2``).
    """
    path = resolve_mapping(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    joints_raw = data.get("joints")
    if not isinstance(joints_raw, Mapping) or set(joints_raw.keys()) != set(JOINT_NAMES):
        raise ValueError(f"{path}: 'joints' must contain exactly {JOINT_NAMES}.")
    transforms: dict[str, JointTransform] = {}
    for name in JOINT_NAMES:
        item = joints_raw[name]
        limits = item.get("nexarm_limits")
        if not isinstance(limits, Sequence) or len(limits) != 2:
            raise ValueError(f"{path}: joint {name!r} must define nexarm_limits as [min, max].")
        s_raw = item["s"]
        if type(s_raw) is not int and not (isinstance(s_raw, float) and s_raw.is_integer()):
            raise ValueError(f"{path}: joint {name!r} sign s must be integer -1 or +1.")
        transforms[name] = JointTransform(
            name=name,
            s=int(s_raw),
            k=float(item["k"]),
            o=float(item["o"]),
            nexarm_min=float(limits[0]),
            nexarm_max=float(limits[1]),
        )
    target = data.get("target_checkpoint") or {}
    mapping = SO101Mapping(
        transforms,
        source_path=path,
        target_revision=target.get("revision") if isinstance(target, Mapping) else None,
    )
    if calibration_path is not None:
        mapping = mapping.with_calibration_file(calibration_path, use_degrees=use_degrees)
    return mapping
