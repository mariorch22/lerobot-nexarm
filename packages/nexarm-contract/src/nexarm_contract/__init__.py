"""Shared NexArm contract: joint names, the NexArm <-> SO-101 mapping and the policy wire format.

Pure standard library, so the laptop client, the GPU server and the dataset tools can all
depend on it without pulling in each other's dependencies.
"""

from .joints import JOINT_KEYS, JOINT_NAMES
from .mappings import MAPPINGS, mapping_sha256, resolve_mapping
from .so101_mapping import SO101Mapping, load_so101_mapping

__all__ = [
    "JOINT_KEYS",
    "JOINT_NAMES",
    "MAPPINGS",
    "SO101Mapping",
    "load_so101_mapping",
    "mapping_sha256",
    "resolve_mapping",
]
