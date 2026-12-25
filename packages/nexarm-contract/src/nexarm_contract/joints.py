"""Joint order shared by the follower, the leader, the datasets and both policies (SO-101 naming)."""

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# Observation/action keys: arm joints in degrees, gripper 0..100.
JOINT_KEYS = tuple(f"{name}.pos" for name in JOINT_NAMES)
