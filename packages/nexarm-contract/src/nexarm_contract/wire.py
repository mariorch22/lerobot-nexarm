"""Constants and helpers of the ``/health`` + ``/predict`` protocol shared by client and server.

A ``/predict`` request is ``{"task": str, "frames": [frame, ...]}`` with frames oldest first.
Each frame carries ``state`` (6 floats, SO-101 units), ``last_command`` (6 floats or null) and
optionally ``image_scene`` / ``image_wrist`` (base64 JPEG). The answer is
``{"commands": [[6 floats] * plan_steps], "seconds": float}``.
"""

HISTORY = 8  # default consecutive control ticks per request (SO-101 F3A n_obs_steps)
PLAN_STEPS = 32  # default commands per plan (n_action_steps)
IMAGE_FIELDS = ("image_scene", "image_wrist")


def snapshot_indices(history: int, snapshots: int) -> list[int]:
    """Observation-frame indices that carry images for a policy with ``snapshots`` image slots.

    Mirrors ``lerobot.policies.flux3.f3.packing.pack_history_video``: ``[history - 1]`` for a
    single snapshot, otherwise evenly spaced rounded indices.
    """
    if history < 1:
        raise ValueError(f"history must be >= 1, got {history}")
    if snapshots < 1:
        raise ValueError(f"snapshots must be >= 1, got {snapshots}")
    if snapshots == 1:
        return [history - 1]
    return [round(j * (history - 1) / (snapshots - 1)) for j in range(snapshots)]
