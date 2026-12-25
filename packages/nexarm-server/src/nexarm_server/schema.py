"""Pydantic models of the ``/predict`` request and response (see ``nexarm_contract.wire``)."""

from pydantic import BaseModel, Field


class Frame(BaseModel):
    """One control tick. Arm joints in degrees, gripper 0..100, same order as the plugin."""

    # Base64 JPEG per camera. May be omitted on non-snapshot history frames when the
    # client sends only the indices reported by /health["image_indices"].
    image_scene: str | None = None  # fixed scene camera
    image_wrist: str | None = None  # wrist camera
    state: list[float] = Field(min_length=6, max_length=6)
    # Command that was sent to the arm right before this tick; None at episode start.
    last_command: list[float] | None = Field(default=None, min_length=6, max_length=6)


class PredictRequest(BaseModel):
    task: str
    # Oldest first, newest last. The checkpoint wants n_obs_steps (8) frames; if fewer
    # are sent (episode start), the oldest frame is repeated, like LeRobot's own runner does.
    frames: list[Frame] = Field(min_length=1)


class PredictResponse(BaseModel):
    commands: list[list[float]]  # n_action_steps (32) absolute commands, same units as state
    seconds: float
