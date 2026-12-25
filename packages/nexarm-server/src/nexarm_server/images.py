"""Decode request images and assemble the observation history the policies expect."""

import base64
import io

import numpy as np
from PIL import Image

from .schema import Frame


def decode_image(encoded: str) -> np.ndarray:
    """base64 JPEG -> float32 array (3, H, W) in [0, 1]. No resize; the model does that."""
    image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255


def reconstruct_image_stack(frames: list[Frame], field: str, indices: list[int]) -> np.ndarray:
    """Decode frames into a ``(T, 3, H, W)`` float32 stack, filling omitted non-snapshot slots.

    Every index in ``indices`` must carry a non-None base64 image. If non-snapshot
    frames omit images (reduced payload mode), they are filled from the nearest
    decoded snapshot so the tensor shape stays ``(len(frames), 3, H, W)`` while the
    snapshot slices remain bit-identical to full-payload decoding.
    """
    if not frames:
        raise ValueError("frames must be non-empty")
    decoded: dict[int, np.ndarray] = {}
    for idx in indices:
        if not 0 <= idx < len(frames):
            raise ValueError(f"snapshot index {idx} out of range for {len(frames)} frames")
        encoded = getattr(frames[idx], field)
        if encoded is None:
            raise ValueError(f"missing {field} at required snapshot index {idx}")
        decoded[idx] = decode_image(encoded)
    for idx, frame in enumerate(frames):
        if idx in decoded:
            continue
        encoded = getattr(frame, field)
        if encoded is not None:
            decoded[idx] = decode_image(encoded)
    first_idx = min(decoded)
    current = decoded[first_idx]
    stack = []
    for idx in range(len(frames)):
        if idx in decoded:
            current = decoded[idx]
        stack.append(current)
    return np.stack(stack)


def pad_frames(frames: list[Frame], n: int) -> list[Frame]:
    """Keep the newest n frames; repeat the oldest one at the front if there are fewer."""
    frames = frames[-n:]
    return [frames[0]] * (n - len(frames)) + frames
