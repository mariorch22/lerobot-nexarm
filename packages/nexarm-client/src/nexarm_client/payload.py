"""Image preprocessing and JSON encoding of ``/predict`` requests."""

import base64
import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

IMAGE_HW = (256, 256)  # per-camera cell in Flux3Config(camera_layout="side_by_side", canvas_hw=(256, 512))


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


def encode_image_cv2(rgb: np.ndarray, quality: int = 90, size: tuple[int, int] | None = (256, 256)) -> str:
    """Squash to `size` (default 256x256, what the model uses anyway; None = native), encode as base64 JPEG.

    Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py, encode_image).

    This is the old client's image path: ``size`` is ``(width, height)`` as OpenCV expects, the resize
    uses ``cv2.INTER_AREA`` and an image already at ``size`` is encoded as is. It is not bit-identical to
    :func:`encode_image` (``resize_for_flux3``, antialiased bilinear torch interpolation); use it for
    policies trained on images that went through the old client (the RL / Queens Kiss vision policies).
    """
    small = (
        rgb
        if size is None or tuple(rgb.shape[1::-1]) == tuple(size)
        else cv2.resize(rgb, tuple(size), interpolation=cv2.INTER_AREA)
    )
    ok, jpeg = cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])  # OpenCV wants BGR
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(jpeg.tobytes()).decode()


def encode_request_body(task: str, frames: list[dict]) -> bytes:
    """Serialize a ``/predict`` payload as UTF-8 JSON bytes."""
    return json.dumps({"task": task, "frames": frames}).encode()
