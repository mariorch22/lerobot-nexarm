"""Camera guard: stop a real-arm run when a camera fails while the arm moves.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/client.py), class ``CameraGuard``
and the stop message of ``Client._camera_stop``.

Usage in a control loop (``loop.Client`` wires this in):

    guard = CameraGuard()
    problem = guard.update({"scene": scene_rgb, "wrist": wrist_rgb}, time.perf_counter())
    if problem:
        reason = stop_reason(problem)  # send no further command; the servos hold the last one

``update`` is called once per observed tick with the raw RGB uint8 images (before any resize or
JPEG encoding). Once it has returned a problem the caller must end the run; the guard itself keeps
no "tripped" flag, so the caller remembers the first problem (as SRC ``Client.camera_problem``).
"""

import cv2
import numpy as np

SCENE = "scene"
WRIST = "wrist"


class CameraGuard:
    """Notice a failed camera while the arm moves: a frozen image, or one camera showing the other's picture.

    On 2026-12-21 the wrist camera failed in two of 13 recorded runs (qk3_park_03, _13): it froze for ~0.5 s
    at a time and delivered the scene camera's picture or garbage, and the policy kept steering by it.
    Limits from those recordings: healthy runs repeat an image at most twice (0.08 s) and their wrist/scene
    correlation stays below 0.42; the failed ones reach 12 repeats and 1.0.
    """

    FROZEN_READS = 6  # identical images in a row ...
    FROZEN_S = 0.2  # ... over at least this long
    SAME_VIEW = 0.6  # correlation of the 32x24 gray images
    SAME_VIEW_READS = 2  # in a row, so that one broken USB frame does not stop a run

    def __init__(self, scene: str = SCENE, wrist: str = WRIST):
        """``scene`` / ``wrist`` name the two image keys compared by the same-view check."""
        self.scene, self.wrist = scene, wrist
        # camera -> (image copy, first seen, repeats)
        self.last: dict[str, tuple[np.ndarray, float, int]] = {}
        self.same_view = 0

    @staticmethod
    def _small(image: np.ndarray) -> np.ndarray:
        gray = cv2.resize(
            cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (32, 24), interpolation=cv2.INTER_AREA
        ).astype(float)
        return gray.ravel() - gray.mean()

    def update(self, images: dict[str, np.ndarray], now: float) -> str | None:
        """Check one tick's images; return what is wrong, or None.

        ``images`` maps camera name to an RGB uint8 image and must contain the scene and wrist keys;
        ``now`` is a monotonic time in seconds (``time.perf_counter()``).
        """
        for name, image in images.items():
            previous = self.last.get(name)
            if previous is None or not np.array_equal(previous[0], image):
                self.last[name] = (image.copy(), now, 0)
                continue
            reference, since, repeats = previous
            self.last[name] = (reference, since, repeats + 1)
            if repeats + 1 >= self.FROZEN_READS and now - since >= self.FROZEN_S:
                return f"{name} camera frozen: same image for {now - since:.2f} s ({repeats + 1} repeats)"
        a, b = self._small(images[self.scene]), self._small(images[self.wrist])
        norm = float(np.linalg.norm(a) * np.linalg.norm(b))
        similarity = float(a @ b) / norm if norm > 0 else 0.0
        self.same_view = self.same_view + 1 if similarity > self.SAME_VIEW else 0
        if self.same_view >= self.SAME_VIEW_READS:
            return f"wrist and scene camera show the same picture (similarity {similarity:.2f})"
        return None


def stop_reason(problem: str) -> str:
    """Run stop reason for a camera guard problem (SRC ``Client._camera_stop``).

    No further command is sent, so the servos hold the last one.
    """
    return f"camera guard: {problem}. Arm holds its position; check the camera's USB cable"
