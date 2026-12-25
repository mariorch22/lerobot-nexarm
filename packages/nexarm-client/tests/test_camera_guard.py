"""Unit tests for the camera guard.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/tests/test_cloud_integration.py),
``CameraRobot`` and ``test_client_camera_guard_stops_on_a_failed_camera``, run against the guard
directly (the loop integration is tested where ``loop.Client`` wires the guard in).
"""

import numpy as np
import pytest

from nexarm_client.camera_guard import CameraGuard, stop_reason

FPS = 30.0


class CameraFeed:
    """Noisy, different pictures per camera until `fail_at` observations, then `failure` takes over."""

    def __init__(self, failure: str = "", fail_at: int = 10):
        self.rng = np.random.default_rng(0)
        self.failure, self.fail_at, self.reads = failure, fail_at, 0
        self.views = {
            "scene": self.rng.integers(0, 200, (6, 8, 3)),
            "wrist": self.rng.integers(0, 200, (6, 8, 3)),
        }
        self.frozen = None

    def picture(self, name: str) -> np.ndarray:
        view = np.kron(self.views[name], np.ones((80, 80, 1), dtype=int))
        return (view + self.rng.integers(0, 20, view.shape)).astype(np.uint8)

    def read(self) -> dict[str, np.ndarray]:
        self.reads += 1
        failed = bool(self.failure) and self.reads > self.fail_at
        wrist = self.picture("scene" if failed and self.failure == "swapped" else "wrist")
        if failed and self.failure == "frozen":
            wrist = self.frozen
        self.frozen = wrist
        return {"scene": self.picture("scene"), "wrist": wrist}


def run_guard(feed: CameraFeed, seconds: float = 1.5) -> tuple[str | None, int]:
    """Feed ticks at 30 Hz until the guard reports a problem; return (problem, tick)."""
    guard = CameraGuard()
    for tick in range(int(seconds * FPS)):
        problem = guard.update(feed.read(), tick / FPS)
        if problem:
            return problem, tick
    return None, -1


@pytest.mark.parametrize(
    "failure, words",
    [("frozen", "wrist camera frozen"), ("swapped", "same picture")],
)
def test_camera_guard_stops_on_a_failed_camera(failure, words):
    problem, tick = run_guard(CameraFeed(failure))
    assert problem is not None and words in problem
    assert tick < 25  # stopped inside the first plan (SRC: fewer than 25 commands sent)


def test_camera_guard_accepts_healthy_cameras():
    assert run_guard(CameraFeed(""), seconds=3.0) == (None, -1)


def test_frozen_needs_six_repeats_and_two_tenths_of_a_second():
    image = np.full((48, 64, 3), 7, dtype=np.uint8)
    other = np.random.default_rng(1).integers(0, 255, (48, 64, 3)).astype(np.uint8)

    fast = CameraGuard()  # 20 identical reads within 0.1 s: too short to count as frozen
    for i in range(20):
        assert fast.update({"scene": other + i, "wrist": image}, i * 0.005) is None

    slow = CameraGuard()  # 5 repeats over a long time: too few
    for i in range(6):
        assert slow.update({"scene": other + i, "wrist": image}, i * 1.0) is None
    problem = slow.update({"scene": other + 6, "wrist": image}, 6.0)
    assert problem == "wrist camera frozen: same image for 6.00 s (6 repeats)"


def test_a_changed_image_resets_the_frozen_count():
    guard = CameraGuard()
    a = np.full((48, 64, 3), 7, dtype=np.uint8)
    b = np.full((48, 64, 3), 8, dtype=np.uint8)
    scene = np.random.default_rng(2).integers(0, 255, (48, 64, 3)).astype(np.uint8)
    for i in range(5):
        assert guard.update({"scene": scene + i, "wrist": a}, i * 0.1) is None
    for i in range(5, 11):  # new image: count starts again, 5 repeats are not enough
        assert guard.update({"scene": scene + i, "wrist": b}, i * 0.1) is None
    assert "wrist camera frozen" in guard.update({"scene": scene + 11, "wrist": b}, 1.1)


def test_guard_keeps_a_copy_so_in_place_writes_are_not_mistaken_for_repeats():
    guard = CameraGuard()
    buffer = np.zeros((48, 64, 3), dtype=np.uint8)
    scene = np.random.default_rng(3).integers(0, 255, (48, 64, 3)).astype(np.uint8)
    for i in range(20):
        buffer[...] = i  # a driver that reuses its frame buffer
        assert guard.update({"scene": scene + i, "wrist": buffer}, i * 0.1) is None


def test_one_same_view_frame_does_not_stop_but_two_in_a_row_do():
    rng = np.random.default_rng(4)
    scene = [rng.integers(0, 255, (48, 64, 3)).astype(np.uint8) for _ in range(4)]
    wrist = rng.integers(0, 255, (48, 64, 3)).astype(np.uint8)
    guard = CameraGuard()
    assert guard.update({"scene": scene[0], "wrist": scene[0].copy()}, 0.0) is None  # one broken USB frame
    assert guard.update({"scene": scene[1], "wrist": wrist}, 0.1) is None  # resets
    assert guard.update({"scene": scene[2], "wrist": scene[2].copy()}, 0.2) is None
    problem = guard.update({"scene": scene[3], "wrist": scene[3].copy()}, 0.3)
    assert problem == "wrist and scene camera show the same picture (similarity 1.00)"


def test_flat_images_do_not_count_as_the_same_view():
    guard = CameraGuard()
    for i in range(5):  # uniform images have zero variance: similarity 0, not a division by zero
        flat = np.full((48, 64, 3), 10 * i, dtype=np.uint8)
        assert guard.update({"scene": flat, "wrist": flat.copy()}, i * 0.1) is None


def test_camera_names_are_configurable():
    rng = np.random.default_rng(5)
    guard = CameraGuard(scene="front", wrist="hand")
    assert (
        guard.update(
            {
                "front": rng.integers(0, 255, (48, 64, 3)).astype(np.uint8),
                "hand": rng.integers(0, 255, (48, 64, 3)).astype(np.uint8),
            },
            0.0,
        )
        is None
    )
    same = rng.integers(0, 255, (48, 64, 3)).astype(np.uint8)
    guard.update({"front": same, "hand": same.copy()}, 0.1)
    assert "same picture" in guard.update({"front": same + 1, "hand": same + 1}, 0.2)


def test_stop_reason_names_the_problem_and_the_held_arm():
    reason = stop_reason("wrist camera frozen: same image for 0.50 s (12 repeats)")
    assert reason.startswith("camera guard: wrist camera frozen")
    assert "Arm holds its position" in reason
