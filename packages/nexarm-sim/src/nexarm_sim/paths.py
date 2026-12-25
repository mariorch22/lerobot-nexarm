"""Where the simulator finds its data: package assets, the external arm model and repo-relative files.

Package data (chess scene XMLs, camera profiles, V3 measurements) ships inside ``nexarm_sim/assets``.
The NexArm arm model is not part of this repo: clone https://github.com/khanhthanhdev/lerobot-nexarm
into ``third_party/khanhthanhdev-lerobot-nexarm`` (with ``git lfs pull --include "sim/assets/**"``) or
point the environment variable ``NEXARM_ARM_MODEL`` at that clone. Repo files (configs/,
calibration/, third_party/) are resolved against the workspace root found by ``repo_root()``, so commands
work from any subfolder of the repo; outputs stay relative to the current directory.
"""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
CHESS_DIR = ASSETS_DIR / "chess"  # was Schach/ next to nexarm-f3a
CHESS_SCENE = CHESS_DIR / "chess_scene.xml"
CAMERA_CONFIG = ASSETS_DIR / "sim_camera.json"
CAMERA_DETAIL_CONFIG = ASSETS_DIR / "sim_camera_detail.json"
MEASUREMENTS = ASSETS_DIR / "measurements.toml"
V2_CAMERA_POINTS = ASSETS_DIR / "v2_camera_points.json"

ARM_MODEL_ENV = "NEXARM_ARM_MODEL"
REPO_ROOT_ENV = "NEXARM_REPO_ROOT"


def _is_workspace_root(path: Path) -> bool:
    pyproject = path / "pyproject.toml"
    try:
        return pyproject.is_file() and "[tool.uv.workspace]" in pyproject.read_text(encoding="utf-8")
    except OSError:
        return False


def repo_root() -> Path:
    """The lerobot-nexarm workspace root.

    $NEXARM_REPO_ROOT if set, else the first parent of the current directory (or of this package, for
    the editable install) whose pyproject.toml declares the uv workspace, else the current directory.
    The old nexarm-f3a code used absolute paths here; a silent fallback to the cwd would make the sim
    run without the follower calibration whenever a command starts outside the repo root.
    """
    env = os.environ.get(REPO_ROOT_ENV)
    if env:
        return Path(env).resolve()
    for start in (Path.cwd().resolve(), PACKAGE_DIR):
        for candidate in (start, *start.parents):
            if _is_workspace_root(candidate):
                return candidate
    return Path.cwd().resolve()


DEFAULT_ARM_MODEL = repo_root() / "third_party" / "khanhthanhdev-lerobot-nexarm"

# Repo files, absolute (resolved against the workspace root).
INFERENCE_CONFIG = repo_root() / "configs" / "inference.yaml"
FOLLOWER_CALIBRATION = repo_root() / "calibration" / "follower" / "follower.json"
OUTPUTS_DIR = Path("outputs")


def arm_model_dir() -> Path:
    """Root of the external arm model clone: $NEXARM_ARM_MODEL, else third_party/... in the repo root."""
    return Path(os.environ.get(ARM_MODEL_ENV) or DEFAULT_ARM_MODEL).resolve()


def mjcf_dir() -> Path:
    """MJCF folder of the arm model (holds nexarm.xml, workcell.xml and scene.xml)."""
    return arm_model_dir() / "sim" / "description" / "mjcf"


def arm_scene() -> Path:
    """The arm model's plain scene.xml (no chessboard)."""
    return mjcf_dir() / "scene.xml"


def inference_config() -> Path:
    """configs/inference.yaml of the repo."""
    return INFERENCE_CONFIG.resolve()


def follower_calibration() -> Path:
    """calibration/follower/follower.json of the repo."""
    return FOLLOWER_CALIBRATION.resolve()
