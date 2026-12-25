"""Queens Kiss: knock the Black King over with the Queen, then toss it into the box (V3 twin).

Phase 1 vision policies (BC, SAC, residual SAC), phase 2 state-based residual SAC ("model 2"), the
real-arm runtime, the vision handover glue and the analysis tools. Ported from
marius788/BlackForestLabFluxAction3 (nexarm-f3a/rl/qk_*.py, vision/, tools/).

Package data lives in nexarm_rl/qk/assets (was nexarm-f3a/rl/ and nexarm-f3a/config/). Outputs go to
outputs/... and trained weights to $NEXARM_POLICY_DIR (default policies/), both relative to the current
directory: run commands from the repo root.
"""

import os
from pathlib import Path

QK_ASSETS = Path(__file__).resolve().parent / "assets"
QK_TASK_FILE = QK_ASSETS / "qk_task.json"  # was rl/qk_task.json
QK_TRACKS_FILE = QK_ASSETS / "qk_tracks.npz"  # was rl/qk_tracks.npz
QK_REAL_TOSSES = QK_ASSETS / "qk_real_tosses.json"  # was rl/qk_real_tosses.json
JOINT_LIMITS_QK = QK_ASSETS / "joint_limits_qk.json"  # was config/joint_limits_qk.json


def policy_dir() -> Path:
    """Trained weights (not in git): $NEXARM_POLICY_DIR, else policies/ below the current directory."""
    return Path(os.environ.get("NEXARM_POLICY_DIR") or "policies")
