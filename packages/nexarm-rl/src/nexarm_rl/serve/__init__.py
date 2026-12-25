"""Serve the trained RL policies through the nexarm_server app (was nexarm-f3a/cloud/server.py --rl-policy,
--qk-policy and the Queens Kiss pipeline mode, plus cloud/qk_live.py).

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/server.py, cloud/qk_live.py).

    uv run python -m nexarm_rl.serve --rl-policy outputs/rl/sac/residual_seed0/policy.pt

nexarm_server stays free of rl imports: this package builds its app with
``nexarm_server.app.create_app`` and the ``warmup`` / ``extra_health`` / ``extra_routes`` hooks.
"""

from .app import QK_WARMUP_TASK, RL_WARMUP_TASK, WARMUP_STATE, WARMUP_TASK, create_app, warmup_request
from .cli import main
from .models import QKPipelineModel, QKVisionModel, RLStateModel, decode_image_uint8

__all__ = [
    "QK_WARMUP_TASK",
    "RL_WARMUP_TASK",
    "WARMUP_STATE",
    "WARMUP_TASK",
    "QKPipelineModel",
    "QKVisionModel",
    "RLStateModel",
    "create_app",
    "decode_image_uint8",
    "main",
    "warmup_request",
]
