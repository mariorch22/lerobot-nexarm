"""The RL policy server app: ``nexarm_server.app.create_app`` plus warmup plans and the Queens Kiss live page.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/server.py, warmup_request, create_app).

/health keeps every key of nexarm_server and adds the old server's ``warmup_s``, ``qk_live`` and
``joint_map`` (None: commands and states are in the robot frame), plus ``client_history`` (2 for the
RL / Queens Kiss models, read by ``nexarm_client.negotiation.resolve_policy_settings``).
/qk/live serves the live page of the three-stage pipeline, /qk/live/state its snapshots.
"""

from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from nexarm_server.app import create_app as create_server_app
from nexarm_server.schema import Frame, PredictRequest

from .models import QKPipelineModel

WARMUP_TASK = "move the white pawn two squares forward"
WARMUP_STATE = [-3.9, 21.6, -12.0, 61.7, -2.7, 36.4]  # a pose inside the chess training range
RL_WARMUP_TASK = "move the white pawn from e2 to e4"  # the rl policies only know these pawn tasks
QK_WARMUP_TASK = "Queens Kiss"
LIVE_PAGE = Path(__file__).resolve().with_name("qk_live.html")


def warmup_request(task: str = WARMUP_TASK, n_frames: int = 8) -> PredictRequest:
    """A plan request with grey 256x256 images, shaped exactly like the client's real requests."""
    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), (128, 128, 128)).save(buffer, format="JPEG", quality=90)
    grey = base64.b64encode(buffer.getvalue()).decode()
    frame = Frame(image_scene=grey, image_wrist=grey, state=WARMUP_STATE, last_command=WARMUP_STATE)
    return PredictRequest(task=task, frames=[frame] * n_frames)


def create_app(
    load_model,
    warmup_runs: int = 2,
    warmup_task: str = WARMUP_TASK,
    joint_frame: str | None = None,
    *,
    api_token: str | None = None,
) -> FastAPI:
    """joint_frame: the mapping description reported by /health from the start (None = robot frame)."""
    warmup_s: list[float] = []

    def warmup(model) -> None:
        # /health says "warmup" and /predict answers 503 until the dummy plans are done.
        request = warmup_request(warmup_task, getattr(model, "n_obs_steps", 8))
        for run in range(warmup_runs):
            start = time.perf_counter()
            if isinstance(model, QKPipelineModel):
                model.predict(request, monitor=False)  # warmup plans stay off the live page
            else:
                model.predict(request)
            warmup_s.append(round(time.perf_counter() - start, 3))
            print(f"warmup plan {run + 1}/{warmup_runs}: {warmup_s[-1]:.2f} s", flush=True)

    def extra_health(model) -> dict:
        return {
            "warmup_s": warmup_s,
            "qk_live": "/qk/live" if isinstance(model, QKPipelineModel) else None,
            # Frames nexarm_client should send per plan (it uses max(n_obs_steps, client_history)).
            # The stateful RL / Queens Kiss models report n_obs_steps = 1 for the warmup but restart
            # their episode on every single-frame request, so they ask for two. None: no hint.
            "client_history": getattr(model, "client_history", None) if model else None,
            # None: commands and states are in the robot frame; otherwise the mapping in use.
            # Known before the model has loaded, so a client asking early gets the right frame.
            "joint_map": joint_frame
            if joint_frame is not None
            else (getattr(model, "joint_map_source", None) if model else None),
        }

    def live_routes(app: FastAPI, server_state) -> None:
        @app.get("/qk/live", include_in_schema=False)
        def qk_live_page():
            if not LIVE_PAGE.is_file():
                raise HTTPException(404, "Queens Kiss live view unavailable")
            return FileResponse(LIVE_PAGE, media_type="text/html", headers={"Cache-Control": "no-store"})

        @app.get("/qk/live/state", include_in_schema=False)
        async def qk_live_state(
            camera: Literal["auto", "scene", "wrist", "measurement"] = "auto",
            frame_id: str = "",
            after: str = "",
        ):
            state = server_state()
            status, model = state["status"], state["model"]
            if status != "ready":
                data = {"status": status, "reason": state["error"]}
            elif isinstance(model, QKPipelineModel):
                # Keep waiting viewers out of FastAPI's worker pool used for /predict.
                data = await asyncio.to_thread(model.live.read, camera, frame_id, after)
            else:
                data = {"status": "unavailable"}
            return JSONResponse(data, headers={"Cache-Control": "no-store"})

    return create_server_app(
        load_model,
        api_token=api_token,
        warmup=warmup,
        extra_health=extra_health,
        extra_routes=live_routes,
    )
