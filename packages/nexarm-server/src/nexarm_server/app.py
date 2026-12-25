"""FastAPI app with ``/health`` and ``/predict``. Stateless: every plan resets policy and processors.

Optional extension points (all default to None, which keeps the plain server unchanged) let other
packages add to the app without this package importing them, e.g. ``nexarm_rl.serve``:

- ``warmup(model)`` runs once after loading while /health reports ``"warmup"``; /predict answers 503
  until it returns. An exception sets the status to ``"error"`` like a failed load.
- ``extra_health(model)`` returns extra keys for the /health answer (``model`` may be None); core keys win.
- ``extra_routes(app, server_state)`` registers more routes; ``server_state()`` returns a snapshot
  ``{"status", "model", "error"}`` of the server.
"""

import hmac
import threading
import time
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException

from nexarm_contract.mappings import mapping_sha256 as _mapping_sha256

from .schema import PredictRequest, PredictResponse


def _verify_bearer_token(authorization: str | None, expected_token: str) -> None:
    """Validate an ``Authorization: Bearer <token>`` header in constant time."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")
    provided = authorization[len("Bearer ") :].strip()
    if not hmac.compare_digest(provided, expected_token):
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")


def create_app(
    load_model,
    *,
    eager: bool = False,
    api_token: str | None = None,
    so101_mapping: Path | None = None,
    warmup: Callable[[object], None] | None = None,
    extra_health: Callable[[object | None], dict] | None = None,
    extra_routes: Callable[[FastAPI, Callable[[], dict]], None] | None = None,
) -> FastAPI:
    app = FastAPI(title="NexArm F3A inference")
    state = {"status": "loading", "model": None, "error": None}
    lock = threading.Lock()  # one GPU, one robot: one prediction at a time
    token = (api_token or "").strip() or None
    mapping_sha256 = _mapping_sha256(so101_mapping) if so101_mapping is not None else None
    mapping_path_str = str(so101_mapping) if so101_mapping is not None else None

    def load():
        try:
            state["model"] = load_model()
            if warmup is not None:
                state["status"] = "warmup"
                warmup(state["model"])
            state["status"] = "ready"
        except Exception as exc:
            state["status"], state["error"] = "error", f"{type(exc).__name__}: {exc}"
            raise

    if eager:
        load()
    else:
        # Load in the background so /health answers while the weights are loading (about 80 s).
        threading.Thread(target=load, daemon=True).start()

    @app.get("/health")
    def health():
        model = state["model"]
        core = {
            "status": state["status"],
            "model": model.name if model else None,
            "error": state["error"],
            "policy_type": getattr(model, "policy_type", None) if model else None,
            "n_obs_steps": getattr(model, "n_obs_steps", None) if model else None,
            "history_snapshots": getattr(model, "history_snapshots", None) if model else None,
            "image_indices": getattr(model, "image_indices", None) if model else None,
            "n_action_steps": getattr(model, "n_action_steps", None) if model else None,
            "adapter_repo": getattr(model, "adapter_repo", None) if model else None,
            "adapter_revision": getattr(model, "adapter_revision", None) if model else None,
            "adapter_path": getattr(model, "adapter_path", None) if model else None,
            "base_revision": getattr(model, "base_revision", None) if model else None,
            "merged_lora": getattr(model, "merged_lora", None) if model else None,
            "so101_mapping_sha256": mapping_sha256,
            "so101_mapping_path": mapping_path_str,
        }
        # Extensions may add keys but never override the core ones the client relies on.
        extra = extra_health(model) if extra_health is not None else {}
        return {**extra, **core}

    @app.post("/predict")
    def predict(
        request: PredictRequest,
        authorization: str | None = Header(default=None),
    ) -> PredictResponse:
        if token is not None:
            _verify_bearer_token(authorization, token)
        if state["status"] != "ready":
            raise HTTPException(503, f"model is {state['status']}")
        start = time.perf_counter()
        with lock:
            try:
                commands = state["model"].predict(request)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return PredictResponse(commands=commands, seconds=time.perf_counter() - start)

    if extra_routes is not None:

        def server_state() -> dict:
            return {"status": state["status"], "model": state["model"], "error": state["error"]}

        extra_routes(app, server_state)

    return app
