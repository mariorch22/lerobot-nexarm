"""FastAPI app with ``/health`` and ``/predict``. Stateless: every plan resets policy and processors."""

import hmac
import threading
import time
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
        return {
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

    return app
