# /// script
# requires-python = ">=3.12"
# dependencies = ["fastapi", "uvicorn", "pillow", "numpy"]
# ///
"""FLUX 3 Action & Pi0.5 inference server for the NexArm. Runs on the GPU instance.

    python server.py                      FLUX 3 Action (needs setup_remote.sh layout)
    python server.py --pi05 CKPT_DIR      Pi0.5 checkpoint (full, expert-only, or LoRA)
    uv run server.py --mock               no model: returns the measured state N times

The server only listens on 127.0.0.1:8000 and is reached through an SSH tunnel.
It keeps no state between requests: every plan resets the policy and both processors.
"""

import argparse
import base64
import hashlib
import hmac
import io
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

MODELS = Path(__file__).resolve().parent / "lerobot" / "models"
POLICY_DIR = MODELS / "flux-3-action-so101"
ENCODERS_DIR = MODELS / "flux-3-action-base"


class Frame(BaseModel):
    """One control tick. Arm joints in degrees, gripper 0..100, same order as the plugin."""

    # Base64 JPEG per camera. May be omitted on non-snapshot history frames when the
    # client sends only the indices reported by /health["image_indices"].
    image_scene: str | None = None  # fixed scene camera
    image_wrist: str | None = None  # wrist camera
    state: list[float] = Field(min_length=6, max_length=6)
    # Command that was sent to the arm right before this tick; None at episode start.
    last_command: list[float] | None = Field(default=None, min_length=6, max_length=6)


class PredictRequest(BaseModel):
    task: str
    # Oldest first, newest last. The checkpoint wants n_obs_steps (8) frames; if fewer
    # are sent (episode start), the oldest frame is repeated, like LeRobot's own runner does.
    frames: list[Frame] = Field(min_length=1)


class PredictResponse(BaseModel):
    commands: list[list[float]]  # n_action_steps (32) absolute commands, same units as state
    seconds: float


def decode_image(encoded: str) -> np.ndarray:
    """base64 JPEG -> float32 array (3, H, W) in [0, 1]. No resize; the model does that."""
    image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255


def snapshot_indices(history: int, snapshots: int) -> list[int]:
    """Return observation-frame indices consumed by FLUX 3 Action's ``pack_history_video``.

    Mirrors ``lerobot.policies.flux3.f3.packing.pack_history_video``:
    ``[history - 1]`` when ``snapshots == 1``, else evenly spaced rounded indices.
    """
    if history < 1:
        raise ValueError(f"history must be >= 1, got {history}")
    if snapshots < 1:
        raise ValueError(f"snapshots must be >= 1, got {snapshots}")
    if snapshots == 1:
        return [history - 1]
    return [round(j * (history - 1) / (snapshots - 1)) for j in range(snapshots)]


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


def _read_text_if_file(path: Path) -> str | None:
    try:
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            return value or None
    except OSError:
        return None
    return None


def _read_json_if_file(path: Path) -> dict | None:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _mapping_sha256(path: Path | None) -> str | None:
    """SHA-256 of a mapping JSON file with CRLF normalized to LF (matches sha256sum on Linux)."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"SO-101 mapping file not found: {p}")
    raw = p.read_bytes().replace(b"\r\n", b"\n")
    json.loads(raw.decode("utf-8"))  # fail fast on malformed JSON
    return hashlib.sha256(raw).hexdigest()


def _resolve_base_revision(policy_dir: Path | None) -> str | None:
    """Best-effort lookup of base model revision from marker files, config.json, or git."""
    if policy_dir is None:
        return None
    p = Path(policy_dir)
    for candidate in (p / ".hf_revision", p.parent / ".hf_revision"):
        if rev := _read_text_if_file(candidate):
            return rev
    if cfg := _read_json_if_file(p / "config.json"):
        for key in ("revision", "hf_revision", "commit_sha", "_commit_hash"):
            val = cfg.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    try:
        if (p / ".git").exists() or (p.parent / ".git").exists():
            out = subprocess.run(
                ["git", "-C", str(p), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _resolve_adapter_metadata(
    adapter: Path | None,
    *,
    adapter_repo: str | None = None,
    adapter_revision: str | None = None,
) -> dict[str, str | None]:
    """Best-effort lookup of adapter provenance from local marker and config files."""
    if adapter is None:
        return {"adapter_repo": None, "adapter_revision": None, "adapter_path": None}
    p = Path(adapter)
    repo = adapter_repo
    revision = adapter_revision
    search_dirs = (p, p.parent) if p.name == "pretrained_model" else (p,)
    for directory in search_dirs:
        if repo is None:
            repo = _read_text_if_file(directory / ".hf_repo")
        if revision is None:
            revision = _read_text_if_file(directory / ".hf_revision")
        if train_cfg := _read_json_if_file(directory / "train_config.json"):
            if repo is None:
                for key in ("repo_id", "adapter_repo", "hf_repo"):
                    val = train_cfg.get(key)
                    if isinstance(val, str) and val.strip():
                        repo = val.strip()
                        break
            if revision is None:
                for key in ("revision", "adapter_revision", "hf_revision", "commit_sha"):
                    val = train_cfg.get(key)
                    if isinstance(val, str) and val.strip():
                        revision = val.strip()
                        break
        if adapter_cfg := _read_json_if_file(directory / "adapter_config.json"):
            if repo is None:
                val = adapter_cfg.get("repo_id")
                if isinstance(val, str) and val.strip():
                    repo = val.strip()
            if revision is None:
                val = adapter_cfg.get("revision")
                if isinstance(val, str) and val.strip():
                    revision = val.strip()
    return {
        "adapter_repo": repo,
        "adapter_revision": revision,
        "adapter_path": str(p),
    }


def pad_frames(frames: list[Frame], n: int) -> list[Frame]:
    """Keep the newest n frames; repeat the oldest one at the front if there are fewer."""
    frames = frames[-n:]
    return [frames[0]] * (n - len(frames)) + frames


class MockModel:
    name = "mock"
    policy_type = "mock"
    n_obs_steps = 1
    history_snapshots = 1
    image_indices = [0]
    adapter_repo = None
    adapter_revision = None
    adapter_path = None
    base_revision = None
    merged_lora = False

    def __init__(self, n_action_steps: int = 32):
        self.n_action_steps = n_action_steps

    def predict(self, request: PredictRequest) -> list[list[float]]:
        return [list(request.frames[-1].state)] * self.n_action_steps


class SweepModel(MockModel):
    """Mock with a visible test motion for the simulated arm. Never use it with the real arm.

    It moves slowly from the measured state towards one of two poses and switches the
    pose every five seconds.
    """

    name = "mock sweep"
    poses = ([35.0, 10.0, 35.0, 70.0, 0.0, 100.0], [-35.0, -10.0, 10.0, 45.0, 0.0, 0.0])
    step = [0.5, 0.5, 0.5, 0.5, 0.5, 3.0]  # per tick: 15 degrees per second, gripper 90 per second

    def predict(self, request: PredictRequest) -> list[list[float]]:
        target = self.poses[int(time.monotonic() / 5) % 2]
        position = list(request.frames[-1].state)
        commands = []
        for _ in range(self.n_action_steps):
            position = [
                p + max(-s, min(s, t - p)) for p, t, s in zip(position, target, self.step, strict=True)
            ]
            commands.append(position)
        return commands


class Flux3Model:
    """The SO-101 checkpoint with its saved processors, loaded as in the LeRobot F3A docs."""

    def __init__(
        self,
        adapter: Path | None = None,
        text_encoder_on_cpu: bool = False,
        *,
        policy_dir: Path | None = None,
        encoders_dir: Path | None = None,
        label: str | None = None,
        merge_lora: bool = False,
    ):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.flux3 import Flux3Config, Flux3Policy

        p_dir = Path(policy_dir) if policy_dir is not None else POLICY_DIR
        e_dir = Path(encoders_dir) if encoders_dir is not None else ENCODERS_DIR
        self.torch = torch
        config = Flux3Config.from_pretrained(str(p_dir))
        config.device = "cuda"
        config.video_vae_id = str(e_dir / "video_vae.safetensors")
        config.text_encoder_id = str(e_dir / "text_encoder")
        self.policy = Flux3Policy.from_pretrained(str(p_dir), config=config).eval()
        self.merged_lora = False
        if adapter is not None:  # optional LoRA adapter trained on our own data
            from peft import PeftModel

            self.policy = PeftModel.from_pretrained(self.policy, str(adapter)).eval()
            if merge_lora:
                self.policy = self.policy.merge_and_unload().eval()
                self.merged_lora = True
        # An adapter directory carries its own saved processors; otherwise use the base ones.
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config,
            pretrained_path=str(adapter or p_dir),
            preprocessor_overrides={"device_processor": {"device": "cuda"}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        if text_encoder_on_cpu:  # saves about 8 GiB of VRAM
            self.policy.frozen.text_encoder.cpu()
        gpu_name = torch.cuda.get_device_name(0)
        if label:
            effective_label = label
        elif adapter is not None:
            adapter_path = Path(adapter)
            if adapter_path.name == "pretrained_model" and adapter_path.parent.name:
                effective_label = adapter_path.parent.name
            else:
                effective_label = adapter_path.name
        else:
            effective_label = None
        self.name = f"{gpu_name} ({effective_label})" if effective_label else gpu_name
        self.policy_type = "flux3"
        self.n_obs_steps = config.n_obs_steps
        self.history_snapshots = int(getattr(config, "history_snapshots", config.n_obs_steps))
        self.image_indices = snapshot_indices(self.n_obs_steps, self.history_snapshots)
        self.n_action_steps = config.n_action_steps
        meta = _resolve_adapter_metadata(adapter)
        self.adapter_repo = meta["adapter_repo"]
        self.adapter_revision = meta["adapter_revision"]
        self.adapter_path = meta["adapter_path"]
        self.base_revision = _resolve_base_revision(p_dir)

    def predict(self, request: PredictRequest) -> list[list[float]]:
        torch = self.torch
        frames = pad_frames(request.frames, self.n_obs_steps)
        # History inputs need an explicit batch dimension: (1, T, ...).
        batch = {
            "observation.state": torch.tensor([f.state for f in frames])[None],
            # Anchor for integrating the predicted deltas into absolute commands.
            "observation.command_history": torch.tensor([f.last_command or f.state for f in frames])[None],
            "observation.images.scene": torch.from_numpy(
                reconstruct_image_stack(frames, "image_scene", self.image_indices)
            )[None],
            "observation.images.wrist": torch.from_numpy(
                reconstruct_image_stack(frames, "image_wrist", self.image_indices)
            )[None],
            "task": [request.task],
        }
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.preprocessor(batch))  # normalized, (1, 42, 6)
            commands = self.postprocessor(chunk)  # absolute degrees / gripper percent
        return commands[0, : self.n_action_steps].float().cpu().tolist()


class Pi05Model:
    """PI0.5 checkpoint (full/expert-only or PEFT LoRA) with its saved processors."""

    policy_type = "pi05"

    def __init__(
        self,
        checkpoint: Path,
        n_action_steps: int | None = None,
        base_model: Path | None = None,
    ):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05 import PI05Config, PI05Policy

        self.torch = torch
        checkpoint = Path(checkpoint)
        config = PI05Config.from_pretrained(str(checkpoint))
        config.device = "cuda"
        if (checkpoint / "adapter_config.json").is_file():
            from peft import PeftModel

            base_path = str(base_model) if base_model is not None else str(config.pretrained_path)
            base_policy = PI05Policy.from_pretrained(base_path, config=config).eval()
            self.policy = PeftModel.from_pretrained(base_policy, str(checkpoint)).eval()
        else:
            self.policy = PI05Policy.from_pretrained(str(checkpoint), config=config).eval()

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": "cuda"}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.name = f"pi05 ({torch.cuda.get_device_name(0)})"
        self.n_obs_steps = config.n_obs_steps
        self.history_snapshots = 1
        self.image_indices = snapshot_indices(self.n_obs_steps, 1)
        steps = n_action_steps if n_action_steps is not None else min(32, config.n_action_steps)
        if not 1 <= steps <= config.chunk_size:
            raise ValueError(f"n_action_steps must be in 1..{config.chunk_size}, got {steps}")
        self.n_action_steps = steps
        is_adapter = (checkpoint / "adapter_config.json").is_file()
        meta = _resolve_adapter_metadata(checkpoint if is_adapter else None)
        self.adapter_repo = meta["adapter_repo"]
        self.adapter_revision = meta["adapter_revision"]
        self.adapter_path = meta["adapter_path"] if is_adapter else str(checkpoint)
        base_rev_dir = base_model if base_model is not None else (checkpoint if not is_adapter else None)
        self.base_revision = _resolve_base_revision(base_rev_dir)
        self.merged_lora = False

    def predict(self, request: PredictRequest) -> list[list[float]]:
        torch = self.torch
        frame = request.frames[-1]
        if frame.image_scene is None or frame.image_wrist is None:
            raise ValueError("missing image_scene or image_wrist on newest frame")
        # Unbatched single tick; PI05's preprocessor starts with to_batch_processor.
        batch = {
            "observation.state": torch.tensor(frame.state, dtype=torch.float32),
            "observation.images.scene": torch.from_numpy(decode_image(frame.image_scene)),
            "observation.images.wrist": torch.from_numpy(decode_image(frame.image_wrist)),
            "task": request.task,
        }
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.preprocessor(batch))  # (1, chunk_size, 6)
            commands = self.postprocessor(chunk)
        return commands[0, : self.n_action_steps].float().cpu().tolist()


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
    mapping_sha256 = _mapping_sha256(so101_mapping)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="no model, repeat the state 32 times")
    parser.add_argument(
        "--mock-sweep", action="store_true", help="no model, slow test motion (simulation only!)"
    )
    parser.add_argument("--adapter", type=Path, help="LoRA adapter directory (optional)")
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=None,
        help="base flux-3-action-so101 directory override (for offline Uni-Server paths)",
    )
    parser.add_argument(
        "--encoders-dir",
        type=Path,
        default=None,
        help="base flux-3-action-base directory override (for offline Uni-Server paths)",
    )
    parser.add_argument("--text-encoder-on-cpu", action="store_true")
    parser.add_argument(
        "--merge-lora",
        action="store_true",
        default=False,
        help="merge LoRA adapter into base weights via merge_and_unload() (opt-in; verify parity first)",
    )
    parser.add_argument(
        "--pi05", type=Path, help="PI0.5 pretrained_model directory (serves Pi0.5 instead of FLUX 3 Action)"
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        help="with --pi05 LoRA adapter: optional base pi05_base directory override",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="commands returned per /predict call (default 32)",
    )
    parser.add_argument(
        "--so101-mapping",
        type=Path,
        default=None,
        help="expected SO-101 mapping JSON whose SHA-256 is exposed in /health['so101_mapping_sha256']",
    )
    parser.add_argument(
        "--api-token",
        default=None,
        help="optional Bearer token required on /predict (default: NEXARM_API_TOKEN env var)",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    if args.mock or args.mock_sweep:
        steps = args.n_action_steps if args.n_action_steps is not None else 32
        cls = SweepModel if args.mock_sweep else MockModel

        def load_model():
            return cls(steps)

    elif args.pi05 is not None:

        def load_model():
            return Pi05Model(args.pi05, args.n_action_steps, args.base_model)

    else:

        def load_model():
            return Flux3Model(
                args.adapter,
                args.text_encoder_on_cpu,
                policy_dir=args.policy_dir,
                encoders_dir=args.encoders_dir,
                merge_lora=args.merge_lora,
            )

    api_token = args.api_token if args.api_token is not None else os.environ.get("NEXARM_API_TOKEN")
    uvicorn.run(
        create_app(load_model, api_token=api_token, so101_mapping=args.so101_mapping),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
