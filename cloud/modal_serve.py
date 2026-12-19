"""Serve FLUX 3 Action (base or LoRA fine-tune) on Modal over HTTPS (`@modal.asgi_app()`).

Reuses `cloud/server.py` (`Flux3Model` + `create_app`) and shares the persistent Modal Volume
`nexarm-lora-workspace` with `cloud/modal_train.py` so the ~25 GB F3A base weights are downloaded
only once. LeRobot, PyTorch, NATTEN and FastAPI are baked into the Modal image.

One-time setup:
    uv tool install modal && modal setup

Deploy (base checkpoint or a Hugging Face LoRA adapter; swap adapter without rebuilding image):
    $env:NEXARM_ADAPTER_REPO = "Mario12355/nexarm_lora_chess_v2_so101_5k"
    $env:NEXARM_API_TOKEN = "<optional-bearer-token>"
    modal deploy cloud/modal_serve.py

Run the exact same laptop client without an SSH tunnel (`/health` auto-negotiates F3A params):
    uv run python cloud/client.py `
      --url https://<workspace>--nexarm-serve-flux3server-web.modal.run `
      --config examples/nexarm/inference.yaml `
      --so101-mapping calib/nexarm_to_so101.json `
      --task "move the white pawn from e2 to e4"

Configuration env vars (read at deploy time; `HF_TOKEN` also read from `cloud/.env`):
    NEXARM_ADAPTER_REPO         Optional HF model repo id (empty serves base F3A SO-101)
    NEXARM_ADAPTER_SUBDIR       Subdirectory inside adapter repo (default: pretrained_model; '' for root)
    NEXARM_ADAPTER_REVISION     Optional HF branch/tag/commit inside adapter repo
    NEXARM_GPU                  Modal GPU type (default: L40S; e.g. A100-40GB, A100-80GB, H100)
    NEXARM_SCALEDOWN_S          Idle seconds before scaling to zero (default: 300)
    NEXARM_TEXT_ENCODER_ON_CPU  Set 1 to keep text encoder on CPU (saves ~8 GiB VRAM)
    NEXARM_API_TOKEN            Optional Bearer token required by POST /predict (recommended)
    NEXARM_APP_NAME             Modal app name (default: nexarm-serve)

Logs & shutdown:
    modal app logs nexarm-serve
    modal app stop nexarm-serve
"""

import os
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import modal

DEFAULT_APP_NAME = "nexarm-serve"
DEFAULT_GPU = "L40S"
DEFAULT_SCALEDOWN_S = 300
STARTUP_TIMEOUT_S = 900
REQUEST_TIMEOUT_S = 120
VOLUME_NAME = "nexarm-lora-workspace"
HERE = Path(__file__).resolve().parent
WORKSPACE = "/content"
VOL_MOUNT = "/vol"
LEROBOT_COMMIT = "2f05d8f64d62a865c368a9fdf0ba3d8423e28035"
POLICY_REVISION = "e2584b2698e3b88368854976e354af87ec9893c6"
ENCODER_REVISION = "62878e2925e59b7a89ec14463ce89932624c490d"
MARKER_NAME = f".setup_done_{LEROBOT_COMMIT}_{POLICY_REVISION}_{ENCODER_REVISION}"
SAFE_REF_RE = re.compile(r"[\w./-]+")


def parse_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def parse_positive_int(value: str | None, default: int, name: str) -> int:
    raw = (value or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {name} must be a positive integer, got '{value}'") from exc
    if parsed < 1:
        raise SystemExit(f"ERROR: {name} must be >= 1, got {parsed}")
    return parsed


def load_deploy_config(
    env: Mapping[str, str],
    *,
    env_path: Path | None = None,
    setup_script: Path | None = None,
) -> dict[str, str | int]:
    """Validate deploy-time settings and confirm F3A pin alignment with setup_remote.sh."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import lora_common

    expected_marker = lora_common.setup_marker_path(WORKSPACE, setup_script or HERE / "setup_remote.sh")
    if expected_marker != f"{WORKSPACE}/{MARKER_NAME}":
        lora_common.fail(
            f"cloud/modal_serve.py pins out of sync with setup_remote.sh "
            f"(expected {expected_marker}, got {WORKSPACE}/{MARKER_NAME})"
        )

    if env_path is not None:
        lora_common.load_env_file(env_path)

    hf_token = (env.get("HF_TOKEN") or env.get("HF_ACCESS_TOKEN") or "").strip()
    if not hf_token:
        lora_common.fail("HF_TOKEN is missing; put it into cloud/.env or export HF_TOKEN")

    app_name = lora_common.validate_name(
        (env.get("NEXARM_APP_NAME") or DEFAULT_APP_NAME).strip() or DEFAULT_APP_NAME,
        "NEXARM_APP_NAME",
    )
    adapter_repo = (env.get("NEXARM_ADAPTER_REPO") or "").strip()
    if adapter_repo:
        adapter_repo = lora_common.validate_repo_id(adapter_repo)
    raw_subdir = env["NEXARM_ADAPTER_SUBDIR"] if "NEXARM_ADAPTER_SUBDIR" in env else None
    adapter_subdir = lora_common.validate_adapter_subdir(raw_subdir)
    adapter_revision = (env.get("NEXARM_ADAPTER_REVISION") or "").strip()
    if adapter_revision and (
        not SAFE_REF_RE.fullmatch(adapter_revision) or ".." in adapter_revision.split("/")
    ):
        lora_common.fail(f"invalid NEXARM_ADAPTER_REVISION: '{adapter_revision}'")

    gpu = (env.get("NEXARM_GPU") or DEFAULT_GPU).strip() or DEFAULT_GPU
    scaledown_s = parse_positive_int(
        env.get("NEXARM_SCALEDOWN_S"), DEFAULT_SCALEDOWN_S, "NEXARM_SCALEDOWN_S"
    )
    text_encoder_on_cpu = "1" if parse_bool(env.get("NEXARM_TEXT_ENCODER_ON_CPU")) else "0"
    api_token = (env.get("NEXARM_API_TOKEN") or "").strip()

    return {
        "app_name": app_name,
        "gpu": gpu,
        "scaledown_s": scaledown_s,
        "hf_token": hf_token,
        "adapter_repo": adapter_repo,
        "adapter_subdir": adapter_subdir,
        "adapter_revision": adapter_revision,
        "text_encoder_on_cpu": text_encoder_on_cpu,
        "api_token": api_token,
    }


def base_weights_ready(vol_models: Path, vol_marker: Path) -> bool:
    """Return True iff the pinned F3A SO-101 checkpoint and base encoders exist on the volume."""
    policy = vol_models / "flux-3-action-so101"
    encoders = vol_models / "flux-3-action-base"
    return (
        vol_marker.is_file()
        and (policy / "config.json").is_file()
        and ((policy / "model.safetensors").is_file() or (policy / "model.safetensors.index.json").is_file())
        and (encoders / "video_vae.safetensors").is_file()
        and (encoders / "text_encoder").is_dir()
    )


def _default_snapshot_download():
    from huggingface_hub import snapshot_download

    return snapshot_download


def ensure_base_weights(
    vol_models: Path,
    vol_marker: Path,
    token: str,
    *,
    download_fn: Callable[..., str] | None = None,
) -> bool:
    """Download pinned F3A base weights onto the persistent volume if absent.

    Returns True when files were downloaded (caller should commit the Modal volume).
    """
    if base_weights_ready(vol_models, vol_marker):
        return False

    download = download_fn or _default_snapshot_download()
    policy_dir = vol_models / "flux-3-action-so101"
    encoders_dir = vol_models / "flux-3-action-base"
    policy_dir.mkdir(parents=True, exist_ok=True)
    encoders_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading F3A SO-101 base weights onto Modal volume (first run only)...", flush=True)
    download(
        repo_id="black-forest-labs/flux-3-action-so101",
        repo_type="model",
        revision=POLICY_REVISION,
        local_dir=str(policy_dir),
        token=token,
    )
    download(
        repo_id="black-forest-labs/flux-3-action-base",
        repo_type="model",
        revision=ENCODER_REVISION,
        allow_patterns=["video_vae.safetensors", "text_encoder/*"],
        local_dir=str(encoders_dir),
        token=token,
    )
    vol_marker.touch()
    if not base_weights_ready(vol_models, vol_marker):
        raise RuntimeError(f"F3A base weights incomplete under {vol_models} after download")
    return True


def download_adapter(
    repo_id: str,
    subdir: str,
    revision: str,
    dest_root: Path,
    token: str,
    *,
    download_fn: Callable[..., str] | None = None,
) -> Path:
    """Download a Hugging Face LoRA adapter and validate that adapter_config.json is present."""
    download = download_fn or _default_snapshot_download()
    repo_dir = dest_root / repo_id.replace("/", "__")
    adapter_dir = repo_dir / subdir if subdir else repo_dir
    repo_dir.mkdir(parents=True, exist_ok=True)

    kwargs: dict[str, object] = {
        "repo_id": repo_id,
        "repo_type": "model",
        "local_dir": str(repo_dir),
        "token": token,
    }
    if subdir:
        kwargs["allow_patterns"] = [f"{subdir}/*"]
    if revision:
        kwargs["revision"] = revision
    download(**kwargs)

    if not (adapter_dir / "adapter_config.json").is_file():
        hint = (
            "set NEXARM_ADAPTER_SUBDIR='' if files sit at repo root"
            if subdir
            else "set NEXARM_ADAPTER_SUBDIR=pretrained_model if saved in a subfolder"
        )
        raise FileNotFoundError(
            f"Missing {adapter_dir / 'adapter_config.json'} after downloading {repo_id} ({hint})"
        )
    return adapter_dir


if modal.is_local():
    _cfg = load_deploy_config(os.environ, env_path=HERE / ".env")
    _app_name = str(_cfg["app_name"])
    _gpu = str(_cfg["gpu"])
    _scaledown_s = int(_cfg["scaledown_s"])
    _secret_dict = {
        "HF_TOKEN": str(_cfg["hf_token"]),
        "NEXARM_ADAPTER_REPO": str(_cfg["adapter_repo"]),
        "NEXARM_ADAPTER_SUBDIR": str(_cfg["adapter_subdir"]),
        "NEXARM_ADAPTER_REVISION": str(_cfg["adapter_revision"]),
        "NEXARM_TEXT_ENCODER_ON_CPU": str(_cfg["text_encoder_on_cpu"]),
        "NEXARM_API_TOKEN": str(_cfg["api_token"]),
    }
else:
    _app_name = DEFAULT_APP_NAME
    _gpu = DEFAULT_GPU
    _scaledown_s = DEFAULT_SCALEDOWN_S
    _secret_dict = {
        "HF_TOKEN": "",
        "NEXARM_ADAPTER_REPO": "",
        "NEXARM_ADAPTER_SUBDIR": "pretrained_model",
        "NEXARM_ADAPTER_REVISION": "",
        "NEXARM_TEXT_ENCODER_ON_CPU": "0",
        "NEXARM_API_TOKEN": "",
    }

app = modal.App(_app_name)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "curl")
    .pip_install("uv")
    .env({"PYTHONUNBUFFERED": "1", "GIT_LFS_SKIP_SMUDGE": "1"})
    .run_commands(
        "bash -euo pipefail -c '"
        f"mkdir -p {WORKSPACE}/lerobot && cd {WORKSPACE}/lerobot && "
        "git init -q && "
        f"git fetch --quiet --no-progress --depth 1 https://github.com/huggingface/lerobot.git {LEROBOT_COMMIT} && "
        "git checkout -q FETCH_HEAD && "
        "uv pip install --system \"torch==2.11.0\" \"torchvision==0.26.0\" --index-url https://download.pytorch.org/whl/cu128 && "
        "uv pip install --system -e \".[training,flux3,peft,diffusion]\" && "
        "uv pip install --system \"natten==0.21.6+torch2110cu128\" --find-links https://whl.natten.org/ && "
        "uv pip install --system \"fastapi[standard]\" uvicorn pillow && "
        "rm -rf /root/.cache/uv"
        "'"
    )
    .add_local_file(HERE / "server.py", remote_path=f"{WORKSPACE}/server.py")
)
_secrets = [modal.Secret.from_dict(_secret_dict)]


@app.cls(
    image=image,
    gpu=_gpu,
    volumes={VOL_MOUNT: volume},
    secrets=_secrets,
    scaledown_window=_scaledown_s,
    startup_timeout=STARTUP_TIMEOUT_S,
    timeout=REQUEST_TIMEOUT_S,
    max_containers=1,
)
class Flux3Server:
    @modal.enter()
    def load_model(self):
        hf_tok = os.environ.pop("HF_TOKEN", "").strip()
        vol_root = Path(VOL_MOUNT)
        vol_models = vol_root / "lerobot" / "models"
        vol_marker = vol_root / MARKER_NAME

        if ensure_base_weights(vol_models, vol_marker, hf_tok):
            volume.commit()

        adapter_repo = os.environ.get("NEXARM_ADAPTER_REPO", "").strip()
        if adapter_repo:
            subdir = os.environ.get("NEXARM_ADAPTER_SUBDIR", "pretrained_model")
            revision = os.environ.get("NEXARM_ADAPTER_REVISION", "").strip()
            adapter_dir = download_adapter(
                adapter_repo,
                subdir,
                revision,
                Path(WORKSPACE) / "adapters",
                hf_tok,
            )
            label = f"modal/{adapter_repo}"
        else:
            adapter_dir = None
            label = "modal/base"

        if WORKSPACE not in sys.path:
            sys.path.insert(0, WORKSPACE)
        import server

        self.model = server.Flux3Model(
            adapter=adapter_dir,
            text_encoder_on_cpu=parse_bool(os.environ.get("NEXARM_TEXT_ENCODER_ON_CPU")),
            policy_dir=vol_models / "flux-3-action-so101",
            encoders_dir=vol_models / "flux-3-action-base",
            label=label,
        )
        self._api_token = os.environ.get("NEXARM_API_TOKEN", "").strip() or None

    @modal.asgi_app()
    def web(self):
        if WORKSPACE not in sys.path:
            sys.path.insert(0, WORKSPACE)
        import server

        return server.create_app(lambda: self.model, eager=True, api_token=self._api_token)
