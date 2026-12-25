"""Run FLUX 3 Action LoRA training on Modal (https://modal.com) instead of Colab.

Reuses the same remote job as the Colab backend (setup_remote.sh + recipes.job_script):
setup -> dataset download -> lerobot_train -> every new checkpoint synced to a private HF model repo.
LeRobot and its `.venv` are baked into the Modal image on fast local SSD, while the ~25 GB F3A
model weights live on a persistent Modal Volume mounted at `/vol` so only the first run downloads them.

One-time (and after edits to this file). Run from the repository root; Modal loads this file
standalone in the container, so it imports `nexarm_train` only locally:
    uv tool install modal && modal setup
    modal deploy packages/nexarm-train/src/nexarm_train/backends/modal_train.py

Train (spawns on the deployed app and returns immediately; safe to close terminal/laptop right away):
    modal run packages/nexarm-train/src/nexarm_train/backends/modal_train.py \
        --dataset-repo Mario12355/nexarm_queenskiss_v1_so101 --run queenskiss_v1_so101_10k --steps 10000 --max-hours 6

Options: --gpu (default A100-80GB; e.g. H100, H200, A100-40GB, L40S), --batch-size 1|2|4|8, --save-freq N,
--resume, --output-repo owner/name, --max-hours H (hard cost cap, default 10), --wait (block until finished).
Logs: `modal app logs nexarm-lora` (or https://modal.com/apps). Stop: `modal app stop nexarm-lora`.

`HF_TOKEN` comes from the repository-root `.env` or the environment and is passed as a Modal Secret.
"""

import os
import shutil
import subprocess
from pathlib import Path

import modal

APP_NAME = "nexarm-lora"
WORKSPACE = "/content"
VOL_MOUNT = "/vol"
TOKEN_REMOTE = f"{WORKSPACE}/.hf_token"
TIMEOUT_S = 24 * 60 * 60  # Modal maximum
LEROBOT_COMMIT = "2f05d8f64d62a865c368a9fdf0ba3d8423e28035"
POLICY_REVISION = "e2584b2698e3b88368854976e354af87ec9893c6"
ENCODER_REVISION = "62878e2925e59b7a89ec14463ce89932624c490d"
MARKER_NAME = f".setup_done_{LEROBOT_COMMIT}_{POLICY_REVISION}_{ENCODER_REVISION}"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("nexarm-lora-workspace", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "curl", "tmux", "procps")
    .pip_install("uv")
    .env({"PYTHONUNBUFFERED": "1", "GIT_LFS_SKIP_SMUDGE": "1"})
    .run_commands(
        "bash -euo pipefail -c '"
        "unset UV_SYSTEM_PYTHON; "
        f"mkdir -p {WORKSPACE}/lerobot && cd {WORKSPACE}/lerobot && "
        "git init -q && "
        f"git fetch --quiet --no-progress --depth 1 https://github.com/huggingface/lerobot.git {LEROBOT_COMMIT} && "
        "git checkout -q FETCH_HEAD && "
        "uv venv --python 3.12 && "
        "source .venv/bin/activate && "
        'uv pip install "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128 && '
        'uv pip install -e ".[training,flux3,peft,diffusion]" && '
        'uv pip install "natten==0.21.6+torch2110cu128" --find-links https://whl.natten.org/ && '
        "rm -rf /root/.cache/uv"
        "'"
    )
)

# Modal objects must be defined identically locally and in the container; only the token value
# is read locally (the container receives the real secret from Modal).
if modal.is_local():
    from nexarm_train import recipes as lora_common

    _hf_token = lora_common.hf_token()
else:
    _hf_token = ""
_secrets = [modal.Secret.from_dict({"HF_TOKEN": _hf_token})]


@app.function(image=image, gpu="A100-80GB", volumes={VOL_MOUNT: volume}, secrets=_secrets, timeout=TIMEOUT_S)
def train(run: str, setup_bytes: bytes, runner_bytes: bytes) -> int:
    ws = Path(WORKSPACE)
    (ws / "logs").mkdir(parents=True, exist_ok=True)
    vol_models = Path(VOL_MOUNT) / "lerobot" / "models"
    vol_models.mkdir(parents=True, exist_ok=True)
    local_models = ws / "lerobot" / "models"
    if local_models.is_symlink() or local_models.is_file():
        local_models.unlink()
    elif local_models.is_dir():
        shutil.rmtree(local_models)
    local_models.symlink_to(vol_models)

    vol_marker = Path(VOL_MOUNT) / MARKER_NAME
    local_marker = ws / MARKER_NAME
    models_ready = (
        vol_marker.is_file()
        and (vol_models / "flux-3-action-so101" / "config.json").is_file()
        and (
            (vol_models / "flux-3-action-so101" / "model.safetensors").is_file()
            or (vol_models / "flux-3-action-so101" / "model.safetensors.index.json").is_file()
        )
        and (vol_models / "flux-3-action-base" / "video_vae.safetensors").is_file()
        and (vol_models / "flux-3-action-base" / "text_encoder").is_dir()
    )
    if models_ready:
        local_marker.touch()

    token_path = Path(TOKEN_REMOTE)
    token_path.write_text(os.environ["HF_TOKEN"].strip() + "\n", encoding="utf-8")
    token_path.chmod(0o600)
    (ws / "setup_remote.sh").write_bytes(setup_bytes)
    runner = ws / f"runner_{run}.sh"
    runner.write_bytes(runner_bytes)
    log_file = ws / "logs" / f"{run}.log"
    try:
        # Stream to Modal logs and keep the log file the job uploads to the Hub.
        rc = subprocess.run(
            ["bash", "-c", f'set -o pipefail; bash "{runner}" 2>&1 | tee -a "{log_file}"'],
            check=False,
        ).returncode
    finally:
        token_path.unlink(missing_ok=True)
        if local_marker.is_file() and not vol_marker.is_file():
            vol_marker.touch()
            volume.commit()
    print(f"NEXARM_EXIT_CODE={rc}", flush=True)
    return rc


@app.local_entrypoint()
def main(
    dataset_repo: str,
    run: str = "nexarm_lora",
    steps: int = 0,
    save_freq: int = 0,
    batch_size: int = 2,
    resume: bool = False,
    output_repo: str = "",
    gpu: str = "A100-80GB",
    max_hours: float = 10.0,
    wait: bool = False,
):
    lora_common.validate_name(run, "run")
    lora_common.validate_repo_id(dataset_repo)
    expected_marker = lora_common.setup_marker_path(WORKSPACE)
    if expected_marker != f"{WORKSPACE}/{MARKER_NAME}":
        lora_common.fail(
            f"modal_train.py pins out of sync with setup_remote.sh "
            f"(expected {expected_marker}, got {WORKSPACE}/{MARKER_NAME})"
        )
    out_repo = (
        lora_common.validate_repo_id(output_repo)
        if output_repo
        else lora_common.default_output_repo(dataset_repo, run)
    )
    setup_bytes = lora_common.SETUP_SCRIPT.read_bytes().replace(b"\r\n", b"\n")
    runner_bytes = lora_common.job_script(
        dataset_repo=dataset_repo,
        output_repo=out_repo,
        run=run,
        steps=steps or None,
        resume=resume,
        batch_size=batch_size,
        save_freq=save_freq or None,
        workspace=WORKSPACE,
        token_file=TOKEN_REMOTE,
    ).encode("utf-8")

    print(
        f"Spawning LoRA job '{run}' on deployed Modal app '{APP_NAME}' ({gpu}) -> {out_repo} ...", flush=True
    )
    # Hard cost cap: Modal kills the container after max_hours; checkpoints are already on the Hub.
    timeout_s = int(min(max(max_hours, 0.25) * 3600, TIMEOUT_S))
    print(f"Hard time limit: {timeout_s / 3600:.1f} h (--max-hours)", flush=True)
    try:
        fn = modal.Function.from_name(APP_NAME, "train").with_options(gpu=gpu, timeout=timeout_s)
        call = fn.spawn(run, setup_bytes, runner_bytes)
    except modal.exception.NotFoundError:
        lora_common.fail(
            f"deployed Modal app '{APP_NAME}' not found. Deploy it once first:\n"
            "  modal deploy packages/nexarm-train/src/nexarm_train/backends/modal_train.py"
        )
    print(f"Job spawned on Modal (call: {call.object_id}). Safe to close terminal/laptop now.", flush=True)
    print(f"Logs:     modal app logs {APP_NAME}", flush=True)
    print(f"Stop:     modal app stop {APP_NAME}", flush=True)
    print(f"Download: hf download {out_repo} --local-dir outputs/lora/{run}", flush=True)
    if wait:
        rc = call.get()
        if rc != 0:
            lora_common.fail(f"training job '{run}' exited with code {rc}")
        print(f"\nJob '{run}' completed.", flush=True)
