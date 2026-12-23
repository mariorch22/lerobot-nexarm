# Cloud Training & Inference (`cloud/`)

Modular cloud stack for **FLUX 3 Action (F3A)** LoRA fine-tuning and remote inference for the NexArm.
**vast.ai**, **Google Colab**, and **Modal** share the same F3A setup pins (`setup_remote.sh`) and LoRA training recipe (`lora_common.py`), while `server.py` + `client.py` communicate over `/health` + `/predict`.

## Architecture

```mermaid
flowchart LR
    Core["Shared Core (lora_common + setup_remote)"]
    Vast["vast.ai (deploy.py)"]
    Colab["Colab (colab.py)"]
    ModalT["Modal Train (modal_train.py)"]
    ModalS["Modal Serve (modal_serve.py)"]
    Train["LoRA Training (HF Hub)"]
    Server["server.py (FastAPI)"]
    Client["client.py / replay_eval.py"]

    Core --> Vast
    Core --> Colab
    Core --> ModalT
    Core --> ModalS
    Vast --> Train
    Colab --> Train
    ModalT --> Train
    Vast -.->|"SSH tunnel"| Server
    ModalS -->|"HTTPS @modal.asgi_app"| Server
    Train -->|"adapter"| Server
    Client <-->|"HTTP / HTTPS (/health, /predict)"| Server
```

## Components

| File | Runs on | Role |
| --- | --- | --- |
| `lora_common.py` | Laptop / WSL | Shared F3A LoRA recipe (`batch 1` or `2`), HF dataset download + contract check, log curve table, `.env` loader |
| `setup_remote.sh` | GPU host | Idempotent setup at pinned LeRobot commit (`2f05d8f6...`), Torch 2.11 cu128, NATTEN, ~25 GB F3A weights |
| `deploy.py` | Windows / Linux | vast.ai orchestrator: rent/reuse RTX 5090, resumable SHA-256 uploads, SSH tunnel, LoRA training, `logs`/`curves`/`fetch`/`down` |
| `colab.py` | WSL / Linux / macOS | Google Colab CLI orchestrator (`google-colab-cli`): GPU fallback (`A100,G4`), single-exec LoRA training, HF Hub checkpoint/log upload, `curves`/`status`/`stop` |
| `modal_train.py` | Windows / Linux (Modal) | Serverless F3A LoRA training on Modal (`A100-80GB`/`H100`/`L40S`) with persistent `nexarm-lora-workspace` volume |
| `modal_serve.py` | Windows / Linux (Modal) | Serverless F3A (+ optional HF LoRA adapter) HTTPS inference via `@modal.asgi_app()`, auto-scaled to zero |
| `server.py` | GPU host / Modal | Stateless FastAPI `/health` and `/predict` (`Flux3Model`, `Pi05Model`, `--mock` / `--mock-sweep`), optional Bearer auth (`NEXARM_API_TOKEN`) |
| `client.py` | Laptop | 30 Hz control loop with `/health` auto-negotiation (`history`, `plan_steps`, resize), dry-run default, drift/jump/travel guards, `--auth-token` |
| `sim.py` | Laptop | MuJoCo NexArm stand-in for `client.py --sim` (uses external MJCF model under `third_party/`) |
| `replay_eval.py` | Laptop | Offline evaluation comparing model 32-step plans against recorded human actions (`model` vs `hold`) |
| `lab13.py` | Windows / Linux | Separate coursework ACT training script on vast.ai RTX 4090 (independent of F3A) |

## One-Time Setup

1. Copy `cloud/.env.example` to `cloud/.env` (gitignored) and set:
   - `HF_TOKEN` — read token with accepted access to `black-forest-labs/flux-3-action-so101` and `flux-3-action-base` (plus any private dataset).
   - `VASTAI_API_KEY` — required only for `deploy.py`.
   - `SSH_KEY_PATH` — optional for `deploy.py` (default `~/.ssh/id_ed25519`, no passphrase).
2. For **Google Colab**, install `google-colab-cli` in WSL Ubuntu / Linux / macOS:
   ```bash
   uv tool install --with keyrings.alt google-colab-cli
   # In headless WSL (no OS keyring), persist the OAuth token in a local file:
   echo 'export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring' >> ~/.bashrc
   export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
   colab usage
   ```

## Option A — LoRA Training on Google Colab (`colab.py`)

Run in **WSL Ubuntu** (`cd /mnt/c/Users/mario/robot/lerobot-nexarm`). Pulls datasets from the Hugging Face Hub, runs idempotent setup + training in a single `colab exec --timeout 0` job, and pushes `checkpoints/last/` plus the run log to a private Hugging Face model repo (`--output-repo`, default `<owner>/nexarm_lora_<run>`).

```bash
# 1. Quick 40-step probe (tries A100, falls back to G4)
python3 cloud/colab.py train \
  --dataset-repo Mario12355/nexarm_chess_v1 \
  --run chess_probe --steps 40

# 2. Inspect loss curve (downloads /content/logs/<run>.log)
python3 cloud/colab.py curves --run chess_probe

# 3. Full run with automatic session stop on exit (success or failure)
python3 cloud/colab.py train \
  --dataset-repo Mario12355/nexarm_chess_v1 \
  --run chess_v1 --stop-after

# Download the trained adapter locally from the Hub:
hf download Mario12355/nexarm_lora_chess_v1 --local-dir outputs/lora/chess_v1

# Check credits or stop manually:
python3 cloud/colab.py status
python3 cloud/colab.py stop
```

- **Resume across sessions:** pass `--resume` to restore `checkpoints/last/` from `--output-repo` if `/content/lerobot/outputs/<run>` does not exist on the VM.
- **GPU fallback:** `--gpu A100,G4` (default) tries each GPU in order; env vars like `COLAB_CLI_ASSIGN_RETRIES` pass through unchanged.
- **Token hygiene:** `HF_TOKEN` is uploaded as `/content/.hf_token`, deleted immediately after `export` in `job.sh` (and via bash `trap` / Python `colab rm` fallback), and never enters CLI args or cell text.

## Option B — Training & Inference on vast.ai (`deploy.py`)

Run from Windows PowerShell (`cd C:\Users\mario\robot\lerobot-nexarm`). Manages a single RTX 5090 instance identified by label `nexarm-f3a` (`--max-price` default `1.0 $/h`).

```powershell
# LoRA training (local dataset OR Hugging Face --dataset-repo; use --batch-size 1 on 32 GB)
uv run cloud/deploy.py train --dataset-repo Mario12355/nexarm_chess_v1 --run chess_v1 --batch-size 1
uv run cloud/deploy.py logs
uv run cloud/deploy.py curves --run chess_v1
uv run cloud/deploy.py fetch --run chess_v1

# Serve base checkpoint or a trained adapter behind local tunnel http://127.0.0.1:8000
uv run cloud/deploy.py up
uv run cloud/deploy.py up --adapter outputs/lora/chess_v1/pretrained_model
uv run cloud/deploy.py up --adapter-run chess_v1 --step 8000
uv run cloud/deploy.py up --adapter-remote /workspace/adapters/pretrained_model
uv run cloud/deploy.py up --adapter-repo Mario12355/nexarm_lora_chess_v1 --adapter-subdir pretrained_model

# Status & billing control (Ctrl+C only closes the tunnel!)
uv run cloud/deploy.py status
uv run cloud/deploy.py down            # stop compute billing (disk remains)
uv run cloud/deploy.py down --destroy  # delete instance and disk
```

- Training and serving never run at the same time (mutually guarded via `tmux` sessions `train` and `f3a`).
- Uploads resume automatically at the last remote byte and verify SHA-256 before extraction. If Windows OpenSSH drops uploads, set `$env:NEXARM_SSH_PATH = 'C:\Program Files\Git\usr\bin\ssh.exe'`.

## Option C — Training & HTTPS Serving on Modal (`modal_train.py` & `modal_serve.py`)

Both scripts reuse the shared persistent Modal Volume `nexarm-lora-workspace` so the ~25 GB F3A base weights are downloaded only once. Swapping `NEXARM_ADAPTER_REPO` or `NEXARM_API_TOKEN` updates Modal Secrets only and does **not** rebuild the container image.

```powershell
# One-time setup:
uv tool install modal && modal setup

# LoRA training on Modal:
modal deploy cloud/modal_train.py
modal run cloud/modal_train.py --dataset-repo Mario12355/nexarm_queenskiss_v1_so101 --run qk_modal --steps 5000

# Serve F3A base or an HF LoRA adapter over direct HTTPS (no SSH tunnel needed):
$env:NEXARM_ADAPTER_REPO = "Mario12355/nexarm_lora_chess_v2_so101_5k"
$env:NEXARM_API_TOKEN = "<your-secret-token>"   # optional Bearer auth (or put in cloud/.env)
modal deploy cloud/modal_serve.py

# Point the exact same client.py at the Modal URL (--auth-token or $env:NEXARM_API_TOKEN):
uv run python cloud/client.py `
  --url https://<workspace>--nexarm-serve-flux3server-web.modal.run `
  --config examples/nexarm/inference.yaml `
  --so101-mapping calib/nexarm_to_so101.json `
  --task "move the white pawn from e2 to e4"

# Stop billing / check logs:
modal app logs nexarm-serve
modal app stop nexarm-serve
```

## Running the Client & Offline Eval

All clients connect to `--url` (default `http://127.0.0.1:8000`, e.g. SSH tunnel to vast.ai/Uni-GPU or direct HTTPS `https://...modal.run`). `client.py` reads `GET /health` to auto-negotiate `history`, `plan_steps`, and image resizing (`256x256` for FLUX 3 Action vs native resolution for Pi0.5) unless overridden on the CLI. Pass `--auth-token` (or set `NEXARM_API_TOKEN`) for Bearer-protected HTTPS endpoints.

```powershell
# 1. End-to-end tunnel check without hardware
uv run python cloud/client.py --task "move the white pawn from e2 to e4" --fake-robot

# 2. Offline replay evaluation on held-out episodes
uv run python cloud/replay_eval.py --dataset outputs/datasets/nexarm_f3a_stack_boxes_v1 --episodes 14 15 16 17

# 3. MuJoCo simulation
uv run --with mujoco python cloud/client.py --task "put the small box on top of the big box" `
  --sim third_party/khanhthanhdev-lerobot-nexarm/sim/description/mjcf/scene.xml `
  --video outputs/sim.mp4 --execute

# 4. Real NexArm follower (dry-run is default; add --execute only after safety checks)
uv run python cloud/client.py --task "move the white pawn from e2 to e4" --config examples/nexarm/inference.yaml
```

**Client safety defaults:** dry-run unless `--execute`, pre-execution state drift check, per-step jump guard (`--arm-jump 15`, `--gripper-jump 30`), optional `--max-arm-travel`, `--max-plans`, `--timeout 30`, and JSONL logging to `outputs/cloud_client.jsonl`.

## Local Tests (No GPU, No Cloud, No Hardware)

```powershell
uv run pytest tests/test_colab.py tests/test_cloud.py tests/test_cloud_client.py
uv run --with fastapi --with httpx pytest tests/test_cloud.py tests/test_cloud_client.py
```
