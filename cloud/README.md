# Cloud Training & Inference (`cloud/`)

Modular cloud stack for **FLUX 3 Action (F3A)** LoRA fine-tuning and remote inference for the NexArm.
Both **vast.ai** and **Google Colab** share the same provisioning script (`setup_remote.sh`), LoRA training recipe, Hugging Face dataset downloader, and log parser (`lora_common.py`).

## Architecture

```mermaid
flowchart LR
    Core["Shared Core (lora_common + setup_remote)"]
    Vast["vast.ai (deploy.py)"]
    Colab["Colab (colab.py)"]
    Train["LoRA Training"]
    Server["server.py (:8000)"]
    Client["client.py / replay_eval.py"]

    Core --> Vast
    Core --> Colab
    Vast --> Train
    Colab --> Train
    Vast -.->|"SSH tunnel"| Server
    Train -->|"adapter"| Server
    Client <-->|"HTTP /predict"| Server
```

## Components

| File | Runs on | Role |
| --- | --- | --- |
| `lora_common.py` | Laptop / WSL | Shared F3A LoRA recipe (`batch 1` or `2`), HF dataset download + contract check, log curve table, `.env` loader |
| `setup_remote.sh` | GPU host | Idempotent setup at pinned LeRobot commit (`2f05d8f6...`), Torch 2.11 cu128, NATTEN, ~25 GB F3A weights |
| `deploy.py` | Windows / Linux | vast.ai orchestrator: rent/reuse RTX 5090, resumable SHA-256 uploads, SSH tunnel, LoRA training, `logs`/`curves`/`fetch`/`down` |
| `colab.py` | WSL / Linux / macOS | Google Colab CLI orchestrator (`google-colab-cli`): GPU fallback (`A100,G4`), single-exec LoRA training, HF Hub checkpoint/log upload, `curves`/`status`/`stop` |
| `server.py` | GPU host | Stateless FastAPI `/health` and `/predict` (`127.0.0.1:8000`), optional PEFT LoRA adapter, `--mock` / `--mock-sweep` |
| `client.py` | Laptop | 30 Hz control loop with 8-tick history, dry-run default, drift/jump/travel safety guards, real follower, `--sim`, or `--fake-robot` |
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

## Running the Client & Offline Eval

All clients connect to `http://127.0.0.1:8000` (real server behind tunnel, or local mock `uv run cloud/server.py --mock`).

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
