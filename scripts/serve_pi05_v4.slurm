#!/usr/bin/env bash
#SBATCH --job-name=serve_pi05_v4
#SBATCH --gres=gpu:l20:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/data/raachmario/outputs/%x_%j.log

# Serve the Pi0.5 full fine-tune v4 (Mario12355/nexarm_pi05_queenskiss_base_vision_v4, step 18000)
# offline on the Uni-Server (10.14.17.180) for live evaluation at the NexArm.
#
# Full L20 on purpose: the model needs only ~9 GB, but a shared half card (--gres=shard:1) also
# shares compute with another job, which makes /predict latency unpredictable during live runs.
# For a quick trial without live timing, a half card is enough:  sbatch --gres=shard:1 ...
#
# Mapping: the training dataset nexarm_queenskiss_clean108_so101 uses calib/nexarm_to_so101.json
# (k=1.0), NOT nexarm_to_so101_v2.json. The client must pass the same file; /health exposes its SHA-256.
#
# Server files (no git checkout on the cluster; huggingface.co is blocked there):
#   ssh raachmario@10.14.17.180 "mkdir -p /data/raachmario/nexarm_serve/cloud /data/raachmario/nexarm_serve/calib"
#   scp cloud/server.py raachmario@10.14.17.180:/data/raachmario/nexarm_serve/cloud/
#   scp calib/nexarm_to_so101.json raachmario@10.14.17.180:/data/raachmario/nexarm_serve/calib/
#   scp scripts/serve_pi05_v4.slurm raachmario@10.14.17.180:/data/raachmario/nexarm_serve/
#
# Submit, tunnel, stop:
#   sbatch /data/raachmario/nexarm_serve/serve_pi05_v4.slurm
#   ssh -N -L 8000:127.0.0.1:8000 raachmario@10.14.17.180      (on the laptop)
#   scancel <JOBID>
#
# The client's --eval-preset expects exactly 32 commands per plan, so keep N_ACTION_STEPS=32
# unless you run the client without the preset and with a matching --plan-steps.

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME=/data/raachmario/cache/hf
export TORCH_HOME=/data/raachmario/cache/torch
export TMPDIR=/data/raachmario/tmp
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

REPO_DIR="${REPO_DIR:-/data/raachmario/nexarm_serve}"
VENV_PYTHON="${VENV_PYTHON:-/data/raachmario/lerobot/.venv/bin/python}"
CHECKPOINT="${CHECKPOINT:-/data/raachmario/outputs/pi05_queenskiss_base_vision_v4/checkpoints/018000/pretrained_model}"
MAPPING_PATH="${MAPPING_PATH:-${REPO_DIR}/calib/nexarm_to_so101.json}"
N_ACTION_STEPS="${N_ACTION_STEPS:-32}"
PORT="${PORT:-8000}"

echo "=== serve_pi05_v4 preflight ==="
echo "host:           $(hostname)"
echo "server:         ${REPO_DIR}/cloud/server.py"
echo "python:         ${VENV_PYTHON}"
echo "checkpoint:     ${CHECKPOINT}"
echo "mapping_path:   ${MAPPING_PATH}"
echo "n_action_steps: ${N_ACTION_STEPS}"
echo "port:           ${PORT}"

command -v "${VENV_PYTHON}" >/dev/null 2>&1 || { echo "ERROR: python not found: ${VENV_PYTHON}" >&2; exit 1; }
[[ -f "${REPO_DIR}/cloud/server.py" ]] || { echo "ERROR: missing ${REPO_DIR}/cloud/server.py" >&2; exit 1; }
[[ -f "${CHECKPOINT}/model.safetensors" ]] || { echo "ERROR: missing ${CHECKPOINT}/model.safetensors" >&2; exit 1; }
[[ -f "${CHECKPOINT}/policy_preprocessor.json" ]] || { echo "ERROR: missing processors in ${CHECKPOINT}" >&2; exit 1; }
[[ -f "${MAPPING_PATH}" ]] || { echo "ERROR: missing MAPPING_PATH: ${MAPPING_PATH}" >&2; exit 1; }
if [[ -f "${CHECKPOINT}/adapter_config.json" ]]; then
    echo "WARNING: ${CHECKPOINT} is a LoRA adapter, not the v4 full fine-tune" >&2
fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true

exec "${VENV_PYTHON}" "${REPO_DIR}/cloud/server.py" \
    --pi05 "${CHECKPOINT}" \
    --n-action-steps "${N_ACTION_STEPS}" \
    --so101-mapping "${MAPPING_PATH}" \
    --port "${PORT}"
