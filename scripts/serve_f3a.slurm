#!/usr/bin/env bash
#SBATCH --job-name=serve-f3a
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

# Serve FLUX 3 Action (+ optional LoRA adapter) offline on the Uni-Server (10.14.17.180, 8x L20 46 GB).
# Always request a FULL L20 (--gres=gpu:1), NOT --gres=shard:1 (~23 GB), because loading Qwen3-VL
# peaks around 25 GB VRAM even when --text-encoder-on-cpu is set afterwards.
#
# TODO (Uni-Server check): copy partition / account / module loads from ~/serve_pi05.slurm if needed.
#
# Offline weights (huggingface.co is blocked on the Uni-Cluster): download locally and copy with scp/pscp:
#   hf download black-forest-labs/flux-3-action-so101 \
#       --revision e2584b2698e3b88368854976e354af87ec9893c6 \
#       --local-dir ./models/flux-3-action-so101
#   hf download black-forest-labs/flux-3-action-base \
#       --revision 62878e2925e59b7a89ec14463ce89932624c490d \
#       --local-dir ./models/flux-3-action-base
#   hf download Mario12355/nexarm_lora_queenskiss_clean108_bs8_v1 \
#       --revision baseline-clean108-split-step8500 \
#       --include "pretrained_model/*" \
#       --local-dir ./adapters/queenskiss_clean108_step8500
#   scp -r ./models ./adapters raachmario@10.14.17.180:/data/raachmario/
#
# SSH tunnel from Windows laptop (direct if serving on 10.14.17.180, like ~/serve_pi05.slurm):
#   ssh -N -L 8000:127.0.0.1:8000 raachmario@10.14.17.180
#   (If routed to a separate compute node, add: -J raachmario@10.14.17.180 raachmario@<NODE>)
#
# Submit with optional overrides:
#   sbatch scripts/serve_f3a.slurm
#   TEXT_ENCODER_ON_CPU=1 MERGE_LORA=0 PORT=8000 sbatch scripts/serve_f3a.slurm
#   # For baseline clean108 checkpoint: override MAPPING_PATH to calib/nexarm_to_so101.json!
#   MAPPING_PATH=/data/raachmario/lerobot-nexarm/calib/nexarm_to_so101.json sbatch scripts/serve_f3a.slurm

set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

REPO_DIR="${REPO_DIR:-/data/raachmario/lerobot-nexarm}"
VENV_PYTHON="${VENV_PYTHON:-/data/raachmario/lerobot/.venv/bin/python}"
POLICY_DIR="${POLICY_DIR:-/data/raachmario/models/flux-3-action-so101}"
ENCODERS_DIR="${ENCODERS_DIR:-/data/raachmario/models/flux-3-action-base}"
ADAPTER_DIR="${ADAPTER_DIR:-/data/raachmario/adapters/queenskiss_clean108_step8500/pretrained_model}"
MAPPING_PATH="${MAPPING_PATH:-${REPO_DIR}/calib/nexarm_to_so101_v2.json}"
TEXT_ENCODER_ON_CPU="${TEXT_ENCODER_ON_CPU:-0}"
MERGE_LORA="${MERGE_LORA:-0}"
PORT="${PORT:-8000}"

echo "=== serve_f3a preflight ==="
echo "host:         $(hostname)"
echo "repo:         ${REPO_DIR}"
echo "python:       ${VENV_PYTHON}"
echo "policy_dir:   ${POLICY_DIR}"
echo "encoders_dir: ${ENCODERS_DIR}"
echo "adapter_dir:  ${ADAPTER_DIR:-<none>}"
echo "mapping_path: ${MAPPING_PATH}"
echo "port:         ${PORT}"
echo "te_on_cpu:    ${TEXT_ENCODER_ON_CPU}"
echo "merge_lora:   ${MERGE_LORA}"

command -v "${VENV_PYTHON}" >/dev/null 2>&1 || { echo "ERROR: python not found: ${VENV_PYTHON}" >&2; exit 1; }
[[ -f "${REPO_DIR}/cloud/server.py" ]] || { echo "ERROR: missing ${REPO_DIR}/cloud/server.py" >&2; exit 1; }
[[ -d "${POLICY_DIR}" ]] || { echo "ERROR: missing POLICY_DIR: ${POLICY_DIR}" >&2; exit 1; }
[[ -d "${ENCODERS_DIR}" ]] || { echo "ERROR: missing ENCODERS_DIR: ${ENCODERS_DIR}" >&2; exit 1; }
[[ -f "${ENCODERS_DIR}/video_vae.safetensors" ]] || { echo "ERROR: missing video_vae.safetensors in ${ENCODERS_DIR}" >&2; exit 1; }
[[ -d "${ENCODERS_DIR}/text_encoder" ]] || { echo "ERROR: missing text_encoder/ in ${ENCODERS_DIR}" >&2; exit 1; }
[[ -f "${MAPPING_PATH}" ]] || { echo "ERROR: missing MAPPING_PATH: ${MAPPING_PATH}" >&2; exit 1; }
if [[ -n "${ADAPTER_DIR}" && ! -d "${ADAPTER_DIR}" ]]; then
    echo "ERROR: missing ADAPTER_DIR: ${ADAPTER_DIR}" >&2
    exit 1
fi

"${VENV_PYTHON}" -c "import torch, natten, peft; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

CMD=(
    "${VENV_PYTHON}" "${REPO_DIR}/cloud/server.py"
    --policy-dir "${POLICY_DIR}"
    --encoders-dir "${ENCODERS_DIR}"
    --so101-mapping "${MAPPING_PATH}"
    --port "${PORT}"
)
if [[ -n "${ADAPTER_DIR}" ]]; then
    CMD+=(--adapter "${ADAPTER_DIR}")
fi
if [[ "${TEXT_ENCODER_ON_CPU}" == "1" ]]; then
    CMD+=(--text-encoder-on-cpu)
fi
if [[ "${MERGE_LORA}" == "1" ]]; then
    CMD+=(--merge-lora)
fi

echo "Starting: ${CMD[*]}"
exec "${CMD[@]}"
