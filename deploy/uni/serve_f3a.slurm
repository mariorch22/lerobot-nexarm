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
# Server code (no git checkout on the cluster). From the repo root:
#   ssh raachmario@10.14.17.180 "mkdir -p /data/raachmario/nexarm_serve/packages"
#   scp -r packages/nexarm-contract packages/nexarm-server raachmario@10.14.17.180:/data/raachmario/nexarm_serve/packages/
#   scp deploy/uni/serve_f3a.slurm raachmario@10.14.17.180:/data/raachmario/nexarm_serve/
#
# SSH tunnel from Windows laptop (direct if serving on 10.14.17.180, like ~/serve_pi05.slurm):
#   ssh -N -L 8000:127.0.0.1:8000 raachmario@10.14.17.180
#   (If routed to a separate compute node, add: -J raachmario@10.14.17.180 raachmario@<NODE>)
#
# Submit with optional overrides:
#   sbatch /data/raachmario/nexarm_serve/serve_f3a.slurm
#   TEXT_ENCODER_ON_CPU=1 MERGE_LORA=0 PORT=8000 sbatch /data/raachmario/nexarm_serve/serve_f3a.slurm
#   # For the baseline clean108 checkpoint use mapping v1 (SO101_MAPPING; MAPPING_PATH is still accepted):
#   SO101_MAPPING=v1 sbatch /data/raachmario/nexarm_serve/serve_f3a.slurm

set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

REPO_DIR="${REPO_DIR:-/data/raachmario/nexarm_serve}"
VENV_PYTHON="${VENV_PYTHON:-/data/raachmario/lerobot/.venv/bin/python}"
POLICY_DIR="${POLICY_DIR:-/data/raachmario/models/flux-3-action-so101}"
ENCODERS_DIR="${ENCODERS_DIR:-/data/raachmario/models/flux-3-action-base}"
ADAPTER_DIR="${ADAPTER_DIR:-/data/raachmario/adapters/queenskiss_clean108_step8500/pretrained_model}"
SO101_MAPPING="${SO101_MAPPING:-${MAPPING_PATH:-v2}}"  # v1, v2 or a JSON path
SERVER_SRC="${REPO_DIR}/packages/nexarm-server/src"
CONTRACT_SRC="${REPO_DIR}/packages/nexarm-contract/src"
export PYTHONPATH="${SERVER_SRC}:${CONTRACT_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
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
echo "so101_map:    ${SO101_MAPPING}"
echo "port:         ${PORT}"
echo "te_on_cpu:    ${TEXT_ENCODER_ON_CPU}"
echo "merge_lora:   ${MERGE_LORA}"

command -v "${VENV_PYTHON}" >/dev/null 2>&1 || { echo "ERROR: python not found: ${VENV_PYTHON}" >&2; exit 1; }
[[ -f "${SERVER_SRC}/nexarm_server/__main__.py" ]] || { echo "ERROR: missing ${SERVER_SRC}/nexarm_server (copy packages/, see header)" >&2; exit 1; }
[[ -f "${CONTRACT_SRC}/nexarm_contract/__init__.py" ]] || { echo "ERROR: missing ${CONTRACT_SRC}/nexarm_contract (copy packages/, see header)" >&2; exit 1; }
[[ -d "${POLICY_DIR}" ]] || { echo "ERROR: missing POLICY_DIR: ${POLICY_DIR}" >&2; exit 1; }
[[ -d "${ENCODERS_DIR}" ]] || { echo "ERROR: missing ENCODERS_DIR: ${ENCODERS_DIR}" >&2; exit 1; }
[[ -f "${ENCODERS_DIR}/video_vae.safetensors" ]] || { echo "ERROR: missing video_vae.safetensors in ${ENCODERS_DIR}" >&2; exit 1; }
[[ -d "${ENCODERS_DIR}/text_encoder" ]] || { echo "ERROR: missing text_encoder/ in ${ENCODERS_DIR}" >&2; exit 1; }
if [[ "${SO101_MAPPING}" != "v1" && "${SO101_MAPPING}" != "v2" && ! -f "${SO101_MAPPING}" ]]; then
    echo "ERROR: SO101_MAPPING must be v1, v2 or an existing JSON file: ${SO101_MAPPING}" >&2
    exit 1
fi
if [[ -n "${ADAPTER_DIR}" && ! -d "${ADAPTER_DIR}" ]]; then
    echo "ERROR: missing ADAPTER_DIR: ${ADAPTER_DIR}" >&2
    exit 1
fi

"${VENV_PYTHON}" -c "import torch, natten, peft; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

CMD=(
    "${VENV_PYTHON}" -m nexarm_server
    --policy-dir "${POLICY_DIR}"
    --encoders-dir "${ENCODERS_DIR}"
    --so101-mapping "${SO101_MAPPING}"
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
