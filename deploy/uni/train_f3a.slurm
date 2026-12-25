#!/usr/bin/env bash
#SBATCH --job-name=train-f3a-v2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --requeue

# Train FLUX 3 Action LoRA on nexarm_queenskiss_clean_v2_so101 on the Uni-Server (1x L20, 46 GB VRAM).
#
# === Server info needed before first submission ===
# 1. Partition & max walltime:  sinfo -o "%P %l %G %m %N"
# 2. Module loads, account/QoS, and venv path from ~/serve_pi05.slurm
# 3. Verify packages in venv:   torch, natten, peft, lerobot (pinned commit 2f05d8f64d62a865c368a9fdf0ba3d8423e28035)
# 4. Copy required artifacts from laptop (huggingface.co is blocked on the Uni-Cluster):
#      scp -r ./models/flux-3-action-so101 raachmario@10.14.17.180:/data/raachmario/models/
#      scp -r ./models/flux-3-action-base  raachmario@10.14.17.180:/data/raachmario/models/
#      scp -r ./nexarm_queenskiss_clean_v2_so101 raachmario@10.14.17.180:/data/raachmario/data/
#
# === What --policy.augment=true does (lerobot/policies/flux3/f3/packing.py:58-59,91-131) ===
# One random draw is shared across ALL cameras and ALL frames in a training window (so the model
# cannot read augmentation as motion):
#   - Random crop of AUG_CROP_FRACTION = 0.95 (height & width), resized back with antialias=True
#   - ColorJitter in random permutation order:
#       AUG_BRIGHTNESS = 0.3  (factor in [0.7, 1.3])
#       AUG_CONTRAST   = 0.4  (factor in [0.6, 1.4])
#       AUG_SATURATION = 0.5  (factor in [0.5, 1.5])
#       AUG_HUE        = 0.08 (factor in [-0.08, 0.08])
#
# === Step calculation (from clean_v2 parquet validation) ===
# clean_v2 has 108 episodes, 53,071 frames (trimmed from 58,565; 9.38% removed).
#   effective_updates = ceil(2.5 * 53071 / 8) = 16585
# NOTE: lerobot_train --steps counts MICROBATCHES. With batch_size=8, grad_accum=1,
#   steps = 16585 * 1 = 16585.
# If VRAM requires batch_size=4, grad_accum=2 (same effective batch 8):
#   steps = 16585 * 2 = 33170  (this script scales STEPS automatically with GRAD_ACCUM!).
#
# === Hyperparameters matching baseline clean108 run ===
# Baseline (from examples/flux3/lora.json & docs/baseline_f3a_clean108_split.md):
#   AdamW lr=1e-4 (heads 5x = 5e-4), betas=[0.9, 0.999], weight_decay=0.0, grad_clip_norm=1.0
#   EMA: {"type": "constant", "update_after_step": 0, "decay": 0.999}
#   Differences in clean_v2 run: dataset.eval_split=0.0, policy.augment=true, gripper k=0.4,
#   fresh start from base model (no old adapter), save_freq=1000.
#
# === Usage ===
#   # 1) Smoke run (50 steps, logs VRAM and s/step):
#   SMOKE=1 DATASET_REV=<40-char-sha> sbatch deploy/uni/train_f3a.slurm
#   # Or locally inside an interactive GPU allocation:
#   SMOKE=1 DATASET_REV=<40-char-sha> bash deploy/uni/train_f3a.slurm --smoke
#
#   # 2) Full run (requeue-safe; resumes automatically if checkpoints/last exists):
#   DATASET_REV=<40-char-sha> sbatch deploy/uni/train_f3a.slurm

set -euo pipefail

SMOKE="${SMOKE:-0}"
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
    shift
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LEROBOT_DIR="${LEROBOT_DIR:-/data/raachmario/lerobot}"
VENV_PYTHON="${VENV_PYTHON:-${LEROBOT_DIR}/.venv/bin/python}"
POLICY_DIR="${POLICY_DIR:-/data/raachmario/models/flux-3-action-so101}"
ENCODERS_DIR="${ENCODERS_DIR:-/data/raachmario/models/flux-3-action-base}"
DATASET_REPO="${DATASET_REPO:-Mario12355/nexarm_queenskiss_clean_v2_so101}"
DATASET_REV="${DATASET_REV:-}"
DATA_ROOT="${DATA_ROOT:-/data/raachmario/data/nexarm_queenskiss_clean_v2_so101}"
RUN_NAME="${RUN_NAME:-queenskiss_clean_v2_bs8_v1}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/raachmario/outputs/${RUN_NAME}}"

BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
BASE_UPDATES="${BASE_UPDATES:-16585}"  # ceil(2.5 * 53071 / 8)
SAVE_FREQ="${SAVE_FREQ:-1000}"

if [[ -z "${DATASET_REV}" || "${DATASET_REV}" == "latest" || "${DATASET_REV}" == "main" ]]; then
    echo "ERROR: set DATASET_REV to an exact 40-char commit SHA (never empty, 'latest', or 'main')" >&2
    exit 1
fi
if [[ "${SMOKE}" == "1" ]]; then
    OUTPUT_DIR="${OUTPUT_DIR}_smoke"
    STEPS=50
    SAVE_FREQ=50
else
    STEPS=$(( BASE_UPDATES * GRAD_ACCUM ))
fi

echo "=== train_f3a_slurm preflight ==="
echo "host:         $(hostname)"
echo "lerobot_dir:  ${LEROBOT_DIR}"
echo "policy_dir:   ${POLICY_DIR}"
echo "encoders_dir: ${ENCODERS_DIR}"
echo "dataset:      ${DATASET_REPO} @ ${DATASET_REV}"
echo "data_root:    ${DATA_ROOT}"
echo "output_dir:   ${OUTPUT_DIR}"
echo "smoke:        ${SMOKE}"
echo "batch_size:   ${BATCH_SIZE}  grad_accum: ${GRAD_ACCUM}  steps (microbatches): ${STEPS}"
echo "save_freq:    ${SAVE_FREQ}"

command -v "${VENV_PYTHON}" >/dev/null 2>&1 || { echo "ERROR: python not found: ${VENV_PYTHON}" >&2; exit 1; }
[[ -d "${LEROBOT_DIR}" ]] || { echo "ERROR: missing LEROBOT_DIR: ${LEROBOT_DIR}" >&2; exit 1; }
[[ -f "${POLICY_DIR}/config.json" ]] || { echo "ERROR: missing ${POLICY_DIR}/config.json" >&2; exit 1; }
[[ -f "${ENCODERS_DIR}/video_vae.safetensors" ]] || { echo "ERROR: missing video_vae.safetensors" >&2; exit 1; }
[[ -d "${ENCODERS_DIR}/text_encoder" ]] || { echo "ERROR: missing text_encoder/" >&2; exit 1; }
[[ -f "${DATA_ROOT}/meta/info.json" ]] || { echo "ERROR: missing ${DATA_ROOT}/meta/info.json" >&2; exit 1; }
[[ -f "${DATA_ROOT}/meta/so101_mapping.json" ]] || { echo "ERROR: missing ${DATA_ROOT}/meta/so101_mapping.json" >&2; exit 1; }

nvidia-smi || true

cd "${LEROBOT_DIR}"
LAST_CFG="${OUTPUT_DIR}/checkpoints/last/pretrained_model/train_config.json"

if [[ -f "${LAST_CFG}" ]]; then
    echo "=== RESUME detected: ${LAST_CFG} ==="
    CMD=(
        "${VENV_PYTHON}" -m lerobot.scripts.lerobot_train
        "--config_path=${LAST_CFG}"
        "--resume=true"
    )
else
    echo "=== FRESH START from base model ${POLICY_DIR} ==="
    CMD=(
        "${VENV_PYTHON}" -m lerobot.scripts.lerobot_train
        "--config_path=examples/flux3/lora.json"
        "--policy.path=${POLICY_DIR}"
        "--policy.device=cuda"
        "--policy.video_vae_id=${ENCODERS_DIR}/video_vae.safetensors"
        "--policy.text_encoder_id=${ENCODERS_DIR}/text_encoder"
        "--policy.augment=true"
        "--dataset.repo_id=${DATASET_REPO}"
        "--dataset.root=${DATA_ROOT}"
        "--dataset.eval_split=0.0"
        "--output_dir=${OUTPUT_DIR}"
        "--eval_steps=0"
        "--batch_size=${BATCH_SIZE}"
        "--accelerator.gradient_accumulation.steps=${GRAD_ACCUM}"
        "--save_freq=${SAVE_FREQ}"
        "--steps=${STEPS}"
    )
fi

echo "Running: ${CMD[*]}"
START_TS=$(date +%s)
"${CMD[@]}"
END_TS=$(date +%s)
ELAPSED=$(( END_TS - START_TS ))
echo "=== Finished in ${ELAPSED}s ==="
if [[ "${SMOKE}" == "1" ]]; then
    echo "=== Smoke summary (target steps=${STEPS}) ==="
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
    "${VENV_PYTHON}" -c "print(f'smoke wall time: ${ELAPSED}s, avg s/step (incl. load): {${ELAPSED}/${STEPS}:.3f}')"
fi
