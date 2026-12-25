#!/usr/bin/env bash
#SBATCH --job-name=train-f3a-v2-resume
#SBATCH --gres=gpu:l20:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/data/raachmario/outputs/%x_%j.log

# Continue the FLUX 3 Action LoRA run queenskiss_clean_v2_bs8_ddp4_v1 (job 479, stopped at step
# 16,585 = 2.5 epochs) to 5 epochs on the Uni-Server, with DDP on DP_WORLD full L20 cards.
#
# Resume, not warm start: job 479 used a constant learning rate (1e-4, heads 5e-4; no warmup, no
# decay), so the optimizer, EMA, RNG and scheduler state in checkpoints/last continue unchanged.
# Only the step budget and the data-parallel size change:
#   job 479:  4 GPUs x batch 2 = effective batch 8,  16,585 steps
#   resume:   6 GPUs x batch 2 = effective batch 12, +ceil(2.5 * 53071 / 12) = +11,057 steps
#   TARGET_STEPS = 16585 + 11057 = 27642  (about 5.0 epochs in total)
# LeRobot accepts a different dp_world_size on resume (map-style dataset); it logs a warning that
# the data order is not sample-exact per rank. Checkpoints keep landing every 1,000 steps in the
# same output_dir, so every intermediate checkpoint can be tested at the arm.
#
# Requeue-safe: a requeued job starts again from checkpoints/last.
#
#   sbatch deploy/uni/train_f3a_resume_ddp.slurm
#   DP_WORLD=4 TARGET_STEPS=33170 sbatch --gres=gpu:l20:4 deploy/uni/train_f3a_resume_ddp.slurm

set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LEROBOT_DIR="${LEROBOT_DIR:-/data/raachmario/lerobot}"
VENV_DIR="${VENV_DIR:-${LEROBOT_DIR}/.venv}"
RUN_DIR="${RUN_DIR:-/data/raachmario/outputs/queenskiss_clean_v2_bs8_ddp4_v1}"
DP_WORLD="${DP_WORLD:-6}"
TARGET_STEPS="${TARGET_STEPS:-27642}"

LAST_CFG="${RUN_DIR}/checkpoints/last/pretrained_model/train_config.json"
LAST_STEP_FILE="${RUN_DIR}/checkpoints/last/training_state/training_step.json"

echo "=== train_f3a_resume_ddp preflight ($(date)) ==="
echo "host: $(hostname) | job: ${SLURM_JOB_ID:-local} | restarts: ${SLURM_RESTART_COUNT:-0}"
echo "run_dir:      ${RUN_DIR}"
echo "dp_world:     ${DP_WORLD}  target_steps: ${TARGET_STEPS}"

[[ -x "${VENV_DIR}/bin/torchrun" ]] || { echo "ERROR: missing ${VENV_DIR}/bin/torchrun" >&2; exit 1; }
[[ -f "${LAST_CFG}" ]] || { echo "ERROR: missing ${LAST_CFG}" >&2; exit 1; }
[[ -f "${LAST_STEP_FILE}" ]] || { echo "ERROR: missing ${LAST_STEP_FILE}" >&2; exit 1; }
echo "resume from:  $(readlink -f "${RUN_DIR}/checkpoints/last")"
cat "${LAST_STEP_FILE}"; echo

LAST_STEP=$("${VENV_DIR}/bin/python" -c "import json,sys; print(json.load(open(sys.argv[1]))['step'])" "${LAST_STEP_FILE}")
if (( LAST_STEP >= TARGET_STEPS )); then
    echo "Nothing to do: checkpoint step ${LAST_STEP} >= target ${TARGET_STEPS}"
    exit 0
fi

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

cd "${LEROBOT_DIR}"
CMD=(
    "${VENV_DIR}/bin/torchrun" --standalone "--nproc_per_node=${DP_WORLD}"
    -m lerobot.scripts.lerobot_train
    "--config_path=${LAST_CFG}"
    "--resume=true"
    "--parallelism.dp_replicate=${DP_WORLD}"
    "--steps=${TARGET_STEPS}"
)
echo "Running: ${CMD[*]}"
START_TS=$(date +%s)
"${CMD[@]}"
echo "=== Finished in $(( $(date +%s) - START_TS ))s ==="
