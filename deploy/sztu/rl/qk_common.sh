# Sourced by every Queens Kiss job on sztu-gpu (node sjd). Paths of the synced tree (sync_to_sztu.sh).
# Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/rl/slurm/qk_common.sh).
# The synced snapshot ($ROOT/lerobot-nexarm) is not pip-installed on the node and the training venv has
# no LeRobot: put the package src folders on PYTHONPATH and run from the repo root (outputs/ relative to it).
ROOT=${QK_ROOT:-/data/keckmarius/queens_kiss}
PY=${QK_PY:-/data/keckmarius/venv/bin/python}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LAB12_DIR=$ROOT/lab12
export PYTHONUNBUFFERED=1
REPO="$ROOT/lerobot-nexarm"
for pkg in nexarm-contract lerobot-robot-nexarm nexarm-sim nexarm-vision nexarm-rl nexarm-client nexarm-server; do
    PYTHONPATH="$REPO/packages/$pkg/src${PYTHONPATH:+:$PYTHONPATH}"
done
export PYTHONPATH
cd "$REPO"
echo "== $(date '+%F %T') job ${SLURM_JOB_ID:-local} ${SLURM_JOB_NAME:-} on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
