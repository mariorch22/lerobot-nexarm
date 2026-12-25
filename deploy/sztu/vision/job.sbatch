#!/usr/bin/env bash
# Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/vision/slurm/job.sbatch).
# train / evaluate live in nexarm_vision; synthetic / handover / pipeline_demo need the RL environment
# and live in nexarm_rl.qk.
#SBATCH -J qkv
#SBATCH -p gpu0
#SBATCH --gres=gpu:l20:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --nice=10000
#SBATCH -o logs/%x-%j.log
set -euo pipefail
: "${QK_ROOT:?Set to isolated snapshot}"
[[ "$QK_ROOT" != /data/keckmarius/queens_kiss && -d "$QK_ROOT/lerobot-nexarm/packages/nexarm-vision" ]]
source <(tr -d '\r' < "$QK_ROOT/lerobot-nexarm/deploy/sztu/rl/qk_common.sh")
source <(tr -d '\r' < "$QK_ROOT/lerobot-nexarm/deploy/sztu/vision/common.sh")
export OMP_NUM_THREADS=2
module=$1
shift
case "$module" in
  train|evaluate) "$PY" -m "nexarm_vision.$module" "$@" ;;
  synthetic|handover|pipeline_demo) "$PY" -m "nexarm_rl.qk.$module" "$@" ;;
  *) exit 2 ;;
esac
