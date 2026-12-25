#!/usr/bin/env bash
# Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/vision/slurm/train_scaled.sh).
# Submit with sbatch --dependency=afterok:<array_id> ...
#SBATCH -J qkv_scale_train
#SBATCH -p gpu0
#SBATCH --gres=gpu:l20:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --nice=10000
#SBATCH -o logs/%x-%j.log
set -euo pipefail
: "${QK_ROOT:?}"
dataset=${1:?dataset directory}
expected=${2:?shard count}
out=${3:?training directory}
shift 3
cd "$QK_ROOT/lerobot-nexarm"
shopt -s nullglob
parts=("$dataset"/shard-*)
[[ ${#parts[@]} == "$expected" ]]
for part in "${parts[@]}"; do
    [[ $(wc -l < "$part/frames.jsonl") == 1000 ]]
done
bash deploy/sztu/vision/job.sbatch train "$out" "${parts[@]}" "$@"
