#!/usr/bin/env bash
# Copy everything the Queens Kiss RL pipeline needs to the SZTU GPU node (sztu-gpu, /data NVMe).
# Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/rl/slurm/sync_to_sztu.sh).
#
#   bash deploy/sztu/rl/sync_to_sztu.sh            code + course files (seconds)
#   bash deploy/sztu/rl/sync_to_sztu.sh --pull     fetch results (outputs/rl/qk*) back here
#
# The remote copy has the workspace layout: $REMOTE/lerobot-nexarm/packages/<pkg>/src, configs/,
# calibration/ and third_party/; jobs run from $REMOTE/lerobot-nexarm (outputs/ relative to it).
# The sztu-gpu training venv has no LeRobot: put the package src folders on PYTHONPATH there
# (nexarm_rl.common's headless shim then imports lerobot_robot_nexarm.bus / .calibration only).
#
# Git Bash on Windows: uses the Windows OpenSSH client (its agent holds the key; Git Bash's own ssh
# is refused with "Permission denied (publickey)").
set -euo pipefail
export MSYS_NO_PATHCONV=1                              # keep /data/... remote paths intact in Git Bash
SSH=${SSH:-/c/Windows/System32/OpenSSH/ssh.exe}
[ -x "$SSH" ] || SSH=ssh
HOST=${HOST_ALIAS:-sztu-gpu}
REMOTE=${REMOTE:-/data/keckmarius/queens_kiss}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)          # repo root (lerobot-nexarm, contains packages/)
LAB12=${LAB12_DIR:-"/c/SZTU/Reinforcment Learning/Lap Sessions/Week12/Lab12_Vision_DRL_en"}  # = nexarm_rl.common.DEFAULT_LAB12_DIR

if [ "${1:-}" = "--pull" ]; then
    mkdir -p "$ROOT/outputs/rl"
    "$SSH" "$HOST" "cd $REMOTE/lerobot-nexarm/outputs/rl && tar --exclude='*.npz' --exclude='online_replay*' -czf - qk_* 2>/dev/null" \
        | tar -C "$ROOT/outputs/rl" -xzf -
    echo "pulled -> $ROOT/outputs/rl"
    exit 0
fi

cd "$ROOT"
OPTIONAL=()
for path in calibration third_party/khanhthanhdev-lerobot-nexarm/sim; do
    [ -e "$path" ] && OPTIONAL+=("$path")
done
tar --exclude=__pycache__ --exclude='*.egg-info' --exclude='*.pyc' -czf - \
    pyproject.toml uv.lock configs deploy/sztu \
    packages/nexarm-contract packages/lerobot-robot-nexarm packages/nexarm-sim \
    packages/nexarm-vision packages/nexarm-rl packages/nexarm-client packages/nexarm-server \
    "${OPTIONAL[@]}" \
    | "$SSH" "$HOST" "mkdir -p $REMOTE/logs $REMOTE/lerobot-nexarm/outputs/rl && tar -C $REMOTE/lerobot-nexarm -xzf - && cd $REMOTE/lerobot-nexarm && sed -i 's/\r$//' deploy/sztu/*/*.sh deploy/sztu/*/*.sbatch 2>/dev/null; true"
tar -C "$LAB12" -czf - lab12_util.py lab12_vision.py \
    | "$SSH" "$HOST" "mkdir -p $REMOTE/lab12 && tar -C $REMOTE/lab12 -xzf -"
echo "synced -> $HOST:$REMOTE/lerobot-nexarm"
