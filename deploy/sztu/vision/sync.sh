#!/usr/bin/env bash
# Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/vision/slurm/sync.sh).
# Run with Git Bash, from the isolated worktree. A fresh destination is mandatory.
# The snapshot gets the workspace layout below $root/lerobot-nexarm (packages/<pkg>/src, configs/,
# calibration/, deploy/, third_party/.../sim); the jobs put the src folders on PYTHONPATH (common.sh).
set -euo pipefail
export MSYS_NO_PATHCONV=1
SSH=${SSH:-/c/Windows/System32/OpenSSH/ssh.exe}
[[ -x "$SSH" ]] || SSH=ssh
host=${HOST_ALIAS:-sztu-gpu}
id=${1:?new version required}
[[ "$id" =~ ^[a-zA-Z0-9_-]+$ ]]
root=/data/keckmarius/qkv_"$id"
cd "$(dirname "$0")/../../.."
"$SSH" "$host" "mkdir '$root' && mkdir '$root/logs' && mkdir '$root/lerobot-nexarm'"
tar --exclude=__pycache__ --exclude='*.pyc' --exclude='*.egg-info' --exclude=outputs -czf - \
  configs calibration deploy/sztu \
  packages/{nexarm-contract,lerobot-robot-nexarm,nexarm-sim,nexarm-vision,nexarm-rl,nexarm-client,nexarm-server} \
  third_party/khanhthanhdev-lerobot-nexarm/sim \
  | "$SSH" "$host" "cd '$root/lerobot-nexarm' && tar -xzf - && sed -i 's/\r$//' deploy/sztu/vision/* deploy/sztu/rl/*"
echo "export QK_ROOT=$root"
