# Sourced by the vision jobs on sztu-gpu after deploy/sztu/rl/qk_common.sh.
# Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/vision/slurm/, new helper for the workspace layout).
# The synced snapshot ($QK_ROOT/lerobot-nexarm, see sync.sh) is not pip-installed on the node: put the
# package src folders on PYTHONPATH and run from the repo root (outputs/ relative to it).
REPO="$QK_ROOT/lerobot-nexarm"
for pkg in nexarm-contract lerobot-robot-nexarm nexarm-sim nexarm-vision nexarm-rl nexarm-client nexarm-server; do
    PYTHONPATH="$REPO/packages/$pkg/src${PYTHONPATH:+:$PYTHONPATH}"
done
export PYTHONPATH
cd "$REPO"
