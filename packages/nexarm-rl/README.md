# nexarm-rl

Reinforcement learning for the NexArm: pawn moves and the Queens Kiss pipeline (residual SAC, BC, phase-2 grasp and toss)

Ported from [marius788/BlackForestLabFluxAction3](https://github.com/marius788/BlackForestLabFluxAction3) (Marius Keck).

## What is inside

| Module | Content |
|---|---|
| `nexarm_rl.common` | paths, demo/eval episode IDs, Lab 12 course loader, fast demo-cache loader, headless plugin shim |
| `nexarm_rl.agents` | Gaussian policy, BC training, `SACAgent` (course recipe plus critic burn-in), policy save/load |
| `nexarm_rl.replay` | drops numerically broken episodes, n-step returns via Lab 12 |
| `nexarm_rl.pawn.pawn_env` | `PawnMoveEnv`, the MuJoCo pawn-move environment (course interface `reset`/`step`) |
| `nexarm_rl.pawn.move_checker` | the 10 success checks per physics step |
| `nexarm_rl.pawn.make_demos`, `base_policy`, `collect_demos` | task parameters, demo tracks, demo buffers |
| `nexarm_rl.pawn.residual_env` | `ResidualPawnEnv`: demo tracker plus residual action |
| `nexarm_rl.pawn.train_bc`, `train_sac`, `evaluate`, `plot_results` | training, evaluation, plots |
| `nexarm_rl.pawn.runtime` | `PolicyRunner`: runs a trained pawn policy outside the simulator (for the RL server) |
| `nexarm_rl.pawn.check_deployment` | dress rehearsal: client loop plus server, the simulated twin plays the arm |
| `nexarm_rl.pawn.rehearsal_client` | adapter from the old `cloud/client.py` helpers to `nexarm_client` (plan and range guards) |
| `nexarm_rl/pawn/assets/` | `pawn_task.json`, `demo_tracks.npz`, `joint_limits.json`, `joint_limits_rl.json` |
| `nexarm_rl.qk.env`, `expert`, `residual_env` | `QueensKissEnv` (V3 twin, 84x84 scene + wrist images), two-phase scripted expert, residual env and `QKResidualController` |
| `nexarm_rl.qk.vision_models`, `collect_demos`, `train`, `evaluate`, `view_policy` | phase 1 ("model 1"): Vision-BC / SAC / residual SAC, demos, evaluation, MuJoCo viewer |
| `nexarm_rl.qk.phase2_env`, `phase2_train` | phase 2 ("model 2"): state-based residual SAC that picks the measured King and tosses it |
| `nexarm_rl.qk.runtime`, `pipeline` | real-arm runners: `QKVisionPolicyRunner` and the three-stage `QKPipelineRunner` |
| `nexarm_rl.qk.synthetic`, `handover`, `pipeline_demo`, `live_trials` | vision glue: rendered board frames, matched hand-over counterfactuals, pipeline demos |
| `nexarm_rl.qk.check_replays`, `record_act`, `dashboard` | replay screening (derives the assets), recording/ACT helper, training dashboard |
| `nexarm_rl.qk.tools.*` | `extract_tosses`, `fit_toss_servo`, `offset_sweep`, `pipeline_sim_check`, `vision_compare`, `king_measure`, `build_dataset` |
| `nexarm_rl/qk/assets/` | `qk_task.json`, `qk_tracks.npz`, `qk_real_tosses.json`, `joint_limits_qk.json` |
| `nexarm_rl.serve` | RL policy server (was `cloud/server.py --rl-policy / --qk-policy`): `RLStateModel`, `QKVisionModel`, `QKPipelineModel`, warmup plans, `/qk/live` page; built on `nexarm_server.app.create_app` |

The German hand-over notes are in [docs/README.md](docs/README.md) and
[docs/RL_Ideen_und_Erkenntnisse.md](docs/RL_Ideen_und_Erkenntnisse.md).

## Running

Run commands from the repo root: `outputs/` is relative to the current directory. `configs/`,
`calibration/` and `third_party/` are found through the workspace root (`NEXARM_REPO_ROOT` overrides it).
Trained weights are not in git: put them below `policies/` or point `NEXARM_POLICY_DIR` at them
(the layout `policies/queens_kiss_v2/...` from Marius' repo stays the same).

```powershell
uv run python -m nexarm_rl.pawn.make_demos --copies 0      # needs the V2 dataset
uv run python -m nexarm_rl.pawn.base_policy                # needs the V2 dataset
uv run python -m nexarm_rl.pawn.collect_demos              # needs LAB12_DIR
uv run python -m nexarm_rl.pawn.train_bc --seed 0
uv run python -m nexarm_rl.pawn.train_sac --seed 0         # needs LAB12_DIR
uv run python -m nexarm_rl.pawn.evaluate --policy base replay outputs/rl/bc/seed0/policy.pt
uv run python -m nexarm_rl.pawn.plot_results
uv run python -m nexarm_rl.pawn.runtime --write-client-limits
uv run python -m nexarm_rl.pawn.check_deployment --move e2-e4 --episodes 3   # needs a running RL server
```

Outputs (demos, models, curves, evaluations) go to `outputs/rl/` (git-ignored).

### Queens Kiss

```powershell
uv run python -m nexarm_rl.qk.collect_demos --kind sac --n-success 80 --workers 8
uv run python -m nexarm_rl.qk.train --mode bc --seed 0
uv run python -m nexarm_rl.qk.train --mode residual --seed 0
uv run python -m nexarm_rl.qk.evaluate eval --policy outputs/rl/qk_residual/seed0/policy.pt --episodes 100
uv run python -m nexarm_rl.qk.view_policy --policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt   # opens the MuJoCo viewer
uv run python -m nexarm_rl.qk.phase2_train train --seed 0 --steps 300000
uv run python -m nexarm_rl.qk.phase2_train eval --base-only
uv run python -m nexarm_rl.qk.tools.pipeline_sim_check --episodes 5       # needs the model 1/2 and vision weights
uv run python -m nexarm_rl.qk.dashboard --ssh sztu-gpu                    # training dashboard in the browser
uv run python -m nexarm_rl.qk.check_replays --source "F:/queens kiss/nexarm_queenskiss_v1"   # needs the dataset
```

`check_replays` rewrites `qk_task.json`, `qk_tracks.npz` and `joint_limits_qk.json`, and
`tools.extract_tosses` rewrites `qk_real_tosses.json`, inside `nexarm_rl/qk/assets/` (editable install).
The trained Queens Kiss weights keep the old layout below `$NEXARM_POLICY_DIR` (default `policies/`),
e.g. `policies/queens_kiss_v2/qk_residual/seed4/policy.pt`; the vision weights are expected in
`outputs/vision/`. Serving the policies (`--qk-policy`, the pipeline mode) is `nexarm_rl.serve`.

### Serving a policy (laptop CPU)

```powershell
uv run python -m nexarm_rl.serve --rl-policy outputs/rl/sac/residual_seed0/policy.pt
uv run python -m nexarm_rl.serve --qk-policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt --qk-push-steps 62,70
uv run python -m nexarm_rl.serve --qk-policy policies/queens_kiss_v2/qk_residual/seed4/policy.pt `
    --qk-model2 policies/queens_kiss_v2/qk_p2_residual/seed0/policy.pt `
    --qk-vision-weights policies/queens_kiss_v2/vision/julius_b_e003.pt `
    --qk-calibration packages/nexarm-vision/src/nexarm_vision/configs/scene_20261223_1848_empty.json `
    --qk-push-steps 62,70 --qk-place-shift 17,22      # three-stage pipeline, live page on /qk/live
```

The server listens on `127.0.0.1:8000` and keeps episode state between requests: a request with a
single frame starts a new episode. `nexarm-client` takes its history length from `/health`
(`n_obs_steps` = 1), so pass `--history 2` to it, otherwise every plan restarts the episode. The
real-arm features the old client had (`--joint-limits`, `--home`, step/chunk guards, `--scene-size`,
camera guard, run recording) are missing in `nexarm_client`; see [docs/CLIENT_GAPS.md](docs/CLIENT_GAPS.md).
FLUX 3 Action, Pi0.5 and the mocks are served by `nexarm-server`.

## Data and weights

- **Arm model** (required for every simulator command): the external MuJoCo model in
  `third_party/khanhthanhdev-lerobot-nexarm` or `$NEXARM_ARM_MODEL`, see
  [nexarm-sim](../nexarm-sim/README.md).
- **Shipped in the package:** `pawn_task.json` and `demo_tracks.npz`, enough for `--policy base`,
  residual SAC and the runtime.
- **V2 dataset** (`NEXARM_V2_SOURCE`): only to re-derive the task and the demo tracks.
- **Lab 12 course code** (`LAB12_DIR`, folder with `lab12_util.py`): for demo buffers and SAC training.
  It is not part of this repo.
- **Trained policies** (`*.pt`) are not in git. They live below `outputs/rl/` after training, or below
  `$NEXARM_POLICY_DIR` (default `policies/`).

`make_demos` writes `pawn_task.json` and `runtime --write-client-limits` writes
`joint_limits_rl.json` into `nexarm_rl/pawn/assets/`, as the old scripts wrote into `rl/` and `config/`.
This works with the editable workspace install.

## SZTU GPU node

`deploy/sztu/rl/sync_to_sztu.sh` copies the workspace packages, configs and the arm model to the
SZTU node (`--pull` fetches `outputs/rl/qk*` back). Humans run it. The Queens Kiss Slurm jobs
(`qk_common.sh`, `qk_*.sbatch`, `qk_*_submit.sh`, `qk_smoke.sh`) are in the same folder; they expect the
snapshot at `$QK_ROOT/lerobot-nexarm` and put the package `src` folders on `PYTHONPATH`.

## Tests

```powershell
uv run pytest packages/nexarm-rl -q
```

Tests that need the arm model, the V2 dataset or the Lab 12 course file skip with a reason. The server
tests (`test_serve.py`, the server part of `test_rl_runtime.py`) run in-process with FastAPI's TestClient.
