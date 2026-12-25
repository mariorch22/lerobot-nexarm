# nexarm-sim

Calibrated MuJoCo twin of the NexArm: robot, cameras, lighting, chess scene, recording and sim-vs-real validation

Ported from [marius788/BlackForestLabFluxAction3](https://github.com/marius788/BlackForestLabFluxAction3) (Marius Keck).

## What is inside

| Module | Was (in `nexarm-f3a/`) | Content |
|---|---|---|
| `nexarm_sim.robot` | `cloud/sim.py` | `MujocoRobot` (same interface as the follower), joint mapping (`SIGN`, `OFFSET`, `JAW_OPEN`), chess helpers, `replay_episode` |
| `nexarm_sim.camera` | `cloud/sim_camera.py` | real-camera look (fisheye, ISP, noise, AV1 round trip), `load_config`, `fit` CLI |
| `nexarm_sim.lighting` | `cloud/sim_lighting.py` | lights, soft shadows, per-camera lighting |
| `nexarm_sim.physics` | `cloud/sim_physics.py` | piece and housing contacts, board magnetism |
| `nexarm_sim.scene` | `cloud/sim_scene.py` | Staunton meshes, workcell, lab layout |
| `nexarm_sim.metrics` | `cloud/sim_metrics.py` | sim-vs-real evaluation harness |
| `nexarm_sim.record` | `cloud/sim_record.py` | replay real episodes in MuJoCo and export a LeRobot v3.0 dataset |
| `nexarm_sim.camera_stats` | `cloud/camera_stats.py` | image statistics of real recordings |
| `nexarm_sim.build_scene` | `sim_v3/build_scene.py` | V3 workcell on top of the calibrated V2 chess scene |
| `nexarm_sim.paths` | new | where assets, the arm model and repo files are found |
| `nexarm_sim.validation.*` | `cloud/*.py`, `tools/check_f3a_dataset.py` | replay audits, camera, board and motor checks, 50-variant render |

Package data in `nexarm_sim/assets/`: the chess scene (`chess/*.xml`, was `Schach/`), camera profiles
(`sim_camera.json`, `sim_camera_detail.json`), V3 measurements (`measurements.toml`) and the annotated
V2 camera points (`v2_camera_points.json`).

The browser dashboard (`cloud/sim_web.py`) drives the policy client loop, so it lives in
`nexarm_client.sim_web` (install `nexarm-client[sim]`).

## What it needs

- **Arm model (not in git).** Clone https://github.com/khanhthanhdev/lerobot-nexarm into
  `third_party/khanhthanhdev-lerobot-nexarm` (and `git lfs pull --include "sim/assets/**"`), or point
  `NEXARM_ARM_MODEL` at the clone. The chess scene is copied next to its MJCF files on first use.
- **Repo files**, resolved against the workspace root (`nexarm_sim.paths.repo_root()`, override with
  `NEXARM_REPO_ROOT`): `configs/inference.yaml` and `calibration/follower/follower.json` (joint
  normalization). Without them the sim converts joints unnormalized.
- **Recorded datasets** for replay/validation, e.g. `../local/V1SchachBauer_clean` (sibling of the repo)
  or a path passed with `--source` / `--dataset`.
- Outputs go below `outputs/` (for example `outputs/sim_v3/chess_v3.mjb`, `outputs/simulation_data/...`).

## Commands (from the repo root)

```powershell
uv run python -m nexarm_sim.record --episodes 4 --seed 42           # sim replay -> LeRobot dataset
uv run python -m nexarm_sim.metrics --real ../local/V1SchachBauer_clean --out outputs/simulation_data/00_baseline
uv run python -m nexarm_sim.camera fit --dataset ../local/V1SchachBauer_clean --episode 0
uv run python -m nexarm_sim.build_scene                             # writes outputs/sim_v3/chess_v3.mjb
uv run python -m nexarm_sim.validation.check_f3a_dataset <dataset>  # LeRobot dataset sanity check
uv run python -m nexarm_sim.validation.compare_sim_real --dataset ../local/V1SchachBauer_clean --episode 0
uv run python -m nexarm_client.sim_web                              # browser dashboard (nexarm-client[sim])
uv run nexarm-client --sim third_party/khanhthanhdev-lerobot-nexarm/sim/description/mjcf/scene.xml ...
```

Console scripts: `nexarm-sim-record`, `nexarm-sim-metrics`, `nexarm-sim-camera`, `nexarm-sim-build-scene`,
`nexarm-check-f3a-dataset`. Every other module with a `main()` runs as `python -m nexarm_sim.<module>`.

## Tests

```powershell
uv run pytest packages/nexarm-sim -q
```

Tests that need the arm model skip if it is missing; tests that need `../local/V1SchachBauer_clean` skip
without it. `tests/data/so101_mapping.json` is the old `config/so101_mapping.json`, used as a test fixture.
