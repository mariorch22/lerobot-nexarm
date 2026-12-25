# Client gaps: status of what the RL and Queens Kiss policies need from `nexarm_client`

The old repo (marius788/BlackForestLabFluxAction3, `nexarm-f3a/cloud/client.py`, the **SRC client**)
drove the arm for the policies now served by `nexarm-rl-serve` (`python -m nexarm_rl.serve`). This file
first listed what `nexarm-client` lacked compared with the SRC client. The gaps are now closed in
`nexarm_client`, ported from the SRC client with its thresholds and stop conditions. All new features are
off by default except two on the real arm (`--config` without `--sim`): the camera guard and the run
recording. F3A / Pi0.5 runs without the new flags send the same requests as before and use the same guards.

Nothing here has been tested on the arm yet. Humans have to check homing, the camera guard and a
Queens Kiss run at the arm before relying on them. Use `deploy/lab/run_queens_kiss.ps1` (dry-run first).

| # | Gap | Status | How / where |
|---|---|---|---|
| 1 | History negotiation reset every RL episode (blocker) | closed | `nexarm_rl.serve` reports `/health["client_history"] = 2` for the RL/QK models (`n_obs_steps` stays 1 for the warmup). `negotiation.resolve_policy_settings` uses `max(n_obs_steps, client_history)` when no `--history` is given; servers without the key negotiate as before. The launcher also passes `--history 2`. |
| 2 | Joint limits and range guard | closed | `guards.load_joint_limits` / `guards.out_of_range`; `loop.Client(joint_limits=, range_margin=5.0)` checks after `plan_problem`; flags `--joint-limits`, `--range-margin`, `--no-range-guard`. `--joint-limits` is optional (F3A has none); a given file that is missing or invalid is an error. Stricter than SRC: an empty `joints` mapping or NaN bounds are refused. |
| 3 | Homing before the first plan | closed | `nexarm_client/homing.py` (`home_path`, `parse_pose`, `load_start_pose`, `stable_state`, `home`, `resolve_home_pose`); flags `--home`, `--home-pose`, `--home-speed` (15), `--home-gripper-speed` (30). Runs after connect and the startup stability check, before plan 1, in the robot frame, outside the model history and the `--log` file; written to `plans.jsonl` of the recording. A home problem stops with exit code 1 (SRC returned 0). The home pose is checked against the given joint limits even with `--no-range-guard` (SRC skipped that check then). |
| 4 | Full-plan checks (step / chunk span) | closed | `loop.Client(step_arm_jump=, step_gripper_jump=, chunk_arm_span=, chunk_gripper_span=)`: if any is set, `guards.check_plan` runs after `plan_problem` with the SRC defaults 10/25/45/60 for the unset ones. Flags of the same names (default off) and `--src-plan-checks`. Note: `check_plan` compares command 1 with the measured state using `--arm-jump`, also when the anchor guard (F3A) is on. |
| 5 | Plans of any length | no change needed | `plan_steps` is negotiated from `/health["n_action_steps"]` (3 for the RL server). Do not force `--plan-steps` for these servers. |
| 6 | Scene image size (`--scene-size`) | closed | `payload.encode_image_cv2` (SRC `encode_image`, cv2 INTER_AREA). `loop.Client(scene_size=None | "native" | (w, h))`: when set, both cameras use the SRC path (scene at that size, wrist squashed to 256x256); when not set, the old `resize_for_flux3` path is unchanged. `--scene-size native|WxH`, not combinable with `--resize/--no-resize`. `sim_web` uses the same function. |
| 7 | Camera guard | closed | `nexarm_client/camera_guard.py` (SRC thresholds: 6 identical images over 0.2 s; wrist/scene correlation > 0.6 twice in a row). `loop.Client(camera_guard=)` checks every observed tick and stops before the next command; the stop is logged (`stopped: camera guard`) and recorded. On by default on the real arm, off for `--fake-robot` / `--sim`; `--no-camera-guard`. |
| 8 | Run recording and `review_run` | closed | `nexarm_client/recording.py` (`RunRecorder`, `free_record_dir`) and `nexarm_client/review_run.py` (console script `nexarm-review-run`, needs a reinstall of the package to appear). `loop.Client(recorder=)` encodes both images at every tick so the recording holds exactly the JPEGs sent; ticks are flushed only while waiting for the server. On by default on the real arm (`outputs/runs/<time>_<mode>`), off for fake/sim unless `--record-dir`; `--no-record`. Differences from SRC: one tick fewer per plan (the pre-execute read is not a tick here); states are recorded in the frame sent to the model (robot frame unless `--so101-mapping`); `auth_token` is never written to `run.json`. |
| 9 | Fresh-state check and joint frame | closed (frame) / kept (fresh state) | `server_health`, `describe_server`, `frame_mismatch` moved to `negotiation.py`. With `--joint-limits` the client prints the server's joint frame; with `--execute` on the real arm it refuses (exit 1) when the limits come from an SO-101-converted dataset and the server does not convert, otherwise it warns. The fresh-state check stays as it was (drift against the plan state or the last command). |
| 10 | Smaller differences | closed / kept | `--port` overrides `robot.port` of `--config`. `--config` together with `--sim` passes the config to `MujocoRobot(config_path=...)` (camera guard and recording then stay off). Kept: `--timeout` default 30 s (the launcher passes 20), relative `calibration_dir` is not resolved against the config folder (run from the repo root). |
| 11 | Launchers | closed | `deploy/lab/run_queens_kiss.ps1`: starts `uv run nexarm-rl-serve` with the same `--qk-*` flags, then `uv run nexarm-client --config configs/inference.yaml --joint-limits packages/nexarm-rl/src/nexarm_rl/qk/assets/joint_limits_qk.json --scene-size 640x480 --history 2 --arm-jump 25 --gripper-jump 100 --chunk-gripper-span 100 --range-margin 5.05 --home --record-dir outputs/runs/qk3_park_NN`. Dry-run by default; `-Execute` asks for "JA". Weights from `$env:NEXARM_POLICY_DIR` (default `policies`). Never run by agents. `record-queens-kiss.cmd` / `dashboard-queens-kiss.cmd`: see `packages/nexarm-rl/README.md`. |

`nexarm_rl.pawn.rehearsal_client` now re-exports the helpers from `nexarm_client` (no copies left).
`RehearsalClient` keeps its own `check_plan` + range checks inside `plan_problem`, so the dress
rehearsal rejects the same plans as before.

Still open:

- Hardware acceptance at the arm: homing speed and follow check, camera guard on real cameras, a full
  Queens Kiss dry-run and execute run with the recording reviewed in `nexarm-review-run`.
- Whether the QK vision policies need the cv2 path for the wrist image is not measured; `--scene-size`
  switches both cameras to the SRC path, which is what they were trained with.
