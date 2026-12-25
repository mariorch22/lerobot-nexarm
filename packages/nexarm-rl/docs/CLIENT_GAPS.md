# Client gaps: what the RL and Queens Kiss policies need from `nexarm_client` on the real arm

The old repo (marius788/BlackForestLabFluxAction3, `nexarm-f3a/cloud/client.py`, called **SRC client**
below) drove the arm for the policies served by `cloud/server.py --rl-policy / --qk-policy`. In this
workspace those policies are served by `python -m nexarm_rl.serve`, and the laptop side is
`nexarm_client` (`nexarm-client`). This file lists what `nexarm_client` does not do yet, compared with
the SRC client. **Nothing here is ported yet**. Each entry gives the SRC location (line numbers refer to
`nexarm-f3a/cloud/client.py` at the time of the port) and a suggested place in this workspace.

Until these gaps are closed, real-arm runs of the RL and Queens Kiss policies should use the SRC client,
or be limited to `--fake-robot` / `--sim` / dry-run with `nexarm-client`. `nexarm_rl.pawn.check_deployment`
already works around some of the gaps with its own `nexarm_rl.pawn.rehearsal_client.RehearsalClient`
(see section 9).

Status of the server side: `nexarm_rl.serve` keeps the SRC server behaviour (episode state, warmup plans,
`/health` keys `warmup_s`, `qk_live`, `joint_map`, the `/qk/live` page). It is built on
`nexarm_server.app.create_app`, so `/health` also carries `n_obs_steps` (1) and `n_action_steps` (3)
from the models, and `nexarm_client` negotiates its settings from those keys (see section 1).

## 1. History negotiation resets every RL episode (blocker)

- **What**: the RL models (`RLStateModel`, `QKVisionModel`, `QKPipelineModel`) start a new episode on
  every request that carries a single frame. They report `n_obs_steps = 1` so that the warmup plan
  starts an episode. The SRC client ignored `/health` and sent `--history` frames (default 8; the QK
  launcher used `--history 2`), so every plan after the first one carried at least two frames.
  `nexarm_client.negotiation.resolve_policy_settings` takes `history` from `/health["n_obs_steps"]`
  unless `--history` is given. With the default settings `nexarm-client` therefore sends one frame per
  request, and the policy restarts at step 0 on every plan.
- **SRC**: `Client.__init__` `history=HISTORY` (line ~304), `--history` (line ~693), `QKPipelineModel.predict`
  comment in `cloud/server.py` ("with --history 2 every later one carries two").
- **Workaround now**: always pass `--history 2` to `nexarm-client` for these servers.
- **Suggested target**: either `nexarm_rl.serve` advertises a separate history hint in `/health`
  (for example an extra key read by `resolve_policy_settings`), or `nexarm_client.negotiation` treats
  servers that report a stateful RL model specially. Do not change `n_obs_steps` of the models without
  also changing the warmup, which relies on it.

## 2. Joint limits and the range guard (`--joint-limits`, `--range-margin`, `--no-range-guard`)

- **What**: the SRC client loads the training joint ranges (`joints` in a joint-limits JSON) and rejects
  any plan whose arm commands leave the range by more than `--range-margin` (default 5 deg; the gripper is
  not checked). With `--execute` on the real arm a missing limits file is an error. The RL docs use
  `joint_limits_rl.json` (pawn) and `joint_limits_qk.json` (Queens Kiss, margin 5.05 in the launcher).
- **SRC**: `load_joint_limits` (line 68), `out_of_range` (line 116), check in `Client._run` (line ~561),
  CLI flags and loading (lines ~712-728, ~768-778).
- **Where they are now**: `load_joint_limits` and `out_of_range` are copied unchanged into
  `nexarm_rl/pawn/rehearsal_client.py`. The files are package data:
  `nexarm_rl/pawn/assets/joint_limits_rl.json`, `nexarm_rl/qk/assets/joint_limits_qk.json`.
- **Suggested target**: `nexarm_client/guards.py` (`load_joint_limits`, `out_of_range`), a `joint_limits`
  / `range_margin` argument of `nexarm_client.loop.Client` checked after `plan_problem`, and the three CLI
  flags in `nexarm_client/cli.py`.

## 3. Homing before the first plan (`--home`, `--home-pose`, `--home-speed`, `--home-gripper-speed`)

- **What**: drive slowly (half-cosine profile, peak 15 deg/s, gripper 30 points/s) to the training start
  pose (`start_pose` of the joint-limits file, or `--home-pose`) before the first plan. The move is outside
  the model history and the recording; every tick checks that the arm follows, a lag must be confirmed
  by a second read, a confirmed lag makes the arm hold where it is. The start comes from several
  agreeing reads (`stable_state`); dry-run only prints. The home pose must lie inside the training range.
  The RL policies were trained from that start pose, so this matters for them.
- **SRC**: `load_start_pose` (line 74), `parse_pose` (line 82), `home_path` (line 90), `Client.stable_state`
  (line 386), `Client.home` (line 412), CLI flags (lines ~730-745) and checks (lines ~779-795),
  call before `run` (after line 858). Tests: `tests/test_cloud_integration.py::test_home_*`,
  `test_client_home_*`.
- **Partly there**: `nexarm_client.robots.wait_stable_state` waits for two agreeing reads before plan 1,
  but it does not move the arm and it raises instead of retrying through `TimeoutError` replies.
- **Suggested target**: `nexarm_client/homing.py` (`home_path`, `parse_pose`, `load_start_pose`, a
  `home(robot, target, ...)` function using `wait_stable_state` or a port of `stable_state`), CLI flags in
  `nexarm_client/cli.py`.

## 4. Full-plan checks with step and chunk-span limits

- **What**: the SRC jump guard checks the first command against the measured state (`--arm-jump` 15,
  `--gripper-jump` 30), every step against the previous one (`--step-arm-jump` 10,
  `--step-gripper-jump` 25) and every command against the measured state (`--chunk-arm-span` 45,
  `--chunk-gripper-span` 60; the QK launcher used `--arm-jump 25 --gripper-jump 100
  --chunk-gripper-span 100`). `nexarm_client.loop.Client.plan_problem` instead limits each command
  against the previous one by `--arm-jump` / `--gripper-jump` (so the step limit becomes 15 instead of
  10, or 25 with the launcher values) and optionally `--max-arm-travel`.
- **SRC**: `check_plan` (line 138), call in `Client._run` (line 548), flags (lines ~666-690).
- **Partly there**: `check_plan` is already in `nexarm_client/guards.py` (added for `sim_web.py`), but
  `loop.Client` and the CLI do not call it. `RehearsalClient` calls it on top of `plan_problem`.
- **Suggested target**: optional `step_*` / `chunk_*` arguments on `loop.Client` that call
  `guards.check_plan`, and the four CLI flags.

## 5. Plans of any length

- **What**: the RL server answers 3 commands per plan; after the episode horizon it keeps answering with the
  held last command. `nexarm_client.guards.plan_commands` requires exactly `plan_steps` commands.
  This works only because `plan_steps` is negotiated from `/health["n_action_steps"]` (3). The SRC
  client accepted any non-empty plan.
- **SRC**: `Client._run` uses `answer["commands"]` as is (line ~530); `check_plan` only rejects empty plans.
- **Suggested target**: nothing has to change as long as `/health` reports `n_action_steps`; keep in mind
  that `--plan-steps` must not be forced to another value for these servers. `RehearsalClient` takes the
  length from every answer.

## 6. Scene image size for the three-stage Queens Kiss pipeline (`--scene-size`)

- **What**: the pipeline measures the King on the native 640x480 scene image, while the wrist image stays
  256x256 as in training. The SRC client resized only the scene image to `--scene-size` (`native` or
  `WxH`) and always squashed the wrist image to 256x256 with `cv2.resize(..., INTER_AREA)`.
  `nexarm_client` has only `--resize` / `--no-resize`, which applies to both cameras, and resizes with
  `resize_for_flux3` (bilinear, antialiased torch interpolation), which is not bit-identical to the
  SRC resize. The QK vision policies were trained on images that went through the SRC path, so check
  both differences before a real run.
- **SRC**: `encode_image(rgb, quality, size)` (line 48), `Client.observe` (line 334), `--scene-size`
  (line ~688) and parsing (lines ~749-757).
- **Suggested target**: a per-camera size option in `nexarm_client.loop.Client` (`scene_size`,
  `wrist_size`) and `--scene-size` in the CLI; an option to use the SRC `cv2.INTER_AREA` resize if the
  QK policies turn out to be sensitive to the interpolation.

## 7. Camera guard (`--no-camera-guard`)

- **What**: stop the run when a camera freezes (same image 6 times over 0.2 s) or when the wrist camera
  shows the scene camera's picture (correlation > 0.6 twice in a row). Found on 2026-12-21 in two of 13
  Queens Kiss runs, where the policy kept steering by a broken wrist image. On by default on the real arm.
- **SRC**: `CameraGuard` (line 243), use in `Client.observe` / `_camera_stop` / `_run` (lines ~337-341,
  504-507), flag (line ~725), construction (line 839). Tests: `test_client_camera_guard_stops_on_a_failed_camera`.
- **Suggested target**: `nexarm_client/camera_guard.py` and an optional `camera_guard` argument of
  `loop.Client`.

## 8. Run recording and `review_run` (`--record-dir`, `--no-record`)

- **What**: record every tick's camera images (exactly the JPEGs sent to the server), state and last
  command to `ticks.jsonl` + `ticks/*.jpg`, the full plans, rejections, home moves and the stop reason to
  `plans.jsonl`, and the CLI settings to `run.json`; ticks are buffered while the arm moves and written
  while waiting for the server. Default `outputs/runs/<time>_<mode>`, never reusing a directory
  (`free_record_dir`). `cloud/review_run.py` prints per-plan latency and repeated (frozen) camera images
  and renders a side-by-side video. The Queens Kiss protocol and `nexarm_rl.qk.tools.extract_tosses`
  / `nexarm_vision.tools.extract_run_frames` read such run folders.
- **SRC**: `Client.__init__` recording fields (lines ~316-332), `observe` (line 334), `flush_recording`
  (line 354), `record_plan` (line 372), `run` (line 495), `free_record_dir` (line 639), CLI
  (lines ~705-711, ~808-822); `cloud/review_run.py` (125 lines). Tests:
  `test_client_records_camera_images_states_and_plans`, `test_free_record_dir_never_reuses_a_recorded_run`.
- **Partly there**: `nexarm_client` writes one JSONL log line per plan (`--log`) with a run header
  (`run_log.build_run_header`), but no images and no full plans.
- **Suggested target**: `nexarm_client/recording.py` (recorder used by `loop.Client`), and
  `nexarm_client/review_run.py` with a `nexarm-review-run` console script.

## 9. Fresh-state check and joint-frame check

- **Fresh-state check**: after a plan arrived, the SRC client reads the arm again and checks the plan's
  first command against that fresh read with the jump limits (`Client._run`, line 571). `nexarm_client`
  compares the fresh read with the state the plan was made from (drift against `--arm-jump` /
  `--gripper-jump`, or against the last command with the anchor guard). Both catch a garbled read, but the
  rejection condition differs.
- **Joint frame**: the SRC client printed the server's joint frame (`server_health`, `describe_server`)
  and refused `--execute` when the joint-limits file came from an SO-101-converted dataset but the server
  did not convert (`frame_mismatch`, lines 187-220, check at line ~850). `nexarm_client` checks the
  SO-101 mapping by SHA-256 instead (`negotiation.verify_mapping_compatibility`), which does not look at
  joint-limits files. The RL servers always run in the robot frame (`/health["joint_map"]` is None).
- **Where they are now**: `server_health`, `describe_server`, `frame_mismatch` are copied into
  `nexarm_rl/pawn/rehearsal_client.py` and used by `check_deployment`.
- **Suggested target**: move them to `nexarm_client/negotiation.py` together with the range guard
  (section 2), since `frame_mismatch` reads the joint-limits file.

## 10. Smaller differences

| SRC client | `nexarm_client` | Note |
|---|---|---|
| `--port` overrides `robot.port` of `--config` (`load_follower`, line 608) | no override | edit the YAML instead |
| `load_follower` resolves a relative `calibration_dir` against the config folder | not resolved | run from the repo root |
| `--timeout` default 5 s | default 30 s | the QK launcher used 20 s |
| `--config` may be combined with `--sim` (camera/calibration settings for the sim) | exactly one of `--config`, `--fake-robot`, `--sim` | `MujocoRobot(args.sim, args.video)` without `config_path` |
| prints `Task: ...` and the server's joint frame before connecting | prints `Server ready: ...` | cosmetic |

## 11. Launchers not ported

- `tools/run_queens_kiss.ps1` (starts `cloud/server.py --qk-policy ... --qk-model2 ...` and then the SRC
  client with `--joint-limits config/joint_limits_qk.json --scene-size 640x480 --history 2 --arm-jump 25
  --gripper-jump 100 --chunk-gripper-span 100 --range-margin 5.05 --record-dir outputs/runs/qk3_park_NN`).
  The server half maps to `python -m nexarm_rl.serve` with the same `--qk-*` flags (the calibration
  default is now `nexarm_vision/configs/...`, the joint limits are `nexarm_rl/qk/assets/joint_limits_qk.json`).
  The client half needs sections 1-8 first.
- `record-queens-kiss.cmd` / `dashboard-queens-kiss.cmd`: see `packages/nexarm-rl/README.md`.
