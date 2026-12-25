# Project status

Status: 2026-11-14. This file describes what was built, what came out of it and what is
open. Details on individual decisions are in `PORTING_NOTES.md`, operating the cloud is
covered in `packages/nexarm-train/README.md`.

## Summary

- The cloud path runs with the real model: one command rents an RTX 5090, loads
  FLUX 3 Action and provides the API. The client, on the other hand, fetched plans with a
  simulated arm and executed them at 30 Hz.
- On the real arm, only raw teleoperation has run so far. The client has never been
  connected to the arm.
- The bottleneck is the calibration of the follower. Without it the client does not start
  with the arm, and the units for the model are not right.

## What was built

| Part | Location | Task |
| --- | --- | --- |
| Plugin | `packages/lerobot-robot-nexarm/` | Serial protocol, follower and leader for LeRobot, calibration, conversion ticks ↔ degrees |
| Raw teleoperation | `nexarm_client/teleoperate_raw.py` | Leader drives follower without calibration, with camera preview |
| Deployment | `nexarm_train/backends/vast.py` | `up`, `status`, `down`: rent, set up, open tunnel, stop |
| Setup | `nexarm_train/setup_remote.sh` | Installation on the instance following the BFL guide, model download, server start |
| Server | `packages/nexarm-server/` | FastAPI with `/health` and `/predict`, runs on the instance |
| Client | `packages/nexarm-client/` | Loop on the laptop: observe, fetch plan, check, send 32 commands |

LeRobot is pinned to commit `2f05d8f64d62a865c368a9fdf0ba3d8423e28035`, on the laptop
and on the instance.

## How cloud inference works

1. `deploy.py up` searches for the cheapest verified RTX 5090, rents it and recognizes it
   later by the label `nexarm-f3a`.
2. `setup_remote.sh` installs LeRobot with Torch 2.11 (cu128) and NATTEN and downloads
   `flux-3-action-so101` and the required parts of `flux-3-action-base` at fixed revisions.
3. The server listens only on `127.0.0.1:8000` of the instance. The laptop reaches it through
   an SSH tunnel.
4. The client sends up to the last eight steps (two JPEGs, joint values, last
   command) and the task text. The server answers with 32 absolute commands.
5. The client checks the first command against the measured state (15°, gripper 30) and
   sends the 32 commands at 30 Hz. Without `--execute` it sends nothing.

## Results

### First real run on vast.ai (2026-11-14)

- Rented: RTX 5090 in Romania for $0.553/h.
- The installation went through: Torch 2.11.0+cu128 detects the card, LeRobot 0.7.1, NATTEN
  0.21.6. The model download took about three and a half minutes.
- The configuration of the checkpoint matches server and client: cameras
  `observation.images.scene` and `observation.images.wrist`, `n_obs_steps` 8,
  `n_action_steps` 32, `chunk_size` 42, 30 fps.
- Two bugs in the scripts occurred and are fixed (commit `9b1fe20`):
  - An aborted clone left a half `lerobot` folder behind, and the next run
    failed with `reference is not a tree`. The script now fetches only the pinned
    commit and repairs such a folder.
  - vast.ai reports a stopped instance as `exited`. `up` treated this as an error;
    now it starts it again. This fix has not yet been tested against vast.ai.

### Client against the real model, with a simulated arm

Run over 25 seconds with `--fake-robot --execute`, 9 plans:

| Measurement | Result |
| --- | --- |
| Model compute time per plan | 1.04 s |
| Transfer and tunnel | approx. 0.6 s |
| Latency at the laptop per plan | 1.66 s (first plan 2.80 s) |
| Command execution rate | 29.8 to 29.9 Hz |

- The arm would move for 1.07 s and then stand still for 1.66 s. The motion would therefore be jerky.
- The planned commands themselves say nothing. The simulated arm delivers gray images
  and the zero position, and with that the model moved `shoulder_lift` by a good 60°
  within one plan.
- The jump check only sees the first command of a plan. It does not catch a large motion
  within a plan.

### Tests without hardware

- With FastAPI: 219 passed (`uv run --with fastapi --with httpx pytest`), as of commit
  `d7e53aa`. In the plain plugin environment 216 passed, 3 skipped.
- The client also ran over real HTTP against the local mock server at just under 30 Hz.

### Recording by our colleague (2026-11-13)

Folder `C:\Users\mario\robot\lerobot-20261113T055149Z-1-001`, recorded at the arm with the
Hiwonder fork, not with this plugin.

- One dataset in format v3.0: 1 episode, 599 frames, 20 s, task "put the small box on
  top of the big box", cameras `scene` and `wrist` at 640×480.
- The joint values are raw ticks, not degrees. They are not usable for the model as they
  are, but can be converted afterwards with a real calibration.
- The two calibration files are placeholders from the fork (0 to 4095, zero point 2048).
- About 19% of the camera images are repeats. The cameras deliver about 25 images per
  second.
- The leader arm and the operator are in the image of the scene camera.
- The follower does not reach the leader everywhere: `shoulder_lift` at rest 3290 instead of
  3445, gripper open 2776 instead of 2833. It follows with a delay of about 3 steps.
- The gripper does not go below 1238 in this episode.

### More recordings (2026-11-13, afternoon)

Folder `C:\Users\mario\robot\lerobot-20261114T070646Z-1-001`: four datasets with a total of
29 episodes of the same task, including one set with 20 episodes (381 s).

- The joint values are now degrees and the gripper 0 to 100, exactly per the plugin's formula.
- Leader and operator are no longer in the image.
- Recorded with this plugin. Configuration and calibration have been in the same folder
  under `lerobot\env.Marius-…\env.Marius\nexarm-f3a\` since 2026-11-14.
- The follower calibration is valid and matches the recordings exactly. The
  zero points lie 7 to 19 ticks off the servo center 2048, so practically in Hiwonder's
  home position. All `drive_mode` are set to 0, signs were not adjusted.
- The gripper is mapped to 1195 to 2833. The `wrist_roll` range (1008 to 3147)
  contains no encoder wraparound.
- Value range of the 29 episodes (1st to 99th percentile): `shoulder_lift` −48 to 20°,
  `elbow_flex` −47 to 56°, gripper 0 to 97. The checkpoint was trained on 85 to 184°, 61 to
  179° and gripper 0.5 to 54.
- Episode 16 of the 20-episode set contains a read error at frame 156/157: all joints
  jump within one step.
- 22 to 31% of the camera images are repeats.

### Simulated arm in MuJoCo (2026-11-14)

The client replaces the arm with a MuJoCo model (`--sim`, today `nexarm_sim.robot` from the `nexarm-sim` package). The model
comes from `github.com/khanhthanhdev/lerobot-nexarm` and lies uncommitted in
`third_party/`.

- Run against the local mock server: the client gets rendered images, the arm
  holds its position, a video is written. About 18 steps per second in real time.
- Run against the real model: the arm did not move to the boxes, but raised
  `shoulder_lift` plan by plan until the jump check aborted in plan 4.
- The cause is very likely the zero position. The statistics in the checkpoint
  (`dataset_statistics.json`) show the range in which the model was trained
  (1st to 99th percentile, in degrees):

  | Joint | from | to |
  | --- | --- | --- |
  | `shoulder_pan` | −92 | 54 |
  | `shoulder_lift` | 85 | 184 |
  | `elbow_flex` | 61 | 179 |
  | `wrist_flex` | −24 | 81 |
  | `wrist_roll` | −125 | 60 |
  | `gripper` | 0.5 | 54 |

  The simulation started with `shoulder_lift` −1° and `elbow_flex` 18°, so far outside.
  The recordings from 2026-11-13 are also outside (`shoulder_lift` −49 to 28°).
- Second attempt with a shifted zero position (`shoulder_lift` and `elbow_flex` 90° in
  the CAD home position, gripper up to 54, start in the middle of the training range): the arm
  stretched out flat forward onto the table within four plans and did not move to the boxes.
  The shift is guessed; which pose corresponds to which angle at BFL is
  unknown. Further guessing at signs brings little.
- Replaying a real episode (episode 2 of the 20-episode set) in the simulation, side
  by side with the video: with the model's unchanged mapping the poses do
  not match. If `elbow_flex` is reversed, they roughly agree (arm above the box, gripper
  pointing down). `shoulder_pan` and `wrist_roll` move too little in the episode to
  check their direction. Since then the simulation uses the units of the recordings.
- From the same images: gripper 0 is open, at about 28 it holds the small box.
- The LeRobot docs say about this that these values belong to the calibration of BFL's own arm
  and are not a general SO-101 calibration. The intended approach is LoRA training
  on our own data with a consistently identical calibration.
- Assumptions: 0° is the CAD home position, gripper 100 is open.
- The other repo states 1195 as open and 2833 as closed for the follower gripper.
  If that is right, the real gripper needs `drive_mode` 1 so that 100 means open as on the SO-101.
  This needs to be checked at the arm.

## What has run on the real arm

- Raw teleoperation with the follower on COM13 and the leader on COM14.
- Recording with two cameras, but with the Hiwonder fork.

Not run: calibration with the plugin, `lerobot-teleoperate` and `lerobot-record` with
the plugin, the cloud client in dry-run or with `--execute`.

## Open points

- **Follower calibration.** The gripper measures 1191/1192, allowed is from 1195.
  `wrist_roll` jumps across the encoder limit. Zero points and signs per joint must be
  set by someone at the arm.
- **Loop rate with cameras.** In raw teleoperation one step took 38 to 43 ms,
  which would be less than 30 Hz.
- **Latency.** 1.66 s per plan leads to jerky motion. A closer instance or
  smaller requests could reduce the transfer share; the model itself needs 1.04 s.
- **Model on real images.** Whether the SO-101 checkpoint plans anything sensible on the NexArm without
  fine-tuning is untested.
- **Bridge mode.** The question of what the firmware does when leaving bridge mode is open in
  `PORTING_NOTES.md`.
- **Not built:** recording as a dataset in the client (`--record`), conversion of the
  fork recordings from ticks to degrees.

## Deviations from `CLOUD_BRIDGE.md`

The original planning in the workspace folder is outdated in these places:

- The code lives in the workspace packages under `packages/` (see the README).
- Instead of `session_start.py`, `session_stop.py` and `status.py` there is one `deploy.py` that
  also rents the instance itself. It does not need a `VAST_INSTANCE_ID`.
- `/predict` takes a list of up to eight steps (`frames`) instead of a single
  image pair, because the checkpoint expects eight steps of history.
- The response contains only `commands` and `seconds`, no `request_id` and no
  broken-down timings.
- The server does no warm-up run. The first plan therefore takes longer.
- In dry-run, `last_command` stays empty so that no commands count as sent that the
  arm never received.
- The fixed camera is called `scene` instead of `front` in the examples.

## Next steps

1. At the arm: calibrate the follower and resolve the two blockers (gripper limit, `wrist_roll`).
2. Run the client in dry-run with arm and cameras against the real model and look at the
   planned commands.
3. Only after that `--execute`, with coordinate limits set, a clear workspace and
   a person at the power switch.
4. Possible without the arm: send the recordings through the model and compare the plans with the
   human's commands, as soon as the 20 runs are there.
5. Possible without the arm: run the client with `--sim` against the real model and watch the
   video. This checks the loop and roughly the directions, but not whether the
   model solves the task.

## Keep an eye on costs

`Ctrl+C` only closes the tunnel. The instance keeps costing money until `uv run nexarm-vast
down` has run. `down --destroy` deletes it together with the model.
