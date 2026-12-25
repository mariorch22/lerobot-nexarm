# lerobot-nexarm

A standalone LeRobot plugin for the Hiwonder NexArm with HX-30HM servos. It provides
a CommProtocol motor bus, `nexarm_follower` and `nexarm_leader`, and leaves upstream
LeRobot untouched. It targets exactly one commit:
`2f05d8f64d62a865c368a9fdf0ba3d8423e28035`.

The Python distribution name is **`lerobot_robot_nexarm`**. Plugin discovery at the
pinned commit needs this prefix. Importing the package registers both device types.
The agent that wrote this package never connected or moved the hardware; the
automated tests run against serial and camera mocks only.
Source comparison, decisions and limits are in [PORTING_NOTES.md](PORTING_NOTES.md).

## Repository layout

The repo is a uv workspace with eight packages and one lock file. Arrows point to what
a package may import; `tests/test_architecture.py` enforces it.

| Package | Import name | What it holds | Depends on |
|---|---|---|---|
| `packages/nexarm-contract` | `nexarm_contract` | joint names, NexArm ↔ SO-101 mappings `v1`/`v2`, wire constants (stdlib only) | – |
| `packages/lerobot-robot-nexarm` | `lerobot_robot_nexarm` | the LeRobot plugin: motor bus, `nexarm_follower`, `nexarm_leader` | contract, LeRobot |
| `packages/nexarm-client` | `nexarm_client` | laptop runtime: policy client loop, replay eval, raw teleop, diagnostics | contract, plugin |
| `packages/nexarm-server` | `nexarm_server` | GPU inference server for FLUX 3 Action and Pi0.5 | contract |
| `packages/nexarm-train` | `nexarm_train` | LoRA recipes, vast.ai/Colab/Modal backends, Lab13, dataset builders | contract (+ ships the server) |
| `packages/nexarm-sim` | `nexarm_sim` | calibrated MuJoCo twin: robot, cameras, lighting, chess scene, sim-vs-real validation | contract, plugin |
| `packages/nexarm-vision` | `nexarm_vision` | Queens Kiss king detection: board-camera geometry, Multi48 net, capture tools | contract, sim |
| `packages/nexarm-rl` | `nexarm_rl` | pawn-move and Queens Kiss RL (residual SAC, BC, phase 2), RL policy serving | sim, vision, client, server |

Everything else is not Python: `configs/` (LeRobot CLI configs), `deploy/uni/` (Slurm
scripts for the Uni server), `deploy/sztu/` (RL and vision jobs on the SZTU cluster), `docs/` and
repo-level tests in `tests/`. Commands below
run from the repo root, because configs and outputs use paths relative to it.

`nexarm-sim`, `nexarm-vision` and `nexarm-rl` are ported from Marius Keck's
[BlackForestLabFluxAction3](https://github.com/marius788/BlackForestLabFluxAction3). The MuJoCo
simulation needs the arm model in `third_party/khanhthanhdev-lerobot-nexarm` (not committed); trained
RL and vision weights are not in git either (`policies/` or `NEXARM_POLICY_DIR`). Details are in the
package READMEs.

## Installation on Windows with uv and Python 3.12

In PowerShell, inside the existing `lerobot-nexarm` repo:

```powershell
# The upstream LFS test images are not needed to build the packages.
$env:GIT_LFS_SKIP_SMUDGE = "1"
# Creates .venv with Python 3.12, the pinned LeRobot and all five packages (editable):
uv sync --locked
uv run pytest
```

`uv sync` installs the workspace packages in editable mode, so code changes are live
without reinstalling. To install only the plugin next to an existing pinned LeRobot,
`uv pip install -e packages/lerobot-robot-nexarm` works as well.

With `uv run` you don't need to activate the venv. If you want to:
`.\.venv\Scripts\Activate.ps1`. Do not install `hiwonder-fork` or `old/finsh` into
the same environment, since both use the import name `lerobot`.
`core_scripts` pulls in the dependencies of the standard CLIs.

On the GPU server, `uv sync --locked --extra cloud` adds the upstream `flux3` extra
**at the same git commit** (the server package has the same as `nexarm-server[flux3]`).
The plugin itself never loads a model.

## Finding ports and cameras

A human runs these during hardware setup:

```powershell
uv run lerobot-find-port
uv run lerobot-find-cameras opencv
```

The examples use the ports last assigned on our setup: follower `COM13`, leader
`COM14`. Look them up again if you plug in differently; camera indices `1`/`2` are
placeholders. `lerobot-find-port` is a generic enumeration tool and takes no
`--robot.type`. While the arm runs, Hiwonder's PC tool and serial monitors must not
hold the same port.

The examples configure `scene` (fixed external camera) and `wrist` at 640×480,
30 fps, `MJPG`. `fourcc`, indices and names are all configurable; after renaming a
camera, check the dataset and policy mapping too. The F3A SO-101 checkpoint we
checked calls the external camera `scene`, so the examples use that name directly.

## Raw teleoperation like in `old`, without the calibration dialog

For the first test with the leader there is the same raw-value flow as in `old`.
Run it from this repo; the ports last assigned were follower COM13 and leader COM14:

```powershell
uv run --locked nexarm-teleop-raw --follower-port=COM13 --leader-port=COM14
```

**This command can move the arm.** The leader gets torque off, the follower gets
bridge on and torque on, exactly as in the old normal teleoperation mode. The script
reads follower and leader positions, applies the unchanged shoulder mirroring and
gripper formula, and sends raw targets. The extra position read after each write is
kept. Without `--camera-config` no cameras are opened. There are no calibration
files, no model and no recording. The default rate is 30 Hz; you can pass something
like `--fps=20 --duration=10`. Ctrl+C ends the run, sends the bridge exit command and
closes both ports. As in `old`, disconnecting sends no extra torque-off to the
follower.

The same raw mode **with cameras and live images in Rerun**:

```powershell
uv run --locked nexarm-teleop-raw --follower-port=COM13 --leader-port=COM14 --camera-config=configs/teleoperate.yaml
```

The script takes its camera read path from the vendor fork and uses the current
LeRobot cameras. It reads only `robot.cameras` from the
[existing YAML](configs/teleoperate.yaml): `scene` on index 1 and `wrist` on
index 2, each 640×480, 30 fps, MJPG. Adjust indices and names there to match your
setup and find the cameras with `uv run lerobot-find-cameras opencv`. The COM ports
still come from the two CLI arguments. Calibration fields, `fps` and `display_data`
in the YAML are ignored for this call.

With `--camera-config` the Rerun viewer opens by default and shows the images plus
raw joint values in encoder ticks. Rerun is already part of `core_scripts`. To keep
the viewer responsive, live images are sent as timestamped JPEG (quality 80); this
does not change camera settings or motor values. `--no-display-data` reads the same
cameras without a viewer, and `--display-data` shows raw positions even without a
camera config. Cameras warm up before the serial ports open. The Windows fallback to
a fresh frame on stale images is kept. Ctrl+C or a camera or serial error closes
ports, cameras and viewer. This call can also move the arm and does not need a
finished calibration.

Show the **teleoperation rate you actually get** with `--show-fps`:

```powershell
uv run --locked nexarm-teleop-raw --follower-port=COM13 --leader-port=COM14 --camera-config=configs/teleoperate.yaml --show-fps
```

Once per second it prints `Measured FPS` with loop iterations per second. `loop` is
the mean time including the FPS limiter, `work` the time without that wait, and
`target` the value set with `--fps`. On exit it also prints `Overall FPS`. The
measurement covers serial, camera reads and Rerun: it times the whole teleoperation
loop, not the camera sensor's own frame rate. Timing and rate limiting use
`perf_counter()`, because on Windows with Python 3.12 `monotonic()` is too coarse
for single 30 Hz iterations. For a comparison, turn the viewer off with
`--no-display-data` or drop the camera config entirely.

The so-called calibration in `old` only wrote a blanket `0..4095`, offset `2048` and
`drive_mode=0` for every axis. Raw teleoperation doesn't need that file, so the
script creates no placeholder and never changes an existing calibration. Both arms
must answer position reads before the first target is sent; a timeout is reported
with role and port. Whether the torque-on start sequence fixes the position timeout
seen so far still has to be checked at the arm.

The F3A SO-101 checkpoint is a different story: normal plugin operation needs joint
angles and gripper percentages in the matching reference frame, which requires the
measured zero points, ranges and signs. The standard CLI examples below are for this
normalized mode.

## Calibration: follower first, then leader

**The following commands open real devices. They are meant for the human hardware
acceptance test.** Support the arm mechanically when torque is turned off.
Calibration stays torque off the whole time.

```powershell
uv run lerobot-calibrate --robot.type=nexarm_follower --robot.port=COM13 --robot.id=follower --robot.calibration_dir=calibration/follower
uv run lerobot-calibrate --teleop.type=nexarm_leader --teleop.port=COM14 --teleop.id=leader --teleop.calibration_dir=calibration/leader --teleop.follower_calibration_path=calibration/follower/follower.json
```

Run each shell command on its own at the `PS ...>` prompt. While calibration waits
for ENTER, don't paste further `uv run ...` commands: it is an input dialog of the
program. Ctrl+C aborts without saving a new calibration. In normalized plugin mode,
start teleoperation only after both calibrations have finished.

The interactive routine:

1. Put the arm in the SO-101 middle/reference pose and press ENTER. The six raw
   positions are stored as host-side zero points `homing_offset`. Match the pose on
   the real arm; no servo offsets are written.
2. Move each joint slowly through its usable range, one after another. ENTER starts
   and stops the recording for each joint. All six axes are monitored while
   recording and no joint is driven automatically. The `raw`, `min`, `max` display
   shows the measured values of the current joint. If its value doesn't change, the
   routine aborts right after that joint. Don't force a blocked joint; check the
   port assignment and torque release instead.
3. A jump of more than 2048 ticks between samples is treated as a possible
   `4095↔0` encoder wrap and aborts with an error instead of correcting the wrap.
   Moving too fast can also trigger this conservative abort. The error names the
   joint, previous and current raw value, the difference and both full measurement
   vectors. Since all joints are monitored, a gripper outlier can also abort during
   the base recording. The message alone does not prove a real encoder wrap.
4. Check the saved file and set the directions by hand. Torque stays off; disconnect
   and reconnect both devices before controlling them.

The examples use `calibration/follower/follower.json` and
`calibration/leader/leader.json` relative to the working directory. Without
`calibration_dir`, LeRobot's default paths apply:
`HF_LEROBOT_CALIBRATION/robots/nexarm_follower/<id>.json` and
`HF_LEROBOT_CALIBRATION/teleoperators/nexarm_leader/<id>.json`.
The default base is `HF_HOME/lerobot/calibration`; environment overrides are honored.

Each of the six entries holds `id`, `drive_mode`, `homing_offset`, `range_min` and
`range_max`. **`drive_mode: 0` means sign +1, `1` means −1.** For the gripper, `1`
flips the percentage scale to `100-v`. Which side is open is measured by a human at
the arm; there is no assumed default. The follower gripper range must lie within
`[1195, 2833]`.

The leader points to **the same file as the follower via
`follower_calibration_path`**. Its raw values first go through the unchanged
shoulder mirroring `4096-pos` and the gripper formula `2833+(pos-2048)*4`. Clamping
and normalization with the follower calibration come after that. The directions in
the leader's own measurement file are not applied to teleop actions on top. To change
a direction, edit the follower file and **restart both devices**.

Incomplete or invalid calibrations and the old blanket signature (all axes
`0..4095`, offset `2048`, `drive_mode=0`) are rejected. Without a valid calibration
no actions are sent. A reconnect is needed even after an automatic first
calibration. On abort, torque is turned off, the follower leaves the bridge and the
previous file is kept.

## Units and the F3A contract

The default is **degrees for the five arm joints and `[0,100]` for the gripper**.
The [SO-101 model card](https://huggingface.co/black-forest-labs/flux-3-action-so101#calibration-and-normalization)
confirms these units. Checked checkpoint revision:
`e2584b2698e3b88368854976e354af87ec9893c6`.
The seven config and normalizer files were downloaded without model weights; see the
[check report with hashes and quantiles](reference/contract_report.json).

Degrees are computed as `sign*(raw-homing_offset)*360/4095`. The measured reference
zero, software signs, `round()` on the way back and clamping to the calibrated raw
limits are deliberate NexArm extensions over the pinned SO driver. These units alone
do not make an SO-101 checkpoint geometrically transferable to the NexArm.

`use_degrees: false` offers `[-100,100]` for the arm axes instead, centered on the
measured range. For the checked checkpoint, **leave it true**; leader and follower
must use the same mode. The F3A processors do their own model normalization and delta
integration and must never get raw NexArm encoder values as input. The plugin already
passes hardware values to LeRobot and recorded datasets in degrees and percent.

## Teleoperation and recording

First adjust ports and indices, run both calibrations and check the directions at
the arm. The examples use the same calibration paths as above.

For a first test without cameras there is a separate config. With the ports last
assigned on our setup, follower COM13 and leader COM14:

```powershell
uv run lerobot-teleoperate --config_path=configs/teleoperate_no_cameras.yaml --robot.port=COM13 --teleop.port=COM14
```

A CLI override with `--robot.cameras="{}"` does not reliably clear camera entries
already read from the YAML with the pinned parser. Use the separate config instead,
and check the COM assignment again on other hardware.

```powershell
uv run lerobot-teleoperate --config_path=configs/teleoperate.yaml
uv run lerobot-record --config_path=configs/record.yaml
```

The recording example records ten episodes locally. Adjust dataset name, task and
timing, then check the episodes in the dataset visualizer.
`send_action()` returns the normalized, rounded and clamped **targets that were
sent**, and LeRobot stores those as actions. Measured values stay observations.
`readback_after_write: true` keeps the extra CMD 96 read after CMD 97. Set it to
`false` only after a human has checked the timing.

The inference example needs a checkpoint that fits your own setup:

```powershell
uv run lerobot-rollout --config_path=configs/inference.yaml --policy.path=YOUR_ADAPTED_CHECKPOINT
```

It sets `return_to_initial_position: false` because the plugin does not report a
hold capability. F3A adaptation and the policy server are not part of this package.

## Troubleshooting

- **Follower does not move:** check port and role. The driver sends CMD 68 with `1`
  on connect and with `0` on disconnect; the firmware must support the LeRobot bridge
  mode. Without a valid calibration, or after calibrating without reconnecting,
  actions are blocked on purpose.
- **Torque on disconnect:** the vendor default `disable_torque_on_disconnect: false`
  is kept, so the disconnect sequence sends no torque-off in normal operation. What
  the firmware actually does after leaving the bridge has to be checked by a human.
  Calibration, aborts and failed connects turn torque off regardless.
- **Leader timeout / checksum:** the known firmware bug requires accepting both the
  full and the short checksum. This tolerance stays as it is. Debug text is skipped;
  position reads are tried three times.
- **Follower doesn't answer during calibration:** with the follower port confirmed
  and external power on, a human can dump the transport:
  `uv run --locked nexarm-diagnose --port=COM13`.
  Support the arm first. The call uses the same bridge and torque-off path, sends no
  position targets and needs no calibration. It prints TX and received RX bytes and
  sends the bridge exit command when it ends. A timeout without RX and received but
  unparseable frames are different findings.
  To test the suspicion that opening the port restarts the board:
  `uv run --locked nexarm-diagnose --port=COM13 --startup-wait=2`.
  Only this diagnostic call waits before the first bridge command; normal driver
  behavior is unchanged and RTS/DTR are not toggled. This is an unconfirmed
  hypothesis, not a firmware fix.
  Adding `--probe-before-torque-off` reads once before the torque-off command to see
  whether that command matters. The initial hardware torque state is unknown here;
  the test still sends neither torque-on nor position targets. This option is not a
  calibration mode and does not change the production driver.
  `--inactive-control-lines` is another explicit diagnostic comparison: DTR and RTS
  are set to False before opening, to look for an RTS/DTR-triggered reset. Example:
  `uv run --locked nexarm-diagnose --port=COM13 --startup-wait=2 --inactive-control-lines`.
  The default keeps the original port opening. Whether this option has any effect on
  the actual NexArm board is not proven yet; it is neither a firmware update nor a
  change to the installed robot driver.
  If the follower stays silent, the USB link can be checked independently of the
  servo bridge. Support the follower, switch it off and unplug USB; then switch it
  on, plug USB back in and wait for it to boot. In normal firmware mode:
  `uv run --locked nexarm-diagnose --port=COM13 --controller-probe --startup-wait=5 --inactive-control-lines`.
  This mode sends only the vendor's CMD 1 firmware version query and no bridge,
  torque or position commands. A version confirms controller communication; a
  timeout does not identify the installed firmware. Inside an active bridge this
  query is unreliable. It is a hardware test and is not run by the agent.
- **0/4095 outliers despite a successful reply:** a human test showed a CMD 96
  packet with a valid checksum but values like -1 and 21197. The old driver clamps
  such values and can hide invalid readings that way. The plugin, the raw script and
  the diagnostic therefore use `ValidatedNexArmMotorsBus`: position replies must
  carry CMD 96, exactly twelve bytes and six values in 0..4095. Invalid replies are
  logged with a warning and requested again within the existing three attempts. If
  all attempts fail, the read aborts. The diagnostic shows how many position replies
  were discarded. Last known values are never used as a substitute. Real 0/4095
  values stay allowed, and wrap detection and the separate gripper calibration limit
  remain. The original `bus.py` is unchanged.
- **Port busy:** close Hiwonder's tool, the Arduino monitor and other LeRobot
  processes.
- **Stale camera frames:** the Windows fallback waits for a new frame via
  `async_read`. Close other camera programs and check indices and `fourcc`.
- **Rerun memory limit / transport errors:** the viewer keeps a limited history, and
  dropping old data at the memory limit is expected. The raw script sends live images
  compressed and timestamped. A gRPC transport error means the viewer connection was
  lost; it doesn't tell you why. Stop the old run with Ctrl+C, close the old Rerun
  window and start again. `--no-display-data` lets you compare the teleoperation rate
  with cameras still active but no viewer.
- **WSL:** attach serial USB devices to WSL with usbipd first. USB cameras under WSL
  are unreliable; the examples target native Windows with COM ports.
- **Plugin missing:** make sure the package is installed in the same environment as
  the CLI. `Name: lerobot_robot_nexarm` in the distribution metadata is required at
  the pin; an arbitrarily named module on `PYTHONPATH` is not enough.

## Tests and bumping the pin

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The tests forbid real `serial.Serial` calls and replace the transport with byte
stream mocks. Discovery also runs in a fresh process, and the examples are checked
against the actual CLI dataclasses.

To bump, pick the new upstream commit deliberately and change **every** reference
together: the git URLs in `packages/lerobot-robot-nexarm/pyproject.toml` (dependency
and `cloud` extra), `packages/nexarm-server/pyproject.toml` (`flux3` extra) and
`packages/nexarm-train/pyproject.toml` (`data` extra), plus `LEROBOT_COMMIT` in
`nexarm_train/setup_remote.sh`, `lab13.py`, `backends/modal_train.py` and
`backends/modal_serve.py`. `git grep 2f05d8f6` lists them all. Compare discovery, base classes, calibration format,
motor units, camera and processor APIs and example schemas again. Rerun `uv lock`,
installation and tests; check the checkpoint revision and statistics separately. Add
the decisions to `PORTING_NOTES.md`. Only then repeat the human acceptance test:
torque-off position comparison with Hiwonder's tool, calibration and signs,
teleoperation, ten episodes and the dataset visualizer.

## Cloud inference (FLUX 3 Action on vast.ai)

`uv run nexarm-vast up` rents the cheapest RTX 5090, installs LeRobot with
FLUX 3 Action following BFL's instructions, downloads the SO-101 model, ships
`nexarm-server` and exposes the API at `http://127.0.0.1:8000`. `uv run nexarm-vast down`
stops the instance again. The laptop side is `uv run nexarm-client`. Requirements,
workflow and API are described in [packages/nexarm-train/README.md](packages/nexarm-train/README.md);
the Uni-Server variant is in `deploy/uni/`.

## Running RL / Queens Kiss policies on the real arm

The RL and Queens Kiss policies are served by `uv run nexarm-rl-serve` and driven by the same
`nexarm-client`. The launcher does both steps (dry-run by default, `-Execute` asks for `JA`):

```powershell
$env:NEXARM_POLICY_DIR = "C:\path\to\policies"   # default: policies\ in the repo root
powershell -ExecutionPolicy Bypass -File deploy\lab\run_queens_kiss.ps1 -FollowerPort COM23
powershell -ExecutionPolicy Bypass -File deploy\lab\run_queens_kiss.ps1 -FollowerPort COM23 -Execute
```

Client flags for these policies (all off unless given; F3A / Pi0.5 runs are unchanged):
`--joint-limits FILE` with `--range-margin` (range guard), `--home` (slow move to the training
start pose before plan 1), `--scene-size 640x480|native` (old cv2 image path, wrist 256x256),
`--src-plan-checks` or `--step-*` / `--chunk-*` (full-plan check), `--port COM..` (overrides the
YAML). On the real arm (`--config`) the camera guard and the run recording
(`outputs/runs/<time>_<mode>`) are on; turn them off with `--no-camera-guard` / `--no-record`.
Review a recorded run with `uv run nexarm-review-run outputs\runs\<run>`. Status and differences
from the old client: [packages/nexarm-rl/docs/CLIENT_GAPS.md](packages/nexarm-rl/docs/CLIENT_GAPS.md).
