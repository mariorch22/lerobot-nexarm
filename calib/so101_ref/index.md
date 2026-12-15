# SO-101 Reference Poses (`lerobot/community_dataset_v3`)

Reference frames and joint vectors extracted for aligning NexArm joint conventions to `black-forest-labs/flux-3-action-so101` at revision `e2584b2698e3b88368854976e354af87ec9893c6` ("Use statistics for current LeRobot calibration").

- **Source dataset:** `lerobot/community_dataset_v3` → subset `Anybalsmith/pickplacelegocube3` (`robot_type: so101_follower`, 51 episodes, 21,526 frames, 30 fps)
- **Camera:** `observation.images.front_side` (640×480, facing the front of the SO-101 arm: **arm's left = image right**, **arm's right = image left**)
- **Machine-readable metadata:** [poses.json](poses.json)

## Dataset Quantiles vs. Checkpoint `e2584b26`

| Joint | Checkpoint `e2584b26` `state.q01`..`q99` | `Anybalsmith/pickplacelegocube3` `q01`..`q99` | Units |
|---|---:|---:|---|
| `shoulder_pan.pos` | `-37.97` .. `+35.29` | `-73.05` .. `+22.35` | deg |
| `shoulder_lift.pos` | `-99.32` .. `+43.08` | `-98.81` .. `+12.11` | deg |
| `elbow_flex.pos` | `-45.78` .. `+90.31` | `-7.84` .. `+99.55` | deg |
| `wrist_flex.pos` | `+22.99` .. `+95.70` | `+10.78` .. `+98.24` | deg |
| `wrist_roll.pos` | `-68.71` .. `+17.75` | `-3.01` .. `+68.06` | deg |
| `gripper.pos` | `+0.45` .. `+40.32` | `0.00` .. `+31.73` (max `38.65`) | % (`0` = closed, `100` = open) |

## Extracted Reference Poses

| File | Pose | Ep / Frame | `shoulder_pan` | `shoulder_lift` | `elbow_flex` | `wrist_flex` | `wrist_roll` | `gripper` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [01_rest_start.png](01_rest_start.png) | Rest pose at episode start (folded back) | 17 / 5 | -8.61 | -98.81 | +99.46 | +53.72 | +5.66 | 0.00 |
| [02_arm_raised.png](02_arm_raised.png) | Arm raised (mid-air over cup) | 17 / 215 | -48.03 | -35.49 | +35.21 | +82.23 | +26.07 | 6.05 |
| [03_reaching_forward.png](03_reaching_forward.png) | Reaching forward / wrist bent down | 26 / 204 | -50.04 | +10.50 | -18.62 | +98.06 | +22.00 | 5.84 |
| [04_pan_negative.png](04_pan_negative.png) | Shoulder pan extreme negative (arm left) | 0 / 372 | -80.33 | -22.06 | +33.48 | +81.96 | +15.18 | 5.84 |
| [05_pan_positive.png](05_pan_positive.png) | Shoulder pan extreme positive (arm right) | 40 / 304 | +24.72 | +1.49 | +42.18 | +40.78 | +70.70 | 29.42 |
| [06_wrist_flex_low.png](06_wrist_flex_low.png) | Wrist nearly straight (low `wrist_flex`) | 34 / 353 | +1.63 | +7.10 | +52.79 | +2.24 | +56.85 | 10.60 |
| [07_gripper_closed.png](07_gripper_closed.png) | Gripper closed (`0.0%`) | 24 / 99 | -41.05 | +15.00 | +4.12 | +67.09 | +25.91 | 0.00 |
| [08_gripper_open.png](08_gripper_open.png) | Gripper wide open (`38.65%`) | 25 / 168 | -28.36 | +12.11 | +22.52 | +56.36 | +35.01 | 38.65 |

## Visual Inspection & SO-101 Physical Direction Observations

From `front_side` (facing the robot from the front):

- **`shoulder_pan`:** `04_pan_negative` (`-80.33°`) swings to the **arm's left** (image right, over the green cup); `05_pan_positive` (`+24.72°`) swings to the **arm's right** (image left, over the Lego brick). So **`+shoulder_pan` = clockwise from above (arm turns right)**, **`-shoulder_pan` = counter-clockwise (arm turns left)**.
- **`shoulder_lift`:** `01_rest_start` (`-98.81°`) has the upper arm folded **all the way back**; `02_arm_raised` (`-35.49°`) raises it toward vertical; `03_reaching_forward` (`+10.50°`) and `07_gripper_closed` (`+15.00°`) lean the upper arm **forward past vertical**. So **`+shoulder_lift` = upper arm pitches forward/down** (from rest toward workspace), **`-shoulder_lift` = upper arm pitches back/up**.
- **`elbow_flex`:** `01_rest_start` (`+99.46°`) has the forearm **folded tightly in** against the upper arm; `02_arm_raised` (`+35.21°`) opens toward L-shape; `03_reaching_forward` (`-18.62°`) extends **upward past 90°**. So **`+elbow_flex` = elbow bends/closes** (forearm folds inward/down toward upper arm), **`-elbow_flex` = elbow extends/opens**.
- **`wrist_flex`:** `06_wrist_flex_low` (`+2.24°`) has the gripper nearly inline/tilted up relative to the forearm; `03_reaching_forward` (`+98.06°`) bends the gripper sharply **downward**. So **`+wrist_flex` = wrist pitches down** (toward table), **`-wrist_flex` = wrist tilts up**.
- **`wrist_roll`:** Comparing `04_pan_negative` (`+15.18°`, servo body on image right) → `08_gripper_open` (`+35.01°`) → `05_pan_positive` (`+70.70°`, jaw plane tilted further): verify exact sign carefully against NexArm `wrist_roll` in Step 3 using the wrist camera/joint axis.
- **`gripper`:** `07_gripper_closed` (`0.00%`) has jaws shut tight; `08_gripper_open` (`38.65%`) has jaws open wider than the Lego brick (`~32 mm` wide 2×4 Lego brick!). So **`0%` = closed, larger `%` = open**.

---

## Frame Previews

### 1. `01_rest_start.png` — `[-8.61, -98.81, +99.46, +53.72, +5.66, 0.00]`
![01_rest_start](01_rest_start.png)

### 2. `02_arm_raised.png` — `[-48.03, -35.49, +35.21, +82.23, +26.07, 6.05]`
![02_arm_raised](02_arm_raised.png)

### 3. `03_reaching_forward.png` — `[-50.04, +10.50, -18.62, +98.06, +22.00, 5.84]`
![03_reaching_forward](03_reaching_forward.png)

### 4. `04_pan_negative.png` — `[-80.33, -22.06, +33.48, +81.96, +15.18, 5.84]`
![04_pan_negative](04_pan_negative.png)

### 5. `05_pan_positive.png` — `[+24.72, +1.49, +42.18, +40.78, +70.70, 29.42]`
![05_pan_positive](05_pan_positive.png)

### 6. `06_wrist_flex_low.png` — `[+1.63, +7.10, +52.79, +2.24, +56.85, 10.60]`
![06_wrist_flex_low](06_wrist_flex_low.png)

### 7. `07_gripper_closed.png` — `[-41.05, +15.00, +4.12, +67.09, +25.91, 0.00]`
![07_gripper_closed](07_gripper_closed.png)

### 8. `08_gripper_open.png` — `[-28.36, +12.11, +22.52, +56.36, +35.01, 38.65]`
![08_gripper_open](08_gripper_open.png)
