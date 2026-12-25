# LoRA training of FLUX 3 Action on NexArm data: preparation

Status: 2026-11-14. Based on BFL's guide "SO-101 with LeRobot", the LeRobot docs
`flux3.mdx` at the pinned commit and the code in `lerobot/policies/flux3`. Nothing has been
trained yet.

## Result

Training with the existing 29 episodes is technically possible right away. The data
meets the required format, and with the fixed statistics of the checkpoint not a
single value is clipped. Two things speak against a good result: the amount of data
is small (9.3 minutes; BFL mentions about 200 demonstrations for its example), and two
joints lie far outside the range the checkpoint knows.

## What the guide requires and what we have

| Requirement | Our recordings |
| --- | --- |
| LeRobot dataset v3, 30 Hz | met |
| Six absolute commands, six measured values, joint order as on SO-101 | met |
| Arm joints in degrees, gripper in percentage points | met |
| Task text per episode | met ("put the small box on top of the big box") |
| Cameras `observation.images.scene` and `observation.images.wrist` | met, no `rename_map` needed |
| The same calibration throughout, also later during inference | met for the recordings; the file lives with the recordings, not in the repo |
| One dataset | met with the cleaned set, see below |

## The checkpoint statistics stay fixed

The guide is clear: the normalization belongs to the checkpoint and is not replaced during
LoRA training. Other statistics would need a specially prepared base. The code
converts every value like this and clips at ±6:

    normalized = 2 × (value − q01) / (q99 − q01) − 1

BFL's own data thus lies roughly between −1 and 1. Our 29 episodes give:

| Quantity | 1st percentile | Median | 99th percentile |
| --- | --- | --- | --- |
| State `shoulder_pan` | −0.04 | 0.21 | 0.47 |
| State `shoulder_lift` | −3.67 | −3.14 | −2.31 |
| State `elbow_flex` | −2.85 | −2.26 | −1.09 |
| State `wrist_flex` | −0.82 | 0.00 | 1.21 |
| State `wrist_roll` | 0.13 | 0.33 | 0.51 |
| State gripper | −1.01 | −0.99 | 2.63 |
| Command steps of the five arm joints | −0.92 | around 0 | 0.52 |
| Command gripper (absolute) | −1.00 | −0.99 | 2.69 |

- Nothing is clipped; all values stay below 6.
- The command steps per time step fit well. The model predicts steps, not absolute
  angles; that is the part that counts.
- `shoulder_lift` and `elbow_flex` lie completely outside as state, and so does the closed
  gripper. The model receives these inputs in a range it has never
  seen. According to the guide, the heads for state and action are fully trained during LoRA and
  can learn this; whether 29 episodes are enough for that is open.

## Open decisions

1. **Offset for `shoulder_lift` and `elbow_flex`?** Adding 156° and 133° puts
   both in the middle of the checkpoint's range. The command steps do not change as a result.
   Against it: we do not know which pose corresponds to which angle on BFL's arm.
   An offset makes the numbers familiar, but possibly with the wrong meaning, and it
   would be an additional conversion that must be identical in training and inference.
   Recommendation: train without an offset first, use the offset only as a second attempt.
2. **Gripper direction.** In our data 0 is open and 100 is closed. The checkpoint
   has seen 0.5 to 54; which direction it means is not stated anywhere. On the SO-101 in LeRobot,
   100 is usually open. For training this is not critical, as long as recordings and
   inference use the same calibration.
3. **More data.** More episodes of the same task with unchanged calibration and
   camera position are the safest lever.

## The training dataset

`outputs/datasets/nexarm_f3a_stack_boxes_v1` (not committed, 265 MB): 18 episodes,
9,790 frames, 5.4 minutes. Built with `lerobot-edit-dataset` from the 20-episode set from
2026-11-13 (`nexarm_f3a_stack_boxes_20261113_170045`), without two episodes:

- Episode 0: 40 s up to the time limit, the follower jumps 34° to the leader position at the start.
- Episode 16: read error, all joints jump within three frames.

In all 18 episodes the small box lies on the big one at the end (spot check on the first and
last image of the scene camera). Checked against the original: states and commands are
identical, the video frames match at the start, middle and end of five episodes.

Next to it lies `nexarm_f3a_stack_boxes_v1.calibration` with `follower.json`, `leader.json`
and the `record.yaml` of the recording. From now on this calibration belongs to the model.

Not used: the nine episodes of the three small sets (different camera position, different
object, person or hand in the image, all ended at the 20 s limit).

Known weaknesses of the data:

- 24 to 35% of the scene camera images and 21 to 26% of the wrist camera images are
  repeats; the cameras effectively deliver 20 to 23 images per second.
- The timestamps are nominal. Whether the recording loop really held 30 Hz cannot be read
  from the files.
- Episodes 15 to 17 (formerly 17 to 19) end while the gripper is still at the box.
- The default setting holds back the last 20% of the episodes for evaluation. That leaves
  about 14 for training.
## Training

On the rented instance, LeRobot, model and encoder are already in place the way the guide
requires (`/workspace/lerobot`, `models/flux-3-action-so101`, `models/flux-3-action-base`).
The call according to the guide, extended with `--dataset.root` for a local dataset:

```sh
cd /workspace/lerobot && source .venv/bin/activate
python -m lerobot.scripts.lerobot_train \
  --config_path=examples/flux3/lora.json \
  --policy.path=models/flux-3-action-so101 --policy.device=cuda \
  --policy.video_vae_id=models/flux-3-action-base/video_vae.safetensors \
  --policy.text_encoder_id=models/flux-3-action-base/text_encoder \
  --dataset.repo_id=local/nexarm_f3a_stack_boxes_v1 --dataset.root=/workspace/data/nexarm_f3a_stack_boxes_v1 \
  --output_dir=outputs/nexarm_lora
```

The default setting: one GPU, batch 2, accumulation 4, 10,000 micro-steps (2,500
optimizer steps), rank 32, BF16, gradient checkpointing, EMA 0.999. A checkpoint is saved
every 500 micro-steps.

Not known:

- whether the training fits into the 32 GB of an RTX 5090; the guide only says to check
  the memory requirements on your own hardware,
- how long 10,000 micro-steps take and what they cost,
- whether `--dataset.root` works like this with the merged dataset.

A short trial run with `--steps=40` cheaply clarifies the first two points.

## Afterwards: inference

`lerobot-rollout` from the guide needs model and arm on the same computer and does not fit
our setup. Our inference server (`nexarm-server`) has `--adapter` for this: it loads the
base checkpoint and the trained adapter on top of it. The client stays unchanged.

Order for the first test:

1. Client with `--sim` against the trained model. The simulation uses the same
   units as the recordings.
2. Client with the real arm in dry-run.
3. `--execute`.

The guide recommends comparing the normal and the EMA adapter with the same starts;
EMA is not automatically better on the SO-101.
