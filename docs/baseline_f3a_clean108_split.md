# Baseline checkpoint: F3A LoRA `queenskiss_clean108_bs8_v1` (step 8500)

"Before" baseline for live evals before switching to a training run without `eval_split` and with an adjusted gripper mapping.

> **Important serving note:** For live evals use **`pretrained_model`** (not `pretrained_model_ema`). The constant EMA (`decay=0.999`) has not fully settled yet at 8,500 updates.

## Reference data

| Field | Value |
| --- | --- |
| **HF model repo** | `Mario12355/nexarm_lora_queenskiss_clean108_bs8_v1` |
| **Commit SHA** | `d87fb6aa46aeff487ca4de17654ce3686a27adae` (`2026-12-19 04:40:51+00:00`; folder upload before that: `95203652aaadbe60c739efcc8aae79fa7957dbf1`) |
| **HF tag** | `baseline-clean108-split-step8500` → `d87fb6aa46aeff487ca4de17654ce3686a27adae` |
| **Base checkpoint** | `black-forest-labs/flux-3-action-so101` (rev. `e2584b2698e3b88368854976e354af87ec9893c6`) |
| **Dataset** | `Mario12355/nexarm_queenskiss_clean108_so101` (SHA `4237bbc32ec71dcb5ed6310d0e52c28c33b8a8f6`, 108 episodes, 58,565 frames) |
| **Backend** | Modal (`cloud/modal_train.py`), app `nexarm-lora` (`ap-Zm8cN7bqLaYkK5ZGmcYbO8`), started `2026-12-19 07:23:55+08:00`, stopped `2026-12-19 12:44:40+08:00` (`state: stopped`, `tasks: 0`) |
| **Saved step** | `8500` of `15000` (`save_freq=500`, resumed from step `2000`) |
| **Epochs / samples** | `1.40` epochs (`68,000` samples on `48,666` train frames) |
| **Metrics (checkpoint log step 8500)** | `loss=0.178`, `action_mse=0.117`, `video_mse=0.112`, `grdn=0.479` |
| **Last Modal log before stop (step 8580)** | `loss=0.182`, `action_mse=0.126`, `video_mse=0.119`, `grdn=0.414` (aborted after step 8583: `Runner terminated.`) |

Last successful upload line in the Modal log:

```text
Training:  50%|█████     | 6505/13000 [5:14:01<5:30:36,  3.05s/step]== uploaded checkpoint step 8500 to Mario12355/nexarm_lora_queenskiss_clean108_bs8_v1
```

## Data split & hyperparameters

- **Split (`eval_split=0.2`, 1 task, `eval_steps=0`):**
  - Train episodes: **`0–85`** (86 episodes, 48,666 frames)
  - Never seen in training: **`86–107`** (22 episodes)
- **`batch_size` / `grad_accum`:** `8` / `1` (effective batch size `8`, `8,500` optimizer updates at step 8500)
- **Optimizer / LR:** AdamW, `lr=1e-4` (heads `5x = 5e-4`), `betas=[0.9, 0.999]`, `weight_decay=0.0`, `grad_clip_norm=1.0`
- **Augmentation:** `policy.augment=false`, `dataset.image_transforms.enable=false`
- **EMA:** `{"type": "constant", "update_after_step": 0, "decay": 0.999}`

## Gripper normalization

- Base quantiles stay fixed with F3A `conditioning="history"` (they are not overwritten by the dataset):
  - `action`: `q01=0.0`, `q99=40.733001708984375` (`clip=6.0`)
  - `state`: `q01=0.44999998807907104`, `q99=40.32400131225586` (`clip=6.0`)
  - `action_scale=2.0`, `action_channel_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 2.0]` (squared in `flow_loss` → `4.0×` weight for the gripper relative to individual arm joints)
- Mapping `calib/nexarm_to_so101.json`: `s=-1`, `k=1.0`, `o=100.0` (`q_so101 = 100 - q_nexarm`) → **`61.75%`** of the `action` gripper values (`36,163 / 58,565`) and **`61.82%`** of the `state` gripper values (`36,205 / 58,565`, together ~62%) lie above the base `q99`.

## Verification on Hugging Face (commit `d87fb6aa46aeff487ca4de17654ce3686a27adae`)

All 11 `.safetensors` headers were read via range request (the `data_offsets` end matches the file size exactly), all JSON files parse without errors, and `training_state/training_step.json` confirms `step: 8500` (`batch_size: 8`, `grad_accum_steps: 1`, `mixed_precision: "bf16"`).

### `.safetensors` (headers OK)

| File | Size (B) | Tensors | SHA-256 |
| --- | ---: | ---: | --- |
| `pretrained_model/adapter_model.safetensors` | 471,775,248 | 642 | `d4ce9cf0988f8a0ae63467597ab613850f91edf19d110c15eff5ca82a062ee65` |
| `pretrained_model/policy_preprocessor_step_3_flux3_observation_history_normalizer.safetensors` | 360 | 4 | `86b5d152c9df39a640248215469c97a3facf240d481ee0e3e29fd185b423e458` |
| `pretrained_model/policy_preprocessor_step_4_flux3_action_target_normalizer.safetensors` | 184 | 2 | `4f77ef797c9feff5fa6e851c68ac37723f4b3311e8b2bb71380f7f7c2883f6c4` |
| `pretrained_model/policy_postprocessor_step_0_flux3_action_history_unnormalizer.safetensors` | 184 | 2 | `4f77ef797c9feff5fa6e851c68ac37723f4b3311e8b2bb71380f7f7c2883f6c4` |
| `pretrained_model_ema/adapter_model.safetensors` | 471,775,248 | 642 | `c9bfacfc1de7fc61514ae09ffd70a5bded33a00565adced9c08bb17f428e6045` |
| `pretrained_model_ema/policy_preprocessor_step_3_flux3_observation_history_normalizer.safetensors` | 360 | 4 | `86b5d152c9df39a640248215469c97a3facf240d481ee0e3e29fd185b423e458` |
| `pretrained_model_ema/policy_preprocessor_step_4_flux3_action_target_normalizer.safetensors` | 184 | 2 | `4f77ef797c9feff5fa6e851c68ac37723f4b3311e8b2bb71380f7f7c2883f6c4` |
| `pretrained_model_ema/policy_postprocessor_step_0_flux3_action_history_unnormalizer.safetensors` | 184 | 2 | `4f77ef797c9feff5fa6e851c68ac37723f4b3311e8b2bb71380f7f7c2883f6c4` |
| `training_state/ema_state.safetensors` | 547,499,144 | 642 | `27b0c38316ff070344b260aa7606052771951cf00a7356053b8eb48e708bde22` |
| `training_state/optimizer_state.safetensors` | 867,901,456 | 1,920 | `d165d0386610361c8325b735c4cd43074efe87fb2cbbf161a184ddf3a2210874` |
| `training_state/rng_state.safetensors` | 15,712 | 8 | `c2096383663224410f6eee224189615a976b21f786f079d323630a253db18140` |

### JSON files (`pretrained_model/` & `training_state/`)

| File | Size (B) | SHA-256 |
| --- | ---: | --- |
| `pretrained_model/adapter_config.json` | 1,364 | `1808baba8110d6ea7fc58c3b3aca97676fbf53cb4718a3bfb4d957dace647bcc` |
| `pretrained_model/config.json` | 3,402 | `4e198fc36f23b9337677c3f384057f9960aaa07fe400189eb32bd9eab0574f2a` |
| `pretrained_model/train_config.json` | 10,904 | `46c41256874d3e9e078d53140933e6caca5e1e660a4393de111fb30d4ad13e8c` |
| `pretrained_model/policy_preprocessor.json` | 1,573 | `98053a263f6ec10dbf8df5835a567bd48aece9f7ec911cd8423b742ac568e639` |
| `pretrained_model/policy_postprocessor.json` | 536 | `becfefcda2c7116d31d83c8877b015d30dffaedbfce8fa2d854521b738b81d62` |
| `training_state/training_step.json` | 255 | `12ec221d66bddb35708d5b373ffa7e01ca8ae66324efd902e8acb093c18765c6` |
| `training_state/scheduler_state.json` | 284 | `d115c0fb63afc487bb14e12f4133c2ec91eed24a82e1ce855c044aac9fe03b13` |
