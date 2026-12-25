# F3A SO-101 contract check

`contract_report.json` contains the revision, SHA-256, file sizes and the quantiles that were read.
Only the small contract of the checkpoint was downloaded,
no `model.safetensors`, no encoder and no other model weights.
The downloaded originals under `flux3-so101/` are local and gitignored.

Reproduction with an approved account logged in via `hf auth login`:

```powershell
$files = @(
  "config.json",
  "dataset_statistics.json",
  "policy_preprocessor.json",
  "policy_postprocessor.json",
  "policy_preprocessor_step_3_flux3_observation_history_normalizer.safetensors",
  "policy_preprocessor_step_4_flux3_action_target_normalizer.safetensors",
  "policy_postprocessor_step_0_flux3_action_history_unnormalizer.safetensors"
)
hf download black-forest-labs/flux-3-action-so101 @files --revision e2584b2698e3b88368854976e354af87ec9893c6 --local-dir reference/flux3-so101
uv run python -B -m nexarm_server.inspect_checkpoint reference/flux3-so101 --report docs/reference/contract_report.json
```

The script reads only local JSONs and small normalizer files. It checks that all
downloads have the same revision and that the quantiles match exactly between the
JSON and all three safetensors. It does not initialize any policy or hardware.

The numeric quantiles alone do not decide the unit here: all
state quantiles lie within ±100. The explicit statement `use_degrees=True`
in the [model card](https://huggingface.co/black-forest-labs/flux-3-action-so101#calibration-and-normalization)
sets degrees. Action quantiles describe deltas of the first five channels and
an absolute gripper, not absolute joint endpoints.
