"""Pi0.5 checkpoint (full fine-tune, expert-only or PEFT LoRA) with its saved processors."""

from pathlib import Path

from nexarm_contract.wire import snapshot_indices

from ..images import decode_image
from ..provenance import resolve_adapter_metadata, resolve_base_revision
from ..schema import PredictRequest


class Pi05Model:
    """PI0.5 checkpoint (full/expert-only or PEFT LoRA) with its saved processors."""

    policy_type = "pi05"

    def __init__(
        self,
        checkpoint: Path,
        n_action_steps: int | None = None,
        base_model: Path | None = None,
    ):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05 import PI05Config, PI05Policy

        self.torch = torch
        checkpoint = Path(checkpoint)
        config = PI05Config.from_pretrained(str(checkpoint))
        config.device = "cuda"
        if (checkpoint / "adapter_config.json").is_file():
            from peft import PeftModel

            base_path = str(base_model) if base_model is not None else str(config.pretrained_path)
            base_policy = PI05Policy.from_pretrained(base_path, config=config).eval()
            self.policy = PeftModel.from_pretrained(base_policy, str(checkpoint)).eval()
        else:
            self.policy = PI05Policy.from_pretrained(str(checkpoint), config=config).eval()

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": "cuda"}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.name = f"pi05 ({torch.cuda.get_device_name(0)})"
        self.n_obs_steps = config.n_obs_steps
        self.history_snapshots = 1
        self.image_indices = snapshot_indices(self.n_obs_steps, 1)
        steps = n_action_steps if n_action_steps is not None else min(32, config.n_action_steps)
        if not 1 <= steps <= config.chunk_size:
            raise ValueError(f"n_action_steps must be in 1..{config.chunk_size}, got {steps}")
        self.n_action_steps = steps
        is_adapter = (checkpoint / "adapter_config.json").is_file()
        meta = resolve_adapter_metadata(checkpoint if is_adapter else None)
        self.adapter_repo = meta["adapter_repo"]
        self.adapter_revision = meta["adapter_revision"]
        self.adapter_path = meta["adapter_path"] if is_adapter else str(checkpoint)
        base_rev_dir = base_model if base_model is not None else (checkpoint if not is_adapter else None)
        self.base_revision = resolve_base_revision(base_rev_dir)
        self.merged_lora = False

    def predict(self, request: PredictRequest) -> list[list[float]]:
        torch = self.torch
        frame = request.frames[-1]
        if frame.image_scene is None or frame.image_wrist is None:
            raise ValueError("missing image_scene or image_wrist on newest frame")
        # Unbatched single tick; PI05's preprocessor starts with to_batch_processor.
        batch = {
            "observation.state": torch.tensor(frame.state, dtype=torch.float32),
            "observation.images.scene": torch.from_numpy(decode_image(frame.image_scene)),
            "observation.images.wrist": torch.from_numpy(decode_image(frame.image_wrist)),
            "task": request.task,
        }
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.preprocessor(batch))  # (1, chunk_size, 6)
            commands = self.postprocessor(chunk)
        return commands[0, : self.n_action_steps].float().cpu().tolist()
