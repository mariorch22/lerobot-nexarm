"""FLUX 3 Action SO-101 checkpoint with an optional PEFT LoRA adapter."""

import os
from pathlib import Path

from nexarm_contract.wire import snapshot_indices

from ..images import pad_frames, reconstruct_image_stack
from ..provenance import resolve_adapter_metadata, resolve_base_revision
from ..schema import PredictRequest

# Default weight layout of nexarm_train/setup_remote.sh: $NEXARM_WORKSPACE/lerobot/models/...
MODELS = Path(os.environ.get("NEXARM_WORKSPACE", "/workspace")) / "lerobot" / "models"
POLICY_DIR = MODELS / "flux-3-action-so101"
ENCODERS_DIR = MODELS / "flux-3-action-base"


class Flux3Model:
    """The SO-101 checkpoint with its saved processors, loaded as in the LeRobot F3A docs."""

    def __init__(
        self,
        adapter: Path | None = None,
        text_encoder_on_cpu: bool = False,
        *,
        policy_dir: Path | None = None,
        encoders_dir: Path | None = None,
        label: str | None = None,
        merge_lora: bool = False,
    ):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.flux3 import Flux3Config, Flux3Policy

        p_dir = Path(policy_dir) if policy_dir is not None else POLICY_DIR
        e_dir = Path(encoders_dir) if encoders_dir is not None else ENCODERS_DIR
        self.torch = torch
        config = Flux3Config.from_pretrained(str(p_dir))
        config.device = "cuda"
        config.video_vae_id = str(e_dir / "video_vae.safetensors")
        config.text_encoder_id = str(e_dir / "text_encoder")
        self.policy = Flux3Policy.from_pretrained(str(p_dir), config=config).eval()
        self.merged_lora = False
        if adapter is not None:  # optional LoRA adapter trained on our own data
            from peft import PeftModel

            self.policy = PeftModel.from_pretrained(self.policy, str(adapter)).eval()
            if merge_lora:
                self.policy = self.policy.merge_and_unload().eval()
                self.merged_lora = True
        # An adapter directory carries its own saved processors; otherwise use the base ones.
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config,
            pretrained_path=str(adapter or p_dir),
            preprocessor_overrides={"device_processor": {"device": "cuda"}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        if text_encoder_on_cpu:  # saves about 8 GiB of VRAM
            self.policy.frozen.text_encoder.cpu()
        gpu_name = torch.cuda.get_device_name(0)
        if label:
            effective_label = label
        elif adapter is not None:
            adapter_path = Path(adapter)
            if adapter_path.name == "pretrained_model" and adapter_path.parent.name:
                effective_label = adapter_path.parent.name
            else:
                effective_label = adapter_path.name
        else:
            effective_label = None
        self.name = f"{gpu_name} ({effective_label})" if effective_label else gpu_name
        self.policy_type = "flux3"
        self.n_obs_steps = config.n_obs_steps
        self.history_snapshots = int(getattr(config, "history_snapshots", config.n_obs_steps))
        self.image_indices = snapshot_indices(self.n_obs_steps, self.history_snapshots)
        self.n_action_steps = config.n_action_steps
        meta = resolve_adapter_metadata(adapter)
        self.adapter_repo = meta["adapter_repo"]
        self.adapter_revision = meta["adapter_revision"]
        self.adapter_path = meta["adapter_path"]
        self.base_revision = resolve_base_revision(p_dir)

    def predict(self, request: PredictRequest) -> list[list[float]]:
        torch = self.torch
        frames = pad_frames(request.frames, self.n_obs_steps)
        # History inputs need an explicit batch dimension: (1, T, ...).
        batch = {
            "observation.state": torch.tensor([f.state for f in frames])[None],
            # Anchor for integrating the predicted deltas into absolute commands.
            "observation.command_history": torch.tensor([f.last_command or f.state for f in frames])[None],
            "observation.images.scene": torch.from_numpy(
                reconstruct_image_stack(frames, "image_scene", self.image_indices)
            )[None],
            "observation.images.wrist": torch.from_numpy(
                reconstruct_image_stack(frames, "image_wrist", self.image_indices)
            )[None],
            "task": [request.task],
        }
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.preprocessor(batch))  # normalized, (1, 42, 6)
            commands = self.postprocessor(chunk)  # absolute degrees / gripper percent
        return commands[0, : self.n_action_steps].float().cpu().tolist()
