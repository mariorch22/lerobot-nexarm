"""Dry-run (default) or execute an ACT policy on the NexArm follower.

    uv run python scripts/rollout_act_lab13.py                     # dry-run: log 60 s
    uv run python scripts/rollout_act_lab13.py --execute           # real control
    uv run python scripts/rollout_act_lab13.py --duration 10       # short test
    uv run python scripts/rollout_act_lab13.py --config examples/nexarm/inference.yaml

Output is always appended to ``outputs/lab13/act_rollout.jsonl``.
Ctrl+C stops cleanly: the arm holds torque and the follower stays in bridge mode.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEFAULT_CHECKPOINT = PROJECT / "outputs" / "lab13" / "nexarm_act" / "pretrained_model"
DEFAULT_CONFIG = PROJECT / "examples" / "nexarm" / "inference.yaml"
LOG_PATH = PROJECT / "outputs" / "lab13" / "act_rollout.jsonl"
DATASET_REPO = "mario/nexarm_pick_lab13_20261126_162957"
DATASET_ROOT = Path.home() / ".cache" / "huggingface" / "lerobot" / DATASET_REPO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rollout_act")


def fail(msg: str) -> None:
    logger.error(msg)
    sys.exit(1)


def load_policy(checkpoint: Path):
    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import make_policy

    cfg = ACTConfig.from_pretrained(str(checkpoint))
    if not DATASET_ROOT.is_dir():
        fail(f"Dataset not found at {DATASET_ROOT}. Download it first with: hf download {DATASET_REPO}")
    ds_meta = LeRobotDatasetMetadata(repo_id=DATASET_REPO, root=DATASET_ROOT)
    policy = make_policy(cfg, ds_meta=ds_meta, pretrained_path=checkpoint)
    policy.eval()
    logger.info(
        "ACTPolicy loaded: %s parameters on %s",
        f"{sum(p.numel() for p in policy.parameters()):,}",
        policy.config.device,
    )
    return policy, cfg


def load_processors(checkpoint: Path, device: str):
    from lerobot.processor import load_pretrained_policy_processors

    overrides = {"device_processor": {"device": device}}
    preprocessor, postprocessor = load_pretrained_policy_processors(
        checkpoint,
        preprocessor_overrides=overrides,
        postprocessor_overrides=overrides,
    )
    logger.info("Pre-/Postprocessor loaded (device=%s)", device)
    return preprocessor, postprocessor


def build_robot(config_path: Path):
    import yaml

    from lerobot_robot_nexarm.config_nexarm import NexArmFollowerConfig
    from lerobot_robot_nexarm.nexarm_follower import NexArmFollower

    raw = yaml.safe_load(config_path.read_text())
    robot_raw = raw.get("robot", raw)  # support both {robot: {...}} and flat formats
    cameras_raw = robot_raw.pop("cameras", {})
    cameras = {}
    for name, cam_cfg in cameras_raw.items():
        cam_type = cam_cfg.pop("type", "opencv")
        if cam_type == "opencv":
            from lerobot.cameras.opencv import OpenCVCameraConfig

            cameras[name] = OpenCVCameraConfig(**cam_cfg)
        else:
            fail(f"Unsupported camera type: {cam_type}")

    # Remove any unknown keys before constructing config
    known_fields = {f.name for f in NexArmFollowerConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in robot_raw.items() if k in known_fields}
    cfg = NexArmFollowerConfig(cameras=cameras, **filtered)
    # Explicitly disable SO-101 mapping: the ACT policy was trained on NexArm-native coordinates
    cfg.so101_mapping_path = None
    robot = NexArmFollower(cfg)
    logger.info("Robot: %s (port=%s)", cfg.type, cfg.port)
    return robot


def make_observation(robot, state_names: list[str]) -> dict:
    obs = robot.get_observation()
    state = torch.tensor([float(obs[key]) for key in state_names], dtype=torch.float32)
    scene = obs["scene"]
    wrist = obs["wrist"]
    # Camera returns uint8 [0,255] HWC; policy expects float [0,1] CHW (matches training dataset)
    if scene.dtype == np.uint8:
        scene = scene.astype(np.float32) / 255.0
    if wrist.dtype == np.uint8:
        wrist = wrist.astype(np.float32) / 255.0
    scene = torch.from_numpy(np.ascontiguousarray(np.transpose(scene, (2, 0, 1))))  # HWC -> CHW
    wrist = torch.from_numpy(np.ascontiguousarray(np.transpose(wrist, (2, 0, 1))))
    return {
        "observation.state": state,
        "observation.images.scene": scene,
        "observation.images.wrist": wrist,
    }


def run(
    checkpoint: Path,
    config_path: Path,
    duration: float,
    execute: bool,
) -> None:
    # --- Load policy -----------------------------------------------------------
    policy, policy_cfg = load_policy(checkpoint)
    device = str(policy.config.device)
    preprocessor, postprocessor = load_processors(checkpoint, device)
    n_action_steps = policy_cfg.n_action_steps
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    state_keys = [f"{name}.pos" for name in joint_names]

    # --- Connect robot ---------------------------------------------------------
    robot = build_robot(config_path)
    logger.info("Connecting to %s on %s ...", robot.config.type, robot.config.port)
    robot.connect()
    logger.info("Connected. Calibrated: %s, action-ready: %s", robot.is_calibrated, robot._action_ready)
    if execute and not robot._action_ready:
        robot.disconnect()
        fail("Robot is not action-ready. Calibrate first, then reconnect with calibrate=False.")

    log_path = LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Control loop ----------------------------------------------------------
    mode = "EXECUTE" if execute else "DRY-RUN"
    logger.info(
        "Starting %s for %.0f s (n_action_steps=%d, device=%s)",
        mode,
        duration,
        n_action_steps,
        device,
    )
    policy.reset()
    ticks, plans = 0, 0
    deadline = time.perf_counter() + duration
    step_duration = 1.0 / 30.0  # 30 Hz

    try:
        while time.perf_counter() < deadline:
            loop_start = time.perf_counter()

            raw_obs = make_observation(robot, state_keys)
            preprocessed = preprocessor(raw_obs)
            with torch.no_grad():
                action_tensor = policy.select_action(preprocessed)
            action_normalized = action_tensor.squeeze(0).cpu().numpy().tolist()
            action_unnorm = postprocessor(action_tensor).squeeze(0).cpu().numpy().tolist()

            # Log every tick
            entry = {
                "time": time.time(),
                "tick": ticks,
                "plan": plans,
                "mode": mode,
                "state": [float(raw_obs["observation.state"][i]) for i in range(6)],
                "action_norm": action_normalized,
                "action": action_unnorm,
                "executed": execute,
            }

            if execute:
                action_dict = {
                    f"{name}.pos": float(v) for name, v in zip(joint_names, action_unnorm, strict=True)
                }
                robot.send_action(action_dict)
                entry["sent"] = action_unnorm

            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

            # A new plan is generated when the action queue is empty
            if len(policy._action_queue) == 0:
                plans += 1
                if ticks > 0:
                    logger.debug("Plan %d after %d ticks", plans, ticks)

            ticks += 1
            elapsed = time.perf_counter() - loop_start
            if elapsed < step_duration:
                time.sleep(step_duration - elapsed)

    except KeyboardInterrupt:
        logger.info("Interrupted by user (Ctrl+C).")
    finally:
        # Hold torque and stay in bridge mode; the user must explicitly disconnect
        logger.info("Stopping loop after %d ticks, %d plans.", ticks, plans)
        if not execute:
            robot.disconnect()
        else:
            logger.info("Arm holds position. Disconnect manually or call robot.disconnect().")
        logger.info("Log: %s", log_path)

    print(f"\nDone. {ticks} ticks, {plans} policy calls logged to {log_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="path to pretrained_model"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="robot config YAML")
    parser.add_argument("--duration", type=float, default=60.0, help="rollout duration in seconds")
    parser.add_argument("--execute", action="store_true", help="actually send actions to the arm")
    args = parser.parse_args()

    if not args.checkpoint.is_dir():
        fail(f"Checkpoint not found: {args.checkpoint}")
    if not args.config.is_file():
        fail(f"Robot config not found: {args.config}")

    run(args.checkpoint, args.config, args.duration, args.execute)


if __name__ == "__main__":
    main()
