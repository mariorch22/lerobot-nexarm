"""Static checks of the Uni-Server Slurm scripts in deploy/uni (no Slurm, no GPU)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNI = ROOT / "deploy" / "uni"


def test_serve_pi05_v4_slurm_uses_full_card_and_v1_mapping():
    text = (UNI / "serve_pi05_v4.slurm").read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash") and "\r" not in text
    directives = [line for line in text.splitlines() if line.startswith("#SBATCH")]
    assert "#SBATCH --gres=gpu:l20:1" in directives
    assert not any("shard" in line or "-p debug" in line for line in directives)
    assert "export HF_HUB_OFFLINE=1" in text
    assert "pi05_queenskiss_base_vision_v4/checkpoints/018000/pretrained_model" in text
    assert 'SO101_MAPPING="${SO101_MAPPING:-${MAPPING_PATH:-v1}}"' in text  # v1 default, never v2
    assert "-m nexarm_server" in text and "cloud/server.py" not in text
    assert "--so101-mapping" in text and "--pi05" in text
    assert 'N_ACTION_STEPS="${N_ACTION_STEPS:-32}"' in text  # matches client --eval-preset


def test_serve_f3a_slurm_configuration_and_preflight():
    text = (UNI / "serve_f3a.slurm").read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash")
    assert "#SBATCH --gres=gpu:1" in text
    assert "#SBATCH --mem=48G" in text
    # Must only mention shard:1 in a warning comment, never as an active #SBATCH directive.
    assert not any(line.startswith("#SBATCH") and "shard" in line for line in text.splitlines())
    assert "export HF_HUB_OFFLINE=1" in text
    for var in (
        "POLICY_DIR",
        "ENCODERS_DIR",
        "ADAPTER_DIR",
        "MAPPING_PATH",
        "TEXT_ENCODER_ON_CPU",
        "MERGE_LORA",
        "PORT",
    ):
        assert var in text
    assert "/data/raachmario/" in text
    assert "baseline-clean108-split-step8500" in text
    assert "pretrained_model" in text
    assert "--policy-dir" in text
    assert "--encoders-dir" in text
    assert "--so101-mapping" in text
    assert "-m nexarm_server" in text and "packages/nexarm-server" in text
    assert "scp -r" in text
    assert "ssh -N -L 8000:127.0.0.1:8000 raachmario@10.14.17.180" in text


def test_train_f3a_slurm_configuration_and_guards():
    text = (UNI / "train_f3a.slurm").read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash")
    assert "#SBATCH --gres=gpu:1" in text
    assert "#SBATCH --mem=48G" in text
    assert "#SBATCH --requeue" in text
    assert "export HF_HUB_OFFLINE=1" in text
    assert "AUG_CROP_FRACTION = 0.95" in text
    assert "AUG_BRIGHTNESS = 0.3" in text
    assert "--policy.augment=true" in text
    assert "--dataset.eval_split=0.0" in text
    assert 'BASE_UPDATES="${BASE_UPDATES:-16585}"' in text
    assert "STEPS=$(( BASE_UPDATES * GRAD_ACCUM ))" in text
    assert 'SAVE_FREQ="${SAVE_FREQ:-1000}"' in text
    assert "checkpoints/last/pretrained_model/train_config.json" in text
    assert "--resume=true" in text
    assert 'DATASET_REV}" == "latest"' in text
    assert "SMOKE" in text
    assert "sinfo" in text
    assert "scp -r" in text
    assert "/data/raachmario/" in text
