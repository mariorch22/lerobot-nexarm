# /// script
# requires-python = ">=3.12"
# dependencies = ["vastai>=1.11,<2", "python-dotenv>=1,<2"]
# ///
"""Run Lab13 ACT training on a rented RTX 4090. Uses cloud/.env and its SSH key."""

import argparse
import math
import re
import shlex
from pathlib import Path

if __package__:
    from . import deploy
else:
    import deploy

DATASET_REPO_ID = "mario/nexarm_pick_lab13_20261126_162957"
DEFAULT_DATASET = Path.home() / ".cache" / "huggingface" / "lerobot" / DATASET_REPO_ID
OUTPUTS = deploy.HERE.parent / "outputs" / "lab13"
REMOTE_WORKSPACE = "/workspace/lab13"
REMOTE_DATA = f"{REMOTE_WORKSPACE}/data"
DEFAULT_RUN = "nexarm_act"
EFFECTIVE_BATCH = 32
SAVE_UPDATES = 5000
SESSION = "lab13-act"
LOG = f"{REMOTE_WORKSPACE}/train.log"

SETUP = """\
set -euo pipefail
LEROBOT_COMMIT=2f05d8f64d62a865c368a9fdf0ba3d8423e28035
export DEBIAN_FRONTEND=noninteractive
export PATH="$HOME/.local/bin:$PATH"
export GIT_LFS_SKIP_SMUDGE=1
apt-get update -qq
apt-get install -y -qq git curl ffmpeg tmux libglib2.0-0
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p /workspace/lab13/lerobot
cd /workspace/lab13/lerobot
if [ "$(git rev-parse HEAD 2>/dev/null)" != "$LEROBOT_COMMIT" ]; then
    git init -q
    git fetch --depth 1 https://github.com/huggingface/lerobot.git "$LEROBOT_COMMIT"
    git checkout -q --detach FETCH_HEAD
fi
[ -x .venv/bin/python ] || uv venv --python 3.12
uv pip install --python .venv/bin/python 'torch==2.11.0' 'torchvision==0.26.0' \\
    --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e '.[training]'
.venv/bin/python - <<'PYTHON'
import av
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Lab13 training requires CUDA with bfloat16 support")
print(torch.cuda.get_device_name(0))
PYTHON
"""


def validate_dataset(dataset: Path):
    """Check that the recorded metadata, Parquet and both camera videos can be uploaded."""
    for pattern in (
        "meta/info.json",
        "meta/stats.json",
        "meta/tasks.parquet",
        "meta/episodes/*/*.parquet",
        "data/*/*.parquet",
        "videos/observation.images.scene/*/*.mp4",
        "videos/observation.images.wrist/*/*.mp4",
    ):
        files = sorted(dataset.glob(pattern))
        if not files:
            deploy.fail(f"dataset {dataset} is missing {pattern}")
        for path in files:
            try:
                with path.open("rb") as stream:
                    if not stream.read(1):
                        deploy.fail(f"dataset file is empty: {path}")
            except OSError as exc:
                deploy.fail(f"cannot read dataset file {path}: {exc}")


def train_script(dataset_name: str, run: str, updates: int, batch_size: int) -> str:
    accumulation = EFFECTIVE_BATCH // batch_size
    # At this LeRobot pin, --steps and --save_freq count microbatches.
    arguments = [
        f"--dataset.repo_id={DATASET_REPO_ID}",
        f"--dataset.root={REMOTE_DATA}/{dataset_name}",
        "--dataset.video_backend=pyav",
        "--policy.type=act",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--output_dir={REMOTE_WORKSPACE}/runs/{run}",
        f"--batch_size={batch_size}",
        "--num_workers=2",
        f"--steps={updates * accumulation}",
        f"--save_freq={SAVE_UPDATES * accumulation}",
        f"--accelerator.gradient_accumulation.steps={accumulation}",
        "--accelerator.mixed_precision=bf16",
    ]
    command = shlex.join([".venv/bin/python", "-m", "lerobot.scripts.lerobot_train", *arguments])
    return f"set -euo pipefail\ncd {REMOTE_WORKSPACE}/lerobot\nexec {command}\n"


class Lab13Deployment(deploy.Deployment):
    label = "nexarm-lab13-act"
    script = "cloud/lab13.py"
    image = "vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu22.04"
    disk_gb = 40
    offer_query = {
        **deploy.OFFER_QUERY,
        "gpu_name": {"eq": "RTX 4090"},
        "gpu_ram": {"gte": 23_000},
        "cpu_ram": {"gte": 16_000},
        "disk_space": {"gte": disk_gb},
    }
    known_hosts = OUTPUTS / "known_hosts"

    def connect(self, max_price: float | None) -> dict:
        self.known_hosts.parent.mkdir(parents=True, exist_ok=True)
        return super().connect(max_price, start_stopped=max_price is not None, require_image=True)

    def launch(self, dataset: Path, run: str, updates: int, batch_size: int, max_price: float):
        instance = self.connect(max_price)
        try:
            if self.ssh(f"tmux has-session -t ={SESSION}", check=False, quiet=True) == 0:
                deploy.fail("Lab13 training is already running. Use `cloud/lab13.py logs`.")
            if self.remote_directory_exists(f"{REMOTE_WORKSPACE}/runs/{run}"):
                deploy.fail(f"run {run!r} already exists; choose another --run")
            self.upload("lab13-setup.sh", SETUP.encode())
            self.ssh("bash /workspace/lab13-setup.sh")
            print(f"Uploading {dataset} ...", flush=True)
            self.upload_dir(dataset, REMOTE_DATA)
            self.upload("lab13-train.sh", train_script(dataset.name, run, updates, batch_size).encode())
            self.ssh(f"tmux new-session -d -s {SESSION} 'bash /workspace/lab13-train.sh > {LOG} 2>&1'")
        except BaseException:
            print(f"Instance {instance['id']} may still be billed. Run `uv run {self.script} down`.")
            raise
        print(f"Launched {run} on {deploy.describe(instance)}.")
        print(f"Watch with `uv run {self.script} logs`. Fetch the checkpoint before stopping the instance.")

    def logs(self):
        self.connect(None)
        running = self.ssh(f"tmux has-session -t ={SESSION}", check=False, quiet=True) == 0
        try:
            self.ssh(f"tail -n 40 {'-f ' if running else ''}{LOG}")
        except KeyboardInterrupt:
            print("\nStopped watching. Check `cloud/lab13.py status` for the instance.")

    def fetch_checkpoint(self, run: str):
        self.connect(None)
        checkpoint = f"{REMOTE_WORKSPACE}/runs/{run}/checkpoints/last"
        if not self.remote_directory_exists(f"{checkpoint}/pretrained_model"):
            deploy.fail(f"run {run!r} has no saved checkpoint yet. Check `cloud/lab13.py logs`.")
        local = OUTPUTS / run
        self.download(checkpoint, "pretrained_model", local)
        print(f"Checkpoint saved to {local / 'pretrained_model'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", nargs="?", default="train", choices=("train", "status", "logs", "fetch", "down")
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="path to the Lab13 dataset")
    parser.add_argument("--run", default=DEFAULT_RUN, help="run name on the instance")
    parser.add_argument(
        "--steps", type=int, default=20_000, help="number of optimizer updates (default: 20000)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, choices=(1, 2, 4, 8, 16, 32), help="GPU microbatch"
    )
    parser.add_argument("--max-price", type=float, default=1.0, help="maximum rental price in USD/hour")
    parser.add_argument("--destroy", action="store_true", help="with down: delete the instance and its disk")
    args = parser.parse_args()
    if args.destroy and args.command != "down":
        parser.error("--destroy requires the down command")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run):
        parser.error("--run may only use letters, numbers, underscores and hyphens")
    if args.steps < 1 or not math.isfinite(args.max_price) or args.max_price <= 0:
        parser.error("--steps and --max-price must be positive and finite")
    if args.command == "train":
        args.dataset = args.dataset.expanduser().resolve()
        validate_dataset(args.dataset)

    deployment = Lab13Deployment()
    if args.command == "train":
        deployment.launch(args.dataset, args.run, args.steps, args.batch_size, args.max_price)
    elif args.command == "status":
        instance = deployment.instance()
        print(deploy.describe(instance) if instance else f"No instance labelled {deployment.label}.")
        if instance:
            for host, port in deploy.ssh_endpoints(instance):
                print(f"SSH endpoint: {host}:{port}")
    elif args.command == "logs":
        deployment.logs()
    elif args.command == "fetch":
        deployment.fetch_checkpoint(args.run)
    else:
        deployment.down(destroy=args.destroy)


if __name__ == "__main__":
    main()
