"""Rent the cheapest RTX 5090 on vast.ai and serve FLUX 3 Action on it.

    uv run nexarm-vast up        rent (or reuse) the instance, install, load the model, open the tunnel
    uv run nexarm-vast status    show our instance and whether the API answers
    uv run nexarm-vast down      stop the instance (add --destroy to delete it and its disk)

LoRA training on the same instance (see docs/LORA.md):

    uv run nexarm-vast train --dataset outputs/datasets/NAME         local dataset
    uv run nexarm-vast train --dataset-repo Mario12355/nexarm_chess_v1  Hugging Face dataset
                                 (--steps 40 for a short trial run)
    uv run nexarm-vast logs      GPU memory and the live training log
    uv run nexarm-vast curves    training and held-out errors as a table, log saved locally
    uv run nexarm-vast fetch     download the trained adapter; do this before `down --destroy`
    uv run nexarm-vast up --adapter outputs/lora/nexarm_lora/pretrained_model   serve with local adapter
    uv run nexarm-vast up --adapter-run nexarm_lora    the same for a run still on the instance
    uv run nexarm-vast up --adapter-remote /workspace/adapters/pretrained_model   existing remote adapter
    uv run nexarm-vast up --adapter-repo owner/repo [--adapter-subdir pretrained_model]   HF Hub adapter

`up` costs money. It ends by holding an SSH tunnel open: the API is then at
http://127.0.0.1:8000 until Ctrl+C. Ctrl+C only closes the tunnel, `down` stops the billing.
Keys come from .env in the repository root (VASTAI_API_KEY, HF_TOKEN); see .env.example.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import BinaryIO

from .. import recipes as lora_common

# The server ships as the source of these two packages; it runs with PYTHONPATH=/workspace/pkgs.
SERVER_PACKAGES = ("nexarm_contract", "nexarm_server")
REMOTE_PKGS = "/workspace/pkgs"


def _skip_pycache(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if "__pycache__" in Path(info.name).parts else info


LABEL = "nexarm-f3a"  # how we recognise our own instance in the vast.ai account
IMAGE = "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04"
DISK_GB = 120  # environment and weights need about 40 GB; the disk cannot be grown later
KNOWN_HOSTS = lora_common.STATE_DIR / "known_hosts"
BLOCKLIST_PATH = lora_common.STATE_DIR / "bad_vast_hosts.json"
PREFLIGHT_HOSTS = ["github.com", "huggingface.co", "pypi.org", "astral.sh"]
MAX_PREFLIGHT_ATTEMPTS = 3


def load_blocklist() -> set[str]:
    """Return the set of machine_ids that failed a connectivity preflight."""
    if not BLOCKLIST_PATH.is_file():
        return set()
    try:
        return set(json.loads(BLOCKLIST_PATH.read_text()))
    except (json.JSONDecodeError, OSError):
        return set()


def save_blocklist(blocked: set[str]) -> None:
    """Persist the blocklist so the next CLI invocation inherits it."""
    BLOCKLIST_PATH.write_text(json.dumps(sorted(blocked), indent=2) + "\n")


fail = lora_common.fail
train_script = lora_common.train_script
training_table = lora_common.training_table
checkpoint = lora_common.checkpoint

# Vast.ai search filter. Memory fields are in MB.
OFFER_QUERY = {
    "gpu_name": {"eq": "RTX 5090"},
    "num_gpus": {"eq": 1},
    "cpu_ram": {"gte": 64_000},
    "cuda_max_good": {"gte": 12.8},
    "disk_space": {"gte": DISK_GB},
    "verified": {"eq": True},
    "rentable": {"eq": True},
    "reliability": {"gte": 0.99},
    "direct_port_count": {"gte": 1},
    "geolocation": {"notin": ["CN", "US"]},  # Hugging Face is not reachable from mainland China
}


def cheapest_offer(offers: list[dict], max_price: float, gpu_name: str = "RTX 5090") -> dict:
    if not offers:
        fail(f"no matching {gpu_name} offer found")
    offer = min(offers, key=lambda o: o["dph_total"])
    if offer["dph_total"] > max_price:
        fail(f"cheapest offer costs {offer['dph_total']:.3f} $/h, above --max-price {max_price}")
    return offer


def ssh_endpoints(instance: dict) -> list[tuple[str, int]]:
    """Return the direct SSH port followed by the advertised vast.ai proxy."""
    endpoints = []
    direct = (instance.get("ports") or {}).get("22/tcp")
    if instance.get("public_ipaddr") and direct:
        endpoints.append((instance["public_ipaddr"].strip(), int(direct[0]["HostPort"])))
    if instance.get("ssh_host") and instance.get("ssh_port"):
        proxy = instance["ssh_host"].strip(), int(instance["ssh_port"])
        if proxy not in endpoints:
            endpoints.append(proxy)
    return endpoints


def ssh_endpoint(instance: dict) -> tuple[str, int] | None:
    return next(iter(ssh_endpoints(instance)), None)


def describe(instance: dict) -> str:
    return (
        f"instance {instance['id']}: {instance.get('gpu_name')}, {instance.get('geolocation')}, "
        f"{instance.get('dph_total', 0):.3f} $/h, status {instance.get('actual_status')}"
    )


def api_health(port: int) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


class Deployment:
    label = LABEL
    image = IMAGE
    disk_gb = DISK_GB
    offer_query = OFFER_QUERY
    known_hosts = KNOWN_HOSTS
    script = "nexarm-vast"

    def __init__(self):
        from dotenv import load_dotenv
        from vastai import VastAI

        load_dotenv(lora_common.ENV_FILE)
        if not os.environ.get("VASTAI_API_KEY"):
            fail(f"VASTAI_API_KEY is missing; put it into {lora_common.ENV_FILE}")
        self.vast = VastAI(api_key=os.environ["VASTAI_API_KEY"], raw=True, quiet=True)
        self.key = Path(os.environ.get("SSH_KEY_PATH") or Path.home() / ".ssh" / "id_ed25519")
        self.host = self.port = None

    # --- vast.ai -----------------------------------------------------------------

    def instance(self) -> dict | None:
        mine = [i for i in self.vast.show_instances() if i.get("label") == self.label]
        if len(mine) > 1:
            fail(f"several instances are labelled {self.label}; clean up in the vast.ai console")
        return mine[0] if mine else None

    def rent(self, max_price: float, blocklist: set[str] | None = None) -> int:
        offers = self.vast.search_offers(
            query=self.offer_query, type="on-demand", order="dph_total", limit=20, storage=self.disk_gb
        )
        if blocklist:
            filtered = [o for o in offers if str(o.get("machine_id", "")) not in blocklist]
            if not filtered and offers:
                fail(
                    f"All {len(offers)} matching offers are from blocklisted machines. "
                    f"Clear the blocklist at {BLOCKLIST_PATH} or try again later."
                )
            offers = filtered
        offer = cheapest_offer(offers, max_price, self.offer_query["gpu_name"]["eq"])
        print(f"Renting offer {offer['id']}: {offer.get('geolocation')}, {offer['dph_total']:.3f} $/h")
        result = self.vast.create_instance(
            id=offer["id"], image=self.image, disk=self.disk_gb, ssh=True, direct=True, label=self.label
        )
        if not result.get("success"):
            fail(f"vast.ai rejected the rental: {result}")
        self.known_hosts.unlink(missing_ok=True)  # a new machine has a new host key
        return result["new_contract"]

    def wait_running(self, instance_id: int, *, start_stopped: bool = True) -> dict:
        print("Waiting for the instance to boot ...")
        started = False
        deadline = time.monotonic() + 15 * 60
        while time.monotonic() < deadline:
            instance = self.vast.show_instance(id=instance_id) or {}
            status = instance.get("actual_status")
            if status == "running" and ssh_endpoint(instance):
                return instance
            if status == "offline":
                fail(f"instance {instance_id} is offline; check the vast.ai console")
            if status in ("exited", "stopped") and not started:  # vast.ai reports a stopped one as exited
                if not start_stopped:
                    fail(f"instance {instance_id} is stopped")
                print("Starting the stopped instance ...")
                self.vast.start_instance(id=instance_id)
                started = True
            time.sleep(10)
        fail(f"instance {instance_id} did not start within 15 minutes; it may still be billed")

    # --- ssh ---------------------------------------------------------------------

    def ssh_command(self, *extra: str) -> list[str]:
        return [
            os.environ.get("NEXARM_SSH_PATH") or "ssh",
            "-T",  # deployment commands and binary transfers use no remote terminal
            "-i", str(self.key),
            "-p", str(self.port),
            "-o", "BatchMode=yes",
            "-o", "IdentitiesOnly=yes",
            "-o", "ConnectTimeout=8",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={self.known_hosts.as_posix()}",
            "-o", "ServerAliveInterval=15",
            *extra,
            f"root@{self.host}",
        ]  # fmt: skip

    def ssh(self, command: str, stdin: bytes | None = None, check: bool = True, quiet: bool = False) -> int:
        """Run a command on the instance; its output goes straight to this terminal."""
        result = subprocess.run(
            [*self.ssh_command(), command],
            input=stdin,
            stdin=subprocess.DEVNULL if stdin is None else None,
            stdout=subprocess.DEVNULL if quiet else None,
            stderr=subprocess.DEVNULL if quiet else None,
        )
        if check and result.returncode:
            fail(f"remote command failed (exit {result.returncode}): {command}")
        return result.returncode

    def _attach_ssh_key(self, instance_id: int) -> None:
        """Try to attach our public key to an instance. Failure is not fatal."""
        public_key = self.key.with_name(self.key.name + ".pub").read_text().strip()
        try:
            attached = self.vast.attach_ssh(instance_id=instance_id, ssh_key=public_key)
            if isinstance(attached, dict) and attached.get("success") is False:
                print("Vast did not add the key. It may already be registered. Trying the SSH login.")
        except Exception as exc:
            print(f"Vast key attachment failed ({type(exc).__name__}). Trying the SSH login anyway.")

    def _run_preflight(self) -> list[str]:
        """Check that the instance can reach the hosts needed during setup.

        Returns a (possibly empty) list of unreachable host names.
        """
        unreachable: list[str] = []
        for host in PREFLIGHT_HOSTS:
            code = self.ssh(
                f"curl -sSf --connect-timeout 10 --max-time 15 https://{host} -o /dev/null",
                check=False,
                quiet=True,
            )
            if code != 0:
                unreachable.append(host)
        return unreachable

    def wait_ssh(self, instance: dict):
        endpoints = ssh_endpoints(instance)
        if not endpoints:
            fail("vast.ai did not advertise an SSH endpoint for this instance")
        deadline = time.monotonic() + 120
        errors = {}
        while True:
            for endpoint in endpoints:
                self.host, self.port = endpoint
                if endpoint not in errors:
                    print(f"Trying SSH on {self.host}:{self.port} ...", flush=True)
                command = [*self.ssh_command(), "true"]
                try:
                    result = subprocess.run(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        encoding="utf-8",
                        errors="replace",
                        timeout=12,
                    )
                except FileNotFoundError:
                    fail(f"SSH client {command[0]!r} not found. Set NEXARM_SSH_PATH to your ssh executable.")
                except subprocess.TimeoutExpired:
                    error = "SSH command did not finish within 12 seconds"
                else:
                    if result.returncode == 0:
                        print(f"SSH connected to {self.host}:{self.port}.", flush=True)
                        return
                    lines = result.stderr.strip().splitlines()
                    error = lines[-1] if lines else f"SSH exited with code {result.returncode}"
                if errors.get(endpoint) != error:
                    print(f"SSH {self.host}:{self.port}: {error}", flush=True)
                    errors[endpoint] = error
            if time.monotonic() >= deadline:
                fail("SSH failed on every advertised endpoint. See the SSH errors above.")
            time.sleep(5)

    def _remote_test(self, flag: str, path: str, label: str) -> bool:
        command = f"test {flag} {shlex.quote(path)}"
        for attempt in range(3):
            code = self.ssh(command, check=False, quiet=attempt < 2)
            if code in (0, 1):
                return code == 0
            if code not in (255, -1, 0xFFFFFFFF):
                fail(f"remote {label} check failed (exit {code}): {path}")
            if attempt < 2:
                print(f"SSH disconnected while checking the {label}. Retrying ...", flush=True)
                time.sleep(2)
        fail(f"SSH disconnected on all three attempts to check the {label}: {path}")

    def remote_directory_exists(self, path: str) -> bool:
        return self._remote_test("-d", path, "checkpoint")

    def remote_file_exists(self, path: str) -> bool:
        return self._remote_test("-f", path, "file")

    def upload(self, name: str, content: bytes | None = None):
        if content is None:
            content = (lora_common.HERE / name).read_bytes().replace(b"\r\n", b"\n")
        with tempfile.TemporaryFile() as source:
            source.write(content)
            remote_file, verify = self.stage_upload(source, "/workspace")
        destination = shlex.quote(f"/workspace/{name}")
        self.ssh(f"{verify} && mv -T -- {remote_file} {destination}")

    def upload_dir(self, local: Path, remote_parent: str):
        """Resume a byte-identical archive and install it only after verifying the upload."""
        with tempfile.TemporaryFile() as archive:
            with tarfile.open(fileobj=archive, mode="w") as tar:
                tar.add(local, arcname=local.name, filter=_skip_pycache)
            remote_archive, verify = self.stage_upload(archive, remote_parent, suffix=".tar")

        temp_pattern = shlex.quote(f"{remote_parent}/.nexarm-unpack-XXXXXXXX")
        destination = shlex.quote(f"{remote_parent}/{local.name}")
        self.ssh(
            "set -e; "
            f"{verify}; "
            f"staging=$(mktemp -d -- {temp_pattern}); "
            "trap 'rm -rf -- \"$staging\"' EXIT; "
            f'tar -xf {remote_archive} -C "$staging"; '
            f"rm -rf -- {destination}; "
            f'mv -T -- "$staging"/{shlex.quote(local.name)} {destination}; '
            f"rm -f -- {remote_archive}"
        )

    def upload_server(self):
        """Ship the current nexarm_contract and nexarm_server sources to /workspace/pkgs."""
        import importlib.util

        self.ssh(f"mkdir -p {REMOTE_PKGS}")
        for package in SERVER_PACKAGES:
            spec = importlib.util.find_spec(package)
            if spec is None or spec.origin is None:
                fail(f"{package} is not installed locally; run `uv sync` in the repository root")
            self.upload_dir(Path(spec.origin).parent, REMOTE_PKGS)

    def stage_upload(self, source: BinaryIO, remote_parent: str, suffix: str = ".part") -> tuple[str, str]:
        size = source.tell()
        source.seek(0)
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        remote_file = shlex.quote(f"{remote_parent}/.nexarm-{digest}{suffix}")
        self.ssh(f"mkdir -p -- {shlex.quote(remote_parent)}")
        self.resume_upload(source, remote_file, size)
        verify = f"printf '%s  %s\\n' {digest} {remote_file} | sha256sum -c -"
        return remote_file, verify

    def resume_upload(self, source: BinaryIO, remote_file: str, size: int):
        """Copy the remaining bytes from a seekable file, reconnecting after transport errors."""
        size_command = f"if [ -f {remote_file} ]; then stat -c %s -- {remote_file}; else echo 0; fi"
        for attempt in range(5):
            status = subprocess.run(
                [*self.ssh_command(), size_command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
            )
            if status.returncode == 0:
                if not status.stdout.strip().isdigit():
                    fail("SSH returned an invalid size for the remote upload")
                offset = int(status.stdout)
                if offset > size:
                    fail(f"remote partial file exceeds the local size: {remote_file}")
                if offset == size:
                    return
                source.seek(offset)
                print(f"Uploading from byte {offset:,} of {size:,} ...", flush=True)
                # An explicit byte offset makes a repeat write safe for the same content.
                command = (
                    f"dd of={remote_file} bs=1M oflag=seek_bytes seek={offset} conv=notrunc status=none"
                    f' && test "$(stat -c %s -- {remote_file})" -eq {size}'
                )
                if subprocess.run([*self.ssh_command(), command], stdin=source).returncode == 0:
                    return
            if attempt < 4:
                print("SSH upload interrupted. Reconnecting to resume ...", flush=True)
                time.sleep(2)
        fail("SSH upload failed after five attempts. Run the command again to resume the partial upload.")

    def download(self, remote_dir: str, names: str, local: Path):
        """Copy entries of a remote directory as a tar stream, following symlinks."""
        process = subprocess.Popen(
            [*self.ssh_command(), f"cd {remote_dir} && tar -chf - {names}"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        )
        local.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=process.stdout, mode="r|") as tar:
            tar.extractall(local, filter="data")
        if process.wait():
            fail(f"download from {remote_dir} failed")

    # --- commands ----------------------------------------------------------------

    def connect(
        self,
        max_price: float | None,
        *,
        start_stopped: bool = True,
        require_image: bool = False,
        run_preflight: bool = True,
    ) -> dict:
        """Find our instance (or rent one if max_price is given) and wait until SSH works.

        When renting a new instance (max_price is not None and no existing instance),
        the connectivity preflight runs after SSH becomes available. If it fails the
        instance is destroyed, its *machine_id* is blocklisted, and we retry with the
        next cheapest offer – up to ``MAX_PREFLIGHT_ATTEMPTS`` times total.

        When reusing an existing instance and *run_preflight* is true (the default),
        the preflight still runs but failures only produce a hint to ``down --destroy``
        so the caller can try a different machine.
        """
        if not self.key.is_file() or not self.key.with_name(self.key.name + ".pub").is_file():
            fail(f"SSH key pair {self.key} not found; create one with ssh-keygen or set SSH_KEY_PATH")

        instance = self.instance()
        if instance:
            # --- reuse an existing instance ------------------------------------------------
            if require_image and (image := instance.get("image_uuid")) and image != self.image:
                fail(
                    f"instance {instance['id']} uses {image}. Remove it in the Vast console "
                    f"before renting with {self.image}."
                )
            if not start_stopped and instance.get("actual_status") in ("exited", "stopped"):
                fail(f"instance {instance['id']} is stopped")
            print(f"Using {describe(instance)}")
            instance = self.wait_running(instance["id"], start_stopped=start_stopped)
            self._attach_ssh_key(instance["id"])
            self.wait_ssh(instance)
            if run_preflight:
                unreachable = self._run_preflight()
                if unreachable:
                    fail(
                        f"Connectivity preflight failed: cannot reach {', '.join(unreachable)}. "
                        f"The instance may be on a restricted network. "
                        f"Run `uv run {self.script} down --destroy` to delete it and try a different one."
                    )
            return instance

        if max_price is None:
            fail(f"no instance labelled {self.label}; nothing to connect to")

        # --- rent a new instance, with preflight retry loop --------------------------------
        blocklist = load_blocklist()
        last_unreachable: list[str] = []
        for _attempt in range(1, MAX_PREFLIGHT_ATTEMPTS + 1):
            instance_id = self.rent(max_price, blocklist)
            try:
                instance = self.wait_running(instance_id, start_stopped=start_stopped)
                self._attach_ssh_key(instance_id)
                self.wait_ssh(instance)
            except BaseException:
                print(f"\nInstance {instance_id} may be running and billed. Run `uv run {self.script} down`.")
                raise

            if not run_preflight:
                return instance

            unreachable = self._run_preflight()
            if not unreachable:
                return instance

            # Preflight failed – destroy the instance, blocklist its machine, try again.
            machine_id = str(instance.get("machine_id", ""))
            print(f"Connectivity preflight failed: cannot reach {', '.join(unreachable)}.")
            print(f"Destroying instance {instance_id} (machine {machine_id}) and blocklisting it.")
            self.vast.destroy_instance(id=instance_id)
            if machine_id:
                blocklist.add(machine_id)
                save_blocklist(blocklist)
            last_unreachable = unreachable

        fail(
            f"Gave up after {MAX_PREFLIGHT_ATTEMPTS} attempts. "
            f"Last preflight failure: cannot reach {', '.join(last_unreachable)}. "
            f"All attempted machines have been blocklisted in {BLOCKLIST_PATH}. "
            f"Try again later or manually remove entries from the blocklist."
        )

    def setup(self, environment: str = ""):
        """Install LeRobot and the model as in BFL's guide; `environment` goes in front of the script."""
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_ACCESS_TOKEN")
        if not hf_token:
            fail(f"HF_TOKEN is missing; put it into {lora_common.ENV_FILE}")
        self.upload_server()
        self.upload("setup_remote.sh")
        # The token is piped through stdin so it never shows up in a command line.
        self.ssh(
            f"read -r HF_TOKEN && export HF_TOKEN && {environment} bash /workspace/setup_remote.sh",
            stdin=hf_token.encode() + b"\n",
        )

    def ensure_setup(self, *, redeploy: bool = False) -> bool:
        """Ensure LeRobot and base models are installed. Returns True if skipped via marker."""
        marker = lora_common.setup_marker_path("/workspace")
        if not redeploy and self.remote_file_exists(marker):
            print(f"Setup marker found ({marker}); skipping setup.")
            return True
        self.setup("START_SERVER=0")
        return False

    def start_server(
        self,
        remote_adapter: str | None = None,
        *,
        check_server_file: bool = True,
    ) -> None:
        """Start (or restart) nexarm_server in tmux session 'f3a'."""
        if check_server_file and not self.remote_file_exists(f"{REMOTE_PKGS}/nexarm_server/__init__.py"):
            self.upload_server()
        server_args = f" --adapter {shlex.quote(remote_adapter)}" if remote_adapter else ""
        inner = (
            f"env -u HF_TOKEN HF_HUB_OFFLINE=1 PYTHONPATH={REMOTE_PKGS} NEXARM_WORKSPACE=/workspace "
            f'"/workspace/lerobot/.venv/bin/python" -m nexarm_server{server_args} '
            '> "/workspace/server.log" 2>&1'
        )
        suffix = f" with adapter {remote_adapter}" if remote_adapter else ""
        print(f"Starting server in tmux session 'f3a'{suffix} (log: /workspace/server.log) ...")
        self.ssh(
            f"tmux kill-session -t f3a 2>/dev/null || true; tmux new-session -d -s f3a {shlex.quote(inner)}"
        )

    def download_hf_adapter(
        self,
        repo_id: str,
        subdir: str | None = "pretrained_model",
    ) -> str:
        """Download a Hugging Face adapter on the instance (HF_TOKEN piped via stdin only)."""
        token = lora_common.hf_token()
        download_sh = lora_common.adapter_download_script(repo_id, subdir, "/workspace").encode()
        self.upload("download_adapter.sh", download_sh)
        self.ssh(
            "read -r HF_TOKEN && export HF_TOKEN && bash /workspace/download_adapter.sh",
            stdin=token.encode() + b"\n",
        )
        return lora_common.adapter_remote_dir(repo_id, subdir, "/workspace")

    def reuse_training_setup(self):
        check = lora_common.setup_check_command("/workspace")
        if self.ssh(check, check=False, quiet=True) != 0:
            fail("existing LeRobot setup or model files are missing. Run train without --reuse-setup.")
        self.ssh("tmux kill-session -t f3a 2>/dev/null || true")
        print("Reusing existing LeRobot environment and model files.")

    def up(
        self,
        max_price: float,
        local_port: int,
        redeploy: bool,
        adapter: Path | None,
        run: str | None,
        step: int | None = None,
        *,
        adapter_remote: str | None = None,
        adapter_repo: str | None = None,
        adapter_subdir: str | None = None,
    ):
        chosen = sum(x is not None for x in (adapter, run, adapter_remote, adapter_repo))
        if chosen > 1:
            fail("give at most one of --adapter, --adapter-run, --adapter-remote, --adapter-repo")
        if adapter_subdir is not None and adapter_repo is None:
            fail("--adapter-subdir can only be used with --adapter-repo")
        if step is not None and run is None:
            fail("--step with up can only be used with --adapter-run")
        if run is not None and not re.fullmatch(r"[\w.-]+", run):
            fail(f"run name '{run}' may only contain letters, digits, '.', '_', '-'")
        if adapter is not None and not (adapter / "adapter_config.json").is_file():
            fail(f"{adapter} is not an adapter directory (no adapter_config.json)")
        if adapter is not None and not re.fullmatch(r"[\w.-]+", adapter.name):
            fail(f"adapter directory name '{adapter.name}' may only contain letters, digits, '.', '_', '-'")
        if adapter_remote is not None:
            adapter_remote = lora_common.validate_remote_path(adapter_remote, "--adapter-remote")
        if adapter_repo is not None:
            adapter_repo = lora_common.validate_repo_id(adapter_repo)
            adapter_subdir = lora_common.validate_adapter_subdir(adapter_subdir)
            lora_common.hf_token()

        # --adapter-remote and --adapter-run point at files already on an existing instance;
        # never rent a brand new empty instance for them.
        existing_only = adapter_remote is not None or run is not None
        instance = self.connect(
            None if existing_only else max_price,
            run_preflight=not existing_only,
        )
        try:
            self.serve(
                instance,
                local_port,
                redeploy,
                adapter,
                run,
                step,
                adapter_remote=adapter_remote,
                adapter_repo=adapter_repo,
                adapter_subdir=adapter_subdir,
            )
        except BaseException:
            print(
                f"\nInstance {instance['id']} is still running and billed. Run `deploy.py down` to stop it."
            )
            raise

    def serve(
        self,
        instance: dict,
        local_port: int,
        redeploy: bool,
        adapter: Path | None,
        run: str | None,
        step: int | None = None,
        *,
        adapter_remote: str | None = None,
        adapter_repo: str | None = None,
        adapter_subdir: str | None = None,
    ):
        if self.ssh("tmux has-session -t train", check=False, quiet=True) == 0:
            fail(
                "a training runs on the instance; the server would take its GPU memory. See `deploy.py logs`."
            )

        remote_adapter: str | None = None
        if run is not None:  # an adapter trained on this instance, no upload needed
            ckpt = checkpoint(step)
            remote_adapter = f"/workspace/lerobot/outputs/{run}/checkpoints/{ckpt}/pretrained_model"
            if not self.remote_directory_exists(remote_adapter):
                fail(f"run '{run}' has no checkpoint '{ckpt}' on the instance")
        elif adapter_remote is not None:  # an adapter already on the instance, no upload
            remote_adapter = lora_common.validate_remote_path(adapter_remote, "--adapter-remote")
            if not self.remote_file_exists(f"{remote_adapter}/adapter_config.json"):
                fail(f"remote adapter '{remote_adapter}' has no adapter_config.json on the instance")
        elif adapter is not None:
            self.upload_dir(adapter, "/workspace/adapters")
            remote_adapter = f"/workspace/adapters/{adapter.name}"

        if adapter_repo is not None:
            skipped = self.ensure_setup(redeploy=redeploy)
            remote_adapter = self.download_hf_adapter(adapter_repo, adapter_subdir)
            self.start_server(remote_adapter, check_server_file=skipped)
        elif remote_adapter is not None:
            skipped = self.ensure_setup(redeploy=redeploy)
            self.start_server(remote_adapter, check_server_file=skipped)
        elif not redeploy and self.ssh("curl -fs http://127.0.0.1:8000/health", check=False, quiet=True) == 0:
            print("Server already runs on the instance; skipping setup (use --redeploy to redo it).")
        else:
            skipped = self.ensure_setup(redeploy=redeploy)
            self.start_server(None, check_server_file=skipped)

        print(f"Opening tunnel 127.0.0.1:{local_port} -> instance, waiting for the model (about 2 min) ...")
        tunnel = subprocess.Popen(
            [*self.ssh_command("-N", "-L", f"{local_port}:127.0.0.1:8000")], stdin=subprocess.DEVNULL
        )
        try:
            deadline = time.monotonic() + 15 * 60
            while (health := api_health(local_port) or {}).get("status") != "ready":
                if health.get("status") == "error":
                    fail(f"model failed to load: {health['error']} (see /workspace/server.log)")
                if tunnel.poll() is not None:
                    fail(f"SSH tunnel exited; is local port {local_port} already in use?")
                if time.monotonic() > deadline:
                    fail("model did not become ready; see /workspace/server.log on the instance")
                time.sleep(5)
            print(f"\nREADY on {health['model']} ({describe(instance)})")
            print(f"API: http://127.0.0.1:{local_port}  (docs: /docs, health: /health)")
            print("Ctrl+C closes the tunnel only. Stop the billing with: uv run nexarm-vast down")
            tunnel.wait()
            print("SSH tunnel ended. The instance is STILL RUNNING; rerun `up` or stop it with `down`.")
        except KeyboardInterrupt:
            print("\nTunnel closed. The instance is STILL RUNNING; run `deploy.py down` to stop it.")
        finally:
            tunnel.terminate()

    def download_hf_dataset(self, repo_id: str):
        token = lora_common.hf_token()
        download_sh = lora_common.dataset_download_script(repo_id, "/workspace").encode()
        self.upload("download_dataset.sh", download_sh)
        self.ssh(
            "read -r HF_TOKEN && export HF_TOKEN && bash /workspace/download_dataset.sh",
            stdin=token.encode() + b"\n",
        )

    def train(
        self,
        max_price: float,
        dataset: Path | None,
        run: str,
        steps: int | None,
        resume: bool,
        batch_size: int,
        *,
        dataset_repo: str | None = None,
        reuse_setup: bool = False,
    ):
        if (dataset is None) == (dataset_repo is None):
            fail("give exactly one of --dataset or --dataset-repo")
        if dataset is not None and not (dataset / "meta" / "info.json").is_file():
            fail(f"{dataset} is not a LeRobot dataset (no meta/info.json)")
        script = train_script(
            dataset.name if dataset is not None else None,
            run,
            steps,
            resume,
            batch_size,
            dataset_repo=dataset_repo,
        )
        instance = self.connect(None if reuse_setup else max_price, run_preflight=not reuse_setup)
        try:
            if self.ssh("tmux has-session -t train", check=False, quiet=True) == 0:
                fail("a training already runs on the instance; watch it with `deploy.py logs`")
            if reuse_setup:
                self.reuse_training_setup()
            else:
                self.setup("START_SERVER=0")  # the server would occupy GPU memory the training needs
            exists = self.ssh(f"test -e /workspace/lerobot/outputs/{run}", check=False, quiet=True) == 0
            if exists != resume:
                fail(
                    f"run '{run}' already exists on the instance; add --resume or choose another --run"
                    if exists
                    else f"run '{run}' does not exist on the instance, nothing to resume"
                )
            if dataset is not None:
                print(f"Uploading {dataset} ...")
                self.upload_dir(dataset, "/workspace/data")
            else:
                print(f"Downloading Hugging Face dataset {dataset_repo} on the instance ...")
                self.download_hf_dataset(dataset_repo)
            self.upload("train.sh", script.encode())
            self.ssh("tmux new-session -d -s train 'bash /workspace/train.sh > /workspace/train.log 2>&1'")
        except BaseException:
            print(
                f"\nInstance {instance['id']} is still running and billed. Run `deploy.py down` to stop it."
            )
            raise
        print(f"\nTraining '{run}' started on {describe(instance)}.")
        print("It keeps running without this terminal. Watch it with: uv run nexarm-vast logs")
        print("When it is done: `deploy.py fetch`, then `deploy.py down`. The instance is billed until then.")

    def logs(self):
        self.connect(None, run_preflight=False)
        running = self.ssh("tmux has-session -t train", check=False, quiet=True) == 0
        print("Training is running." if running else "No training is running; this is the last log.")
        self.ssh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv", check=False)
        try:  # follow the log while the training runs, otherwise just show its end
            self.ssh(f"tail -n 40 {'-f' if running else ''} /workspace/train.log", check=False)
        except KeyboardInterrupt:
            print("\nStopped watching. The training continues on the instance.")

    def fetch(self, run: str, out: Path, step: int | None = None):
        self.connect(None, run_preflight=False)
        last = f"/workspace/lerobot/outputs/{run}/checkpoints/{checkpoint(step)}"
        if not self.remote_directory_exists(f"{last}/pretrained_model"):
            self.ssh(f"ls /workspace/lerobot/outputs/{run}/checkpoints", check=False)
            fail(f"run '{run}' has no checkpoint '{checkpoint(step)}' (saved ones are listed above)")
        self.ssh(f"du -shL {last}/pretrained_model*")
        self.download(last, "pretrained_model*", out)
        print(f"Saved to {out}. Serve it with: uv run nexarm-vast up --adapter {out / 'pretrained_model'}")

    def curves(self, out: Path):
        """Save the training log locally and print how the errors developed."""
        self.connect(None, run_preflight=False)
        result = subprocess.run(
            [*self.ssh_command(), "cat /workspace/train.log"], stdin=subprocess.DEVNULL, capture_output=True
        )
        if result.returncode:
            fail("no training log on the instance")
        log = result.stdout.decode(errors="replace").replace("\r", "\n")
        out.mkdir(parents=True, exist_ok=True)
        (out / "train.log").write_text(log, encoding="utf-8")
        print(training_table(log))
        print(f"\nFull log: {out / 'train.log'}")

    def down(self, destroy: bool):
        instance = self.instance()
        if not instance:
            print(f"No instance labelled {self.label}.")
        elif destroy:
            result = self.vast.destroy_instance(id=instance["id"])
            if isinstance(result, dict) and result.get("success") is False:
                fail(f"vast.ai did not delete instance {instance['id']}; check the vast.ai console")
            print(f"Destroyed instance {instance['id']} including its disk.")
        else:
            result = self.vast.stop_instance(id=instance["id"])
            if isinstance(result, dict) and result.get("success") is False:
                fail(f"vast.ai did not stop instance {instance['id']}; check the vast.ai console")
            print(f"Stopped instance {instance['id']}. Its disk is still billed.")

    def status(self, local_port: int):
        instance = self.instance()
        print(describe(instance) if instance else f"No instance labelled {LABEL}.")
        print(f"API on 127.0.0.1:{local_port}: {api_health(local_port) or 'not reachable'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["up", "status", "down", "train", "logs", "curves", "fetch"])
    parser.add_argument("--max-price", type=float, default=1.0, help="rental limit in $/h (default 1.0)")
    parser.add_argument("--port", type=int, default=8000, help="local tunnel port (default 8000)")
    parser.add_argument(
        "--redeploy", action="store_true", help="re-upload the server package and rerun the setup"
    )
    parser.add_argument("--destroy", action="store_true", help="with down: delete the instance and its disk")
    parser.add_argument("--adapter", type=Path, help="with up: local adapter directory to serve")
    parser.add_argument("--adapter-run", help="with up: serve the adapter of this run on the instance")
    parser.add_argument(
        "--adapter-remote",
        help="with up: remote adapter directory on the instance (e.g. /workspace/adapters/pretrained_model)",
    )
    parser.add_argument(
        "--adapter-repo",
        help="with up: Hugging Face model repo id to download on the instance (e.g. owner/repo)",
    )
    parser.add_argument(
        "--adapter-subdir",
        help=(
            "with up --adapter-repo: subdirectory inside the repo "
            "(default: pretrained_model; use '' or '.' for repo root)"
        ),
    )
    parser.add_argument("--dataset", type=Path, help="with train: local LeRobot dataset directory")
    parser.add_argument("--dataset-repo", help="with train: Hugging Face dataset id (e.g. owner/dataset)")
    parser.add_argument("--run", default="nexarm_lora", help="training run name (default nexarm_lora)")
    parser.add_argument("--steps", type=int, help="with train: microsteps instead of the recipe's 10000")
    parser.add_argument("--batch-size", type=int, default=2, help="with train: 1 fits into 32 GB (default 2)")
    parser.add_argument("--resume", action="store_true", help="with train: continue an existing run")
    parser.add_argument(
        "--reuse-setup", action="store_true", help="with train: use installed models and venv"
    )
    parser.add_argument("--out", type=Path, help="with fetch: target (default outputs/lora/<run>)")
    parser.add_argument("--step", type=int, help="with fetch or up --adapter-run: saved state after N steps")
    args = parser.parse_args()
    if args.command == "train" and (args.dataset is None) == (args.dataset_repo is None):
        parser.error("train needs exactly one of --dataset or --dataset-repo")
    if args.command == "up":
        chosen = sum(
            x is not None for x in (args.adapter, args.adapter_run, args.adapter_remote, args.adapter_repo)
        )
        if chosen > 1:
            parser.error("up takes at most one of --adapter, --adapter-run, --adapter-remote, --adapter-repo")
        if args.adapter_subdir is not None and args.adapter_repo is None:
            parser.error("--adapter-subdir can only be used with --adapter-repo")
        if args.step is not None and args.adapter_run is None:
            parser.error("--step with up can only be used with --adapter-run")
    deployment = Deployment()
    if args.command == "up":
        deployment.up(
            args.max_price,
            args.port,
            args.redeploy,
            args.adapter,
            args.adapter_run,
            args.step,
            adapter_remote=args.adapter_remote,
            adapter_repo=args.adapter_repo,
            adapter_subdir=args.adapter_subdir,
        )
    elif args.command == "train":
        deployment.train(
            args.max_price,
            args.dataset,
            args.run,
            args.steps,
            args.resume,
            args.batch_size,
            dataset_repo=args.dataset_repo,
            reuse_setup=args.reuse_setup,
        )
    elif args.command == "logs":
        deployment.logs()
    elif args.command == "fetch":
        deployment.fetch(args.run, args.out or Path("outputs") / "lora" / args.run, args.step)
    elif args.command == "curves":
        deployment.curves(args.out or Path("outputs") / "lora" / args.run)
    elif args.command == "down":
        deployment.down(args.destroy)
    else:
        deployment.status(args.port)


if __name__ == "__main__":
    main()
