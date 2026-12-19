"""Cloud bridge logic without GPU, vast.ai, SSH or model weights."""

import base64
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

CLOUD = Path(__file__).resolve().parents[1] / "cloud"


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"cloud_{name}", CLOUD / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


deploy = load("deploy")


def test_cheapest_offer_is_chosen_and_price_limit_applies():
    offers = [{"id": 1, "dph_total": 0.7}, {"id": 2, "dph_total": 0.5}]
    assert deploy.cheapest_offer(offers, max_price=1.0)["id"] == 2
    with pytest.raises(SystemExit):
        deploy.cheapest_offer(offers, max_price=0.4)
    with pytest.raises(SystemExit):
        deploy.cheapest_offer([], max_price=1.0)


def test_ssh_endpoint_prefers_direct_port_and_falls_back_to_proxy():
    proxy = {"ssh_host": "ssh5.vast.ai", "ssh_port": 12345}
    direct = {**proxy, "public_ipaddr": "1.2.3.4 ", "ports": {"22/tcp": [{"HostPort": "40022"}]}}
    assert deploy.ssh_endpoint(direct) == ("1.2.3.4", 40022)
    assert deploy.ssh_endpoint(proxy) == ("ssh5.vast.ai", 12345)
    assert deploy.ssh_endpoint({"actual_status": "loading"}) is None


@pytest.mark.parametrize(("codes", "exists"), [([255, 0xFFFFFFFF, 0], True), ([1], False)])
def test_remote_checkpoint_check_distinguishes_a_missing_path_from_a_disconnect(monkeypatch, codes, exists):
    deployment = object.__new__(deploy.Deployment)
    remaining = iter(codes)
    path = "/workspace/lerobot/outputs/run/checkpoints/001000/pretrained_model"

    def ssh(command, *, check, quiet):
        assert command == f"test -d {path}" and not check
        return next(remaining)

    monkeypatch.setattr(deployment, "ssh", ssh)
    monkeypatch.setattr(deploy.time, "sleep", lambda _: None)
    assert deployment.remote_directory_exists(path) is exists
    assert list(remaining) == []


def test_ssh_upload_can_use_an_explicit_client_without_a_terminal(monkeypatch):
    from types import SimpleNamespace

    deployment = object.__new__(deploy.Deployment)
    deployment.host, deployment.port = "ssh.example.test", 40022
    deployment.key = Path("test-key")
    monkeypatch.delenv("NEXARM_SSH_PATH", raising=False)
    assert deployment.ssh_command()[0] == "ssh"

    client = r"C:\Program Files\Git\usr\bin\ssh.exe"
    monkeypatch.setenv("NEXARM_SSH_PATH", client)

    def run(args, *, stdin, **kwargs):
        assert args[:2] == [client, "-T"]
        assert args[-2] == "root@ssh.example.test"
        command = args[-1]
        if command.startswith("if [ -f "):
            return SimpleNamespace(returncode=0, stdout=b"0\n")
        if command.startswith("dd "):
            assert stdin.read() == (CLOUD / "server.py").read_bytes().replace(b"\r\n", b"\n")
        elif command.startswith("printf "):
            assert " | sha256sum -c - && mv -T -- " in command
            assert command.endswith(" /workspace/server.py")
        else:
            assert command == "mkdir -p -- /workspace"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(deploy.subprocess, "run", run)
    deployment.upload("server.py")


def test_train_reuses_existing_setup_without_renting_or_uploading_setup_scripts(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "info.json").write_text("{}")
    deployment = object.__new__(deploy.Deployment)
    commands = []
    uploads = []
    connections = []

    def ssh(command, **kwargs):
        commands.append(command)
        return int(command.startswith(("tmux has-session ", "test -e ")))

    def connect(max_price, **kwargs):
        connections.append(max_price)
        return {"id": 1}

    monkeypatch.setattr(deployment, "ssh", ssh)
    monkeypatch.setattr(deployment, "connect", connect)
    monkeypatch.setattr(deployment, "upload_dir", lambda *args: uploads.append(args))
    monkeypatch.setattr(deployment, "upload", lambda *args: uploads.append(args))
    deployment.train(1.0, dataset, "run", 1000, False, 1, reuse_setup=True)

    assert connections == [None]
    assert any('test "$(git rev-parse HEAD)"' in command for command in commands)
    assert uploads == [
        (dataset, "/workspace/data"),
        ("train.sh", deploy.train_script("dataset", "run", 1000, False, 1).encode()),
    ]
    assert commands[-1].startswith("tmux new-session -d -s train ")


def test_vast_train_supports_huggingface_dataset_repo(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    commands = []
    uploads = []
    downloads = []

    def ssh(command, **kwargs):
        commands.append(command)
        return int(command.startswith(("tmux has-session ", "test -e ")))

    monkeypatch.setattr(deployment, "ssh", ssh)
    monkeypatch.setattr(deployment, "connect", lambda max_price, **kw: {"id": 1})
    monkeypatch.setattr(deployment, "setup", lambda env="": commands.append(f"SETUP:{env}"))
    monkeypatch.setattr(deployment, "download_hf_dataset", downloads.append)
    monkeypatch.setattr(deployment, "upload", lambda *args: uploads.append(args))
    deployment.train(
        1.0,
        None,
        "chess_v1",
        40,
        False,
        1,
        dataset_repo="Mario12355/nexarm_chess_v1",
    )

    assert downloads == ["Mario12355/nexarm_chess_v1"]
    assert uploads == [
        (
            "train.sh",
            deploy.train_script(
                None,
                "chess_v1",
                40,
                False,
                1,
                dataset_repo="Mario12355/nexarm_chess_v1",
            ).encode(),
        )
    ]
    assert commands[-1].startswith("tmux new-session -d -s train ")


def test_train_script_follows_the_recipe_and_rejects_shell_characters():
    script = deploy.train_script("nexarm_f3a_stack_boxes_v1", "nexarm_lora", steps=40, resume=False)
    assert "--config_path=examples/flux3/lora.json" in script
    assert "--policy.path=models/flux-3-action-so101" in script
    assert "--dataset.root=/workspace/data/nexarm_f3a_stack_boxes_v1" in script
    assert "--output_dir=outputs/nexarm_lora" in script and script.rstrip().endswith("--steps=40")
    assert "--eval_steps=0" in script
    assert "--steps" not in deploy.train_script("data", "run", steps=None, resume=False)

    small = deploy.train_script("data", "run", steps=None, resume=False, batch_size=1)
    assert "--batch_size=1" in small and "--accelerator.gradient_accumulation.steps=8" in small
    assert "--steps=20000" in small and "--save_freq=1000" in small  # same samples, divisible by 8
    assert "--eval_steps=0" in small and "--eval_steps=1000" not in small

    resumed = deploy.train_script("data", "run", steps=40, resume=True)
    assert "--resume=true" in resumed and "train_config.json" in resumed and "--steps" not in resumed

    with pytest.raises(SystemExit):
        deploy.train_script("data; rm -rf /", "run", steps=None, resume=False)


def test_training_table_condenses_the_log_and_names_checkpoints():
    line = "INFO 11:13:19 ot_train.py:894 step:{} smpl:20 loss:{} grdn:3.6 video_mse:0.1 action_mse:{}"
    log = "\n".join(line.format(step, 1 / step, 2 / step) for step in range(20, 2020, 20))
    log += "\nINFO ot_train.py:900 Eval loss on held-out episodes: 0.31\nTraining: 100%|###| 2000/2000"
    table = deploy.training_table(log, rows=10).splitlines()
    assert table[0].split() == ["step", "loss", "action_mse", "video_mse"]
    assert 10 <= len([row for row in table if row.strip()[:1].isdigit()]) <= 12
    assert table[1].split()[0] == "20" and "2000" in table[-4]  # first and last training line are kept
    assert table[-1].endswith("Eval loss on held-out episodes: 0.31")
    assert "no evaluation line" in deploy.training_table(line.format(20, 0.5, 0.4))

    assert deploy.checkpoint(None) == "last" and deploy.checkpoint(3000) == "003000"


def test_upload_resumes_at_remote_byte_offset_and_verifies_before_install(tmp_path, monkeypatch):
    import subprocess
    import tarfile
    from types import SimpleNamespace

    source = tmp_path / "dataset"
    (source / "meta").mkdir(parents=True)
    (source / "meta" / "info.json").write_text("{}")
    (source / "data.bin").write_bytes(bytes(range(256)) * 100)
    deployment = object.__new__(deploy.Deployment)
    remote_data = bytearray()
    sent_offsets = []
    remote_commands = []
    run_locally = subprocess.run

    def run(args, *, stdin, **kwargs):
        command = args[-1]
        if command.startswith("if [ -f "):
            return SimpleNamespace(returncode=0, stdout=f"{len(remote_data)}\n".encode())

        offset = len(remote_data)
        assert f"seek={offset} " in command
        sent_offsets.append(offset)
        # A real local child reads from the inherited file handle at the resumed offset.
        receiver = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
        payload = run_locally([sys.executable, "-c", receiver], stdin=stdin, capture_output=True, check=True)
        if not offset:
            remote_data.extend(payload.stdout[:12345])
            return SimpleNamespace(returncode=255)
        remote_data.extend(payload.stdout)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(deployment, "ssh_command", lambda: ["mock-ssh"])
    monkeypatch.setattr(deployment, "ssh", remote_commands.append)
    monkeypatch.setattr(deploy.subprocess, "run", run)
    monkeypatch.setattr(deploy.time, "sleep", lambda _: None)
    deployment.upload_dir(source, "/workspace/data")

    assert sent_offsets == [0, 12345]
    mkdir, install = remote_commands
    assert mkdir == "mkdir -p -- /workspace/data"
    assert hashlib.sha256(remote_data).hexdigest() in install
    extract_at = install.index("tar -xf")
    assert install.index("sha256sum -c -") < extract_at < install.index("rm -rf -- /workspace/data")
    with tarfile.open(fileobj=io.BytesIO(remote_data)) as archive:
        assert archive.extractfile("dataset/data.bin").read() == (source / "data.bin").read_bytes()
        assert archive.extractfile("dataset/meta/info.json").read() == b"{}"


def jpeg(color) -> str:
    stream = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(stream, format="JPEG")
    return base64.b64encode(stream.getvalue()).decode()


@pytest.fixture(scope="module")
def server():
    pytest.importorskip("fastapi", reason="run with: uv run --with fastapi --with httpx pytest")
    return load("server")


def test_image_decoding_and_history_padding(server):
    image = server.decode_image(jpeg((255, 0, 0)))
    assert image.shape == (3, 48, 64) and image.dtype == np.float32
    assert image[0].mean() > 0.9 and image[1].mean() < 0.1  # RGB order, range 0..1

    frames = [server.Frame(image_scene="a", image_wrist="b", state=[float(i)] * 6) for i in range(3)]
    padded = server.pad_frames(frames, 8)
    assert [f.state[0] for f in padded] == [0, 0, 0, 0, 0, 0, 1, 2]  # oldest repeated in front
    assert [f.state[0] for f in server.pad_frames(frames * 4, 8)] == [1, 2, 0, 1, 2, 0, 1, 2]


def test_sweep_mock_moves_in_small_steps_from_the_measured_state(server):
    state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
    frame = server.Frame(image_scene="a", image_wrist="b", state=state)
    commands = server.SweepModel().predict(server.PredictRequest(task="x", frames=[frame]))
    assert len(commands) == 32
    steps = np.abs(np.diff([state, *commands], axis=0))
    assert steps[:, :5].max() <= 0.5 and steps[:, 5].max() <= 3.0  # no jump, also not on the first command
    assert steps.sum() > 10  # it really moves


def test_mock_server_returns_32_commands(server):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    client = TestClient(server.create_app(server.MockModel))
    while client.get("/health").json()["status"] == "loading":
        pass
    state = [1.0, 2.0, 3.0, 4.0, 5.0, 50.0]
    frame = {"image_scene": jpeg((0, 0, 0)), "image_wrist": jpeg((0, 0, 0)), "state": state}
    response = client.post("/predict", json={"task": "pick up the blue block", "frames": [frame]})
    assert response.status_code == 200
    assert response.json()["commands"] == [state] * 32
    assert client.post("/predict", json={"task": "x", "frames": []}).status_code == 422


# ---------------------------------------------------------------------------
# Connectivity preflight tests
# ---------------------------------------------------------------------------


def test_preflight_all_pass(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    calls = []

    def ssh(command, *, check, quiet, **kwargs):
        calls.append(command)
        return 0

    monkeypatch.setattr(deployment, "ssh", ssh)
    assert deployment._run_preflight() == []
    assert len(calls) == len(deploy.PREFLIGHT_HOSTS)
    for host in deploy.PREFLIGHT_HOSTS:
        assert any(host in c for c in calls), f"no curl for {host}"


def test_preflight_some_fail(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    unreachable = {"huggingface.co", "astral.sh"}
    calls = []

    def ssh(command, *, check, quiet, **kwargs):
        calls.append(command)
        for host in unreachable:
            if host in command:
                return 7  # curl "failed to connect" exit code
        return 0

    monkeypatch.setattr(deployment, "ssh", ssh)
    result = deployment._run_preflight()
    assert set(result) == unreachable
    assert len(calls) == len(deploy.PREFLIGHT_HOSTS)


def test_blocklist_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(deploy, "BLOCKLIST_PATH", tmp_path / ".bad_vast_hosts.json")
    assert deploy.load_blocklist() == set()

    blocked = {"42", "7", "123"}
    deploy.save_blocklist(blocked)
    assert deploy.load_blocklist() == blocked

    # Corrupted file returns empty set
    deploy.BLOCKLIST_PATH.write_text("not json")
    assert deploy.load_blocklist() == set()

    # Missing file returns empty set
    deploy.BLOCKLIST_PATH.unlink()
    assert deploy.load_blocklist() == set()


def test_rent_filters_blocklisted_machines(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.vast = type("VastMock", (), {})()  # dummy container for mocked methods
    deployment.vast.search_offers = lambda query, **kwargs: [
        {"id": 1, "dph_total": 0.5, "machine_id": 100, "geolocation": "US"},
        {"id": 2, "dph_total": 0.6, "machine_id": 200, "geolocation": "EU"},
        {"id": 3, "dph_total": 0.7, "machine_id": 300, "geolocation": "US"},
    ]
    deployment.vast.create_instance = lambda id, **kwargs: {"success": True, "new_contract": id}

    monkeypatch.setattr(deployment, "known_hosts", deploy.Path("/tmp/nonexistent"))

    # Without blocklist, picks cheapest (id=1, machine 100)
    instance_id = deployment.rent(1.0)
    assert instance_id == 1

    # With blocklist containing machine 100, picks next cheapest (id=2, machine 200)
    instance_id = deployment.rent(1.0, blocklist={"100"})
    assert instance_id == 2

    # With blocklist containing all machines, fails
    with pytest.raises(SystemExit):
        deployment.rent(1.0, blocklist={"100", "200", "300"})


def test_connect_retry_on_preflight_failure(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.label = "test-label"
    deployment.script = "cloud/deploy.py"
    key_dir = deploy.Path("/tmp/fake-key")
    deployment.key = key_dir

    # Pretend the SSH key files exist
    monkeypatch.setattr(deploy.Path, "is_file", lambda s: True)
    monkeypatch.setattr(deploy.Path, "with_name", lambda s, n: key_dir / "id_ed25519.pub")
    monkeypatch.setattr(deploy.Path, "read_text", lambda s: "ssh-ed25519 AAA...")

    # No existing instance
    monkeypatch.setattr(deployment, "instance", lambda: None)

    rent_calls = []
    destroy_calls = []
    preflight_results = iter(
        [
            ["github.com"],  # attempt 1: github fails
            ["huggingface.co"],  # attempt 2: huggingface fails
            [],  # attempt 3: all pass
        ]
    )

    def rent(max_price, blocklist=None):
        rent_calls.append((max_price, blocklist.copy() if blocklist else None))
        return len(rent_calls)  # instance_id = 1, 2, 3

    monkeypatch.setattr(deployment, "rent", rent)
    monkeypatch.setattr(
        deployment,
        "wait_running",
        lambda instance_id, **kw: {
            "id": instance_id,
            "machine_id": 100 + instance_id,
            "actual_status": "running",
        },
    )
    monkeypatch.setattr(deployment, "_attach_ssh_key", lambda instance_id: None)
    monkeypatch.setattr(deployment, "wait_ssh", lambda instance: None)
    monkeypatch.setattr(deployment, "_run_preflight", lambda: next(preflight_results))
    deployment.vast = type("VastMock", (), {})()
    deployment.vast.destroy_instance = lambda id: destroy_calls.append(id)

    # Mock blocklist IO
    blocklist_state = set()
    monkeypatch.setattr(deploy, "load_blocklist", lambda: blocklist_state)
    monkeypatch.setattr(deploy, "save_blocklist", lambda s: blocklist_state.update(s))

    result = deployment.connect(1.0)
    assert result["id"] == 3
    assert len(rent_calls) == 3
    assert destroy_calls == [1, 2]
    assert "101" in blocklist_state  # machine_id 100 + instance_id 1 = 101?
    assert "102" in blocklist_state  # machine_id 100 + instance_id 2 = 102?


def test_connect_gives_up_after_max_attempts(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.label = "test-label"
    deployment.script = "cloud/deploy.py"
    key_dir = deploy.Path("/tmp/fake-key")
    deployment.key = key_dir

    monkeypatch.setattr(deploy.Path, "is_file", lambda s: True)
    monkeypatch.setattr(deploy.Path, "with_name", lambda s, n: key_dir / "id_ed25519.pub")
    monkeypatch.setattr(deploy.Path, "read_text", lambda s: "ssh-ed25519 AAA...")
    monkeypatch.setattr(deployment, "instance", lambda: None)

    rent_calls = []
    destroy_calls = []

    def rent(max_price, blocklist=None):
        rent_calls.append(max_price)
        return len(rent_calls)

    monkeypatch.setattr(deployment, "rent", rent)
    monkeypatch.setattr(
        deployment,
        "wait_running",
        lambda instance_id, **kw: {
            "id": instance_id,
            "machine_id": 100 + instance_id,
            "actual_status": "running",
        },
    )
    monkeypatch.setattr(deployment, "_attach_ssh_key", lambda instance_id: None)
    monkeypatch.setattr(deployment, "wait_ssh", lambda instance: None)
    monkeypatch.setattr(deployment, "_run_preflight", lambda: ["pypi.org"])
    deployment.vast = type("VastMock", (), {})()
    deployment.vast.destroy_instance = lambda id: destroy_calls.append(id)

    blocklist_state = set()
    monkeypatch.setattr(deploy, "load_blocklist", lambda: blocklist_state)
    monkeypatch.setattr(deploy, "save_blocklist", lambda s: blocklist_state.update(s))

    with pytest.raises(SystemExit) as exc:
        deployment.connect(1.0)
    assert "Gave up after 3 attempts" in str(exc.value)
    assert len(rent_calls) == 3
    assert len(destroy_calls) == 3


def test_connect_reuse_preflight_failure_hint(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.label = "test-label"
    deployment.script = "cloud/deploy.py"
    key_dir = deploy.Path("/tmp/fake-key")
    deployment.key = key_dir

    monkeypatch.setattr(deploy.Path, "is_file", lambda s: True)
    monkeypatch.setattr(deploy.Path, "with_name", lambda s, n: key_dir / "id_ed25519.pub")
    monkeypatch.setattr(deploy.Path, "read_text", lambda s: "ssh-ed25519 AAA...")

    existing = {"id": 42, "machine_id": 999, "actual_status": "running", "label": "test-label"}
    monkeypatch.setattr(deployment, "instance", lambda: existing)
    monkeypatch.setattr(deployment, "wait_running", lambda instance_id, **kw: existing)
    monkeypatch.setattr(deployment, "_attach_ssh_key", lambda instance_id: None)
    monkeypatch.setattr(deployment, "wait_ssh", lambda instance: None)
    monkeypatch.setattr(deployment, "_run_preflight", lambda: ["github.com", "huggingface.co"])

    with pytest.raises(SystemExit) as exc:
        deployment.connect(None)
    message = str(exc.value)
    assert "cannot reach github.com, huggingface.co" in message
    assert "down --destroy" in message


def test_connect_reuse_no_preflight_when_flagged_off(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.label = "test-label"
    key_dir = deploy.Path("/tmp/fake-key")
    deployment.key = key_dir

    monkeypatch.setattr(deploy.Path, "is_file", lambda s: True)
    monkeypatch.setattr(deploy.Path, "with_name", lambda s, n: key_dir / "id_ed25519.pub")
    monkeypatch.setattr(deploy.Path, "read_text", lambda s: "ssh-ed25519 AAA...")

    existing = {"id": 42, "machine_id": 999, "actual_status": "running", "label": "test-label"}
    monkeypatch.setattr(deployment, "instance", lambda: existing)
    monkeypatch.setattr(deployment, "wait_running", lambda instance_id, **kw: existing)
    monkeypatch.setattr(deployment, "_attach_ssh_key", lambda instance_id: None)
    monkeypatch.setattr(deployment, "wait_ssh", lambda instance: None)

    preflight_ran = []
    monkeypatch.setattr(deployment, "_run_preflight", lambda: preflight_ran.append(True) or [])

    result = deployment.connect(None, run_preflight=False)
    assert result == existing
    assert preflight_ran == []  # preflight was skipped


def test_connect_new_instance_skips_preflight_when_flagged_off(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.label = "test-label"
    key_dir = deploy.Path("/tmp/fake-key")
    deployment.key = key_dir

    monkeypatch.setattr(deploy.Path, "is_file", lambda s: True)
    monkeypatch.setattr(deploy.Path, "with_name", lambda s, n: key_dir / "id_ed25519.pub")
    monkeypatch.setattr(deploy.Path, "read_text", lambda s: "ssh-ed25519 AAA...")
    monkeypatch.setattr(deployment, "instance", lambda: None)

    def rent(max_price, blocklist=None):
        return 1

    monkeypatch.setattr(deployment, "rent", rent)
    monkeypatch.setattr(
        deployment,
        "wait_running",
        lambda instance_id, **kw: {
            "id": 1,
            "machine_id": 100,
            "actual_status": "running",
        },
    )
    monkeypatch.setattr(deployment, "_attach_ssh_key", lambda instance_id: None)
    monkeypatch.setattr(deployment, "wait_ssh", lambda instance: None)

    preflight_ran = []
    monkeypatch.setattr(deployment, "_run_preflight", lambda: preflight_ran.append(True) or [])

    result = deployment.connect(1.0, run_preflight=False)
    assert result["id"] == 1
    assert preflight_ran == []  # preflight was skipped


# ---------------------------------------------------------------------------
# up --adapter-remote, --adapter-repo, and fast setup marker skip tests
# ---------------------------------------------------------------------------


def _mock_tunnel_and_health(monkeypatch):
    class FakeTunnel:
        def __init__(self):
            self.terminated = False

        def poll(self):
            return None

        def wait(self):
            return 0

        def terminate(self):
            self.terminated = True

    tunnel = FakeTunnel()
    monkeypatch.setattr(deploy.subprocess, "Popen", lambda *a, **kw: tunnel)
    monkeypatch.setattr(deploy, "api_health", lambda port: {"status": "ready", "model": "RTX 5090"})
    return tunnel


def test_setup_marker_path_matches_setup_remote_sh():
    marker = deploy.lora_common.setup_marker_path("/workspace", CLOUD / "setup_remote.sh")
    script = (CLOUD / "setup_remote.sh").read_text(encoding="utf-8")
    assert marker.startswith("/workspace/.setup_done_")
    parts = marker.removeprefix("/workspace/.setup_done_").split("_")
    assert len(parts) == 3
    for rev in parts:
        assert len(rev) == 40
        assert rev in script


def test_adapter_download_script_variants_and_validation():
    default_sh = deploy.lora_common.adapter_download_script("Mario12355/nexarm_lora_chess")
    assert (
        "hf download --repo-type model Mario12355/nexarm_lora_chess "
        "--include 'pretrained_model/*' --local-dir /workspace/adapters/Mario12355__nexarm_lora_chess"
    ) in default_sh
    assert (
        "/workspace/adapters/Mario12355__nexarm_lora_chess/pretrained_model/adapter_config.json" in default_sh
    )
    assert "HF_TOKEN" not in default_sh

    ema_sh = deploy.lora_common.adapter_download_script(
        "Mario12355/nexarm_lora_chess", "pretrained_model_ema"
    )
    assert "--include 'pretrained_model_ema/*'" in ema_sh
    assert (
        "/workspace/adapters/Mario12355__nexarm_lora_chess/pretrained_model_ema/adapter_config.json" in ema_sh
    )

    root_sh = deploy.lora_common.adapter_download_script("Mario12355/flat_adapter", "")
    assert "--include" not in root_sh
    assert (
        "hf download --repo-type model Mario12355/flat_adapter "
        "--local-dir /workspace/adapters/Mario12355__flat_adapter"
    ) in root_sh
    assert "/workspace/adapters/Mario12355__flat_adapter/adapter_config.json" in root_sh

    assert deploy.lora_common.adapter_remote_dir("Mario12355/flat_adapter", ".") == (
        "/workspace/adapters/Mario12355__flat_adapter"
    )

    for bad in ("/abs/path", "../escape", "a/../b", "a; rm -rf /", "a//b"):
        with pytest.raises(SystemExit):
            deploy.lora_common.validate_adapter_subdir(bad)
    for bad_remote in ("relative/path", "/workspace/../etc", "/workspace/a; rm -rf /"):
        with pytest.raises(SystemExit):
            deploy.lora_common.validate_remote_path(bad_remote)


def test_up_adapter_remote_skips_upload_and_setup_when_marker_exists(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.host, deployment.port, deployment.key = "ssh.example.test", 22, Path("test-key")
    marker = deploy.lora_common.setup_marker_path("/workspace", CLOUD / "setup_remote.sh")
    remote_dir = "/workspace/adapters/pretrained_model"
    existing_files = {f"{remote_dir}/adapter_config.json", marker, "/workspace/server.py"}

    connect_calls = []
    ssh_calls = []
    inst = {
        "id": 7,
        "gpu_name": "RTX 5090",
        "geolocation": "EU",
        "dph_total": 0.5,
        "actual_status": "running",
    }
    monkeypatch.setattr(
        deployment,
        "connect",
        lambda max_price, **kw: connect_calls.append((max_price, kw)) or inst,
    )
    monkeypatch.setattr(deployment, "setup", lambda *a, **kw: pytest.fail("setup must be skipped"))
    monkeypatch.setattr(deployment, "upload", lambda *a, **kw: pytest.fail("no upload expected"))
    monkeypatch.setattr(deployment, "upload_dir", lambda *a, **kw: pytest.fail("no upload expected"))
    monkeypatch.setattr(deployment, "remote_file_exists", lambda path: path in existing_files)

    def ssh(command, **kwargs):
        ssh_calls.append((command, kwargs))
        return 1 if command == "tmux has-session -t train" else 0

    monkeypatch.setattr(deployment, "ssh", ssh)
    tunnel = _mock_tunnel_and_health(monkeypatch)

    deployment.up(1.0, 8000, False, None, None, adapter_remote=f"{remote_dir}/")

    assert connect_calls == [(None, {"run_preflight": False})]
    assert tunnel.terminated
    launch_cmds = [cmd for cmd, _ in ssh_calls if "tmux new-session -d -s f3a" in cmd]
    assert len(launch_cmds) == 1
    assert f"--adapter {remote_dir}" in launch_cmds[0]
    assert "env -u HF_TOKEN HF_HUB_OFFLINE=1" in launch_cmds[0]


def test_up_adapter_remote_fails_when_adapter_config_missing(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    monkeypatch.setattr(deployment, "connect", lambda *a, **kw: {"id": 7})
    monkeypatch.setattr(deployment, "ssh", lambda cmd, **kw: 1 if "tmux has-session" in cmd else 0)
    monkeypatch.setattr(deployment, "remote_file_exists", lambda path: False)
    monkeypatch.setattr(deployment, "setup", lambda *a, **kw: pytest.fail("setup must not run"))
    monkeypatch.setattr(deployment, "upload_dir", lambda *a, **kw: pytest.fail("upload must not run"))

    with pytest.raises(SystemExit) as exc:
        deployment.up(1.0, 8000, False, None, None, adapter_remote="/workspace/adapters/missing")
    assert "adapter_config.json" in str(exc.value)


def test_up_adapter_repo_restart_skips_setup_and_pipes_token_via_stdin(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.host, deployment.port, deployment.key = "ssh.example.test", 22, Path("test-key")
    marker = deploy.lora_common.setup_marker_path("/workspace", CLOUD / "setup_remote.sh")
    token = "hf_super_secret_token_123"
    monkeypatch.setenv("HF_TOKEN", token)

    connect_calls = []
    uploads = []
    ssh_calls = []

    inst = {
        "id": 9,
        "gpu_name": "RTX 5090",
        "geolocation": "EU",
        "dph_total": 0.5,
        "actual_status": "running",
    }
    monkeypatch.setattr(
        deployment,
        "connect",
        lambda max_price, **kw: connect_calls.append((max_price, kw)) or inst,
    )
    monkeypatch.setattr(deployment, "setup", lambda *a, **kw: pytest.fail("setup must be skipped via marker"))
    monkeypatch.setattr(
        deployment, "remote_file_exists", lambda path: path in {marker, "/workspace/server.py"}
    )
    monkeypatch.setattr(deployment, "upload", lambda name, content=None: uploads.append((name, content)))

    def ssh(command, **kwargs):
        ssh_calls.append((command, kwargs))
        return 1 if command == "tmux has-session -t train" else 0

    monkeypatch.setattr(deployment, "ssh", ssh)
    tunnel = _mock_tunnel_and_health(monkeypatch)

    deployment.up(
        1.0,
        8000,
        False,
        None,
        None,
        adapter_repo="Mario12355/nexarm_lora_chess_v2",
        adapter_subdir="pretrained_model",
    )

    assert connect_calls == [(1.0, {"run_preflight": True})]
    assert tunnel.terminated
    assert [name for name, _ in uploads] == ["download_adapter.sh"]
    script_text = uploads[0][1].decode()
    assert token not in script_text
    assert "--include 'pretrained_model/*'" in script_text

    dl_calls = [(cmd, kw) for cmd, kw in ssh_calls if "download_adapter.sh" in cmd]
    assert len(dl_calls) == 1
    assert token not in dl_calls[0][0]
    assert dl_calls[0][1]["stdin"] == f"{token}\n".encode()

    expected_dir = "/workspace/adapters/Mario12355__nexarm_lora_chess_v2/pretrained_model"
    launch_cmds = [cmd for cmd, _ in ssh_calls if "tmux new-session -d -s f3a" in cmd]
    assert len(launch_cmds) == 1
    assert f"--adapter {expected_dir}" in launch_cmds[0]


def test_up_adapter_repo_fresh_instance_runs_setup_before_download(monkeypatch):
    deployment = object.__new__(deploy.Deployment)
    deployment.host, deployment.port, deployment.key = "ssh.example.test", 22, Path("test-key")
    monkeypatch.setenv("HF_TOKEN", "hf_fresh_token")

    events = []
    monkeypatch.setattr(
        deployment,
        "connect",
        lambda max_price, **kw: {
            "id": 10,
            "gpu_name": "RTX 5090",
            "geolocation": "EU",
            "dph_total": 0.5,
            "actual_status": "running",
        },
    )
    monkeypatch.setattr(deployment, "remote_file_exists", lambda path: False)
    monkeypatch.setattr(deployment, "setup", lambda env="": events.append(f"setup:{env}"))
    monkeypatch.setattr(deployment, "upload", lambda name, content=None: events.append(f"upload:{name}"))

    def ssh(command, **kwargs):
        if "download_adapter.sh" in command:
            events.append("download_adapter")
        elif "tmux new-session -d -s f3a" in command:
            events.append(f"start:{command}")
        return 1 if command == "tmux has-session -t train" else 0

    monkeypatch.setattr(deployment, "ssh", ssh)
    _mock_tunnel_and_health(monkeypatch)

    deployment.up(1.0, 8000, False, None, None, adapter_repo="Mario12355/nexarm_lora_chess_v2")

    assert events[:3] == ["setup:START_SERVER=0", "upload:download_adapter.sh", "download_adapter"]
    assert events[3].startswith("start:")
    assert "--adapter /workspace/adapters/Mario12355__nexarm_lora_chess_v2/pretrained_model" in events[3]


def test_up_rejects_conflicting_adapter_options(monkeypatch, tmp_path):
    adapter = tmp_path / "pretrained_model"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")

    deployment = object.__new__(deploy.Deployment)
    monkeypatch.setattr(deployment, "connect", lambda *a, **kw: pytest.fail("must validate before connect"))

    with pytest.raises(SystemExit):
        deployment.up(1.0, 8000, False, adapter, None, adapter_remote="/workspace/adapters/pretrained_model")
    with pytest.raises(SystemExit):
        deployment.up(
            1.0,
            8000,
            False,
            None,
            None,
            adapter_remote="/workspace/adapters/pretrained_model",
            adapter_repo="owner/repo",
        )
    with pytest.raises(SystemExit):
        deployment.up(
            1.0,
            8000,
            False,
            None,
            None,
            adapter_remote="/workspace/adapters/pretrained_model",
            adapter_subdir="pretrained_model",
        )
    with pytest.raises(SystemExit):
        deployment.up(
            1.0,
            8000,
            False,
            None,
            None,
            step=1000,
            adapter_remote="/workspace/adapters/pretrained_model",
        )


def test_server_eager_mode_and_bearer_auth(server):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    api = TestClient(server.create_app(server.MockModel, eager=True, api_token="topsecret"))
    health = api.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ready"

    state = [1.0, 2.0, 3.0, 4.0, 5.0, 50.0]
    payload = {"task": "x", "frames": [{"image_scene": jpeg((0, 0, 0)), "image_wrist": jpeg((0, 0, 0)), "state": state}]}
    assert api.post("/predict", json=payload).status_code == 401
    assert api.post("/predict", json=payload, headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = api.post("/predict", json=payload, headers={"Authorization": "Bearer topsecret"})
    assert ok.status_code == 200
    assert ok.json()["commands"] == [state] * 32


def test_snapshot_indices_and_reconstruct_image_stack(server):
    assert server.snapshot_indices(8, 2) == [0, 7]
    assert server.snapshot_indices(8, 1) == [7]
    assert server.snapshot_indices(8, 3) == [0, 4, 7]
    assert server.snapshot_indices(8, 8) == [0, 1, 2, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError):
        server.snapshot_indices(0, 1)
    with pytest.raises(ValueError):
        server.snapshot_indices(8, 0)

    red = jpeg((255, 0, 0))
    green = jpeg((0, 255, 0))
    blue = jpeg((0, 0, 255))
    full_frames = [
        server.Frame(
            image_scene=red if i == 0 else (blue if i == 7 else green),
            image_wrist=red if i == 0 else (blue if i == 7 else green),
            state=[float(i)] * 6,
        )
        for i in range(8)
    ]
    reduced_frames = [
        server.Frame(
            image_scene=red if i == 0 else (blue if i == 7 else None),
            image_wrist=red if i == 0 else (blue if i == 7 else None),
            state=[float(i)] * 6,
        )
        for i in range(8)
    ]
    full_stack = server.reconstruct_image_stack(full_frames, "image_scene", [0, 7])
    reduced_stack = server.reconstruct_image_stack(reduced_frames, "image_scene", [0, 7])
    assert full_stack.shape == reduced_stack.shape == (8, 3, 48, 64)
    assert np.array_equal(full_stack[[0, 7]], reduced_stack[[0, 7]])

    missing = [server.Frame(image_scene=None, image_wrist=None, state=[0.0] * 6) for _ in range(8)]
    with pytest.raises(ValueError, match="missing image_scene at required snapshot index 0"):
        server.reconstruct_image_stack(missing, "image_scene", [0, 7])


def test_health_exposes_snapshot_metadata_and_predict_maps_value_error_to_422(server):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    class StrictSnapshotModel:
        name = "strict"
        policy_type = "flux3"
        n_obs_steps = 8
        history_snapshots = 2
        image_indices = [0, 7]
        n_action_steps = 32

        def predict(self, request):
            frames = server.pad_frames(request.frames, self.n_obs_steps)
            server.reconstruct_image_stack(frames, "image_scene", self.image_indices)
            return [list(frames[-1].state)] * 32

    api = TestClient(server.create_app(StrictSnapshotModel, eager=True))
    health = api.get("/health").json()
    assert health["history_snapshots"] == 2
    assert health["image_indices"] == [0, 7]

    bad_frames = [{"state": [float(i)] * 6} for i in range(8)]
    resp = api.post("/predict", json={"task": "x", "frames": bad_frames})
    assert resp.status_code == 422
    assert "missing image_scene" in resp.json()["detail"]

    img = jpeg((10, 20, 30))
    ok_frames = [
        {"state": [float(i)] * 6, **({"image_scene": img, "image_wrist": img} if i in (0, 7) else {})}
        for i in range(8)
    ]
    assert api.post("/predict", json={"task": "x", "frames": ok_frames}).status_code == 200


def test_health_exposes_provenance_metadata_and_helpers(server, tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    base_dir = tmp_path / "base_policy"
    base_dir.mkdir()
    (base_dir / ".hf_revision").write_text("rev-base-123\n", encoding="utf-8")
    assert server._resolve_base_revision(base_dir) == "rev-base-123"

    run_dir = tmp_path / "run_x"
    adapter_dir = run_dir / "pretrained_model"
    adapter_dir.mkdir(parents=True)
    (run_dir / ".hf_repo").write_text("Mario12355/demo-adapter\n", encoding="utf-8")
    (adapter_dir / "train_config.json").write_text(
        json.dumps({"revision": "rev-adapter-456"}), encoding="utf-8"
    )
    meta = server._resolve_adapter_metadata(adapter_dir)
    assert meta == {
        "adapter_repo": "Mario12355/demo-adapter",
        "adapter_revision": "rev-adapter-456",
        "adapter_path": str(adapter_dir),
    }

    class ProvenanceModel(server.MockModel):
        adapter_repo = meta["adapter_repo"]
        adapter_revision = meta["adapter_revision"]
        adapter_path = meta["adapter_path"]
        base_revision = "rev-base-123"

    api = TestClient(server.create_app(ProvenanceModel, eager=True))
    health = api.get("/health").json()
    assert health["adapter_repo"] == "Mario12355/demo-adapter"
    assert health["adapter_revision"] == "rev-adapter-456"
    assert health["adapter_path"] == str(adapter_dir)
    assert health["base_revision"] == "rev-base-123"


def test_flux3_merge_lora_opt_in_and_health_flag(server, monkeypatch, tmp_path):
    import types

    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    calls: list[str] = []

    class FakeConfig:
        device = "cpu"
        video_vae_id = ""
        text_encoder_id = ""
        n_obs_steps = 8
        history_snapshots = 2
        n_action_steps = 32

        @classmethod
        def from_pretrained(cls, path):
            calls.append(f"config:{path}")
            return cls()

    class FakeBasePolicy:
        def eval(self):
            return self

    class FakeFlux3Policy:
        @classmethod
        def from_pretrained(cls, path, config=None):
            calls.append(f"policy:{path}")
            return FakeBasePolicy()

    class FakeMergedPolicy:
        def eval(self):
            calls.append("merged.eval")
            return self

    class FakePeftWrapper:
        def eval(self):
            calls.append("peft.eval")
            return self

        def merge_and_unload(self):
            calls.append("merge_and_unload")
            return FakeMergedPolicy()

    class FakePeftModel:
        @classmethod
        def from_pretrained(cls, policy, adapter):
            calls.append(f"peft:{adapter}")
            return FakePeftWrapper()

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(get_device_name=lambda idx: "FakeL20")
    )
    fake_factory = types.SimpleNamespace(
        make_pre_post_processors=lambda *a, **kw: ("pre", "post")
    )
    fake_flux3 = types.SimpleNamespace(Flux3Config=FakeConfig, Flux3Policy=FakeFlux3Policy)
    fake_peft = types.SimpleNamespace(PeftModel=FakePeftModel)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", fake_factory)
    monkeypatch.setitem(sys.modules, "lerobot.policies.flux3", fake_flux3)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    policy_dir = tmp_path / "flux-3-action-so101"
    encoders_dir = tmp_path / "flux-3-action-base"
    adapter_dir = tmp_path / "my_adapter_step8500"
    policy_dir.mkdir()
    encoders_dir.mkdir()
    adapter_dir.mkdir()

    # Default merge_lora=False keeps PeftModel wrapper and includes adapter dir name in model name.
    unmerged = server.Flux3Model(
        adapter=adapter_dir,
        policy_dir=policy_dir,
        encoders_dir=encoders_dir,
    )
    assert unmerged.merged_lora is False
    assert unmerged.name == "FakeL20 (my_adapter_step8500)"
    assert isinstance(unmerged.policy, FakePeftWrapper)
    assert "merge_and_unload" not in calls

    # Opt-in merge_lora=True merges adapter weights and exposes merged_lora=True in /health.
    calls.clear()
    merged = server.Flux3Model(
        adapter=adapter_dir,
        policy_dir=policy_dir,
        encoders_dir=encoders_dir,
        merge_lora=True,
    )
    assert merged.merged_lora is True
    assert isinstance(merged.policy, FakeMergedPolicy)
    assert "merge_and_unload" in calls
    api = TestClient(server.create_app(lambda: merged, eager=True))
    assert api.get("/health").json()["merged_lora"] is True

    # Without adapter, merge_lora=True is a no-op.
    calls.clear()
    base_only = server.Flux3Model(
        adapter=None,
        policy_dir=policy_dir,
        encoders_dir=encoders_dir,
        merge_lora=True,
    )
    assert base_only.merged_lora is False
    assert isinstance(base_only.policy, FakeBasePolicy)
    assert "merge_and_unload" not in calls

    # Adapter stored in .../pretrained_model uses parent directory name as label.
    nested_adapter = tmp_path / "queenskiss_clean108_step8500" / "pretrained_model"
    nested_adapter.mkdir(parents=True)
    nested = server.Flux3Model(
        adapter=nested_adapter,
        policy_dir=policy_dir,
        encoders_dir=encoders_dir,
    )
    assert nested.name == "FakeL20 (queenskiss_clean108_step8500)"


def test_health_reports_so101_mapping_sha256_normalized_for_line_endings(server, tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    lf_path = tmp_path / "map_lf.json"
    crlf_path = tmp_path / "map_crlf.json"
    content = '{\n  "joints": {}\n}\n'
    lf_path.write_bytes(content.encode("utf-8"))
    crlf_path.write_bytes(content.replace("\n", "\r\n").encode("utf-8"))
    expected = hashlib.sha256(content.encode("utf-8")).hexdigest()

    api_lf = TestClient(server.create_app(server.MockModel, eager=True, so101_mapping=lf_path))
    api_crlf = TestClient(server.create_app(server.MockModel, eager=True, so101_mapping=crlf_path))
    health_lf = api_lf.get("/health").json()
    health_crlf = api_crlf.get("/health").json()
    assert health_lf["so101_mapping_sha256"] == expected
    assert health_crlf["so101_mapping_sha256"] == expected
    assert health_lf["so101_mapping_path"] == str(lf_path)

    api_none = TestClient(server.create_app(server.MockModel, eager=True))
    assert api_none.get("/health").json()["so101_mapping_sha256"] is None
