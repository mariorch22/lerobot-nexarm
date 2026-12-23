import importlib
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def lab13(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("cloud.lab13")


def test_lab13_rents_cheapest_4090_with_separate_label(lab13, tmp_path, monkeypatch):
    deployment = object.__new__(lab13.Lab13Deployment)
    calls = []

    def search_offers(**kwargs):
        assert kwargs["query"]["gpu_name"] == {"eq": "RTX 4090"}
        assert kwargs["storage"] == 40
        assert kwargs["order"] == "dph_total"
        return [{"id": 1, "dph_total": 0.6}, {"id": 2, "dph_total": 0.4}]

    def create_instance(**kwargs):
        calls.append(kwargs)
        return {"success": True, "new_contract": 42}

    deployment.vast = SimpleNamespace(
        show_instances=lambda: [{"id": 99, "label": lab13.deploy.LABEL}],
        search_offers=search_offers,
        create_instance=create_instance,
    )
    monkeypatch.setattr(deployment, "known_hosts", tmp_path / "known_hosts")

    assert deployment.instance() is None
    with pytest.raises(SystemExit, match="above --max-price"):
        deployment.rent(0.3)
    assert not calls
    assert deployment.rent(1.0) == 42
    assert len(calls) == 1
    assert calls[0]["id"] == 2
    assert calls[0]["label"] == "nexarm-lab13-act"
    assert calls[0]["image"] == "vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu22.04"


def test_lab13_does_not_restart_an_instance_with_the_previous_image(lab13, tmp_path, monkeypatch):
    deployment = object.__new__(lab13.Lab13Deployment)
    deployment.key = tmp_path / "key"
    deployment.key.touch()
    (tmp_path / "key.pub").touch()
    monkeypatch.setattr(deployment, "known_hosts", tmp_path / "known_hosts")
    monkeypatch.setattr(
        deployment,
        "instance",
        lambda: {"id": 42, "actual_status": "exited", "image_uuid": lab13.deploy.IMAGE},
    )
    monkeypatch.setattr(
        deployment, "wait_running", lambda *a, **kw: pytest.fail("cannot reuse this instance")
    )
    monkeypatch.setattr(
        deployment, "rent", lambda *a, **kw: pytest.fail("cannot rent before old instance is gone")
    )

    with pytest.raises(SystemExit, match="Remove it in the Vast console"):
        deployment.connect(1.0)


def test_lab13_launches_act_with_current_dataset_and_unchanged_update_count(lab13, tmp_path, monkeypatch):
    deployment = object.__new__(lab13.Lab13Deployment)
    dataset = tmp_path / "lab13 recording"
    uploads = []
    commands = []
    monkeypatch.setattr(deployment, "connect", lambda price: {"id": 42})
    monkeypatch.setattr(deployment, "ssh", lambda command, **kwargs: commands.append(command) or 1)
    monkeypatch.setattr(deployment, "remote_directory_exists", lambda path: False)
    monkeypatch.setattr(deployment, "upload", lambda name, data: uploads.append((name, data)))
    monkeypatch.setattr(deployment, "upload_dir", lambda path, remote: uploads.append((path, remote)))

    deployment.launch(dataset, "nexarm_act", 20_000, 8, 1.0)

    assert uploads[0] == ("lab13-setup.sh", lab13.SETUP.encode())
    assert uploads[1] == (dataset, "/workspace/lab13/data")
    assert uploads[2][0] == "lab13-train.sh"
    arguments = shlex.split(uploads[2][1].decode().splitlines()[-1])
    assert f"--dataset.repo_id={lab13.DATASET_REPO_ID}" in arguments
    assert "--dataset.root=/workspace/lab13/data/lab13 recording" in arguments
    assert "--policy.type=act" in arguments
    assert "--policy.device=cuda" in arguments
    assert "--policy.push_to_hub=false" in arguments
    assert "--batch_size=8" in arguments
    assert "--accelerator.gradient_accumulation.steps=4" in arguments
    assert "--steps=80000" in arguments
    assert "--save_freq=20000" in arguments
    assert commands[-1].startswith("tmux new-session -d -s lab13-act ")


def test_missing_dataset_is_rejected_before_contacting_vast(lab13, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lab13.py", "train", "--dataset", str(tmp_path)])
    monkeypatch.setattr(lab13, "Lab13Deployment", lambda: pytest.fail("preflight should fail first"))

    with pytest.raises(SystemExit, match="missing meta/info.json"):
        lab13.main()


@pytest.mark.parametrize("destroy", [False, True])
def test_lab13_down_only_stops_or_destroys_its_labelled_instance(lab13, monkeypatch, destroy):
    deployment = object.__new__(lab13.Lab13Deployment)
    calls = []
    deployment.vast = SimpleNamespace(
        show_instances=lambda: [{"id": 1, "label": lab13.deploy.LABEL}, {"id": 2, "label": deployment.label}],
        stop_instance=lambda *, id: calls.append(("stop", id)),
        destroy_instance=lambda *, id: calls.append(("destroy", id)),
    )
    monkeypatch.setattr(lab13, "Lab13Deployment", lambda: deployment)
    monkeypatch.setattr(sys, "argv", ["lab13.py", "down", *(["--destroy"] if destroy else [])])

    lab13.main()

    assert calls == [("destroy" if destroy else "stop", 2)]


def test_destroy_is_rejected_with_other_commands(lab13, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["lab13.py", "train", "--destroy"])
    monkeypatch.setattr(
        lab13, "Lab13Deployment", lambda: pytest.fail("invalid command must not contact Vast")
    )

    with pytest.raises(SystemExit) as error:
        lab13.main()

    assert error.value.code == 2
    assert "--destroy requires the down command" in capsys.readouterr().err


def test_ssh_wait_falls_back_from_unreachable_direct_port(lab13, monkeypatch, capsys):
    deployment = object.__new__(lab13.Lab13Deployment)
    deployment.key = Path("key")
    seen = []

    def run(command, **kwargs):
        seen.append(command[-2:])
        assert kwargs["timeout"] == 12 and "ConnectTimeout=8" in command
        if command[-2] == "root@192.0.2.1":
            return SimpleNamespace(returncode=255, stderr="ssh: connect: Connection timed out\n")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(lab13.deploy.subprocess, "run", run)
    deployment.wait_ssh(
        {
            "public_ipaddr": "192.0.2.1",
            "ports": {"22/tcp": [{"HostPort": "20022"}]},
            "ssh_host": "ssh.example.test",
            "ssh_port": 30022,
        }
    )
    assert seen == [["root@192.0.2.1", "true"], ["root@ssh.example.test", "true"]]
    assert (deployment.host, deployment.port) == ("ssh.example.test", 30022)
    assert "Connection timed out" in capsys.readouterr().out


def test_ssh_wait_reports_authentication_error(lab13, monkeypatch, capsys):
    deployment = object.__new__(lab13.Lab13Deployment)
    deployment.key = Path("key")
    monkeypatch.setattr(
        lab13.deploy.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=255, stderr="Permission denied (publickey).\n"),
    )
    timestamps = iter([0, 120])
    monkeypatch.setattr(lab13.deploy.time, "monotonic", lambda: next(timestamps))

    with pytest.raises(SystemExit, match="SSH failed on every advertised endpoint"):
        deployment.wait_ssh({"ssh_host": "ssh.example.test", "ssh_port": 30022})

    assert "Permission denied (publickey)" in capsys.readouterr().out
