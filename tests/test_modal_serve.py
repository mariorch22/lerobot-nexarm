"""Tests for cloud/modal_serve.py without Modal account, GPU, or Hugging Face network."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

CLOUD = Path(__file__).resolve().parents[1] / "cloud"


def _make_fake_modal():
    class FakeImage:
        def apt_install(self, *args, **kwargs):
            return self

        def pip_install(self, *args, **kwargs):
            return self

        def env(self, *args, **kwargs):
            return self

        def run_commands(self, *args, **kwargs):
            return self

        def add_local_file(self, *args, **kwargs):
            return self

    class FakeVolume:
        def __init__(self):
            self.commits = 0

        def commit(self):
            self.commits += 1

    class FakeApp:
        def __init__(self, name):
            self.name = name

        def cls(self, *args, **kwargs):
            return lambda cls: cls

    fake = types.ModuleType("modal")
    fake.App = FakeApp
    fake.Volume = SimpleNamespace(from_name=lambda name, create_if_missing=True: FakeVolume())
    fake.Image = SimpleNamespace(debian_slim=lambda **kw: FakeImage())
    fake.Secret = SimpleNamespace(from_dict=lambda d: dict(d))
    fake.is_local = lambda: False
    fake.enter = lambda *a, **kw: lambda fn: fn
    fake.asgi_app = lambda *a, **kw: lambda fn: fn
    return fake


def load_modal_serve():
    fake_modal = _make_fake_modal()
    previous = sys.modules.get("modal")
    sys.modules["modal"] = fake_modal
    try:
        spec = importlib.util.spec_from_file_location("cloud_modal_serve", CLOUD / "modal_serve.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = previous


modal_serve = load_modal_serve()


def test_modal_serve_pins_match_modal_train_and_setup_remote():
    if str(CLOUD) not in sys.path:
        sys.path.insert(0, str(CLOUD))
    import lora_common

    expected_marker = lora_common.setup_marker_path(modal_serve.WORKSPACE, CLOUD / "setup_remote.sh")
    assert expected_marker == f"{modal_serve.WORKSPACE}/{modal_serve.MARKER_NAME}"

    train_source = (CLOUD / "modal_train.py").read_text(encoding="utf-8")
    assert f'LEROBOT_COMMIT = "{modal_serve.LEROBOT_COMMIT}"' in train_source
    assert f'POLICY_REVISION = "{modal_serve.POLICY_REVISION}"' in train_source
    assert f'ENCODER_REVISION = "{modal_serve.ENCODER_REVISION}"' in train_source
    assert modal_serve.VOLUME_NAME == "nexarm-lora-workspace"


def test_load_deploy_config_validates_base_adapter_and_errors():
    cfg = modal_serve.load_deploy_config({"HF_TOKEN": "hf_test"})
    assert cfg == {
        "app_name": "nexarm-serve",
        "gpu": "L40S",
        "scaledown_s": 300,
        "hf_token": "hf_test",
        "adapter_repo": "",
        "adapter_subdir": "pretrained_model",
        "adapter_revision": "",
        "text_encoder_on_cpu": "0",
        "api_token": "",
    }

    custom = modal_serve.load_deploy_config(
        {
            "HF_TOKEN": "hf_test",
            "NEXARM_ADAPTER_REPO": "Mario12355/nexarm_lora_chess_v2_so101_5k",
            "NEXARM_ADAPTER_SUBDIR": "",
            "NEXARM_ADAPTER_REVISION": "main",
            "NEXARM_GPU": "A100-40GB",
            "NEXARM_SCALEDOWN_S": "600",
            "NEXARM_TEXT_ENCODER_ON_CPU": "true",
            "NEXARM_API_TOKEN": "bearer-secret",
            "NEXARM_APP_NAME": "nexarm-serve-dev",
        }
    )
    assert custom["adapter_repo"] == "Mario12355/nexarm_lora_chess_v2_so101_5k"
    assert custom["adapter_subdir"] == ""
    assert custom["gpu"] == "A100-40GB"
    assert custom["scaledown_s"] == 600
    assert custom["text_encoder_on_cpu"] == "1"
    assert custom["api_token"] == "bearer-secret"
    assert custom["app_name"] == "nexarm-serve-dev"

    with pytest.raises(SystemExit):
        modal_serve.load_deploy_config({})  # missing HF_TOKEN
    with pytest.raises(SystemExit):
        modal_serve.load_deploy_config({"HF_TOKEN": "hf_test", "NEXARM_ADAPTER_REPO": "bad_repo"})
    with pytest.raises(SystemExit):
        modal_serve.load_deploy_config({"HF_TOKEN": "hf_test", "NEXARM_ADAPTER_SUBDIR": "/abs"})
    with pytest.raises(SystemExit):
        modal_serve.load_deploy_config({"HF_TOKEN": "hf_test", "NEXARM_SCALEDOWN_S": "0"})


def test_ensure_base_weights_downloads_once_then_skips(tmp_path):
    vol_models = tmp_path / "vol" / "lerobot" / "models"
    vol_marker = tmp_path / "vol" / modal_serve.MARKER_NAME
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        local_dir = Path(kwargs["local_dir"])
        if kwargs["repo_id"] == "black-forest-labs/flux-3-action-so101":
            (local_dir / "config.json").write_text("{}")
            (local_dir / "model.safetensors").write_bytes(b"ok")
        else:
            (local_dir / "video_vae.safetensors").write_bytes(b"vae")
            (local_dir / "text_encoder").mkdir(exist_ok=True)
        return str(local_dir)

    assert not modal_serve.base_weights_ready(vol_models, vol_marker)
    assert (
        modal_serve.ensure_base_weights(vol_models, vol_marker, "hf_tok", download_fn=fake_download) is True
    )
    assert len(calls) == 2
    assert modal_serve.base_weights_ready(vol_models, vol_marker)

    calls.clear()
    assert (
        modal_serve.ensure_base_weights(vol_models, vol_marker, "hf_tok", download_fn=fake_download) is False
    )
    assert calls == []


def test_download_adapter_handles_subdir_root_and_missing_config(tmp_path):
    def fake_download(**kwargs):
        local_dir = Path(kwargs["local_dir"])
        target = local_dir / "pretrained_model" if kwargs.get("allow_patterns") else local_dir
        target.mkdir(parents=True, exist_ok=True)
        (target / "adapter_config.json").write_text("{}")
        return str(local_dir)

    out_sub = modal_serve.download_adapter(
        "Mario12355/nexarm_lora_chess_v2",
        "pretrained_model",
        "",
        tmp_path / "a1",
        "hf_tok",
        download_fn=fake_download,
    )
    assert out_sub == tmp_path / "a1" / "Mario12355__nexarm_lora_chess_v2" / "pretrained_model"

    out_root = modal_serve.download_adapter(
        "Mario12355/nexarm_lora_root",
        "",
        "rev1",
        tmp_path / "a2",
        "hf_tok",
        download_fn=fake_download,
    )
    assert out_root == tmp_path / "a2" / "Mario12355__nexarm_lora_root"

    with pytest.raises(FileNotFoundError, match="NEXARM_ADAPTER_SUBDIR"):
        modal_serve.download_adapter(
            "Mario12355/broken",
            "pretrained_model",
            "",
            tmp_path / "a3",
            "hf_tok",
            download_fn=lambda **kw: str(Path(kw["local_dir"])),
        )


def test_flux3_server_lifecycle_loads_model_pops_hf_token_and_creates_app(tmp_path, monkeypatch):
    monkeypatch.setattr(modal_serve, "VOL_MOUNT", str(tmp_path / "vol"))
    monkeypatch.setattr(modal_serve, "WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("NEXARM_ADAPTER_REPO", "Mario12355/nexarm_lora_chess_v2")
    monkeypatch.setenv("NEXARM_ADAPTER_SUBDIR", "pretrained_model")
    monkeypatch.setenv("NEXARM_TEXT_ENCODER_ON_CPU", "1")
    monkeypatch.setenv("NEXARM_API_TOKEN", "api_secret")

    recorded = {}
    adapter_path = tmp_path / "ws" / "adapters" / "Mario12355__nexarm_lora_chess_v2" / "pretrained_model"
    monkeypatch.setattr(modal_serve, "ensure_base_weights", lambda *a, **kw: True)
    monkeypatch.setattr(modal_serve, "download_adapter", lambda *a, **kw: adapter_path)

    class FakeFlux3Model:
        def __init__(
            self, adapter=None, text_encoder_on_cpu=False, *, policy_dir=None, encoders_dir=None, label=None
        ):
            recorded["model_args"] = (adapter, text_encoder_on_cpu, policy_dir, encoders_dir, label)

    def fake_create_app(load_model, *, eager=False, api_token=None):
        recorded["app_args"] = (load_model(), eager, api_token)
        return "fake-fastapi-app"

    fake_server = types.ModuleType("server")
    fake_server.Flux3Model = FakeFlux3Model
    fake_server.create_app = fake_create_app
    monkeypatch.setitem(sys.modules, "server", fake_server)

    modal_serve.volume.commits = 0
    srv = modal_serve.Flux3Server()
    srv.load_model()
    app_obj = srv.web()

    assert "HF_TOKEN" not in modal_serve.os.environ
    assert modal_serve.volume.commits == 1
    assert recorded["model_args"] == (
        adapter_path,
        True,
        tmp_path / "vol" / "lerobot" / "models" / "flux-3-action-so101",
        tmp_path / "vol" / "lerobot" / "models" / "flux-3-action-base",
        "modal/Mario12355/nexarm_lora_chess_v2",
    )
    assert app_obj == "fake-fastapi-app"
    assert recorded["app_args"][1] is True
    assert recorded["app_args"][2] == "api_secret"
