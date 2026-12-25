"""Inference server: image handling, mocks, auth, /health provenance. No GPU or model weights."""

import base64
import hashlib
import io
import json
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from nexarm_contract.wire import snapshot_indices
from nexarm_server.app import create_app
from nexarm_server.images import decode_image, pad_frames, reconstruct_image_stack
from nexarm_server.models import Flux3Model, MockModel, SweepModel
from nexarm_server.provenance import resolve_adapter_metadata, resolve_base_revision
from nexarm_server.schema import Frame, PredictRequest


def jpeg(color) -> str:
    stream = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(stream, format="JPEG")
    return base64.b64encode(stream.getvalue()).decode()


def test_image_decoding_and_history_padding():
    image = decode_image(jpeg((255, 0, 0)))
    assert image.shape == (3, 48, 64) and image.dtype == np.float32
    assert image[0].mean() > 0.9 and image[1].mean() < 0.1  # RGB order, range 0..1

    frames = [Frame(image_scene="a", image_wrist="b", state=[float(i)] * 6) for i in range(3)]
    padded = pad_frames(frames, 8)
    assert [f.state[0] for f in padded] == [0, 0, 0, 0, 0, 0, 1, 2]  # oldest repeated in front
    assert [f.state[0] for f in pad_frames(frames * 4, 8)] == [1, 2, 0, 1, 2, 0, 1, 2]


def test_sweep_mock_moves_in_small_steps_from_the_measured_state():
    state = [0.0, 0.0, 0.0, 0.0, 0.0, 50.0]
    frame = Frame(image_scene="a", image_wrist="b", state=state)
    commands = SweepModel().predict(PredictRequest(task="x", frames=[frame]))
    assert len(commands) == 32
    steps = np.abs(np.diff([state, *commands], axis=0))
    assert steps[:, :5].max() <= 0.5 and steps[:, 5].max() <= 3.0  # no jump, also not on the first command
    assert steps.sum() > 10  # it really moves


def test_mock_server_returns_32_commands():

    client = TestClient(create_app(MockModel))
    while client.get("/health").json()["status"] == "loading":
        pass
    state = [1.0, 2.0, 3.0, 4.0, 5.0, 50.0]
    frame = {"image_scene": jpeg((0, 0, 0)), "image_wrist": jpeg((0, 0, 0)), "state": state}
    response = client.post("/predict", json={"task": "pick up the blue block", "frames": [frame]})
    assert response.status_code == 200
    assert response.json()["commands"] == [state] * 32
    assert client.post("/predict", json={"task": "x", "frames": []}).status_code == 422


def test_server_eager_mode_and_bearer_auth():

    api = TestClient(create_app(MockModel, eager=True, api_token="topsecret"))
    health = api.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ready"

    state = [1.0, 2.0, 3.0, 4.0, 5.0, 50.0]
    payload = {
        "task": "x",
        "frames": [{"image_scene": jpeg((0, 0, 0)), "image_wrist": jpeg((0, 0, 0)), "state": state}],
    }
    assert api.post("/predict", json=payload).status_code == 401
    assert api.post("/predict", json=payload, headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = api.post("/predict", json=payload, headers={"Authorization": "Bearer topsecret"})
    assert ok.status_code == 200
    assert ok.json()["commands"] == [state] * 32


def test_snapshot_indices_and_reconstruct_image_stack():
    assert snapshot_indices(8, 2) == [0, 7]
    assert snapshot_indices(8, 1) == [7]
    assert snapshot_indices(8, 3) == [0, 4, 7]
    assert snapshot_indices(8, 8) == [0, 1, 2, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError):
        snapshot_indices(0, 1)
    with pytest.raises(ValueError):
        snapshot_indices(8, 0)

    red = jpeg((255, 0, 0))
    green = jpeg((0, 255, 0))
    blue = jpeg((0, 0, 255))
    full_frames = [
        Frame(
            image_scene=red if i == 0 else (blue if i == 7 else green),
            image_wrist=red if i == 0 else (blue if i == 7 else green),
            state=[float(i)] * 6,
        )
        for i in range(8)
    ]
    reduced_frames = [
        Frame(
            image_scene=red if i == 0 else (blue if i == 7 else None),
            image_wrist=red if i == 0 else (blue if i == 7 else None),
            state=[float(i)] * 6,
        )
        for i in range(8)
    ]
    full_stack = reconstruct_image_stack(full_frames, "image_scene", [0, 7])
    reduced_stack = reconstruct_image_stack(reduced_frames, "image_scene", [0, 7])
    assert full_stack.shape == reduced_stack.shape == (8, 3, 48, 64)
    assert np.array_equal(full_stack[[0, 7]], reduced_stack[[0, 7]])

    missing = [Frame(image_scene=None, image_wrist=None, state=[0.0] * 6) for _ in range(8)]
    with pytest.raises(ValueError, match="missing image_scene at required snapshot index 0"):
        reconstruct_image_stack(missing, "image_scene", [0, 7])


def test_health_exposes_snapshot_metadata_and_predict_maps_value_error_to_422():

    class StrictSnapshotModel:
        name = "strict"
        policy_type = "flux3"
        n_obs_steps = 8
        history_snapshots = 2
        image_indices = [0, 7]
        n_action_steps = 32

        def predict(self, request):
            frames = pad_frames(request.frames, self.n_obs_steps)
            reconstruct_image_stack(frames, "image_scene", self.image_indices)
            return [list(frames[-1].state)] * 32

    api = TestClient(create_app(StrictSnapshotModel, eager=True))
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


def test_health_exposes_provenance_metadata_and_helpers(tmp_path):

    base_dir = tmp_path / "base_policy"
    base_dir.mkdir()
    (base_dir / ".hf_revision").write_text("rev-base-123\n", encoding="utf-8")
    assert resolve_base_revision(base_dir) == "rev-base-123"

    run_dir = tmp_path / "run_x"
    adapter_dir = run_dir / "pretrained_model"
    adapter_dir.mkdir(parents=True)
    (run_dir / ".hf_repo").write_text("Mario12355/demo-adapter\n", encoding="utf-8")
    (adapter_dir / "train_config.json").write_text(
        json.dumps({"revision": "rev-adapter-456"}), encoding="utf-8"
    )
    meta = resolve_adapter_metadata(adapter_dir)
    assert meta == {
        "adapter_repo": "Mario12355/demo-adapter",
        "adapter_revision": "rev-adapter-456",
        "adapter_path": str(adapter_dir),
    }

    class ProvenanceModel(MockModel):
        adapter_repo = meta["adapter_repo"]
        adapter_revision = meta["adapter_revision"]
        adapter_path = meta["adapter_path"]
        base_revision = "rev-base-123"

    api = TestClient(create_app(ProvenanceModel, eager=True))
    health = api.get("/health").json()
    assert health["adapter_repo"] == "Mario12355/demo-adapter"
    assert health["adapter_revision"] == "rev-adapter-456"
    assert health["adapter_path"] == str(adapter_dir)
    assert health["base_revision"] == "rev-base-123"


def test_flux3_merge_lora_opt_in_and_health_flag(monkeypatch, tmp_path):
    import types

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

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_name=lambda idx: "FakeL20"))
    fake_factory = types.SimpleNamespace(make_pre_post_processors=lambda *a, **kw: ("pre", "post"))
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
    unmerged = Flux3Model(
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
    merged = Flux3Model(
        adapter=adapter_dir,
        policy_dir=policy_dir,
        encoders_dir=encoders_dir,
        merge_lora=True,
    )
    assert merged.merged_lora is True
    assert isinstance(merged.policy, FakeMergedPolicy)
    assert "merge_and_unload" in calls
    api = TestClient(create_app(lambda: merged, eager=True))
    assert api.get("/health").json()["merged_lora"] is True

    # Without adapter, merge_lora=True is a no-op.
    calls.clear()
    base_only = Flux3Model(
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
    nested = Flux3Model(
        adapter=nested_adapter,
        policy_dir=policy_dir,
        encoders_dir=encoders_dir,
    )
    assert nested.name == "FakeL20 (queenskiss_clean108_step8500)"


def test_health_reports_so101_mapping_sha256_normalized_for_line_endings(tmp_path):

    lf_path = tmp_path / "map_lf.json"
    crlf_path = tmp_path / "map_crlf.json"
    content = '{\n  "joints": {}\n}\n'
    lf_path.write_bytes(content.encode("utf-8"))
    crlf_path.write_bytes(content.replace("\n", "\r\n").encode("utf-8"))
    expected = hashlib.sha256(content.encode("utf-8")).hexdigest()

    api_lf = TestClient(create_app(MockModel, eager=True, so101_mapping=lf_path))
    api_crlf = TestClient(create_app(MockModel, eager=True, so101_mapping=crlf_path))
    health_lf = api_lf.get("/health").json()
    health_crlf = api_crlf.get("/health").json()
    assert health_lf["so101_mapping_sha256"] == expected
    assert health_crlf["so101_mapping_sha256"] == expected
    assert health_lf["so101_mapping_path"] == str(lf_path)

    api_none = TestClient(create_app(MockModel, eager=True))
    assert api_none.get("/health").json()["so101_mapping_sha256"] is None


def test_extra_health_cannot_override_core_keys():
    api = TestClient(
        create_app(MockModel, eager=True, extra_health=lambda model: {"status": "fake", "extra_key": 1})
    )
    health = api.get("/health").json()
    assert health["status"] == "ready" and health["extra_key"] == 1
