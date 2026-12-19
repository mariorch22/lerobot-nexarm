"""Tests for NexArm <-> SO-101 joint mapping, runtime integration, and dataset conversion."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
CALIB_MAPPING = ROOT / "calib" / "nexarm_to_so101.json"
CALIB_FOLLOWER = ROOT / "calibration" / "follower" / "follower.json"
TOOLS_CONVERTER = ROOT / "tools" / "convert_dataset_to_so101.py"
EXPECTED_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
SAMPLE_FOLLOWER_CALIBRATION = {
    "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 2067, "range_min": 262, "range_max": 3861},
    "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": 2060, "range_min": 964, "range_max": 3279},
    "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": 2065, "range_min": 1085, "range_max": 3969},
    "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": 2041, "range_min": 860, "range_max": 3168},
    "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 2065, "range_min": 1008, "range_max": 3147},
    "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 2830, "range_min": 1195, "range_max": 2833},
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mapping_mod = _load_module(
    "so101_mapping_standalone", ROOT / "src" / "lerobot_robot_nexarm" / "so101_mapping.py"
)


def test_final_mapping_json_matches_follower_calibration():
    data = json.loads(CALIB_MAPPING.read_text(encoding="utf-8"))
    assert data["status"] == "final"
    assert tuple(data["joints"].keys()) == EXPECTED_JOINTS

    expected_s = [1, -1, -1, 1, 1, -1]
    expected_o = [1.1, -4.7, 7.0, 0.0, -3.0, 100.0]
    for name, s, o in zip(EXPECTED_JOINTS, expected_s, expected_o, strict=True):
        joint = data["joints"][name]
        assert joint["s"] == s
        assert joint["k"] == pytest.approx(1.0)
        assert joint["o"] == pytest.approx(o)

    if CALIB_FOLLOWER.is_file():
        cal_limits = mapping_mod.calibration_limits_from_file(CALIB_FOLLOWER, use_degrees=True)
        loaded = mapping_mod.load_so101_mapping(CALIB_MAPPING)
        for name in EXPECTED_JOINTS:
            lo, hi = cal_limits[name]
            assert loaded.transforms[name].nexarm_min == pytest.approx(lo, abs=1e-4)
            assert loaded.transforms[name].nexarm_max == pytest.approx(hi, abs=1e-4)


@pytest.mark.parametrize(
    "nexarm_pose",
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 50.0],
        [-3.25, 106.55, -86.15, -9.76, -2.11, 48.96],
        [-4.57, -34.46, -13.36, 59.16, 8.97, 78.27],
        [-21.71, -32.53, -58.29, -2.99, -25.76, 0.18],
        [12.40, 83.52, 2.20, 79.47, 17.14, 91.09],
    ],
)
def test_forward_inverse_round_trip_identity(nexarm_pose):
    mapping = mapping_mod.load_so101_mapping(CALIB_MAPPING)
    so101_pose = mapping.forward_vector(nexarm_pose)
    recovered = mapping.inverse_vector(so101_pose, clamp=True)
    for a, b in zip(recovered, nexarm_pose, strict=True):
        assert abs(a - b) < 1e-9

    as_dict = {f"{name}.pos": val for name, val in zip(EXPECTED_JOINTS, nexarm_pose, strict=True)}
    as_dict["scene"] = "preserved"
    fwd_dict = mapping.forward_dict(as_dict)
    inv_dict = mapping.inverse_dict(fwd_dict, clamp=True)
    assert inv_dict["scene"] == "preserved"
    for name, orig in zip(EXPECTED_JOINTS, nexarm_pose, strict=True):
        assert abs(inv_dict[f"{name}.pos"] - orig) < 1e-9


def test_inverse_clamping_and_validation():
    cal_path = CALIB_FOLLOWER if CALIB_FOLLOWER.is_file() else None
    mapping = mapping_mod.load_so101_mapping(CALIB_MAPPING, calibration_path=cal_path)

    # Gripper inverse must clamp strictly to [0, 100]: q_nexarm = 100 - q_so101
    assert mapping.inverse_value("gripper", 150.0, clamp=True) == pytest.approx(0.0)
    assert mapping.inverse_value("gripper", -25.0, clamp=True) == pytest.approx(100.0)
    assert mapping.inverse_value("gripper", 21.73, clamp=True) == pytest.approx(78.27)

    # Arm joints must clamp to NexArm follower calibration limits
    low_so101 = [-500.0, -500.0, -500.0, -500.0, -500.0, -200.0]
    high_so101 = [500.0, 500.0, 500.0, 500.0, 500.0, 200.0]
    inv_low = mapping.inverse_vector(low_so101, clamp=True)
    inv_high = mapping.inverse_vector(high_so101, clamp=True)
    for name, lo_val, hi_val in zip(EXPECTED_JOINTS, inv_low, inv_high, strict=True):
        t = mapping.transforms[name]
        expected_at_lo = t.nexarm_min if t.s == 1 else t.nexarm_max
        expected_at_hi = t.nexarm_max if t.s == 1 else t.nexarm_min
        assert lo_val == pytest.approx(expected_at_lo)
        assert hi_val == pytest.approx(expected_at_hi)

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            mapping.forward_value("shoulder_pan", bad)
        with pytest.raises(ValueError):
            mapping.inverse_value("gripper", bad)


def test_client_runtime_mapping_round_trip():
    pytest.importorskip("cv2")
    pytest.importorskip("lerobot")
    client_mod = _load_module("cloud_client_runtime_test", ROOT / "cloud" / "client.py")

    cal_path = CALIB_FOLLOWER if CALIB_FOLLOWER.is_file() else None
    mapping = mapping_mod.load_so101_mapping(CALIB_MAPPING, calibration_path=cal_path)

    class MockRobot(client_mod.FakeRobot):
        def __init__(self):
            super().__init__()
            self.state = [-4.57, -34.46, -13.36, 59.16, 8.97, 78.27]
            self.sent = []

        def send_action(self, action):
            self.sent.append([float(action[k]) for k in client_mod.KEYS])
            return super().send_action(action)

    seen_frames = []

    def predict(task, frames):
        seen_frames.append(frames)
        if len(seen_frames) == 2:
            raise OSError("done after first plan history check")
        # Return slight SO-101 delta + out-of-range gripper command (-10 -> nexarm 110 -> clamped 100)
        cur = list(frames[-1]["state"])
        cmd = [cur[0] + 1.0, cur[1], cur[2], cur[3], cur[4], 150.0]
        return {"commands": [cmd] * client_mod.PLAN_STEPS}

    robot = MockRobot()
    cli = client_mod.Client(
        robot,
        predict,
        "move pawn",
        execute=True,
        fps=2000,
        arm_jump=25.0,
        gripper_jump=100.0,
        mapping=mapping,
    )
    reason = cli.run(duration=5.0)
    assert "done after first plan history check" in reason

    # Frame sent to server must be SO-101 coordinates
    expected_so101 = mapping.forward_vector([-4.57, -34.46, -13.36, 59.16, 8.97, 78.27])
    for got, exp in zip(seen_frames[0][0]["state"], expected_so101, strict=True):
        assert got == pytest.approx(exp, abs=1e-6)

    # First robot command must be inverse-mapped to NexArm and gripper clamped to [0, 100] (150 -> 0.0)
    assert robot.sent[0][0] == pytest.approx(-3.57, abs=1e-6)
    assert robot.sent[0][5] == pytest.approx(0.0, abs=1e-6)

    # last_command fed back in plan 2 must be forward-mapped back to SO-101 (matching clamped 0.0 -> 100.0)
    assert seen_frames[1][-1]["last_command"][5] == pytest.approx(100.0, abs=1e-6)

    # Guard against double-mapping on both robot config and Client
    class FakeCfg:
        so101_mapping_path = CALIB_MAPPING

    robot.config = FakeCfg()
    with pytest.raises(ValueError, match="both robot and Client"):
        client_mod.Client(robot, predict, "x", mapping=mapping)


def test_nexarm_follower_runtime_mapping(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot_robot_nexarm import NexArmFollower, NexArmFollowerConfig

    cal_copy = tmp_path / "follower.json"
    if CALIB_FOLLOWER.is_file():
        cal_copy.write_text(CALIB_FOLLOWER.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        cal_copy.write_text(json.dumps(SAMPLE_FOLLOWER_CALIBRATION), encoding="utf-8")
    mapping = mapping_mod.load_so101_mapping(CALIB_MAPPING, calibration_path=cal_copy)

    class FakeBus:
        is_connected = True
        raw_positions = [2041, 2452, 2217, 2714, 2167, 2472]
        written = []

        def connect(self):
            pass

        def enter_lerobot_mode(self):
            pass

        def exit_lerobot_mode(self):
            pass

        def set_torque(self, enabled):
            pass

        def read_positions(self):
            return list(self.raw_positions)

        def write_positions(self, goals):
            self.written.append(list(goals))

        def disconnect(self):
            self.is_connected = False

    with patch("lerobot_robot_nexarm.nexarm_follower.ValidatedNexArmMotorsBus", return_value=FakeBus()):
        cfg = NexArmFollowerConfig(
            port="MOCK",
            calibration_dir=tmp_path.parent,
            id=tmp_path.name,
            so101_mapping_path=CALIB_MAPPING,
            readback_after_write=False,
        )
        # Ensure calibration_fpath points directly to cal_copy
        robot = NexArmFollower(cfg)
        robot.calibration_fpath = cal_copy
        robot._load_calibration()
        robot._action_ready = True

        obs = robot.get_observation()
        # With mapping=None baseline, verify obs == forward(raw_norm)
        from lerobot_robot_nexarm.calibration import JointNormalizer

        norm = JointNormalizer(robot.calibration, use_degrees=True)
        raw_nex = [
            norm.normalize(n, r) for n, r in zip(EXPECTED_JOINTS, robot.bus.raw_positions, strict=True)
        ]
        exp_so101 = mapping.forward_vector(raw_nex)
        for n, exp in zip(EXPECTED_JOINTS, exp_so101, strict=True):
            assert obs[f"{n}.pos"] == pytest.approx(exp, abs=1e-6)

        # send_action in SO-101 space (with out-of-range gripper=-50) must unnormalize via clamped inverse
        so101_cmd = {f"{n}.pos": obs[f"{n}.pos"] for n in EXPECTED_JOINTS}
        so101_cmd["gripper.pos"] = -50.0  # -> nexarm gripper clamped at 100.0 (raw 2833)
        sent = robot.send_action(so101_cmd)
        assert robot.bus.written[-1][5] == 2833
        assert sent["gripper.pos"] == pytest.approx(0.0, abs=1e-6)


def test_dataset_converter_preserves_raw_and_recomputes_stats(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    conv = _load_module("convert_dataset_to_so101", TOOLS_CONVERTER)

    src = tmp_path / "raw_ds"
    dst = tmp_path / "so101_ds"
    (src / "data" / "chunk-000").mkdir(parents=True)
    (src / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (src / "videos" / "observation.images.scene" / "chunk-000").mkdir(parents=True)
    (src / "videos" / "observation.images.scene" / "chunk-000" / "file-000.mp4").write_bytes(b"fake-mp4")

    raw_rows = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 50.0],
        [-4.57, -34.46, -13.36, 59.16, 8.97, 78.27],
        [-3.25, 106.55, -86.15, -9.76, -2.11, 48.96],
    ]
    data_schema = pa.schema(
        [
            pa.field("action", pa.list_(pa.float32(), 6)),
            pa.field("observation.state", pa.list_(pa.float32(), 6)),
            pa.field("episode_index", pa.int64()),
            pa.field("frame_index", pa.int64()),
            pa.field("index", pa.int64()),
        ]
    )
    data_tbl = pa.table(
        {
            "action": pa.array(raw_rows, type=pa.list_(pa.float32(), 6)),
            "observation.state": pa.array(raw_rows, type=pa.list_(pa.float32(), 6)),
            "episode_index": pa.array([0, 0, 1], type=pa.int64()),
            "frame_index": pa.array([0, 1, 0], type=pa.int64()),
            "index": pa.array([0, 1, 2], type=pa.int64()),
        },
        schema=data_schema,
    )
    raw_pq_path = src / "data" / "chunk-000" / "file-000.parquet"
    pq.write_table(data_tbl, raw_pq_path)
    raw_bytes_before = raw_pq_path.read_bytes()

    stat_names = ["min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"]
    ep_fields = [pa.field("episode_index", pa.int64()), pa.field("length", pa.int64())]
    ep_cols = {
        "episode_index": pa.array([0, 1], type=pa.int64()),
        "length": pa.array([2, 1], type=pa.int64()),
    }
    for col in ("action", "observation.state"):
        s0 = conv.compute_vector_stats(raw_rows[:2])
        s1 = conv.compute_vector_stats(raw_rows[2:])
        for st in stat_names:
            ep_fields.append(pa.field(f"stats/{col}/{st}", pa.list_(pa.float64())))
            ep_cols[f"stats/{col}/{st}"] = pa.array([s0[st], s1[st]], type=pa.list_(pa.float64()))
        ep_fields.append(pa.field(f"stats/{col}/count", pa.list_(pa.int64())))
        ep_cols[f"stats/{col}/count"] = pa.array([s0["count"], s1["count"]], type=pa.list_(pa.int64()))
    pq.write_table(
        pa.table(ep_cols, schema=pa.schema(ep_fields)),
        src / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )

    (src / "meta" / "info.json").write_text('{"codebase_version": "v3.0"}\n', encoding="utf-8")
    raw_stats = {
        "action": conv.compute_vector_stats(raw_rows),
        "observation.state": conv.compute_vector_stats(raw_rows),
    }
    raw_stats_path = src / "meta" / "stats.json"
    raw_stats_path.write_text(json.dumps(raw_stats) + "\n", encoding="utf-8")
    raw_stats_before = raw_stats_path.read_bytes()

    conv.convert_dataset(src, dst, CALIB_MAPPING)

    # Raw dataset remains byte-for-byte untouched
    assert raw_pq_path.read_bytes() == raw_bytes_before
    assert raw_stats_path.read_bytes() == raw_stats_before

    # Converted rows equal forward_vector(raw)
    mapping = mapping_mod.load_so101_mapping(CALIB_MAPPING)
    out_tbl = pq.read_table(dst / "data" / "chunk-000" / "file-000.parquet")
    out_states = out_tbl["observation.state"].to_pylist()
    for got, raw in zip(out_states, raw_rows, strict=True):
        exp = mapping.forward_vector(raw)
        for g, e in zip(got, exp, strict=True):
            assert abs(g - e) < 1e-4

    # Meta stats match converted values
    out_stats = json.loads((dst / "meta" / "stats.json").read_text(encoding="utf-8"))
    exp_stats = conv.compute_vector_stats([mapping.forward_vector(r) for r in raw_rows])
    for st in ("min", "max", "mean", "q01", "q99"):
        for g, e in zip(out_stats["observation.state"][st], exp_stats[st], strict=True):
            assert abs(g - e) < 1e-4

    # Cannot overwrite input directory
    with pytest.raises(ValueError, match="distinct"):
        conv.convert_dataset(src, src, CALIB_MAPPING)


def test_local_nexarm_chess_v2_so101_matches_step4():
    pq = pytest.importorskip("pyarrow.parquet")
    v2_so101 = ROOT.parent / "data" / "nexarm_chess_v2_so101"
    try:
        if not v2_so101.is_dir():
            pytest.skip("Local converted dataset ../data/nexarm_chess_v2_so101 not present")
        info = json.loads((v2_so101 / "meta" / "info.json").read_text(encoding="utf-8"))
    except PermissionError:
        pytest.skip("No read permission for ../data/nexarm_chess_v2_so101 in sandbox")
    assert info["total_episodes"] == 90
    assert info["total_frames"] == 29833

    stats = json.loads((v2_so101 / "meta" / "stats.json").read_text(encoding="utf-8"))
    expected_q01 = [-20.53, -88.83, 12.71, -3.16, -29.35, 8.91]
    expected_q99 = [13.94, 27.92, 65.90, 80.88, 14.23, 99.82]
    for j in range(6):
        assert math.isclose(stats["observation.state"]["q01"][j], expected_q01[j], abs_tol=0.05)
        assert math.isclose(stats["observation.state"]["q99"][j], expected_q99[j], abs_tol=0.05)

    ep_tbl = pq.read_table(v2_so101 / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert ep_tbl.num_rows == 90
    for cam in ("scene", "wrist"):
        pairs = set(
            zip(
                ep_tbl[f"videos/observation.images.{cam}/chunk_index"].to_pylist(),
                ep_tbl[f"videos/observation.images.{cam}/file_index"].to_pylist(),
                strict=True,
            )
        )
        for ch, fi in pairs:
            vid = v2_so101 / f"videos/observation.images.{cam}/chunk-{ch:03d}/file-{fi:03d}.mp4"
            assert vid.is_file() and not vid.is_symlink()


def test_so101_mapping_v2_only_scales_gripper_and_keeps_arm_joints_identical():
    v1_path = ROOT / "calib" / "nexarm_to_so101.json"
    v2_path = ROOT / "calib" / "nexarm_to_so101_v2.json"
    v1_data = json.loads(v1_path.read_text(encoding="utf-8"))
    v2_data = json.loads(v2_path.read_text(encoding="utf-8"))

    # All 5 arm joints must be bit-identical JSON dicts.
    for joint in EXPECTED_JOINTS[:5]:
        assert v2_data["joints"][joint] == v1_data["joints"][joint], f"arm joint {joint} changed!"

    # Gripper must be q_so101 = 0.4 * (100 - q_nexarm).
    g2 = v2_data["joints"]["gripper"]
    assert g2["s"] == -1
    assert g2["k"] == 0.4
    assert g2["o"] == 40.0
    assert g2["nexarm_limits"] == [0.0, 100.0]

    m1 = mapping_mod.load_so101_mapping(v1_path)
    m2 = mapping_mod.load_so101_mapping(v2_path)
    for joint in EXPECTED_JOINTS[:5]:
        assert m2.transforms[joint] == m1.transforms[joint]
    for q_nex in (0.0, 12.5, 50.0, 78.27, 100.0):
        expected = 0.4 * (100.0 - q_nex)
        assert m2.forward_value("gripper", q_nex) == pytest.approx(expected)
        assert m2.forward_value("gripper", q_nex) == pytest.approx(0.4 * m1.forward_value("gripper", q_nex))
        assert m2.inverse_value("gripper", expected, clamp=True) == pytest.approx(q_nex)
    # Clamping bounds still map to [0, 100] NexArm.
    assert m2.inverse_value("gripper", -5.0, clamp=True) == pytest.approx(100.0)
    assert m2.inverse_value("gripper", 50.0, clamp=True) == pytest.approx(0.0)
