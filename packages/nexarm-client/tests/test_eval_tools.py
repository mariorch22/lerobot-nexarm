"""Tests for the benchmark and the live eval launcher without GPU/hardware."""

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_MODULES = {"benchmark_predict": "benchmark", "eval_live_preset": "eval_preset"}


def _load_script(name: str):
    return importlib.import_module(f"nexarm_client.{_MODULES[name]}")


def test_benchmark_predict_keep_alive_no_keep_alive_and_reduce_payload(tmp_path):
    bench = _load_script("benchmark_predict")
    seen_ports: list[int] = []
    seen_frame_images: list[list[int]] = []
    seen_auth: list[str | None] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_GET(self):
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(
                {
                    "status": "ready",
                    "policy_type": "flux3",
                    "n_obs_steps": 8,
                    "history_snapshots": 2,
                    "image_indices": [0, 7],
                    "n_action_steps": 32,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode())
            with lock:
                seen_ports.append(self.client_address[1])
                seen_auth.append(self.headers.get("Authorization"))
                seen_frame_images.append(
                    [i for i, f in enumerate(payload["frames"]) if f.get("image_scene") is not None]
                )
            body = json.dumps({"commands": [[0.0] * 6] * 32, "seconds": 0.005}).encode()
            conn_hdr = self.headers.get("Connection", "").lower()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if conn_hdr == "close":
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # 1) Keep-alive full payload: single TCP port across warmup + measured calls.
        full_json = tmp_path / "full.json"
        rc = bench.main(
            [
                "--url",
                url,
                "-n",
                "4",
                "--warmup",
                "1",
                "--auth-token",
                "secret-bench-token",
                "--json-out",
                str(full_json),
            ]
        )
        assert rc == 0
        assert len(seen_ports) == 5
        assert len(set(seen_ports)) == 1
        assert all(idx == list(range(8)) for idx in seen_frame_images)
        assert all(a == "Bearer secret-bench-token" for a in seen_auth)
        full_raw = full_json.read_text(encoding="utf-8")
        assert "secret-bench-token" not in full_raw
        full_summary = json.loads(full_raw)
        assert full_summary["keep_alive"] is True
        assert full_summary["reduce_payload"] is False
        assert full_summary["latency_s"]["median"] >= 0.0
        assert full_summary["server_s"]["median"] == 0.005

        # 2) --no-keep-alive: fresh TCP connection per request.
        seen_ports.clear()
        seen_frame_images.clear()
        no_ka = bench.run_benchmark(
            url=url,
            requests=3,
            warmup=0,
            task="t",
            timeout=5.0,
            keep_alive=False,
            reduce_payload=False,
            resize=True,
            history=None,
        )
        assert no_ka["keep_alive"] is False
        assert len(seen_ports) == 3
        assert len(set(seen_ports)) == 3

        # 3) --reduce-payload: only snapshot indices [0, 7] sent, much smaller payload.
        seen_ports.clear()
        seen_frame_images.clear()
        reduced = bench.run_benchmark(
            url=url,
            requests=2,
            warmup=1,
            task="t",
            timeout=5.0,
            keep_alive=True,
            reduce_payload=True,
            resize=True,
            history=None,
        )
        assert reduced["reduce_payload"] is True
        assert reduced["image_indices"] == [0, 7]
        assert all(idx == [0, 7] for idx in seen_frame_images)
        assert reduced["payload_bytes"] < full_summary["payload_bytes"] * 0.4
    finally:
        srv.shutdown()
        srv.server_close()


def test_benchmark_predict_autodetects_resize_handles_missing_indices_and_https_timeout(monkeypatch):
    bench = _load_script("benchmark_predict")
    seen_probe_timeouts: list[float] = []
    seen_resize: list[bool] = []

    def fake_probe(url, timeout, *, auth_token=None):
        seen_probe_timeouts.append(timeout)
        return {
            "status": "ready",
            "policy_type": "pi05",
            "n_obs_steps": 3,
            "n_action_steps": 20,
        }

    class FakeHTTP:
        def __init__(self, url, timeout):
            pass

        def post_json(self, path, body, headers):
            return {"commands": [[0.0] * 6] * 20, "seconds": 0.01}

        def close(self):
            pass

    real_build_frames = bench._build_frames

    def spy_build_frames(*, history, resize, reduce_payload, image_indices, seed=0):
        seen_resize.append(resize)
        return real_build_frames(
            history=history,
            resize=resize,
            reduce_payload=reduce_payload,
            image_indices=image_indices,
            seed=seed,
        )

    monkeypatch.setattr(bench, "probe_health", fake_probe)
    monkeypatch.setattr(bench, "PersistentHTTPClient", FakeHTTP)
    monkeypatch.setattr(bench, "_build_frames", spy_build_frames)

    summary = bench.run_benchmark(
        url="https://demo.modal.run",
        requests=1,
        warmup=0,
        task="t",
        timeout=30.0,
        keep_alive=True,
        reduce_payload=True,
        resize=None,
        history=None,
    )
    assert seen_probe_timeouts == [180.0]
    assert seen_resize == [False]  # pi05 autodetect
    assert summary["resize"] is False
    assert summary["image_indices"] == [0, 1, 2]  # never null when server omits image_indices


def _eval_command(capsys, *extra: str) -> list[str]:
    preset = _load_script("eval_live_preset")
    assert preset.main(["--task", "QueensKiss", *extra]) == 0  # dry-run: prints only
    return capsys.readouterr().out.split()


def test_eval_live_preset_default_uses_client_eval_preset(capsys):
    cmd = _eval_command(capsys)
    assert "--eval-preset" in cmd and "--prefetch-steps" not in cmd and "--execute" not in cmd


def test_eval_live_preset_prefetch_variant_spells_out_locked_values(capsys):
    cmd = _eval_command(capsys, "--prefetch-steps", "12", "--blend-steps", "4", "--max-arm-travel", "40")
    assert "--eval-preset" not in cmd
    flags = dict(zip(cmd[3::2], cmd[4::2], strict=False))
    assert flags["--prefetch-steps"] == "12" and flags["--blend-steps"] == "4"
    assert (flags["--plan-steps"], flags["--arm-jump"], flags["--gripper-jump"]) == ("32", "15.0", "30.0")
    assert flags["--so101-mapping"] == "v1"
    assert "--max-arm-travel" in cmd


def test_eval_live_preset_locked_values_match_client_preset():
    from nexarm_client.cli import EVAL_PRESET_VALUES

    preset = _load_script("eval_live_preset")
    assert EVAL_PRESET_VALUES == {**preset.LOCKED_VALUES, "prefetch_steps": 0, "blend_steps": 0}


def test_eval_live_preset_rejects_invalid_prefetch(capsys):
    import pytest

    preset = _load_script("eval_live_preset")
    invalid = (
        ["--blend-steps", "4"],
        ["--prefetch-steps", "30", "--blend-steps", "2"],
        ["--prefetch-steps", "-1"],
    )
    for bad in invalid:
        with pytest.raises(SystemExit):
            preset.main(["--task", "t", *bad])
