"""Tests for live-loop scripts (benchmark_predict.py and serve_f3a.slurm) without GPU/hardware."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_serve_f3a_slurm_configuration_and_preflight():
    text = (ROOT / "scripts" / "serve_f3a.slurm").read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash")
    assert "#SBATCH --gres=gpu:1" in text
    assert "#SBATCH --mem=48G" in text
    # Must only mention shard:1 in a warning comment, never as an active #SBATCH directive.
    assert not any(
        line.startswith("#SBATCH") and "shard" in line for line in text.splitlines()
    )
    assert "export HF_HUB_OFFLINE=1" in text
    for var in (
        "POLICY_DIR",
        "ENCODERS_DIR",
        "ADAPTER_DIR",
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
    assert "ssh -N -L 8000:127.0.0.1:8000" in text
