"""Benchmark ``POST /predict`` latency, payload size, and keep-alive reuse.

    python scripts/benchmark_predict.py --url http://127.0.0.1:8000 -n 20 --warmup 3
    python scripts/benchmark_predict.py --url http://127.0.0.1:8000 -n 20 --warmup 3 --reduce-payload
    python scripts/benchmark_predict.py --url http://127.0.0.1:8000 -n 20 --warmup 3 --no-keep-alive
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "cloud") not in sys.path:
    sys.path.insert(0, str(ROOT / "cloud"))

import client as cloud_client  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "median": float(statistics.median(values)),
        "p90": float(_percentile(values, 90.0)),
        "max": float(max(values)),
    }


def _build_frames(
    *,
    history: int,
    resize: bool,
    reduce_payload: bool,
    image_indices: list[int] | None,
    seed: int = 0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    shape = (480, 640, 3)
    keep = set(image_indices) if reduce_payload and image_indices is not None else set(range(history))
    frames: list[dict] = []
    for i in range(history):
        state = [float(i) * 0.5, -10.0, 20.0, 35.0, 0.0, 50.0]
        item: dict = {"state": state, "last_command": None if i == 0 else state}
        if i in keep:
            scene = rng.integers(0, 256, size=shape, dtype=np.uint8)
            wrist = rng.integers(0, 256, size=shape, dtype=np.uint8)
            item["image_scene"] = cloud_client.encode_image(scene, resize=resize)
            item["image_wrist"] = cloud_client.encode_image(wrist, resize=resize)
        frames.append(item)
    return frames


def _post_fresh(url: str, body: bytes, headers: dict[str, str], timeout: float) -> dict:
    req = urllib.request.Request(
        f"{url}/predict",
        data=body,
        headers={"Connection": "close", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_benchmark(
    *,
    url: str,
    requests: int,
    warmup: int,
    task: str,
    timeout: float,
    keep_alive: bool,
    reduce_payload: bool,
    resize: bool | None,
    history: int | None,
    auth_token: str | None = None,
) -> dict:
    base_url = url.rstrip("/")
    token = (auth_token or "").strip() or None
    headers = {"Content-Type": "application/json", **cloud_client._auth_headers(token)}
    health_timeout = max(timeout, 180.0) if base_url.startswith("https://") else min(timeout, 10.0)
    health = cloud_client.probe_health(base_url, health_timeout, auth_token=token)
    eff_history, _, eff_resize = cloud_client.resolve_policy_settings(
        health, history=history, plan_steps=None, resize_images=resize
    )
    image_indices = cloud_client.resolve_image_indices(health, eff_history)
    effective_indices = (
        image_indices if (reduce_payload and image_indices is not None) else list(range(eff_history))
    )
    frames = _build_frames(
        history=eff_history,
        resize=eff_resize,
        reduce_payload=reduce_payload,
        image_indices=image_indices,
    )
    body = cloud_client.encode_request_body(task, frames)
    payload_bytes = len(body)

    http = cloud_client.PersistentHTTPClient(base_url, timeout) if keep_alive else None

    def _call() -> tuple[dict, float]:
        t0 = time.perf_counter()
        if http is not None:
            answer = http.post_json("/predict", body, headers)
        else:
            answer = _post_fresh(base_url, body, headers, timeout)
        return answer, time.perf_counter() - t0

    latency_s: list[float] = []
    server_s: list[float] = []
    network_s: list[float] = []
    try:
        for _ in range(warmup):
            _call()
        for _ in range(requests):
            answer, elapsed = _call()
            latency_s.append(elapsed)
            srv = cloud_client._parse_server_seconds(answer)
            if srv is not None:
                server_s.append(srv)
                network_s.append(max(0.0, elapsed - srv))
    finally:
        if http is not None:
            http.close()

    return {
        "url": cloud_client.sanitize_url(base_url),
        "keep_alive": keep_alive,
        "reduce_payload": reduce_payload,
        "resize": eff_resize,
        "history": eff_history,
        "image_indices": effective_indices,
        "requests": requests,
        "warmup": warmup,
        "payload_bytes": payload_bytes,
        "latency_s": _stats(latency_s),
        "server_s": _stats(server_s),
        "network_s": _stats(network_s),
    }


def _fmt_row(label: str, stats: dict[str, float] | None) -> str:
    if stats is None:
        return f"{label:<10} n/a"
    return (
        f"{label:<10} median={stats['median']:.4f} s  "
        f"p90={stats['p90']:.4f} s  max={stats['max']:.4f} s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("-n", "--requests", type=int, default=20, help="measured requests (default 20)")
    parser.add_argument("--warmup", type=int, default=3, help="warmup requests (default 3)")
    parser.add_argument("--task", default="pick up the piece")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--history", type=int, default=None)
    parser.add_argument("--no-keep-alive", action="store_true", default=False)
    parser.add_argument("--reduce-payload", action="store_true", default=False)
    parser.add_argument(
        "--no-resize",
        dest="resize",
        action="store_false",
        default=None,
        help="send native resolution without 256x256 squashing (default: auto from /health)",
    )
    parser.add_argument(
        "--resize",
        dest="resize",
        action="store_true",
        default=None,
        help="force 256x256 squashing regardless of server policy_type",
    )
    parser.add_argument("--auth-token", default=None, help="Bearer token (default: NEXARM_API_TOKEN)")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.requests < 1:
        parser.error("--requests must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")

    token = args.auth_token if args.auth_token is not None else os.environ.get("NEXARM_API_TOKEN")
    summary = run_benchmark(
        url=args.url,
        requests=args.requests,
        warmup=args.warmup,
        task=args.task,
        timeout=args.timeout,
        keep_alive=not args.no_keep_alive,
        reduce_payload=args.reduce_payload,
        resize=args.resize,
        history=args.history,
        auth_token=token,
    )
    print(
        f"url={summary['url']} keep_alive={summary['keep_alive']} "
        f"reduce_payload={summary['reduce_payload']} resize={summary['resize']} "
        f"history={summary['history']} payload={summary['payload_bytes'] / 1024:.1f} KB "
        f"({summary['payload_bytes']} B)"
    )
    print(_fmt_row("server_s", summary["server_s"]))
    print(_fmt_row("network_s", summary["network_s"]))
    print(_fmt_row("latency_s", summary["latency_s"]))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
