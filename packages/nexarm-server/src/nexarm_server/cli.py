"""FLUX 3 Action & Pi0.5 inference server for the NexArm. Runs on the GPU host.

    nexarm-server                         FLUX 3 Action (needs the setup_remote.sh layout)
    nexarm-server --pi05 CKPT_DIR         Pi0.5 checkpoint (full, expert-only, or LoRA)
    nexarm-server --mock                  no model: returns the measured state N times

The server only listens on 127.0.0.1 and is reached through an SSH tunnel (or Modal HTTPS).
It keeps no state between requests: every plan resets the policy and both processors.
"""

import argparse
import os
from pathlib import Path

from nexarm_contract.mappings import resolve_mapping

from .app import create_app
from .models import Flux3Model, MockModel, Pi05Model, SweepModel


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="no model, repeat the state 32 times")
    parser.add_argument(
        "--mock-sweep", action="store_true", help="no model, slow test motion (simulation only!)"
    )
    parser.add_argument("--adapter", type=Path, help="LoRA adapter directory (optional)")
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=None,
        help="base flux-3-action-so101 directory override (for offline Uni-Server paths)",
    )
    parser.add_argument(
        "--encoders-dir",
        type=Path,
        default=None,
        help="base flux-3-action-base directory override (for offline Uni-Server paths)",
    )
    parser.add_argument("--text-encoder-on-cpu", action="store_true")
    parser.add_argument(
        "--merge-lora",
        action="store_true",
        default=False,
        help="merge LoRA adapter into base weights via merge_and_unload() (opt-in; verify parity first)",
    )
    parser.add_argument(
        "--pi05", type=Path, help="PI0.5 pretrained_model directory (serves Pi0.5 instead of FLUX 3 Action)"
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        help="with --pi05 LoRA adapter: optional base pi05_base directory override",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="commands returned per /predict call (default 32)",
    )
    parser.add_argument(
        "--so101-mapping",
        type=resolve_mapping,
        default=None,
        help="expected SO-101 mapping (v1, v2 or a JSON path); its SHA-256 is exposed in /health",
    )
    parser.add_argument(
        "--api-token",
        default=None,
        help="optional Bearer token required on /predict (default: NEXARM_API_TOKEN env var)",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    if args.mock or args.mock_sweep:
        steps = args.n_action_steps if args.n_action_steps is not None else 32
        cls = SweepModel if args.mock_sweep else MockModel

        def load_model():
            return cls(steps)

    elif args.pi05 is not None:

        def load_model():
            return Pi05Model(args.pi05, args.n_action_steps, args.base_model)

    else:

        def load_model():
            return Flux3Model(
                args.adapter,
                args.text_encoder_on_cpu,
                policy_dir=args.policy_dir,
                encoders_dir=args.encoders_dir,
                merge_lora=args.merge_lora,
            )

    api_token = args.api_token if args.api_token is not None else os.environ.get("NEXARM_API_TOKEN")
    uvicorn.run(
        create_app(load_model, api_token=api_token, so101_mapping=args.so101_mapping),
        host="127.0.0.1",
        port=args.port,
    )
