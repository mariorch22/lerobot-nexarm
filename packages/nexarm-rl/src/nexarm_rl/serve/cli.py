"""RL policy server for the NexArm: pawn and Queens Kiss policies behind /health and /predict, laptop CPU.

Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/cloud/server.py, main; the --rl-policy and
--qk-* parts). FLUX 3 Action, Pi0.5 and the mocks are served by nexarm-server (python -m nexarm_server).

    State-based RL policy from nexarm_rl.pawn (no GPU, no images):
    uv run python -m nexarm_rl.serve --rl-policy outputs/rl/sac/residual_seed0/policy.pt
    (see nexarm_rl.pawn.runtime; the old client took --joint-limits joint_limits_rl.json, see
    packages/nexarm-rl/docs/CLIENT_GAPS.md)

    Queens Kiss vision policy (scene + wrist images, nexarm_rl.qk.train):
    uv run python -m nexarm_rl.serve --qk-policy outputs/rl/qk_sac/seed0/policy.pt

    Three-stage Queens Kiss (nexarm_rl.qk.pipeline), live page on http://127.0.0.1:8000/qk/live:
    uv run python -m nexarm_rl.serve --qk-policy MODEL1.pt --qk-model2 MODEL2.pt

The server only listens on 127.0.0.1:8000. Unlike nexarm-server it keeps episode state between requests
(see RLStateModel). After loading, it answers a few dummy plans (--warmup-runs) before /health says
"ready"; /health reports how long each warmup plan took. The policies were trained in the robot frame,
so states and commands are never converted (/health "joint_map" is None).
"""

import argparse
import json
import os
from pathlib import Path

from nexarm_rl.qk import JOINT_LIMITS_QK
from nexarm_vision import CONFIGS_DIR

from .app import QK_WARMUP_TASK, RL_WARMUP_TASK, WARMUP_TASK, create_app
from .models import QKPipelineModel, QKVisionModel, RLStateModel


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--rl-policy",
        type=Path,
        help="state-based policy from nexarm_rl.pawn (.pt; BC, SAC or residual SAC), robot frame, CPU, "
        "no images",
    )
    parser.add_argument(
        "--qk-policy",
        type=Path,
        help="Queens Kiss vision policy from nexarm_rl.qk.train (.pt), robot frame, CPU, "
        "scene + wrist images",
    )
    parser.add_argument(
        "--qk-model2",
        type=Path,
        help="three-stage Queens Kiss (nexarm_rl.qk.pipeline): model 2 (.pt from nexarm_rl.qk.phase2_train); "
        "--qk-policy is then model 1. The client needs --scene-size 640x480",
    )
    parser.add_argument(
        "--qk-vision-weights",
        type=Path,
        default=Path("outputs/vision/adapted.pt"),
        help="with --qk-model2: Multi48 King pose weights (default outputs/vision/adapted.pt)",
    )
    parser.add_argument(
        "--qk-calibration",
        type=Path,
        default=CONFIGS_DIR / "scene_20261216_ep03.json",
        help="with --qk-model2: board camera profile "
        "(default nexarm_vision/configs/scene_20261216_ep03.json)",
    )
    parser.add_argument(
        "--qk-wait-steps", type=int, default=12, help="with --qk-model2: 10 Hz settle steps before measuring"
    )
    parser.add_argument(
        "--qk-grid-max",
        type=float,
        default=3.0,
        help="with --qk-model2: max board-grid residual in px; above it the camera counts as moved",
    )
    parser.add_argument(
        "--qk-max-bursts", type=int, default=8, help="with --qk-model2: measurement bursts before giving up"
    )
    parser.add_argument(
        "--qk-park",
        default="start",
        help="with --qk-model2: arm pose for the King measurement, out of the camera's view of the board: "
        "'start' (start_pose of nexarm_rl/qk/assets/joint_limits_qk.json, default), "
        "'off' (measure above e5) or "
        "'pan,lift,elbow,wrist_flex,wrist_roll' in degrees",
    )
    parser.add_argument(
        "--qk-place-shift",
        default="off",
        help="pipeline: move the Queen placement by 'dx,dy' mm in the board frame",
    )
    parser.add_argument(
        "--qk-push-steps",
        default="off",
        help="with a residual --qk-policy: 'A,B' ignores the arm residual in control steps A <= t < B, "
        "so the King is knocked over on the lower recorded track (62,70 for the home start pose); "
        "'off' = as trained",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=2,
        help="dummy plans before /health says ready (default 2, 0 = none)",
    )
    parser.add_argument(
        "--warmup-task", default=WARMUP_TASK, help="task text of the warmup plans (gets cached)"
    )
    parser.add_argument(
        "--api-token",
        default=None,
        help="optional Bearer token required on /predict (default: NEXARM_API_TOKEN env var)",
    )
    parser.add_argument("--port", type=int, default=8000)
    # Flags of the old combined server that belong to nexarm-server now. They are still recognised so that
    # combining them with an RL policy fails with the old message instead of "unrecognized arguments".
    parser.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mock-sweep", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--adapter", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--joint-map", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--compile", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be >= 0")
    if args.rl_policy is not None and args.qk_policy is not None:
        parser.error("--rl-policy and --qk-policy are mutually exclusive")
    if args.qk_push_steps == "off":
        args.qk_push_steps = None
    else:
        if args.qk_policy is None:
            parser.error("--qk-push-steps needs --qk-policy")
        try:
            first, last = (int(v) for v in args.qk_push_steps.split(","))
        except ValueError:
            parser.error("--qk-push-steps: 'off' or two comma-separated steps, e.g. 62,70")
        if not 0 <= first < last:
            parser.error("--qk-push-steps: needs 0 <= A < B")
        args.qk_push_steps = (first, last)
    if args.qk_place_shift == "off":
        args.qk_place_shift = None
    else:
        try:
            x, y = (float(v) for v in args.qk_place_shift.split(","))
        except ValueError:
            parser.error("--qk-place-shift: 'off' or 'dx,dy' in mm")
        if args.qk_model2 is None or not (x * x + y * y) ** 0.5 <= 40:
            parser.error("--qk-place-shift needs --qk-model2 and at most 40 mm")
        args.qk_place_shift = (x, y)
    if args.qk_model2 is not None:
        if args.qk_policy is None:
            parser.error("--qk-model2 needs --qk-policy (model 1)")
        for flag, path in (
            ("--qk-model2", args.qk_model2),
            ("--qk-vision-weights", args.qk_vision_weights),
            ("--qk-calibration", args.qk_calibration),
        ):
            if not path.is_file():
                parser.error(f"{flag}: {path} not found")
        if args.qk_park == "off":
            args.qk_park = None
        elif args.qk_park == "start":
            limits = json.loads(JOINT_LIMITS_QK.read_text(encoding="utf-8"))
            start = limits["start_pose"]
            args.qk_park = [
                float(start[k])
                for k in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
            ]
        else:
            try:
                args.qk_park = [float(v) for v in args.qk_park.split(",")]
            except ValueError:
                parser.error("--qk-park: 'start', 'off' or five comma-separated degrees")
            if len(args.qk_park) != 5:
                parser.error("--qk-park: five joint angles (pan, lift, elbow, wrist_flex, wrist_roll)")
    for flag, path in (("--rl-policy", args.rl_policy), ("--qk-policy", args.qk_policy)):
        if path is None:
            continue
        if args.mock or args.mock_sweep or args.adapter or args.joint_map or args.compile:
            parser.error(
                f"{flag} cannot be combined with --mock, --mock-sweep, --adapter, --joint-map or --compile"
            )
        if not path.is_file():
            parser.error(f"{flag}: {path} not found")
        if args.warmup_task == WARMUP_TASK:
            args.warmup_task = RL_WARMUP_TASK if flag == "--rl-policy" else QK_WARMUP_TASK
    if args.rl_policy is None and args.qk_policy is None:
        parser.error(
            "needs --rl-policy or --qk-policy; FLUX 3 Action, Pi0.5 and the mocks are served by "
            "nexarm-server (python -m nexarm_server)"
        )
    print("joint frame: robot frame (rl policy, trained in the robot frame)", flush=True)
    import uvicorn

    def load_model():
        if args.rl_policy is not None:
            return RLStateModel(args.rl_policy)
        if args.qk_model2 is not None:
            return QKPipelineModel(
                args.qk_policy,
                args.qk_model2,
                args.qk_vision_weights,
                args.qk_calibration,
                wait_steps=args.qk_wait_steps,
                grid_max_px=args.qk_grid_max,
                max_bursts=args.qk_max_bursts,
                log_path=Path("outputs/qk_pipeline_events.jsonl"),
                park=args.qk_park,
                push_steps=args.qk_push_steps,
                place_shift=args.qk_place_shift,
            )
        return QKVisionModel(args.qk_policy, push_steps=args.qk_push_steps)

    api_token = args.api_token if args.api_token is not None else os.environ.get("NEXARM_API_TOKEN")
    app = create_app(
        load_model, warmup_runs=args.warmup_runs, warmup_task=args.warmup_task, api_token=api_token
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)
