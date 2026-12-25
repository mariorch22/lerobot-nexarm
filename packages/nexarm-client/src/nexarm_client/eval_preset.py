"""Print or run the standardized live evaluation command for ``nexarm-client``.

By default this script is a dry-run: it prints the exact command without opening
any serial port, camera, or network connection. Pass ``--run`` to execute it.

``--prefetch-steps N`` (optionally with ``--blend-steps M``) builds the prefetch variant
for an A/B comparison: the same locked values as ``nexarm-client --eval-preset`` (plan_steps,
jump limits, config, explicit mapping), but the next plan is requested N steps before the
current one ends. ``nexarm-client --eval-preset`` forbids prefetch, so this variant spells the
locked values out instead of passing ``--eval-preset``.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

# Must equal nexarm_client.cli.EVAL_PRESET_VALUES without prefetch/blend (checked by a test).
LOCKED_VALUES = {"plan_steps": 32, "arm_jump": 15.0, "gripper_jump": 30.0}


def build_command(args: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, "-m", "nexarm_client.cli"]
    if args.prefetch_steps > 0:
        for field, value in LOCKED_VALUES.items():
            cmd.extend([f"--{field.replace('_', '-')}", str(value)])
        cmd.extend(["--prefetch-steps", str(args.prefetch_steps), "--blend-steps", str(args.blend_steps)])
    else:
        cmd.append("--eval-preset")
    cmd += [
        "--url",
        args.url,
        "--task",
        args.task,
        "--config",
        str(args.config),
        "--so101-mapping",
        str(args.so101_mapping),
        "--duration",
        str(args.duration),
        "--log",
        str(args.log),
    ]
    if args.max_plans is not None:
        cmd.extend(["--max-plans", str(args.max_plans)])
    if args.max_arm_travel is not None:
        cmd.extend(["--max-arm-travel", str(args.max_arm_travel)])
    if args.reduce_payload:
        cmd.append("--reduce-payload")
    if args.execute:
        cmd.append("--execute")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--task", required=True, help="English task instruction")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--config", type=Path, default=Path("configs/inference_f3a_live.yaml"))
    parser.add_argument("--so101-mapping", default="v1", help="v1, v2 or a mapping JSON path")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--max-plans", type=int, default=None)
    parser.add_argument("--max-arm-travel", type=float, default=None)
    parser.add_argument("--log", type=Path, default=Path("outputs/cloud_client_eval.jsonl"))
    parser.add_argument("--reduce-payload", action="store_true", default=False)
    parser.add_argument(
        "--prefetch-steps",
        type=int,
        default=0,
        help="request the next plan N steps early (0 = standard --eval-preset; ~12 for 0.4 s latency)",
    )
    parser.add_argument(
        "--blend-steps", type=int, default=0, help="with --prefetch-steps: blend M overlap steps"
    )
    parser.add_argument(
        "--execute", action="store_true", default=False, help="pass --execute to nexarm-client"
    )
    parser.add_argument("--run", action="store_true", default=False, help="actually execute the command")
    args = parser.parse_args(argv)
    plan_steps = LOCKED_VALUES["plan_steps"]
    if args.prefetch_steps < 0 or args.blend_steps < 0:
        parser.error("--prefetch-steps and --blend-steps must be >= 0")
    if args.blend_steps > 0 and args.prefetch_steps == 0:
        parser.error("--blend-steps needs --prefetch-steps > 0")
    if args.prefetch_steps + args.blend_steps >= plan_steps:
        parser.error(f"--prefetch-steps + --blend-steps must be < {plan_steps}")

    cmd = build_command(args)
    print(shlex.join(cmd), flush=True)
    if not args.run:
        return 0
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
