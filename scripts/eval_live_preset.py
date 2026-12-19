"""Print or run the standardized live evaluation command for ``cloud/client.py``.

By default this script is a dry-run: it prints the exact command without opening
any serial port, camera, or network connection. Pass ``--run`` to execute it.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "cloud" / "client.py"),
        "--eval-preset",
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
    parser.add_argument("--config", type=Path, default=Path("examples/nexarm/inference_f3a_live.yaml"))
    parser.add_argument("--so101-mapping", type=Path, default=Path("calib/nexarm_to_so101.json"))
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--max-plans", type=int, default=None)
    parser.add_argument("--max-arm-travel", type=float, default=None)
    parser.add_argument("--log", type=Path, default=Path("outputs/cloud_client_eval.jsonl"))
    parser.add_argument("--reduce-payload", action="store_true", default=False)
    parser.add_argument("--execute", action="store_true", default=False, help="pass --execute to client.py")
    parser.add_argument("--run", action="store_true", default=False, help="actually execute the command")
    args = parser.parse_args(argv)

    cmd = build_command(args)
    print(shlex.join(cmd), flush=True)
    if not args.run:
        return 0
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
