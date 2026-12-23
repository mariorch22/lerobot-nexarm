#!/usr/bin/env python3
"""Run FLUX 3 Action LoRA training on Google Colab via `google-colab-cli`.

Designed for WSL Ubuntu / Linux / macOS (where `colab` is installed). Pure Python 3.12 stdlib;
datasets are pulled from the Hugging Face Hub, training runs detached (`setsid nohup`) on the VM
with every new checkpoint synced to a private Hugging Face model repo (`--output-repo`), and a
bounded attach loop streams logs and reconnects cleanly across VPN/connection drops.

    python3 cloud/colab.py train --dataset-repo Mario12355/nexarm_chess_v2_so101 \
        --run chess --steps 5000 --stop-after
    python3 cloud/colab.py attach --run chess --stop-after
    python3 cloud/colab.py curves --run chess
    python3 cloud/colab.py status
    python3 cloud/colab.py stop

Download a finished adapter locally:

    hf download <output-repo> --local-dir outputs/lora/<run>

`HF_TOKEN` comes from `cloud/.env` or the environment and is never placed in CLI args or cell text.
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import lora_common

HERE = Path(__file__).resolve().parent
WORKSPACE = "/content"
DEFAULT_SESSION = "nexarm-f3a"
DEFAULT_GPUS = "A100,G4"
DEFAULT_ATTACH_SLICE_S = 600
TOKEN_REMOTE = f"{WORKSPACE}/.hf_token"
fail = lora_common.fail

_NETWORK_ERROR_MARKERS = (
    "connection was lost",
    "connectionerror",
    "connectionreset",
    "connection refused",
    "connection aborted",
    "remotedisconnected",
    "name or service not known",
    "temporary failure in name resolution",
    "failed to resolve",
    "nameresolutionerror",
    "gaierror",
    "getaddrinfo",
    "timed out",
    "timeout",
    "max retries exceeded",
    "websocket",
    "broken pipe",
    "ssl",
    "proxyerror",
    "network is unreachable",
    "failed to establish a new connection",
    "connection broken",
    "readtimeout",
    "connecttimeout",
)

_SESSION_GONE_MARKERS = (
    "appears to be lost",
    "not found",
    "no active session",
    "kernel dead",
    "kernel restarting",
)


def classify_colab_error(output: str) -> str:
    """Classify failed `colab` CLI output as 'network', 'session_gone', or 'other'."""
    lower = output.lower()
    if any(marker in lower for marker in _SESSION_GONE_MARKERS) or re.search(r"\b(401|404)\b", lower):
        return "session_gone"
    if any(marker in lower for marker in _NETWORK_ERROR_MARKERS):
        return "network"
    return "other"


def probe_session_status(session: "ColabSession", *, timeout: float = 30.0) -> tuple[str, str]:
    """Query `colab status -s <session>` and return ('alive' | 'gone' | 'unreachable', detail)."""
    try:
        result = session.run_cli(
            ["status", "-s", session.session], check=False, capture=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return ("unreachable", "colab status timed out")
    output = f"{result.stdout or ''}\n{result.stderr or ''}".strip()
    lower = output.lower()
    if result.returncode == 0:
        if "not found" in lower or "no active session" in lower:
            return ("gone", output)
        if session.session.lower() in lower:
            return ("alive", output)
        return ("gone", output)
    if classify_colab_error(output) == "session_gone":
        return ("gone", output)
    return ("unreachable", output)


def wait_for_session_reconnect(
    session: "ColabSession",
    *,
    max_wait_s: float = 7200.0,
    initial_backoff_s: float = 5.0,
    max_backoff_s: float = 60.0,
    sleep_fn=None,
    monotonic_fn=None,
) -> str:
    """Poll `colab status` with exponential backoff until 'alive', 'gone', or 'timeout'."""
    sleep = sleep_fn or time.sleep
    monotonic = monotonic_fn or time.monotonic
    deadline = monotonic() + max(0.0, max_wait_s)
    delay = max(0.1, initial_backoff_s)
    while True:
        state, detail = probe_session_status(session)
        if state == "alive":
            print(f"Session '{session.session}' reachable again; reattaching.", flush=True)
            return "alive"
        if state == "gone":
            print(f"Session '{session.session}' is gone on server: {detail}", flush=True)
            return "gone"
        now = monotonic()
        if now >= deadline:
            return "timeout"
        wait_s = min(delay, deadline - now)
        summary = detail.splitlines()[-1] if detail else "network unreachable"
        print(
            f"Colab unreachable ({summary}); retrying status in {wait_s:.0f}s ...",
            flush=True,
        )
        sleep(wait_s)
        delay = min(delay * 2, max_backoff_s)


def stop_with_retry(
    session: "ColabSession",
    *,
    max_wait_s: float = 600.0,
    initial_backoff_s: float = 5.0,
    max_backoff_s: float = 60.0,
    sleep_fn=None,
    monotonic_fn=None,
) -> bool:
    """Stop the Colab session, retrying with exponential backoff on transient network errors."""
    sleep = sleep_fn or time.sleep
    monotonic = monotonic_fn or time.monotonic
    deadline = monotonic() + max(0.0, max_wait_s)
    delay = max(0.1, initial_backoff_s)
    while True:
        try:
            result = session.run_cli(["stop", "-s", session.session], check=False, capture=True, timeout=30.0)
            output = f"{result.stdout or ''}\n{result.stderr or ''}".strip()
        except subprocess.TimeoutExpired:
            result = None
            output = "colab stop timed out"

        if result is not None and result.returncode == 0:
            if output:
                print(output, flush=True)
            try:
                session.run_cli(["usage"], check=False, timeout=30.0)
            except subprocess.TimeoutExpired:
                pass
            return True

        kind = classify_colab_error(output)
        if kind == "session_gone":
            if output:
                print(output, flush=True)
            return True

        now = monotonic()
        if kind == "network" and now < deadline:
            wait_s = min(delay, deadline - now)
            summary = output.splitlines()[-1] if output else "network error"
            print(f"colab stop failed ({summary}); retrying in {wait_s:.0f}s ...", flush=True)
            sleep(wait_s)
            delay = min(delay * 2, max_backoff_s)
            continue

        print(
            f"WARNING: Failed to stop Colab session '{session.session}' ({output}).\n"
            f"Run manually: python3 cloud/colab.py stop --session {session.session}",
            flush=True,
        )
        return False


def colab_binary() -> str:
    resolved = shutil.which("colab")
    if resolved is None:
        fail(
            "Colab CLI 'colab' not found on PATH. "
            "Install it in WSL Ubuntu / Linux / macOS with `uv tool install google-colab-cli` "
            "(google-colab-cli does not support native Windows)."
        )
    return resolved


class ColabSession:
    def __init__(self, session: str = DEFAULT_SESSION):
        self.session = lora_common.validate_name(session, "session")
        self.binary = colab_binary()
        self.session_started = False

    def run_cli(
        self,
        args: list[str],
        *,
        check: bool = True,
        capture: bool = False,
        capture_stderr: bool = False,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess:
        command = [self.binary, *args]
        # Inherit terminal stdin for foreground commands so OAuth prompts can be answered.
        stdin_mode = subprocess.DEVNULL if capture else None
        result = subprocess.run(
            command,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=stdin_mode,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if (capture or capture_stderr) else None,
            timeout=timeout,
        )
        if check and result.returncode:
            detail = (result.stderr or result.stdout or "").strip() if (capture or capture_stderr) else ""
            suffix = f": {detail.splitlines()[-1]}" if detail else ""
            fail(f"command failed (exit {result.returncode}): {' '.join(command)}{suffix}")
        return result

    def exec_code(
        self,
        code: str,
        *,
        timeout: int = 60,
        capture: bool = True,
    ) -> subprocess.CompletedProcess:
        """Execute inline code via `colab exec -s <session> --timeout <timeout>`."""
        command = [self.binary, "exec", "-s", self.session, "--timeout", str(timeout)]
        proc_timeout = max(timeout + 30, 60) if timeout > 0 else None
        return subprocess.run(
            command,
            input=code,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
            timeout=proc_timeout,
        )

    def session_exists(self) -> bool:
        state, _ = probe_session_status(self)
        return state == "alive"

    def restart_kernel(self, *, timeout: float = 30.0) -> bool:
        """Restart the session's Jupyter kernel (clears stuck/orphaned cells; detached jobs stay alive)."""
        try:
            result = self.run_cli(
                ["restart-kernel", "-s", self.session], check=False, capture=True, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0

    def ensure_session(self, gpus: list[str]):
        if self.session_exists():
            print(f"Reusing active Colab session '{self.session}'.", flush=True)
            self.session_started = True
            return
        for gpu in gpus:
            print(f"Allocating Colab session '{self.session}' (--gpu {gpu}) ...", flush=True)
            returncode, stderr_text = self._run_tee_stderr(["new", "-s", self.session, "--gpu", gpu])
            if returncode == 0:
                self.session_started = True
                return
            lines = [line.strip() for line in stderr_text.splitlines() if line.strip()]
            reason = lines[-1] if lines else f"exit {returncode}"
            print(f"GPU {gpu} allocation failed: {reason}", flush=True)
        fail(f"could not allocate any GPU ({', '.join(gpus)}) for session '{self.session}'")

    def _run_tee_stderr(self, args: list[str]) -> tuple[int, str]:
        """Run the CLI with live stderr (progress/OAuth prompts stay visible) while also capturing it."""
        proc = subprocess.Popen([self.binary, *args], stderr=subprocess.PIPE)
        chunks: list[bytes] = []
        assert proc.stderr is not None
        while True:
            chunk = os.read(proc.stderr.fileno(), 4096)
            if not chunk:
                break
            chunks.append(chunk)
            sys.stderr.buffer.write(chunk)
            sys.stderr.buffer.flush()
        proc.wait()
        return proc.returncode, b"".join(chunks).decode("utf-8", errors="replace")

    def upload_bytes(self, content: bytes, remote: str):
        fd, temp_name = tempfile.mkstemp(prefix="nexarm-colab-")
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            self.run_cli(["upload", "-s", self.session, str(temp_path), remote])
        finally:
            temp_path.unlink(missing_ok=True)

    def launch_detached(
        self,
        *,
        run: str,
        token: str,
        setup_bytes: bytes,
        runner_bytes: bytes,
        launch_bytes: bytes,
    ):
        """Upload token/scripts and launch `runner_<run>.sh` detached via `job_<run>.sh`."""
        runner_remote = f"{WORKSPACE}/runner_{run}.sh"
        job_remote = f"{WORKSPACE}/job_{run}.sh"
        token_uploaded = False
        launched = False
        try:
            self.upload_bytes((token + "\n").encode("utf-8"), TOKEN_REMOTE)
            token_uploaded = True
            self.upload_bytes(setup_bytes, f"{WORKSPACE}/setup_remote.sh")
            self.upload_bytes(runner_bytes, runner_remote)
            self.upload_bytes(launch_bytes, job_remote)
            cell = f"%%bash\nbash {shlex.quote(job_remote)}\n"
            try:
                result = self.exec_code(cell, timeout=60, capture=True)
            except subprocess.TimeoutExpired:
                print(
                    f"Launch cell timed out on session '{self.session}' "
                    "(kernel likely busy from a previous attach); restarting kernel and retrying ...",
                    flush=True,
                )
                if not self.restart_kernel():
                    fail(
                        f"timed out launching detached job '{run}' and failed to restart kernel on "
                        f"session '{self.session}'"
                    )
                try:
                    result = self.exec_code(cell, timeout=60, capture=True)
                except subprocess.TimeoutExpired:
                    fail(
                        f"timed out launching detached job '{run}' on session '{self.session}' "
                        "even after kernel restart"
                    )
            output = f"{result.stdout or ''}\n{result.stderr or ''}".strip()
            for line in output.splitlines():
                stripped = line.strip()
                if stripped.startswith("NEXARM_OTHER_JOB_RUNNING "):
                    parts = stripped.split()
                    other_run = parts[1] if len(parts) > 1 else "unknown"
                    other_pid = parts[2] if len(parts) > 2 else "pid=?"
                    fail(
                        f"refusing to launch '{run}' on session '{self.session}': "
                        f"another job '{other_run}' ({other_pid}) is already running "
                        f"under {WORKSPACE}/job/. "
                        f"Attach to it (`python3 cloud/colab.py attach --session {self.session} "
                        f"--run {other_run}`) or stop it before starting a new run."
                    )
            launched_marker = f"NEXARM_LAUNCHED {run}" in output or f"NEXARM_ALREADY_RUNNING {run}" in output
            if result.returncode != 0 or not launched_marker:
                detail = output.splitlines()[-1] if output else f"exit {result.returncode}"
                fail(f"failed to launch detached job '{run}': {detail}")
            launched = True
            for line in output.splitlines():
                if line.strip():
                    print(line, flush=True)
        finally:
            if token_uploaded and not launched:
                self.run_cli(["rm", "-s", self.session, TOKEN_REMOTE], check=False, capture=True)

    def attach_once(
        self,
        run: str,
        *,
        start_line: int = 0,
        max_seconds: int = DEFAULT_ATTACH_SLICE_S,
    ) -> tuple[str, int | str | None, int]:
        """Run one bounded attach cell until .exit exists, PID dies, slice ends, Ctrl+C, or disconnect."""
        script = lora_common.attach_script(
            run, start_line=start_line, max_seconds=max_seconds, workspace=WORKSPACE
        )
        command = [self.binary, "exec", "-s", self.session, "--timeout", "0"]
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        lines_seen = start_line
        exit_code: int | None = None
        pid_dead: int | None = None
        slice_done = False
        tail_buf: deque[str] = deque(maxlen=40)
        try:
            proc.stdin.write(script)
            proc.stdin.close()
            for line in proc.stdout:
                stripped = line.strip()
                if stripped.startswith("NEXARM_LINE="):
                    try:
                        lines_seen = max(lines_seen, int(stripped.split("=", 1)[1]))
                    except ValueError:
                        pass
                    continue
                if stripped.startswith("NEXARM_EXIT_CODE="):
                    try:
                        exit_code = int(stripped.split("=", 1)[1])
                    except ValueError:
                        pass
                    continue
                if stripped.startswith("NEXARM_PID_DEAD="):
                    try:
                        pid_dead = int(stripped.split("=", 1)[1])
                    except ValueError:
                        pass
                    continue
                if stripped == "NEXARM_SLICE_DONE":
                    slice_done = True
                    continue
                tail_buf.append(line)
                sys.stdout.write(line)
                sys.stdout.flush()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            # Clear the orphaned attach cell on the remote kernel so future
            # `colab exec` calls do not queue behind it.
            self.restart_kernel(timeout=15.0)
            print(
                f"\nDetached from attach stream. Training continues on session '{self.session}'.\n"
                "WARNING: The Jupyter kernel is now idle and Colab may reclaim the VM; reattach soon:\n"
                f"  python3 cloud/colab.py attach --session {self.session} --run {run}",
                flush=True,
            )
            return ("detached", None, lines_seen)

        rc = proc.wait()
        if exit_code is not None:
            return ("exited", exit_code, lines_seen)
        if pid_dead is not None:
            return ("pid_dead", pid_dead, lines_seen)
        if slice_done and rc == 0:
            return ("slice_done", None, lines_seen)
        detail = "".join(tail_buf).strip() or f"colab exec exited with code {rc}"
        return ("disconnected", detail, lines_seen)

    def attach_with_reconnect(
        self,
        run: str,
        *,
        start_line: int = 0,
        max_seconds: int = DEFAULT_ATTACH_SLICE_S,
        max_wait_s: float = 7200.0,
        initial_backoff_s: float = 5.0,
        max_backoff_s: float = 60.0,
        sleep_fn=None,
        monotonic_fn=None,
    ) -> tuple[str, int | None]:
        """Repeatedly run bounded attach cells, reconnecting cleanly across network drops."""
        current_start = start_line
        while True:
            outcome, value, lines_seen = self.attach_once(
                run, start_line=current_start, max_seconds=max_seconds
            )
            current_start = max(current_start, lines_seen)
            if outcome == "slice_done":
                continue
            if outcome in ("exited", "pid_dead", "detached"):
                return (outcome, value if isinstance(value, int) or value is None else None)

            kind = classify_colab_error(str(value or ""))
            if kind == "other":
                print(
                    f"\nAttach failed with non-network error "
                    f"(session '{self.session}' was NOT stopped): {value}",
                    flush=True,
                )
                return ("client_error", None)

            print(
                f"\nAttach connection lost ({str(value or '').splitlines()[-1] if value else 'disconnect'}). "
                f"Probing session '{self.session}' (NOT stopping VM) ...",
                flush=True,
            )
            reconnect_state = wait_for_session_reconnect(
                self,
                max_wait_s=max_wait_s,
                initial_backoff_s=initial_backoff_s,
                max_backoff_s=max_backoff_s,
                sleep_fn=sleep_fn,
                monotonic_fn=monotonic_fn,
            )
            if reconnect_state == "alive":
                # Drop any orphaned attach cell still running on the kernel from before the disconnect.
                self.restart_kernel(timeout=15.0)
                continue
            if reconnect_state == "gone":
                return ("session_gone", None)
            print(
                f"\nReconnect timed out after {max_wait_s:.0f}s; session '{self.session}' was NOT stopped.",
                flush=True,
            )
            return ("timeout", None)

    def train(
        self,
        *,
        gpus: list[str],
        dataset_repo: str,
        output_repo: str,
        run: str,
        steps: int | None,
        resume: bool,
        batch_size: int,
        save_freq: int | None = None,
        attach_slice_s: int = DEFAULT_ATTACH_SLICE_S,
        reconnect_timeout: float = 7200.0,
        sleep_fn=None,
        monotonic_fn=None,
    ) -> tuple[str, int | None]:
        token = lora_common.hf_token(HERE / ".env")
        setup_bytes = (HERE / "setup_remote.sh").read_bytes().replace(b"\r\n", b"\n")
        self.ensure_session(gpus)
        runner_bytes = lora_common.job_script(
            dataset_repo=dataset_repo,
            output_repo=output_repo,
            run=run,
            steps=steps,
            resume=resume,
            batch_size=batch_size,
            save_freq=save_freq,
            workspace=WORKSPACE,
            token_file=TOKEN_REMOTE,
        ).encode("utf-8")
        launch_bytes = lora_common.launch_script(run, workspace=WORKSPACE).encode("utf-8")

        print(f"Launching detached LoRA job '{run}' -> {output_repo} ...", flush=True)
        self.launch_detached(
            run=run,
            token=token,
            setup_bytes=setup_bytes,
            runner_bytes=runner_bytes,
            launch_bytes=launch_bytes,
        )
        return self.attach_with_reconnect(
            run,
            start_line=0,
            max_seconds=attach_slice_s,
            max_wait_s=reconnect_timeout,
            sleep_fn=sleep_fn,
            monotonic_fn=monotonic_fn,
        )

    def curves(self, run: str, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        log_file = out / f"{run}.log"
        self.run_cli(["download", "-s", self.session, f"{WORKSPACE}/logs/{run}.log", str(log_file)])
        log = log_file.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
        print(lora_common.training_table(log))
        print(f"\nFull log: {log_file}")

    def status(self):
        self.run_cli(["status", "-s", self.session], check=False)
        self.run_cli(["usage"], check=False)

    def stop(self):
        if not stop_with_retry(self):
            fail(f"failed to stop session '{self.session}'")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["train", "attach", "curves", "status", "stop"])
    parser.add_argument(
        "--session", "-s", default=DEFAULT_SESSION, help=f"session name (default {DEFAULT_SESSION})"
    )
    parser.add_argument("--gpu", default=DEFAULT_GPUS, help=f"GPU fallback list (default {DEFAULT_GPUS})")
    parser.add_argument(
        "--dataset-repo",
        help="with train: HF dataset id (e.g. Mario12355/nexarm_chess_v2_so101)",
    )
    parser.add_argument("--output-repo", help="with train: HF model repo (default <owner>/nexarm_lora_<run>)")
    parser.add_argument("--run", default="nexarm_lora", help="training run name (default nexarm_lora)")
    parser.add_argument("--steps", type=int, help="with train: microsteps (e.g. 40 for a quick probe)")
    parser.add_argument(
        "--save-freq",
        type=int,
        help="with train: checkpoint interval in microsteps (default 500)",
    )
    parser.add_argument("--batch-size", type=int, default=2, choices=(1, 2), help="microbatch (default 2)")
    parser.add_argument("--resume", action="store_true", help="with train: restore from Hub and resume")
    parser.add_argument(
        "--stop-after",
        action="store_true",
        help=(
            "with train/attach: stop session ONLY once /content/job/<run>.exit "
            "exists or training process is dead"
        ),
    )
    parser.add_argument(
        "--reconnect-timeout",
        type=float,
        default=7200.0,
        help="seconds to retry status on connection drop (default 7200)",
    )
    parser.add_argument(
        "--attach-slice",
        type=int,
        default=DEFAULT_ATTACH_SLICE_S,
        help=f"seconds per bounded attach cell (default {DEFAULT_ATTACH_SLICE_S})",
    )
    parser.add_argument("--out", type=Path, help="with curves: output directory (default outputs/lora/<run>)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    lora_common.validate_name(args.run, "run")

    gpus: list[str] = []
    output_repo = ""
    if args.command == "train":
        if not args.dataset_repo:
            parser.error("train requires --dataset-repo")
        lora_common.validate_repo_id(args.dataset_repo)
        output_repo = (
            lora_common.validate_repo_id(args.output_repo)
            if args.output_repo
            else lora_common.default_output_repo(args.dataset_repo, args.run)
        )
        gpus = [lora_common.validate_name(g.strip(), "gpu") for g in args.gpu.split(",") if g.strip()]
        if not gpus:
            parser.error("--gpu must name at least one GPU")
        if args.steps is not None and args.steps < 1:
            parser.error("--steps must be positive")
        if args.save_freq is not None and args.save_freq < 1:
            parser.error("--save-freq must be positive")
    if args.reconnect_timeout < 0:
        parser.error("--reconnect-timeout must be >= 0")
    if args.attach_slice < 1:
        parser.error("--attach-slice must be >= 1")

    colab = ColabSession(args.session)
    if args.command in ("train", "attach"):
        if args.command == "train":
            outcome, code = colab.train(
                gpus=gpus,
                dataset_repo=args.dataset_repo,
                output_repo=output_repo,
                run=args.run,
                steps=args.steps,
                resume=args.resume,
                batch_size=args.batch_size,
                save_freq=args.save_freq,
                attach_slice_s=args.attach_slice,
                reconnect_timeout=args.reconnect_timeout,
            )
        else:
            outcome, code = colab.attach_with_reconnect(
                args.run,
                start_line=0,
                max_seconds=args.attach_slice,
                max_wait_s=args.reconnect_timeout,
            )

        if args.stop_after and outcome in ("exited", "pid_dead"):
            reason = ".exit file present" if outcome == "exited" else f"training process died (pid {code})"
            print(f"--stop-after: {reason}; stopping Colab session ...", flush=True)
            stop_with_retry(colab)

        if outcome == "exited" and code == 0:
            print(f"\nJob '{args.run}' completed.", flush=True)
            if output_repo:
                print(f"Download locally: hf download {output_repo} --local-dir outputs/lora/{args.run}")
            return
        if outcome == "exited":
            fail(f"training job '{args.run}' exited with code {code}")
        if outcome == "detached":
            return
        if outcome == "pid_dead":
            fail(f"training process for '{args.run}' died (pid {code}) without .exit file")
        if outcome == "session_gone":
            ds_hint = args.dataset_repo or "<DATASET_REPO>"
            resume_cmd = (
                f"python3 cloud/colab.py train --session {args.session} "
                f"--dataset-repo {ds_hint} --run {args.run} --resume"
            )
            if args.steps is not None:
                resume_cmd += f" --steps {args.steps}"
            if args.save_freq is not None:
                resume_cmd += f" --save-freq {args.save_freq}"
            print(
                f"\nSession '{args.session}' is no longer active on Colab.\n"
                f"Resume from Hugging Face Hub checkpoint with:\n"
                f"  {resume_cmd}",
                flush=True,
            )
            fail(f"session '{args.session}' is gone on server")
        fail(f"attach ended ({outcome}); session '{args.session}' was NOT stopped")
    elif args.command == "curves":
        colab.curves(args.run, args.out or Path("outputs") / "lora" / args.run)
    elif args.command == "status":
        colab.status()
    else:
        colab.stop()


if __name__ == "__main__":
    main()
