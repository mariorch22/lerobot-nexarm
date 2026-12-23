"""Tests for shared LoRA helpers and the Google Colab CLI runner without GPU, Colab or network."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CLOUD = Path(__file__).resolve().parents[1] / "cloud"


def load(name: str):
    if str(CLOUD) not in sys.path:
        sys.path.insert(0, str(CLOUD))
    spec = importlib.util.spec_from_file_location(f"cloud_{name}", CLOUD / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lora_common = load("lora_common")
colab_mod = load("colab")


class FakePopen:
    def __init__(self, lines: list[str], returncode: int = 0, *, raise_on_line: BaseException | None = None):
        self.written = ""
        self.stdin = self
        self._lines = list(lines)
        self._raise_on_line = raise_on_line
        self._returncode = returncode
        self.terminated = False
        self.killed = False

    def write(self, text: str) -> int:
        self.written += text
        return len(text)

    def close(self) -> None:
        pass

    @property
    def stdout(self):
        return self

    def __iter__(self):
        yield from self._lines
        if self._raise_on_line is not None:
            raise self._raise_on_line

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout=None) -> int:
        return self._returncode


def test_lora_common_default_output_repo_and_job_script_fresh_and_resume():
    assert lora_common.default_output_repo("Mario12355/nexarm_chess_v1", "chess_v1") == (
        "Mario12355/nexarm_lora_chess_v1"
    )

    fresh = lora_common.job_script(
        dataset_repo="Mario12355/nexarm_chess_v1",
        output_repo="Mario12355/nexarm_lora_chess_probe",
        run="chess_probe",
        steps=40,
        resume=False,
        batch_size=2,
        save_freq=50,
    )
    assert "START_SERVER=0 bash" in fresh
    assert 'if [ -e "$RUN_DIR" ]; then' in fresh
    assert "hf download --repo-type dataset" in fresh
    assert "--eval_steps=0" in fresh
    assert "--save_freq=50" in fresh
    assert "--steps=40" in fresh
    assert "LOG_FILE=/content/logs/chess_probe.log" in fresh
    assert "EXIT_FILE=/content/job/chess_probe.exit" in fresh
    assert "sync_loop" in fresh
    assert "upload_to_hub" in fresh
    assert "env -u HF_TOKEN" in fresh
    assert 'echo "NEXARM_JOB_OK $RUN"' in fresh
    assert "trap on_exit EXIT" in fresh

    small_fresh = lora_common.job_script(
        dataset_repo="Mario12355/nexarm_chess_v1",
        output_repo="Mario12355/nexarm_lora_chess_probe",
        run="chess_probe",
        steps=40,
        resume=False,
        batch_size=1,
    )
    assert "--eval_steps=0" in small_fresh
    assert "--save_freq=1000" in small_fresh
    assert "--eval_steps=1000" not in small_fresh

    large_fresh = lora_common.job_script(
        dataset_repo="Mario12355/nexarm_chess_v1",
        output_repo="Mario12355/nexarm_lora_chess_bs8",
        run="chess_bs8",
        steps=15000,
        resume=False,
        batch_size=8,
        save_freq=1000,
    )
    assert "--batch_size=8" in large_fresh
    assert "--accelerator.gradient_accumulation.steps=1" in large_fresh
    assert "--save_freq=1000" in large_fresh

    mid_fresh = lora_common.job_script(
        dataset_repo="Mario12355/nexarm_chess_v1",
        output_repo="Mario12355/nexarm_lora_chess_bs4",
        run="chess_bs4",
        steps=30000,
        resume=False,
        batch_size=4,
    )
    assert "--batch_size=4" in mid_fresh
    assert "--accelerator.gradient_accumulation.steps=2" in mid_fresh

    resumed = lora_common.job_script(
        dataset_repo="Mario12355/nexarm_chess_v1",
        output_repo="Mario12355/nexarm_lora_chess_v1",
        run="chess_v1",
        steps=60,
        resume=True,
        batch_size=2,
    )
    assert 'hf download --repo-type model "$OUTPUT_REPO" --local-dir "$RESTORE_DIR"' in resumed
    assert "training_step.json" in resumed
    assert "last_link.symlink_to(step_name)" in resumed
    assert '[ ! -L "$RUN_DIR/checkpoints/last" ]' in resumed
    assert "--resume=true" in resumed
    assert "--eval_steps=0" in resumed
    assert "--steps=60" in resumed
    assert "train_config.json" in resumed


def test_hub_restore_snippet_creates_last_symlink_over_existing_dir(tmp_path):
    import os
    import subprocess

    script = lora_common.job_script(
        dataset_repo="Mario12355/nexarm_chess_v2_so101",
        output_repo="Mario12355/nexarm_lora_chess",
        run="chess",
        steps=100,
        resume=True,
    )
    begin = "# NEXARM_RESTORE_BEGIN"
    end = "# NEXARM_RESTORE_END"
    snippet = script.split(begin, 1)[1].split(end, 1)[0]

    checkpoints_dir = tmp_path / "checkpoints"
    restore_dir = checkpoints_dir / "_restore"
    (restore_dir / "pretrained_model").mkdir(parents=True)
    (restore_dir / "training_state").mkdir(parents=True)
    (restore_dir / "pretrained_model" / "train_config.json").write_text('{"steps": 100}', encoding="utf-8")
    (restore_dir / "training_state" / "training_step.json").write_text('{"step": 50}', encoding="utf-8")
    # Pre-existing non-symlink `last` directory must be replaced cleanly by a symlink.
    (checkpoints_dir / "last").mkdir()
    (checkpoints_dir / "last" / "stale.txt").write_text("stale", encoding="utf-8")

    subprocess.run(
        [sys.executable, "-c", snippet, str(checkpoints_dir), str(restore_dir)],
        check=True,
    )
    last_path = checkpoints_dir / "last"
    assert last_path.is_symlink()
    assert os.readlink(last_path) == "000050"
    assert (last_path / "pretrained_model" / "train_config.json").is_file()
    assert not restore_dir.exists()


def test_launch_and_attach_scripts_generation():
    launch = lora_common.launch_script("run1")
    assert "setsid nohup" in launch
    assert "PID_FILE=/content/job/run1.pid" in launch
    assert "EXIT_FILE=/content/job/run1.exit" in launch
    assert "LOG_FILE=/content/logs/run1.log" in launch
    assert "NEXARM_LAUNCHED" in launch
    assert "NEXARM_ALREADY_RUNNING" in launch

    attach = lora_common.attach_script("run1", start_line=12, max_seconds=600)
    assert "START_LINE = 12" in attach
    assert "MAX_SECONDS = 600" in attach
    assert "/content/job/run1.pid" in attach
    assert "/content/job/run1.exit" in attach
    assert "NEXARM_SLICE_DONE" in attach
    assert "NEXARM_EXIT_CODE=" in attach
    assert "replace('\\r', '\\n')" in attach


def test_lora_common_rejects_unsafe_repo_and_workspace_paths():
    with pytest.raises(SystemExit):
        lora_common.validate_repo_id("not-a-repo")
    with pytest.raises(SystemExit):
        lora_common.validate_repo_id("Mario12355/../evil")
    with pytest.raises(SystemExit):
        lora_common.validate_repo_id("Mario12355/chess; rm -rf /")
    with pytest.raises(SystemExit):
        lora_common.validate_workspace("relative/path")
    with pytest.raises(SystemExit):
        lora_common.validate_workspace("/content/../etc")


def test_lora_common_load_env_file_does_not_override_existing_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nHF_TOKEN='from-file'\nexport OTHER_KEY=\"val\" # inline comment\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("OTHER_KEY", raising=False)
    lora_common.load_env_file(env_file)
    assert lora_common.os.environ["HF_TOKEN"] == "from-file"
    assert lora_common.os.environ["OTHER_KEY"] == "val"

    monkeypatch.setenv("HF_TOKEN", "from-os")
    lora_common.load_env_file(env_file)
    assert lora_common.os.environ["HF_TOKEN"] == "from-os"


def test_colab_missing_binary_explains_wsl_install(monkeypatch):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit, match="google-colab-cli"):
        colab_mod.colab_binary()


def test_colab_session_exists_handles_zero_exit_not_found(monkeypatch):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    session = colab_mod.ColabSession("nexarm-f3a")
    responses = iter(
        [
            SimpleNamespace(returncode=0, stdout="No active sessions.\n", stderr=""),
            SimpleNamespace(returncode=0, stdout="", stderr="[colab] Session 'nexarm-f3a' not found.\n"),
            SimpleNamespace(returncode=0, stdout="Session: nexarm-f3a\nGPU: A100\n", stderr=""),
        ]
    )
    monkeypatch.setattr(colab_mod.subprocess, "run", lambda *a, **kw: next(responses))
    assert session.session_exists() is False
    assert session.session_exists() is False
    assert session.session_exists() is True


def test_colab_gpu_fallback_and_reuse_existing_session(monkeypatch, capsys):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    session = colab_mod.ColabSession("nexarm-f3a")
    attempts = []

    def fake_run(command, **kwargs):
        attempts.append(command[1:])
        if command[1] == "status":
            return SimpleNamespace(returncode=1, stdout="", stderr="not found")
        if command[1] == "new" and command[-1] == "A100":
            return SimpleNamespace(returncode=1, stdout="", stderr="trace...\nService Unavailable\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_tee(args):
        result = fake_run([session.binary, *args])
        return result.returncode, result.stderr

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(session, "_run_tee_stderr", fake_tee)
    session.ensure_session(["A100", "G4"])
    assert session.session_started is True
    assert ["new", "-s", "nexarm-f3a", "--gpu", "A100"] in attempts
    assert ["new", "-s", "nexarm-f3a", "--gpu", "G4"] in attempts
    assert "GPU A100 allocation failed: Service Unavailable" in capsys.readouterr().out

    # When already active, do not call `new` or re-check GPU.
    attempts.clear()
    monkeypatch.setattr(
        colab_mod.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="Session: nexarm-f3a\n", stderr=""),
    )
    session.ensure_session(["H100"])
    assert not any(a[0] == "new" for a in attempts)


def test_classify_probe_wait_and_stop_retry(monkeypatch):
    assert colab_mod.classify_colab_error("RuntimeError: Connection was lost.") == "network"
    assert (
        colab_mod.classify_colab_error(
            "HTTPSConnectionPool(host='colab.research.google.com', port=443): NameResolutionError"
        )
        == "network"
    )
    assert (
        colab_mod.classify_colab_error("[colab] Session 'nexarm-f3a' appears to be lost (404/401).")
        == "session_gone"
    )
    assert colab_mod.classify_colab_error("[colab] Session 'nexarm-f3a' not found.") == "session_gone"
    assert colab_mod.classify_colab_error("ValueError: unexpected syntax") == "other"

    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    session = colab_mod.ColabSession("nexarm-f3a")

    status_responses = iter(
        [
            SimpleNamespace(returncode=1, stdout="", stderr="Failed to resolve colab.research.google.com"),
            SimpleNamespace(returncode=1, stdout="", stderr="Temporary failure in name resolution"),
            SimpleNamespace(returncode=0, stdout="[nexarm-f3a] endpoint | Status: IDLE\n", stderr=""),
        ]
    )
    monkeypatch.setattr(colab_mod.subprocess, "run", lambda *a, **kw: next(status_responses))
    now = [0.0]
    sleeps = []

    def fake_sleep(sec):
        sleeps.append(sec)
        now[0] += sec

    state = colab_mod.wait_for_session_reconnect(
        session,
        max_wait_s=120.0,
        initial_backoff_s=5.0,
        max_backoff_s=60.0,
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: now[0],
    )
    assert state == "alive"
    assert sleeps == [5.0, 10.0]

    # Timeout returns "timeout" without erroring.
    monkeypatch.setattr(
        colab_mod.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr="timed out"),
    )
    now[0] = 0.0
    sleeps.clear()
    assert (
        colab_mod.wait_for_session_reconnect(
            session, max_wait_s=12.0, initial_backoff_s=5.0, sleep_fn=fake_sleep, monotonic_fn=lambda: now[0]
        )
        == "timeout"
    )
    assert sleeps == [5.0, 7.0]

    # stop_with_retry retries DNS errors and succeeds.
    stop_responses = iter(
        [
            SimpleNamespace(returncode=1, stdout="", stderr="gaierror: colab.research.google.com"),
            SimpleNamespace(returncode=1, stdout="", stderr="ConnectionError"),
            SimpleNamespace(returncode=0, stdout="[colab] Session terminated.\n", stderr=""),
            SimpleNamespace(returncode=0, stdout="Usage: 10 CU\n", stderr=""),
        ]
    )
    monkeypatch.setattr(colab_mod.subprocess, "run", lambda *a, **kw: next(stop_responses))
    now[0] = 0.0
    sleeps.clear()
    assert (
        colab_mod.stop_with_retry(
            session, max_wait_s=60.0, initial_backoff_s=5.0, sleep_fn=fake_sleep, monotonic_fn=lambda: now[0]
        )
        is True
    )
    assert sleeps == [5.0, 10.0]


def test_colab_train_detached_launch_slice_rollover_and_token_hygiene(monkeypatch):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_test_token")
    session = colab_mod.ColabSession("f3a-chess")
    uploads = {}
    exec_inputs = []
    popen_calls = []

    def fake_run(command, **kwargs):
        if command[1] == "status":
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        if command[1] == "upload":
            uploads[command[5]] = Path(command[4]).read_bytes()
        if command[1] == "exec":
            exec_inputs.append((command, kwargs.get("input", "")))
            return SimpleNamespace(returncode=0, stdout="NEXARM_LAUNCHED chess_probe pid=4242\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    slices = iter(
        [
            FakePopen(["line 0\n", "line 1\n", "NEXARM_LINE=2\n", "NEXARM_SLICE_DONE\n"], returncode=0),
            FakePopen(["line 2\n", "NEXARM_LINE=3\n", "NEXARM_EXIT_CODE=0\n"], returncode=0),
        ]
    )

    def fake_popen(command, **kwargs):
        proc = next(slices)
        popen_calls.append((command, proc))
        return proc

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(colab_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(session, "_run_tee_stderr", lambda args: (0, ""))

    outcome, code = session.train(
        gpus=["A100", "G4"],
        dataset_repo="Mario12355/nexarm_chess_v1",
        output_repo="Mario12355/nexarm_lora_chess_probe",
        run="chess_probe",
        steps=40,
        resume=False,
        batch_size=2,
        attach_slice_s=10,
    )

    assert (outcome, code) == ("exited", 0)
    assert set(uploads) == {
        "/content/.hf_token",
        "/content/setup_remote.sh",
        "/content/runner_chess_probe.sh",
        "/content/job_chess_probe.sh",
    }
    assert uploads["/content/.hf_token"] == b"hf_secret_test_token\n"
    assert len(exec_inputs) == 1
    assert exec_inputs[0][1] == "%%bash\nbash /content/job_chess_probe.sh\n"
    assert len(popen_calls) == 2
    assert "START_LINE = 0" in popen_calls[0][1].written
    assert "MAX_SECONDS = 10" in popen_calls[0][1].written
    assert "START_LINE = 2" in popen_calls[1][1].written
    for cmd, proc in popen_calls:
        assert cmd == ["/usr/bin/colab", "exec", "-s", "f3a-chess", "--timeout", "0"]
        assert "hf_secret_test_token" not in " ".join(cmd)
        assert "hf_secret_test_token" not in proc.written


def test_colab_cleans_up_remote_token_if_upload_fails_before_launch(monkeypatch):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_test_token")
    session = colab_mod.ColabSession("f3a-cleanup")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command[1:])
        if command[1] == "status":
            return SimpleNamespace(returncode=0, stdout="Session: f3a-cleanup\n", stderr="")
        if command[1] == "upload" and command[5] == "/content/job_r1.sh":
            return SimpleNamespace(returncode=1, stdout="", stderr="upload error")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    with pytest.raises(SystemExit, match="command failed"):
        session.train(
            gpus=["A100"],
            dataset_repo="Mario12355/nexarm_chess_v1",
            output_repo="Mario12355/nexarm_lora_r1",
            run="r1",
            steps=40,
            resume=False,
            batch_size=2,
        )

    assert ["rm", "-s", "f3a-cleanup", "/content/.hf_token"] in calls


def test_colab_connection_lost_reconnects_then_stops_only_on_exit_file(monkeypatch):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_test_token")
    monkeypatch.setattr(colab_mod.time, "sleep", lambda _: None)
    stopped = []
    status_calls = iter(
        [
            SimpleNamespace(returncode=0, stdout="[nexarm-f3a] endpoint\n", stderr=""),  # ensure_session
            SimpleNamespace(returncode=1, stdout="", stderr="gaierror: colab.research.google.com"),
            SimpleNamespace(returncode=1, stdout="", stderr="ConnectionError: reset"),
            SimpleNamespace(returncode=0, stdout="[nexarm-f3a] endpoint\n", stderr=""),  # reconnect alive
        ]
    )

    def fake_run(command, **kwargs):
        if command[1] == "status":
            return next(status_calls)
        if command[1] == "exec":
            return SimpleNamespace(returncode=0, stdout="NEXARM_LAUNCHED r1 pid=99\n", stderr="")
        if command[1] == "stop":
            stopped.append(command[1:])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    popen_calls = []
    procs = iter(
        [
            FakePopen(
                [
                    "step:10 loss:0.4\n",
                    "step:20 loss:0.3\n",
                    "NEXARM_LINE=2\n",
                    "RuntimeError: Connection was lost.\n",
                ],
                returncode=1,
            ),
            FakePopen(["step:30 loss:0.2\n", "NEXARM_LINE=3\n", "NEXARM_EXIT_CODE=0\n"], returncode=0),
        ]
    )

    def fake_popen(command, **kwargs):
        proc = next(procs)
        popen_calls.append(proc)
        return proc

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(colab_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "colab.py",
            "train",
            "--dataset-repo",
            "Mario12355/nexarm_chess_v2_so101",
            "--run",
            "r1",
            "--steps",
            "100",
            "--save-freq",
            "50",
            "--stop-after",
        ],
    )

    colab_mod.main()
    assert len(popen_calls) == 2
    assert "START_LINE = 0" in popen_calls[0].written
    assert "START_LINE = 2" in popen_calls[1].written
    assert stopped == [["stop", "-s", "nexarm-f3a"]]


def test_colab_main_stop_after_on_nonzero_exit_code(monkeypatch):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_test_token")
    stopped = []

    def fake_run(command, **kwargs):
        if command[1] == "status":
            return SimpleNamespace(returncode=0, stdout="[nexarm-f3a] endpoint\n", stderr="")
        if command[1] == "exec":
            return SimpleNamespace(returncode=0, stdout="NEXARM_LAUNCHED r1 pid=10\n", stderr="")
        if command[1] == "stop":
            stopped.append(command[1:])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        colab_mod.subprocess,
        "Popen",
        lambda *a, **kw: FakePopen(["OOM error\n", "NEXARM_EXIT_CODE=1\n"], returncode=0),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "colab.py",
            "train",
            "--dataset-repo",
            "Mario12355/nexarm_chess_v2_so101",
            "--run",
            "r1",
            "--stop-after",
        ],
    )

    with pytest.raises(SystemExit, match="exited with code 1"):
        colab_mod.main()
    assert stopped == [["stop", "-s", "nexarm-f3a"]]


def test_colab_session_gone_does_not_stop_and_prints_resume_hint(monkeypatch, capsys):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_test_token")
    stopped = []
    status_calls = iter(
        [
            SimpleNamespace(returncode=0, stdout="[nexarm-f3a] endpoint\n", stderr=""),  # ensure_session
            SimpleNamespace(returncode=0, stdout="[colab] Session 'nexarm-f3a' not found.\n", stderr=""),
        ]
    )

    def fake_run(command, **kwargs):
        if command[1] == "status":
            return next(status_calls)
        if command[1] == "exec":
            return SimpleNamespace(returncode=0, stdout="NEXARM_LAUNCHED chess pid=77\n", stderr="")
        if command[1] == "stop":
            stopped.append(command[1:])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        colab_mod.subprocess,
        "Popen",
        lambda *a, **kw: FakePopen(
            ["[colab] Session 'nexarm-f3a' appears to be lost (404/401).\n"], returncode=1
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "colab.py",
            "train",
            "--dataset-repo",
            "Mario12355/nexarm_chess_v2_so101",
            "--run",
            "chess",
            "--steps",
            "5000",
            "--stop-after",
        ],
    )

    with pytest.raises(SystemExit, match="is gone on server"):
        colab_mod.main()
    assert stopped == []
    out = capsys.readouterr().out
    assert "--dataset-repo Mario12355/nexarm_chess_v2_so101 --run chess --resume --steps 5000" in out


def test_colab_ctrl_c_and_timeout_do_not_stop_session(monkeypatch):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_test_token")
    stopped = []

    def fake_run(command, **kwargs):
        if command[1] == "status":
            return SimpleNamespace(returncode=1, stdout="", stderr="timed out")
        if command[1] == "stop":
            stopped.append(command[1:])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    # 1. Ctrl+C during attach -> returns cleanly, does NOT stop session.
    proc = FakePopen(["step:10\n"], raise_on_line=KeyboardInterrupt())
    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(colab_mod.subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr(
        sys,
        "argv",
        ["colab.py", "attach", "--run", "chess", "--stop-after"],
    )
    colab_mod.main()
    assert proc.terminated is True
    assert stopped == []

    # 2. Reconnect timeout -> exits non-zero, does NOT stop session.
    monkeypatch.setattr(
        colab_mod.subprocess,
        "Popen",
        lambda *a, **kw: FakePopen(["RuntimeError: Connection was lost.\n"], returncode=1),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["colab.py", "attach", "--run", "chess", "--reconnect-timeout", "0", "--stop-after"],
    )
    with pytest.raises(SystemExit, match="was NOT stopped"):
        colab_mod.main()
    assert stopped == []


def test_colab_attach_subcommand_reattaches_and_stops_on_exit(monkeypatch, capsys):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    stopped = []

    def fake_run(command, **kwargs):
        if command[1] == "stop":
            stopped.append(command[1:])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        colab_mod.subprocess,
        "Popen",
        lambda *a, **kw: FakePopen(
            ["step:50 loss:0.2\n", "NEXARM_LINE=1\n", "NEXARM_EXIT_CODE=0\n"], returncode=0
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["colab.py", "attach", "--run", "chess_test", "--stop-after"],
    )
    colab_mod.main()
    out = capsys.readouterr().out
    assert "step:50 loss:0.2" in out
    assert "Job 'chess_test' completed." in out
    assert stopped == [["stop", "-s", "nexarm-f3a"]]


def test_colab_curves_downloads_per_run_log_and_prints_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    session = colab_mod.ColabSession("f3a-curves")
    log_text = (
        "INFO step:20 smpl:40 loss:0.500 video_mse:0.100 action_mse:0.400\n"
        "INFO step:40 smpl:80 loss:0.250 video_mse:0.050 action_mse:0.200\n"
    )

    def fake_run(command, **kwargs):
        if command[1] == "download":
            assert command[4] == "/content/logs/chess_v1.log"
            Path(command[5]).write_text(log_text, encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    out = tmp_path / "curves_out"
    session.curves("chess_v1", out)
    printed = capsys.readouterr().out
    assert "action_mse" in printed and "0.200" in printed
    assert (out / "chess_v1.log").is_file()


def test_colab_launch_detached_restarts_kernel_and_retries_on_timeout(monkeypatch, capsys):
    import subprocess

    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    session = colab_mod.ColabSession("nexarm-f3a")
    calls = []
    exec_attempts = 0

    def fake_run(command, **kwargs):
        nonlocal exec_attempts
        calls.append(command[1:])
        if command[1] == "exec":
            exec_attempts += 1
            if exec_attempts == 1:
                raise subprocess.TimeoutExpired(command, 90)
            return SimpleNamespace(returncode=0, stdout="NEXARM_LAUNCHED chess pid=1234\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    session.launch_detached(
        run="chess",
        token="hf_secret",
        setup_bytes=b"#!/usr/bin/env bash\n",
        runner_bytes=b"#!/usr/bin/env bash\n",
        launch_bytes=b"#!/usr/bin/env bash\n",
    )

    assert exec_attempts == 2
    assert ["restart-kernel", "-s", "nexarm-f3a"] in calls
    assert not any(c[0] == "rm" for c in calls)
    out = capsys.readouterr().out
    assert "restarting kernel and retrying" in out
    assert "NEXARM_LAUNCHED chess pid=1234" in out


def test_colab_launch_detached_cleans_token_if_retry_still_times_out(monkeypatch):
    import subprocess

    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    session = colab_mod.ColabSession("nexarm-f3a")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command[1:])
        if command[1] == "exec":
            raise subprocess.TimeoutExpired(command, 90)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    with pytest.raises(SystemExit, match="even after kernel restart"):
        session.launch_detached(
            run="chess",
            token="hf_secret",
            setup_bytes=b"#!/usr/bin/env bash\n",
            runner_bytes=b"#!/usr/bin/env bash\n",
            launch_bytes=b"#!/usr/bin/env bash\n",
        )

    assert ["restart-kernel", "-s", "nexarm-f3a"] in calls
    assert ["rm", "-s", "nexarm-f3a", "/content/.hf_token"] in calls


def test_colab_attach_ctrl_c_restarts_kernel_to_clear_orphaned_cell(monkeypatch, capsys):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    session = colab_mod.ColabSession("nexarm-f3a")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command[1:])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    proc = FakePopen(["step:10\n"], raise_on_line=KeyboardInterrupt())
    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(colab_mod.subprocess, "Popen", lambda *a, **kw: proc)

    outcome, code, _ = session.attach_once("chess")
    assert (outcome, code) == ("detached", None)
    assert proc.terminated is True
    assert ["restart-kernel", "-s", "nexarm-f3a"] in calls
    assert not any(c[0] == "stop" for c in calls)
    out = capsys.readouterr().out
    assert "idle" in out and "reclaim" in out
    assert "python3 cloud/colab.py attach --session nexarm-f3a --run chess" in out


def test_colab_main_stop_after_on_pid_dead(monkeypatch):
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    stopped = []

    def fake_run(command, **kwargs):
        if command[1] == "stop":
            stopped.append(command[1:])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        colab_mod.subprocess,
        "Popen",
        lambda *a, **kw: FakePopen(["step:10\n", "NEXARM_PID_DEAD=4242\n"], returncode=0),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["colab.py", "attach", "--run", "chess", "--stop-after"],
    )

    with pytest.raises(SystemExit, match="died \\(pid 4242\\)"):
        colab_mod.main()
    assert stopped == [["stop", "-s", "nexarm-f3a"]]


def test_classify_colab_error_session_gone_404_with_colab_url():
    assert (
        colab_mod.classify_colab_error(
            "HTTPError: 404 Client Error: Not Found for url: https://colab.research.google.com/tun/m/m-s-abc/api/kernels"
        )
        == "session_gone"
    )
    assert (
        colab_mod.classify_colab_error(
            "401 Client Error: Unauthorized for url: https://colab.research.google.com/tun/m/m-s-abc"
        )
        == "session_gone"
    )
    assert (
        colab_mod.classify_colab_error(
            "ConnectionError: Failed to establish a new connection to colab.research.google.com"
        )
        == "network"
    )


def test_colab_launch_refuses_when_other_job_pid_alive(tmp_path, monkeypatch):
    import os
    import subprocess

    # 1. End-to-end check of the generated bash launch_script against a live other PID (POSIX only).
    if os.name == "posix":
        job_dir = tmp_path / "job"
        job_dir.mkdir(parents=True)
        (job_dir / "other_run.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
        runner = tmp_path / "runner_new_run.sh"
        runner.write_text("#!/usr/bin/env bash\ntouch should_not_run\n", encoding="utf-8")
        launcher = tmp_path / "job_new_run.sh"
        launcher.write_text(lora_common.launch_script("new_run", workspace=str(tmp_path)), encoding="utf-8")

        res = subprocess.run(["bash", str(launcher)], capture_output=True, text=True, check=False)
        assert res.returncode == 1
        assert f"NEXARM_OTHER_JOB_RUNNING other_run pid={os.getpid()}" in res.stderr
        assert not (tmp_path / "should_not_run").exists()

    # 2. ColabSession.launch_detached surfaces a clear error and removes the uploaded token.
    monkeypatch.setattr(colab_mod.shutil, "which", lambda _: "/usr/bin/colab")
    session = colab_mod.ColabSession("nexarm-f3a")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command[1:])
        if command[1] == "exec":
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="NEXARM_OTHER_JOB_RUNNING other_run pid=9876\nCalledProcessError: exit 1\n",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_mod.subprocess, "run", fake_run)
    with pytest.raises(SystemExit, match="another job 'other_run' \\(pid=9876\\) is already running"):
        session.launch_detached(
            run="new_run",
            token="hf_secret",
            setup_bytes=b"#!/usr/bin/env bash\n",
            runner_bytes=b"#!/usr/bin/env bash\n",
            launch_bytes=b"#!/usr/bin/env bash\n",
        )
    assert ["rm", "-s", "nexarm-f3a", "/content/.hf_token"] in calls
