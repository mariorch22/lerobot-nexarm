"""Shared LoRA training, dataset download, log parsing and env helpers for vast.ai and Colab.

Pure Python standard library so the vast.ai, Colab and Modal backends share the exact same
FLUX 3 Action recipe, validation and log formatting.
"""

import os
import re
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUP_SCRIPT = HERE / "setup_remote.sh"
# Local secrets and backend state, relative to the repository root where the CLIs are run.
ENV_FILE = Path(os.environ.get("NEXARM_ENV_FILE", ".env"))
STATE_DIR = Path(os.environ.get("NEXARM_STATE_DIR", ".nexarm"))
SAFE_NAME_RE = re.compile(r"[\w.-]+")
SAFE_REPO_RE = re.compile(r"[\w.-]+/[\w.-]+")
SAFE_POSIX_RE = re.compile(r"/[\w./-]+")
SAFE_REL_PATH_RE = re.compile(r"[\w./-]+")


def fail(message: str):
    sys.exit(f"ERROR: {message}")


def validate_name(value: str, label: str = "name") -> str:
    if not SAFE_NAME_RE.fullmatch(value) or value in (".", ".."):
        fail(f"'{value}' ({label}) may only contain letters, digits, '.', '_' and '-'")
    return value


def validate_repo_id(repo_id: str) -> str:
    if not SAFE_REPO_RE.fullmatch(repo_id) or any(part in (".", "..") for part in repo_id.split("/")):
        fail(f"'{repo_id}' must be a Hugging Face repo id like 'owner/name'")
    return repo_id


def default_output_repo(dataset_repo: str, run: str) -> str:
    owner = validate_repo_id(dataset_repo).split("/")[0]
    validate_name(run, "run")
    return validate_repo_id(f"{owner}/nexarm_lora_{run}")


def validate_workspace(workspace: str) -> str:
    return validate_remote_path(workspace, "remote workspace path")


def validate_remote_path(path: str, label: str = "remote path") -> str:
    cleaned = path.strip().rstrip("/")
    if not cleaned or not SAFE_POSIX_RE.fullmatch(cleaned) or ".." in cleaned.split("/"):
        fail(f"invalid {label}: '{path}'")
    return cleaned


def validate_adapter_subdir(subdir: str | None) -> str:
    """Validate an optional subdirectory inside a Hugging Face adapter repo.

    Defaults to 'pretrained_model' when omitted; '' or '.' selects the repo root.
    """
    if subdir is None:
        return "pretrained_model"
    raw = subdir.strip()
    if raw.startswith("/"):
        fail(f"invalid --adapter-subdir (must be relative): '{subdir}'")
    cleaned = raw.rstrip("/")
    if cleaned in ("", "."):
        return ""
    parts = cleaned.split("/")
    if not SAFE_REL_PATH_RE.fullmatch(cleaned) or any(part in ("", ".", "..") for part in parts):
        fail(f"invalid --adapter-subdir: '{subdir}'")
    return cleaned


def validate_drive_dir(drive_dir: str) -> str:
    cleaned = drive_dir.strip().strip("/")
    if not cleaned or not SAFE_REL_PATH_RE.fullmatch(cleaned) or ".." in cleaned.split("/"):
        fail(f"invalid Google Drive subdirectory: '{drive_dir}'")
    return cleaned


def dataset_slug(repo_id: str) -> str:
    validate_repo_id(repo_id)
    return repo_id.replace("/", "__")


def load_env_file(path: Path) -> None:
    """Parse KEY=VALUE lines from a .env file without overriding existing OS env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] in ("'", '"'):
            quote = value[0]
            end = value.find(quote, 1)
            if end != -1 and (end == len(value) - 1 or value[end + 1 :].lstrip().startswith("#")):
                value = value[1:end]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)


def hf_token(env_path: Path | None = None) -> str:
    load_env_file(env_path or ENV_FILE)
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HF_ACCESS_TOKEN") or "").strip()
    if not token:
        fail(f"HF_TOKEN is missing; put it into {ENV_FILE} or export HF_TOKEN")
    return token


def lerobot_pin(setup_script: Path | None = None) -> str:
    path = setup_script or SETUP_SCRIPT
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^LEROBOT_COMMIT=([0-9a-f]{40})\b", text, re.MULTILINE)
    if match is None:
        fail(f"could not read LEROBOT_COMMIT from {path}")
    return match[1]


def setup_marker_path(workspace: str = "/workspace", setup_script: Path | None = None) -> str:
    """Return the exact setup-done marker path checked by setup_remote.sh."""
    ws = validate_workspace(workspace)
    path = setup_script or SETUP_SCRIPT
    text = path.read_text(encoding="utf-8")
    values: dict[str, str] = {}
    for key in ("LEROBOT_COMMIT", "POLICY_REVISION", "ENCODER_REVISION"):
        match = re.search(rf"^{key}=([0-9a-f]{{40}})\b", text, re.MULTILINE)
        if match is None:
            fail(f"could not read {key} from {path}")
        values[key] = match[1]
    return (
        f"{ws}/.setup_done_{values['LEROBOT_COMMIT']}_"
        f"{values['POLICY_REVISION']}_{values['ENCODER_REVISION']}"
    )


def setup_check_command(workspace: str = "/workspace", setup_script: Path | None = None) -> str:
    """Shell snippet returning 0 iff the pinned LeRobot venv and F3A base weights exist."""
    ws = validate_workspace(workspace)
    pin = lerobot_pin(setup_script)
    return (
        f"cd {ws}/lerobot && "
        f'test "$(git rev-parse HEAD)" = {pin} && '
        "test -x .venv/bin/python && "
        "test -s models/flux-3-action-so101/config.json && "
        "(test -s models/flux-3-action-so101/model.safetensors || "
        "test -s models/flux-3-action-so101/model.safetensors.index.json) && "
        "test -s models/flux-3-action-base/video_vae.safetensors && "
        "test -d models/flux-3-action-base/text_encoder"
    )


def _dataset_info_check_lines(target_expr: str) -> list[str]:
    return [
        f"python - {target_expr} <<'EOF'",
        "import json, sys",
        "from pathlib import Path",
        "info_path = Path(sys.argv[1]) / 'meta' / 'info.json'",
        "if not info_path.is_file():",
        "    raise SystemExit(f'ERROR: missing {info_path} in downloaded dataset')",
        "info = json.loads(info_path.read_text(encoding='utf-8'))",
        "features = info.get('features') or {}",
        "cams = sorted(k for k in features if k.startswith('observation.images.'))",
        "print('dataset:', info.get('codebase_version'), 'fps:', info.get('fps'),",
        "      'episodes:', info.get('total_episodes'), 'frames:', info.get('total_frames'))",
        "print('cameras:', cams)",
        "expected = {'observation.images.scene', 'observation.images.wrist'}",
        "missing = sorted(expected - set(cams))",
        "if missing:",
        "    print('WARNING: F3A SO-101 expects cameras scene and wrist; missing:', missing)",
        "if info.get('fps') != 30:",
        "    print('WARNING: F3A SO-101 expects 30 fps; dataset reports:', info.get('fps'))",
        "EOF",
    ]


def dataset_download_script(repo_id: str, workspace: str = "/workspace") -> str:
    """Shell snippet that downloads a Hugging Face dataset and prints its metadata contract."""
    ws = validate_workspace(workspace)
    slug = dataset_slug(repo_id)
    target = f"{ws}/data/{slug}"
    return (
        "\n".join(
            [
                "set -euo pipefail",
                f"cd {shlex.quote(f'{ws}/lerobot')}",
                "source .venv/bin/activate",
                f"mkdir -p {shlex.quote(target)}",
                f"echo {shlex.quote(f'== downloading Hugging Face dataset {repo_id} -> {target}')}",
                f"hf download --repo-type dataset {shlex.quote(repo_id)} --local-dir {shlex.quote(target)}",
                *_dataset_info_check_lines(shlex.quote(target)),
            ]
        )
        + "\n"
    )


def adapter_remote_dir(
    repo_id: str,
    subdir: str | None = "pretrained_model",
    workspace: str = "/workspace",
) -> str:
    """Return the remote adapter directory populated by `adapter_download_script`."""
    ws = validate_workspace(workspace)
    slug = dataset_slug(repo_id)
    clean_subdir = validate_adapter_subdir(subdir)
    repo_dir = f"{ws}/adapters/{slug}"
    return f"{repo_dir}/{clean_subdir}" if clean_subdir else repo_dir


def adapter_download_script(
    repo_id: str,
    subdir: str | None = "pretrained_model",
    workspace: str = "/workspace",
) -> str:
    """Shell snippet that downloads a Hugging Face adapter and verifies adapter_config.json."""
    ws = validate_workspace(workspace)
    slug = dataset_slug(repo_id)
    clean_subdir = validate_adapter_subdir(subdir)
    repo_dir = f"{ws}/adapters/{slug}"
    adapter_dir = f"{repo_dir}/{clean_subdir}" if clean_subdir else repo_dir
    download_cmd = f"hf download --repo-type model {shlex.quote(repo_id)}"
    if clean_subdir:
        download_cmd += f" --include {shlex.quote(f'{clean_subdir}/*')}"
    download_cmd += f" --local-dir {shlex.quote(repo_dir)}"
    hint = (
        " (pass --adapter-subdir '' if the adapter is at the repo root, or check --adapter-subdir)"
        if clean_subdir
        else " (pass --adapter-subdir pretrained_model if the adapter is in a subdirectory)"
    )
    missing_msg = f"ERROR: missing {adapter_dir}/adapter_config.json after download{hint}"
    return (
        "\n".join(
            [
                "set -euo pipefail",
                f"cd {shlex.quote(f'{ws}/lerobot')}",
                "source .venv/bin/activate",
                f"mkdir -p {shlex.quote(repo_dir)}",
                f"echo {shlex.quote(f'== downloading Hugging Face adapter {repo_id} -> {adapter_dir}')}",
                download_cmd,
                f"if [ ! -f {shlex.quote(f'{adapter_dir}/adapter_config.json')} ]; then",
                f"  echo {shlex.quote(missing_msg)} >&2",
                "  exit 1",
                "fi",
                f"echo {shlex.quote(f'== adapter ready: {adapter_dir}')}",
            ]
        )
        + "\n"
    )


def _lerobot_train_args(
    repo_id: str,
    data_root: str,
    run: str,
    steps: int | None,
    resume: bool,
    batch_size: int,
    save_freq: int | None = None,
) -> list[str]:
    if resume:
        return [
            f"--config_path=outputs/{run}/checkpoints/last/pretrained_model/train_config.json",
            "--resume=true",
        ]
    arguments = [
        "--config_path=examples/flux3/lora.json",
        "--policy.path=models/flux-3-action-so101",
        "--policy.device=cuda",
        "--policy.video_vae_id=models/flux-3-action-base/video_vae.safetensors",
        "--policy.text_encoder_id=models/flux-3-action-base/text_encoder",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={data_root}",
        f"--output_dir=outputs/{run}",
        # Disable periodic offline eval; dataset.eval_split=0.2 in lora.json still holds out eval episodes.
        "--eval_steps=0",
    ]
    if batch_size == 1:
        # save_freq must stay divisible by the accumulation.
        effective_save = 1000 if save_freq is None else save_freq
        arguments += [
            "--batch_size=1",
            "--accelerator.gradient_accumulation.steps=8",
            f"--save_freq={effective_save}",
        ]
        steps = 20000 if steps is None else steps
    elif batch_size == 4:
        arguments += [
            "--batch_size=4",
            "--accelerator.gradient_accumulation.steps=2",
        ]
        if save_freq is not None:
            arguments.append(f"--save_freq={save_freq}")
    elif batch_size == 8:
        arguments += [
            "--batch_size=8",
            "--accelerator.gradient_accumulation.steps=1",
        ]
        if save_freq is not None:
            arguments.append(f"--save_freq={save_freq}")
    elif save_freq is not None:
        arguments.append(f"--save_freq={save_freq}")
    if steps is not None:
        arguments.append(f"--steps={steps}")
    return arguments


def train_script(
    dataset: str | None,
    run: str,
    steps: int | None,
    resume: bool,
    batch_size: int = 2,
    *,
    dataset_repo: str | None = None,
    workspace: str = "/workspace",
    drive_sync_dir: str | None = None,
) -> str:
    """Shell script for the GPU host: BFL's LoRA recipe on a local or HF dataset, or resuming a run.

    The recipe uses batch 2 with accumulation 4 and 10000 microsteps (fits 40+ GB GPUs like A100).
    Batch 1 with accumulation 8 and 20000 microsteps is the same training in smaller bites for 32 GB.
    """
    if batch_size not in (1, 2, 4, 8):
        fail("--batch-size must be 1, 2, 4 or 8")
    ws = validate_workspace(workspace)
    validate_name(run, "run")

    if dataset_repo is not None:
        repo_id = validate_repo_id(dataset_repo)
        data_root = f"{ws}/data/{dataset_slug(repo_id)}"
    elif dataset is not None:
        validate_name(dataset, "dataset")
        repo_id = f"local/{dataset}"
        data_root = f"{ws}/data/{dataset}"
    elif not resume:
        fail("provide either a local dataset name or a Hugging Face dataset_repo")
    else:
        repo_id = data_root = ""

    arguments = _lerobot_train_args(repo_id, data_root, run, steps, resume, batch_size)

    lines = [
        "set -euo pipefail",
        f"cd {ws}/lerobot",
        "source .venv/bin/activate",
        "export HF_HUB_OFFLINE=1  # everything needed is already on the disk",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less memory lost to fragmentation",
    ]
    if drive_sync_dir is not None:
        clean_drive = validate_drive_dir(drive_sync_dir)
        drive_target = f"/content/drive/{clean_drive}/{run}"
        lines += [
            f"DRIVE_TARGET={shlex.quote(drive_target)}",
            "sync_to_drive() {",
            "  if [ -d /content/drive/MyDrive ]; then",
            '    mkdir -p "$DRIVE_TARGET/checkpoints"',
            f'    if [ -d "outputs/{run}/checkpoints" ]; then',
            f'      cp -rL "outputs/{run}/checkpoints/." "$DRIVE_TARGET/checkpoints/" || true',
            "    fi",
            f'    [ -f "{ws}/train.log" ] && cp -f "{ws}/train.log" "$DRIVE_TARGET/train.log" || true',
            '    echo "== synced checkpoints to $DRIVE_TARGET"',
            "  fi",
            "}",
            "trap sync_to_drive EXIT",
        ]
    lines += [
        "python -m lerobot.scripts.lerobot_train \\",
        *[f"  {argument} \\" for argument in arguments[:-1]],
        f"  {arguments[-1]}",
    ]
    return "\n".join(lines) + "\n"


def training_table(log: str, rows: int = 20) -> str:
    """Condense a LeRobot training log: evenly spaced training lines, then every evaluation line."""
    train = [dict(re.findall(r"(\w+):(\S+)", line)) for line in log.splitlines() if " step:" in line]
    train = [entry for entry in train if "loss" in entry]
    picked = train[:: max(1, len(train) // rows)]
    if train and picked[-1] is not train[-1]:
        picked.append(train[-1])  # always show where the training ended
    lines = ["  step      loss  action_mse  video_mse"]
    lines += [
        f"{e['step']:>6}  {e['loss']:>8}  {e.get('action_mse', '-'):>10}  {e.get('video_mse', '-'):>9}"
        for e in picked
    ]
    evaluations = [line.strip() for line in log.splitlines() if "eval" in line.lower() and "loss" in line]
    return "\n".join(
        [*lines, "", "Held-out episodes:", *(evaluations or ["  no evaluation line in the log yet"])]
    )


def checkpoint(step: int | None) -> str:
    """Directory name of a saved training state: the newest one, or the one after `step` microsteps."""
    return "last" if step is None else f"{step:06d}"


def job_script(
    *,
    dataset_repo: str,
    output_repo: str,
    run: str,
    steps: int | None,
    resume: bool,
    batch_size: int = 2,
    save_freq: int | None = None,
    workspace: str = "/content",
    token_file: str = "/content/.hf_token",
) -> str:
    """Single remote bash job: setup -> restore/fresh check -> dataset -> train -> Hub sync & upload."""
    if batch_size not in (1, 2, 4, 8):
        fail("--batch-size must be 1, 2, 4 or 8")
    if save_freq is not None and save_freq < 1:
        fail("--save-freq must be >= 1")
    ws = validate_workspace(workspace)
    tok = validate_workspace(token_file)
    repo_id = validate_repo_id(dataset_repo)
    out_repo = validate_repo_id(output_repo)
    validate_name(run, "run")

    data_dir = f"{ws}/data/{dataset_slug(repo_id)}"
    run_dir = f"{ws}/lerobot/outputs/{run}"
    job_dir = f"{ws}/job"
    exit_file = f"{job_dir}/{run}.exit"
    log_file = f"{ws}/logs/{run}.log"
    if resume:
        arguments = [
            *_lerobot_train_args(repo_id, data_dir, run, steps, True, batch_size),
            "--eval_steps=0",
            *([f"--save_freq={save_freq}"] if save_freq is not None else []),
            *([f"--steps={steps}"] if steps is not None else []),
        ]
    else:
        arguments = _lerobot_train_args(repo_id, data_dir, run, steps, False, batch_size, save_freq=save_freq)
    quoted_args = [shlex.quote(arg) for arg in arguments]

    if resume:
        state_check = [
            'if [ ! -f "$RUN_DIR/checkpoints/last/pretrained_model/train_config.json" ]; then',
            '  echo "== restoring checkpoint from $OUTPUT_REPO -> $RUN_DIR/checkpoints/"',
            '  RESTORE_DIR="$RUN_DIR/checkpoints/_restore"',
            '  rm -rf "$RESTORE_DIR"',
            '  mkdir -p "$RESTORE_DIR"',
            '  hf download --repo-type model "$OUTPUT_REPO" --local-dir "$RESTORE_DIR"',
            '  python - "$RUN_DIR/checkpoints" "$RESTORE_DIR" <<\'EOF\'',
            "# NEXARM_RESTORE_BEGIN",
            "import json, shutil, sys",
            "from pathlib import Path",
            "checkpoints_dir, restore_dir = Path(sys.argv[1]), Path(sys.argv[2])",
            'step_file = restore_dir / "training_state" / "training_step.json"',
            "if not step_file.is_file():",
            '    raise SystemExit(f"ERROR: missing {step_file} in restored Hub checkpoint")',
            'step = int(json.loads(step_file.read_text(encoding="utf-8"))["step"])',
            'step_name = f"{step:0{max(6, len(str(step)))}d}"',
            "target = checkpoints_dir / step_name",
            "if target.exists():",
            "    shutil.rmtree(target)",
            "restore_dir.rename(target)",
            'last_link = checkpoints_dir / "last"',
            "if last_link.is_symlink():",
            "    last_link.unlink()",
            "elif last_link.is_dir():",
            "    shutil.rmtree(last_link)",
            "elif last_link.exists():",
            "    last_link.unlink()",
            "last_link.symlink_to(step_name)",
            'print(f"restored {target} and linked last -> {step_name}")',
            "# NEXARM_RESTORE_END",
            "EOF",
            "fi",
            (
                'if [ ! -L "$RUN_DIR/checkpoints/last" ] '
                '|| [ ! -f "$RUN_DIR/checkpoints/last/pretrained_model/train_config.json" ]; then'
            ),
            '  echo "ERROR: cannot resume $RUN: missing checkpoints/last symlink or train_config.json" >&2',
            "  exit 1",
            "fi",
        ]
    else:
        state_check = [
            'if [ -e "$RUN_DIR" ]; then',
            '  echo "ERROR: run $RUN already exists at $RUN_DIR; pass --resume or pick another --run" >&2',
            "  exit 1",
            "fi",
        ]

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"WORKSPACE={shlex.quote(ws)}",
        f"RUN={shlex.quote(run)}",
        f"DATASET_REPO={shlex.quote(repo_id)}",
        f"OUTPUT_REPO={shlex.quote(out_repo)}",
        f"DATA_DIR={shlex.quote(data_dir)}",
        f"RUN_DIR={shlex.quote(run_dir)}",
        f"JOB_DIR={shlex.quote(job_dir)}",
        f"EXIT_FILE={shlex.quote(exit_file)}",
        f"LOG_FILE={shlex.quote(log_file)}",
        f"TOKEN_FILE={shlex.quote(tok)}",
        "UPLOADED=0",
        "TRAINING_STARTED=0",
        'TRAIN_PID=""',
        'SYNC_PID=""',
        "",
        'mkdir -p "$JOB_DIR" "$WORKSPACE/logs"',
        "",
        "read_ckpt_step() {",
        '  local step_file="$1/training_state/training_step.json"',
        '  [ -f "$step_file" ] || return 0',
        "  python3 - \"$step_file\" <<'EOF'",
        "import json, sys",
        "from pathlib import Path",
        "try:",
        "    print(int(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))['step']))",
        "except Exception:",
        "    pass",
        "EOF",
        "}",
        "",
        "upload_to_hub() {",
        '  [ -x "$WORKSPACE/lerobot/.venv/bin/python" ] || return 1',
        '  HF_HUB_OFFLINE=0 "$WORKSPACE/lerobot/.venv/bin/python" - '
        '"$OUTPUT_REPO" "$RUN_DIR/checkpoints/last" "$LOG_FILE" <<\'EOF\'',
        "import sys",
        "from pathlib import Path",
        "from huggingface_hub import HfApi",
        "",
        "repo_id, last_arg, log_arg = sys.argv[1], sys.argv[2], sys.argv[3]",
        "api = HfApi()",
        'api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)',
        "last_dir = Path(last_arg).resolve()",
        "if last_dir.is_dir():",
        '    api.upload_folder(folder_path=str(last_dir), repo_id=repo_id, repo_type="model")',
        "log_path = Path(log_arg)",
        "if log_path.is_file():",
        "    api.upload_file(path_or_fileobj=str(log_path), path_in_repo=log_path.name, "
        'repo_id=repo_id, repo_type="model")',
        "EOF",
        "}",
        "",
        "sync_loop() {",
        '  local target_pid="$1"',
        '  local last_synced=""',
        '  last_synced="$(read_ckpt_step "$RUN_DIR/checkpoints/last")"',
        '  while kill -0 "$target_pid" 2>/dev/null; do',
        "    sleep 15 &",
        "    wait $! 2>/dev/null || true",
        '    kill -0 "$target_pid" 2>/dev/null || break',
        '    local cur_step=""',
        '    cur_step="$(read_ckpt_step "$RUN_DIR/checkpoints/last")"',
        '    if [ -n "$cur_step" ] && [ "$cur_step" != "$last_synced" ]; then',
        "      if upload_to_hub; then",
        '        last_synced="$cur_step"',
        '        echo "== uploaded checkpoint step $cur_step to $OUTPUT_REPO"',
        "      else",
        '        echo "WARNING: checkpoint Hub sync failed at step $cur_step (will retry)" >&2',
        "      fi",
        "    fi",
        "  done",
        "}",
        "",
        "on_exit() {",
        "  local rc=$?",
        "  set +e",
        '  if [ -n "$SYNC_PID" ]; then',
        '    kill "$SYNC_PID" 2>/dev/null || true',
        '    wait "$SYNC_PID" 2>/dev/null || true',
        "  fi",
        '  rm -f "$TOKEN_FILE"',
        '  if [ "$UPLOADED" -eq 0 ] && [ "$TRAINING_STARTED" -eq 1 ] && '
        '{ [ -d "$RUN_DIR/checkpoints/last" ] || [ -f "$LOG_FILE" ]; }; then',
        '    echo "== uploading checkpoint and log after exit ($rc) to $OUTPUT_REPO"',
        '    upload_to_hub || echo "WARNING: best-effort Hub upload failed" >&2',
        "  fi",
        '  printf \'%s\\n\' "$rc" > "$EXIT_FILE.tmp"',
        '  mv -f "$EXIT_FILE.tmp" "$EXIT_FILE"',
        "}",
        "trap on_exit EXIT",
        "",
        'export HF_TOKEN="$(cat "$TOKEN_FILE")"',
        'rm -f "$TOKEN_FILE"',
        "",
        'WORKSPACE="$WORKSPACE" START_SERVER=0 bash "$WORKSPACE/setup_remote.sh"',
        'cd "$WORKSPACE/lerobot"',
        "source .venv/bin/activate",
        "",
        *state_check,
        "",
        'mkdir -p "$DATA_DIR"',
        'echo "== downloading Hugging Face dataset $DATASET_REPO -> $DATA_DIR"',
        'hf download --repo-type dataset "$DATASET_REPO" --local-dir "$DATA_DIR"',
        *_dataset_info_check_lines('"$DATA_DIR"'),
        "",
        "TRAINING_STARTED=1",
        "env -u HF_TOKEN HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\",
        "  python -m lerobot.scripts.lerobot_train \\",
        *[f"  {arg} \\" for arg in quoted_args[:-1]],
        f"  {quoted_args[-1]} &",
        "TRAIN_PID=$!",
        'sync_loop "$TRAIN_PID" &',
        "SYNC_PID=$!",
        "TRAIN_RC=0",
        'wait "$TRAIN_PID" || TRAIN_RC=$?',
        'if [ -n "$SYNC_PID" ]; then',
        '  kill "$SYNC_PID" 2>/dev/null || true',
        '  wait "$SYNC_PID" 2>/dev/null || true',
        '  SYNC_PID=""',
        "fi",
        'if [ "$TRAIN_RC" -ne 0 ]; then',
        '  exit "$TRAIN_RC"',
        "fi",
        "",
        'echo "== uploading checkpoints/last and log to $OUTPUT_REPO"',
        "upload_to_hub",
        "UPLOADED=1",
        'echo "NEXARM_JOB_OK $RUN"',
    ]
    return "\n".join(lines) + "\n"


def launch_script(run: str, *, workspace: str = "/content") -> str:
    """Small launcher uploaded as job_<run>.sh: starts runner_<run>.sh detached via setsid nohup."""
    ws = validate_workspace(workspace)
    validate_name(run, "run")
    runner = f"{ws}/runner_{run}.sh"
    job_dir = f"{ws}/job"
    pid_file = f"{job_dir}/{run}.pid"
    exit_file = f"{job_dir}/{run}.exit"
    log_file = f"{ws}/logs/{run}.log"
    return (
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f"RUN={shlex.quote(run)}",
                f"RUNNER={shlex.quote(runner)}",
                f"JOB_DIR={shlex.quote(job_dir)}",
                f"PID_FILE={shlex.quote(pid_file)}",
                f"EXIT_FILE={shlex.quote(exit_file)}",
                f"LOG_FILE={shlex.quote(log_file)}",
                'mkdir -p "$JOB_DIR" "$(dirname "$LOG_FILE")"',
                'if [ -f "$PID_FILE" ]; then',
                '  EXISTING_PID="$(cat "$PID_FILE" 2>/dev/null || true)"',
                '  if [ -n "$EXISTING_PID" ] && kill -0 "$EXISTING_PID" 2>/dev/null; then',
                '    printf "NEXARM_ALREADY_RUNNING %s pid=%s\\n" "$RUN" "$EXISTING_PID"',
                "    exit 0",
                "  fi",
                "fi",
                'for OTHER_PID_FILE in "$JOB_DIR"/*.pid; do',
                '  [ -f "$OTHER_PID_FILE" ] || continue',
                '  [ "$OTHER_PID_FILE" = "$PID_FILE" ] && continue',
                '  OTHER_PID="$(cat "$OTHER_PID_FILE" 2>/dev/null || true)"',
                '  if [ -n "$OTHER_PID" ] && kill -0 "$OTHER_PID" 2>/dev/null; then',
                '    OTHER_RUN="$(basename "$OTHER_PID_FILE" .pid)"',
                '    printf "NEXARM_OTHER_JOB_RUNNING %s pid=%s\\n" "$OTHER_RUN" "$OTHER_PID" >&2',
                "    exit 1",
                "  fi",
                "done",
                'rm -f "$EXIT_FILE" "$EXIT_FILE.tmp" "$PID_FILE"',
                'setsid nohup bash "$RUNNER" </dev/null >>"$LOG_FILE" 2>&1 &',
                "PID=$!",
                'printf \'%s\\n\' "$PID" > "$PID_FILE"',
                'printf "NEXARM_LAUNCHED %s pid=%s\\n" "$RUN" "$PID"',
            ]
        )
        + "\n"
    )


def attach_script(
    run: str,
    *,
    start_line: int = 0,
    max_seconds: int = 600,
    workspace: str = "/content",
    heartbeat_s: int = 60,
) -> str:
    """Bounded remote attach cell: streams normalized log lines until .exit exists or slice ends."""
    ws = validate_workspace(workspace)
    validate_name(run, "run")
    if start_line < 0:
        fail("--start-line must be >= 0")
    if max_seconds < 1:
        fail("--attach-slice must be >= 1")
    if heartbeat_s < 1:
        fail("--heartbeat-s must be >= 1")
    job_dir = f"{ws}/job"
    log_file = f"{ws}/logs/{run}.log"
    return (
        "\n".join(
            [
                "import os, re, sys, time",
                "from pathlib import Path",
                "",
                f"LOG_PATH = Path({log_file!r})",
                f"PID_PATH = Path({f'{job_dir}/{run}.pid'!r})",
                f"EXIT_PATH = Path({f'{job_dir}/{run}.exit'!r})",
                f"START_LINE = {start_line}",
                f"MAX_SECONDS = {max_seconds}",
                f"HEARTBEAT_S = {heartbeat_s}",
                "",
                "def read_int(path):",
                "    try:",
                "        return int(path.read_text(encoding='utf-8').strip())",
                "    except (OSError, ValueError):",
                "        return None",
                "",
                "def pid_alive(pid):",
                "    if pid is None:",
                "        return False",
                "    try:",
                "        os.kill(pid, 0)",
                "    except ProcessLookupError:",
                "        return False",
                "    except PermissionError:",
                "        return True",
                "    return True",
                "",
                "offset = 0",
                "line_no = 0",
                "buf = ''",
                "last_emit = time.monotonic()",
                "last_step = None",
                "slice_deadline = time.monotonic() + MAX_SECONDS",
                "",
                "def drain_lines(*, final=False):",
                "    global offset, line_no, buf, last_emit, last_step",
                "    if not LOG_PATH.is_file():",
                "        return",
                "    with LOG_PATH.open('rb') as handle:",
                "        handle.seek(offset)",
                "        chunk = handle.read()",
                "        offset = handle.tell()",
                "    if chunk:",
                (
                    "        text = chunk.decode('utf-8', errors='replace')"
                    ".replace('\\r\\n', '\\n').replace('\\r', '\\n')"
                ),
                "        buf += text",
                "    if '\\n' in buf:",
                "        parts = buf.split('\\n')",
                "        complete, buf = parts[:-1], parts[-1]",
                "    else:",
                "        complete = []",
                "    if final and buf:",
                "        complete.append(buf)",
                "        buf = ''",
                "    if not complete:",
                "        return",
                "    emitted = False",
                "    for line in complete:",
                "        m = re.search(r'\\bstep:(\\d+)\\b', line)",
                "        if m:",
                "            last_step = int(m.group(1))",
                "        if line_no >= START_LINE:",
                "            sys.stdout.write(line + '\\n')",
                "            emitted = True",
                "        line_no += 1",
                "    if emitted:",
                "        print(f'NEXARM_LINE={line_no}', flush=True)",
                "        last_emit = time.monotonic()",
                "    elif START_LINE > 0 and line_no >= START_LINE:",
                "        print(f'NEXARM_LINE={line_no}', flush=True)",
                "",
                "wait_deadline = min(slice_deadline, time.monotonic() + 30.0)",
                (
                    "while not LOG_PATH.is_file() and not EXIT_PATH.is_file() "
                    "and time.monotonic() < wait_deadline:"
                ),
                "    time.sleep(0.5)",
                "",
                "while True:",
                "    drain_lines(final=False)",
                "    code = read_int(EXIT_PATH)",
                "    if code is not None:",
                "        drain_lines(final=True)",
                "        print(f'NEXARM_LINE={line_no}', flush=True)",
                "        print(f'NEXARM_EXIT_CODE={code}', flush=True)",
                "        break",
                "    pid = read_int(PID_PATH)",
                "    if pid is not None and not pid_alive(pid):",
                "        time.sleep(2.0)",
                "        code = read_int(EXIT_PATH)",
                "        drain_lines(final=True)",
                "        print(f'NEXARM_LINE={line_no}', flush=True)",
                "        if code is not None:",
                "            print(f'NEXARM_EXIT_CODE={code}', flush=True)",
                "        else:",
                "            print(f'NEXARM_PID_DEAD={pid}', flush=True)",
                "        break",
                "    now = time.monotonic()",
                "    if now >= slice_deadline:",
                "        drain_lines(final=False)",
                "        print(f'NEXARM_LINE={line_no}', flush=True)",
                "        print('NEXARM_SLICE_DONE', flush=True)",
                "        break",
                "    if now - last_emit >= HEARTBEAT_S:",
                "        step_info = last_step if last_step is not None else '?'",
                "        print(f'[attach] running (pid={pid or \"?\"}, step={step_info})', flush=True)",
                "        last_emit = now",
                "    time.sleep(1.0)",
            ]
        )
        + "\n"
    )
