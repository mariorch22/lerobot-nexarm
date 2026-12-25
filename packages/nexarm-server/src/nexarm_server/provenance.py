"""Best-effort provenance (base revision, adapter repo/revision) reported in ``/health``."""

import json
import subprocess
from pathlib import Path


def _read_text_if_file(path: Path) -> str | None:
    try:
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            return value or None
    except OSError:
        return None
    return None


def _read_json_if_file(path: Path) -> dict | None:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
    return None


def resolve_base_revision(policy_dir: Path | None) -> str | None:
    """Best-effort lookup of base model revision from marker files, config.json, or git."""
    if policy_dir is None:
        return None
    p = Path(policy_dir)
    for candidate in (p / ".hf_revision", p.parent / ".hf_revision"):
        if rev := _read_text_if_file(candidate):
            return rev
    if cfg := _read_json_if_file(p / "config.json"):
        for key in ("revision", "hf_revision", "commit_sha", "_commit_hash"):
            val = cfg.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    try:
        if (p / ".git").exists() or (p.parent / ".git").exists():
            out = subprocess.run(
                ["git", "-C", str(p), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def resolve_adapter_metadata(
    adapter: Path | None,
    *,
    adapter_repo: str | None = None,
    adapter_revision: str | None = None,
) -> dict[str, str | None]:
    """Best-effort lookup of adapter provenance from local marker and config files."""
    if adapter is None:
        return {"adapter_repo": None, "adapter_revision": None, "adapter_path": None}
    p = Path(adapter)
    repo = adapter_repo
    revision = adapter_revision
    search_dirs = (p, p.parent) if p.name == "pretrained_model" else (p,)
    for directory in search_dirs:
        if repo is None:
            repo = _read_text_if_file(directory / ".hf_repo")
        if revision is None:
            revision = _read_text_if_file(directory / ".hf_revision")
        if train_cfg := _read_json_if_file(directory / "train_config.json"):
            if repo is None:
                for key in ("repo_id", "adapter_repo", "hf_repo"):
                    val = train_cfg.get(key)
                    if isinstance(val, str) and val.strip():
                        repo = val.strip()
                        break
            if revision is None:
                for key in ("revision", "adapter_revision", "hf_revision", "commit_sha"):
                    val = train_cfg.get(key)
                    if isinstance(val, str) and val.strip():
                        revision = val.strip()
                        break
        if adapter_cfg := _read_json_if_file(directory / "adapter_config.json"):
            if repo is None:
                val = adapter_cfg.get("repo_id")
                if isinstance(val, str) and val.strip():
                    repo = val.strip()
            if revision is None:
                val = adapter_cfg.get("revision")
                if isinstance(val, str) and val.strip():
                    revision = val.strip()
    return {
        "adapter_repo": repo,
        "adapter_revision": revision,
        "adapter_path": str(p),
    }
