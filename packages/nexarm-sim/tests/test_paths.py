"""Repo files resolve against the workspace root, not the current directory."""

from pathlib import Path

from nexarm_sim import paths


def test_repo_root_is_found_from_a_subfolder(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.delenv(paths.REPO_ROOT_ENV, raising=False)
    monkeypatch.chdir(root / "packages")
    assert paths.repo_root() == root
    assert paths.INFERENCE_CONFIG == root / "configs" / "inference.yaml"


def test_repo_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.REPO_ROOT_ENV, str(tmp_path))
    assert paths.repo_root() == tmp_path.resolve()
