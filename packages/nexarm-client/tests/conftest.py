import pytest

from nexarm_client import recording


@pytest.fixture(autouse=True)
def runs_dir_in_tmp(tmp_path, monkeypatch):
    """The real-arm default records to outputs/runs/<time>_<mode>; keep that out of the repository."""
    runs = tmp_path / "default_runs"
    monkeypatch.setattr(recording, "DEFAULT_RUNS_DIR", runs)
    return runs
