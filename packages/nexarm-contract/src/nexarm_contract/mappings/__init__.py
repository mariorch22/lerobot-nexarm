"""Bundled NexArm -> SO-101 mapping files and their line-ending independent SHA-256.

``v1`` (gripper k=1.0) is used by the Pi0.5 checkpoints and the clean108 F3A baseline,
``v2`` (gripper k=0.4) by the clean_v2 F3A LoRA adapters. Client and server compare the
SHA-256 of the file they use through ``/health['so101_mapping_sha256']``.
"""

import hashlib
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
MAPPINGS = {
    "v1": _HERE / "nexarm_to_so101.json",
    "v2": _HERE / "nexarm_to_so101_v2.json",
}


def resolve_mapping(value: str | Path) -> Path:
    """Return the bundled mapping for a short name (``v1``/``v2``), otherwise ``value`` as a path."""
    if isinstance(value, str) and value in MAPPINGS:
        return MAPPINGS[value]
    return Path(value)


def mapping_sha256(path: str | Path) -> str:
    """SHA-256 of a mapping JSON with CRLF normalized to LF (matches ``sha256sum`` on Linux).

    Raises ``FileNotFoundError`` for a missing file and ``ValueError`` for malformed JSON.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"SO-101 mapping file not found: {p}")
    raw = p.read_bytes().replace(b"\r\n", b"\n")
    json.loads(raw.decode("utf-8"))  # fail fast on malformed JSON
    return hashlib.sha256(raw).hexdigest()
