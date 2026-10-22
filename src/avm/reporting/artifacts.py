"""Deterministic JSON artifact writing for offline AVM research runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from avm.experiments.contracts import ArtifactPin, validate_artifact_pin


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize JSON deterministically and reject NaN/Infinity values."""

    text = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_json_artifact(
    output_dir: Path | str,
    relative_path: str,
    payload: Any,
    *,
    role: str,
) -> ArtifactPin:
    """Write a new JSON artifact atomically below output_dir and return its pin."""

    relative = Path(relative_path)
    if relative.is_absolute() or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise ValueError("Artifact path must be a clean path below output_dir")
    root = Path(output_dir).resolve()
    destination = (root / relative).resolve()
    if destination == root or root not in destination.parents:
        raise ValueError("Artifact path escapes output_dir")
    content = canonical_json_bytes(payload)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Artifact already exists: {relative_path}")
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, destination)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    pin = ArtifactPin(path=relative.as_posix(), sha256=sha256_bytes(content), role=role)
    validate_artifact_pin(pin)
    return pin


def artifact_table_reference(
    *, path: str, sha256: str, row_count: int, columns: list[str]
) -> dict[str, Any]:
    """Build provenance for the underlying table used by an EDA artifact."""

    pin = ArtifactPin(path=path, sha256=sha256, role="eda_underlying_table")
    validate_artifact_pin(pin)
    if row_count < 0 or len(columns) != len(set(columns)):
        raise ValueError("Table row count or column list is invalid")
    return {
        "path": path,
        "sha256": sha256,
        "row_count": row_count,
        "columns": list(columns),
    }
