"""Append-only JSON run records with repository-relative artifact references."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from avm.experiments.contracts import RUN_SCHEMA_VERSION, RunRecord


def _safe_run_path(registry_dir: Path, run_id: str) -> Path:
    if not run_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for char in run_id
    ):
        raise ValueError(
            "run_id may contain only letters, digits, hyphens, and underscores"
        )
    root = registry_dir.resolve()
    target = (root / f"{run_id}.json").resolve()
    if target.parent != root:
        raise ValueError("Run registry path escapes its directory")
    return target


def write_run_record(registry_dir: Path | str, record: RunRecord) -> Path:
    """Create a new run record; never overwrite an existing run."""

    record.validate()
    root = Path(registry_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = _safe_run_path(root, record.run_id)
    serialized = (
        json.dumps(
            record.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(serialized)
    return target


def read_run_record(registry_dir: Path | str, run_id: str) -> dict[str, Any]:
    """Load and minimally validate one immutable registry record."""

    target = _safe_run_path(Path(registry_dir), run_id)
    payload = json.loads(target.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != RUN_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported or malformed run record schema")
    if payload.get("run_id") != run_id:
        raise ValueError("Run record ID does not match its filename")
    if payload.get("run_kind") not in {"reproduction", "experiment"}:
        raise ValueError("Invalid run record kind")
    if payload.get("status") not in {
        "planned",
        "running",
        "fresh_reproduced",
        "historical_replay",
        "historical_only",
        "failed",
        "parity_failed",
    }:
        raise ValueError("Invalid run record status")
    return payload
