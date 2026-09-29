"""Offline, deterministic replay of stored Batdongsan project HTML snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from avm.parsing.batdongsan_project import (
    PARSER_VERSION,
    parse_project_detail,
    parse_project_directory,
)

SCHEMA_VERSION = "batdongsan-project-source-records-v1"
MANIFEST_SCHEMA_VERSION = "batdongsan-project-snapshot-manifest-v1"
KINDS = frozenset({"directory", "detail"})
PROJECT_ID_RE = re.compile(r"-pj(?P<id>\d+)(?:$|/)", re.IGNORECASE)


def replay_project_snapshots(
    manifest_path: Path,
    snapshot_root: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Parse a manifest of existing HTML files; never open a network connection."""

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or not isinstance(manifest.get("snapshots"), list)
    ):
        raise ValueError("Manifest must use project snapshot schema and snapshots list")
    root = snapshot_root.resolve()
    entries = manifest["snapshots"]
    directory_records: list[dict[str, Any]] = []
    detail_records: list[dict[str, Any]] = []
    snapshot_log: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Snapshot {index} must be an object")
        kind = entry.get("kind")
        url = entry.get("source_url")
        if kind not in KINDS or not isinstance(url, str) or not url.strip():
            raise ValueError(f"Snapshot {index} needs kind and source_url")
        _validate_source_url(url, kind)
        fetched_at = _utc_timestamp(entry.get("fetched_at_utc"))
        path_value = entry.get("snapshot_path")
        if not isinstance(path_value, str) or not path_value.strip():
            raise ValueError(f"Snapshot {index} needs snapshot_path")
        path = (root / path_value).resolve(strict=True)
        if not path.is_relative_to(root) or path.suffix.lower() != ".html":
            raise ValueError("Snapshot path must be an HTML file under snapshot_root")
        key = (kind, url, str(path))
        if key in seen:
            raise ValueError(f"Duplicate manifest snapshot: {index}")
        seen.add(key)
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        provenance = {
            "source_url": url,
            "snapshot_path": str(path.relative_to(root)),
            "snapshot_sha256": digest,
            "fetched_at_utc": fetched_at,
            "parser_version": PARSER_VERSION,
        }
        html = body.decode("utf-8", errors="replace")
        if kind == "directory":
            records = parse_project_directory(html, url)
            for record in records:
                _validate_record(record)
                directory_records.append(_with_provenance(record, provenance))
        else:
            record = parse_project_detail(html, url)
            _validate_record(record)
            expected_id = PROJECT_ID_RE.search(urlparse(url).path).group("id")
            if str(record["source_project_id"]) != expected_id:
                raise ValueError("Detail project ID disagrees with source URL")
            detail_records.append(_with_provenance(record, provenance))
        snapshot_log.append(
            {
                "kind": kind,
                **provenance,
                "parsed_records": len(records) if kind == "directory" else 1,
            }
        )

    directory_ids = [str(row["source_project_id"]) for row in directory_records]
    project_ids = [str(row["source_project_id"]) for row in detail_records]
    duplicate_directory_ids = sorted(
        project_id for project_id, count in Counter(directory_ids).items() if count > 1
    )
    duplicate_detail_ids = sorted(
        project_id for project_id, count in Counter(project_ids).items() if count > 1
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "manifest_sha256": manifest_sha256,
        "parser_version": PARSER_VERSION,
        "directory_records": directory_records,
        "detail_records": detail_records,
        "snapshots": snapshot_log,
    }
    report = {
        "schema_version": "batdongsan-project-replay-report-v1",
        "manifest_sha256": payload["manifest_sha256"],
        "snapshots_by_kind": dict(
            sorted(Counter(row["kind"] for row in snapshot_log).items())
        ),
        "directory_records": len(directory_records),
        "distinct_directory_project_ids": len(set(directory_ids)),
        "duplicate_directory_project_ids": duplicate_directory_ids,
        "detail_records": len(detail_records),
        "distinct_detail_project_ids": len(set(project_ids)),
        "duplicate_detail_project_ids": duplicate_detail_ids,
        "limitations": [
            "Offline replay only; no live acquisition or project canonicalization.",
            "Fields are source claims, not independently verified metadata.",
            "No current project price is emitted as a modeling feature.",
        ],
    }
    _write_json_atomic(output_path, payload, expected_schema=SCHEMA_VERSION)
    _write_json_atomic(
        report_path, report, expected_schema="batdongsan-project-replay-report-v1"
    )
    return report


def _utc_timestamp(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("fetched_at_utc must be an ISO timestamp with timezone")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("fetched_at_utc must be an ISO timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError("fetched_at_utc must include timezone")
    return parsed.astimezone(UTC).isoformat()


def _validate_source_url(url: str, kind: str) -> None:
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc not in {"batdongsan.com.vn", "www.batdongsan.com.vn"}
        or parsed.username is not None
        or parsed.password is not None
        or not parsed.path.startswith("/du-an")
    ):
        raise ValueError("Snapshot URL must be a Batdongsan project page")
    has_id = PROJECT_ID_RE.search(parsed.path) is not None
    if (kind == "detail") != has_id:
        raise ValueError("Snapshot kind disagrees with project URL")


def _validate_record(record: dict[str, Any]) -> None:
    if not isinstance(record, dict):
        raise ValueError("Project parser must return object records")
    project_id = record.get("source_project_id")
    source_url = record.get("source_url")
    if not isinstance(project_id, str) or not project_id.isdigit():
        raise ValueError("Project record requires numeric source_project_id")
    if not isinstance(source_url, str):
        raise ValueError("Project record requires source_url")
    _validate_source_url(source_url, "detail")
    match = PROJECT_ID_RE.search(urlparse(source_url).path)
    if match.group("id") != project_id:
        raise ValueError("Project record ID disagrees with source URL")


def _with_provenance(
    record: dict[str, Any], snapshot_provenance: dict[str, str]
) -> dict[str, Any]:
    parser_provenance = record.get("provenance")
    if parser_provenance is not None and not isinstance(parser_provenance, dict):
        raise ValueError("Project parser provenance must be an object")
    return {
        **record,
        "provenance": {**(parser_provenance or {}), **snapshot_provenance},
    }


def _write_json_atomic(
    path: Path, payload: dict[str, Any], *, expected_schema: str
) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(existing, dict)
            or existing.get("schema_version") != expected_schema
        ):
            raise ValueError(f"Refusing to overwrite non-project artifact: {path}")
        if existing == payload:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
