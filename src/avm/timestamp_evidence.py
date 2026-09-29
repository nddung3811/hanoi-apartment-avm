"""Validation helpers for per-listing acquisition timestamp evidence."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EVIDENCE_SCHEMA_VERSION = "batdongsan-listing-timestamp-evidence-v1"
VERIFIED_TIMESTAMP_PROVENANCE = "verified_listing_acquisition_evidence"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_read(path: Path) -> tuple[bytes, str]:
    """Read an input twice so a changing file cannot be silently frozen."""

    first = path.read_bytes()
    second = path.read_bytes()
    if sha256_bytes(first) != sha256_bytes(second):
        raise RuntimeError(f"Input changed during timestamp audit: {path}")
    return first, sha256_bytes(first)


def parse_timestamp_evidence(data: bytes) -> dict[str, dict[str, Any]]:
    """Parse strict per-listing evidence, rejecting duplicates and naive times."""

    try:
        payload = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Timestamp evidence must be UTF-8 JSON") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != EVIDENCE_SCHEMA_VERSION
    ):
        raise ValueError(
            f"Expected timestamp evidence schema {EVIDENCE_SCHEMA_VERSION!r}"
        )
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError("Timestamp evidence must contain a records list")

    by_listing: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Timestamp evidence record {index} must be an object")
        listing_id = str(record.get("listing_id", "")).strip()
        if not listing_id:
            raise ValueError(f"Timestamp evidence record {index} has no listing_id")
        if listing_id in by_listing:
            raise ValueError(f"Duplicate timestamp evidence listing_id: {listing_id}")

        snapshot_path = str(record.get("snapshot_path", ""))
        if not snapshot_path:
            raise ValueError(
                f"Timestamp evidence for {listing_id} has no snapshot_path"
            )
        expected_sha = str(record.get("snapshot_sha256", ""))
        if not _SHA256_RE.fullmatch(expected_sha):
            raise ValueError(
                f"Timestamp evidence for {listing_id} requires a SHA256 snapshot_sha256"
            )
        evidence_source = str(record.get("evidence_source", "")).strip()
        if not evidence_source:
            raise ValueError(
                f"Timestamp evidence for {listing_id} has no evidence_source"
            )
        source_record_path = str(record.get("source_record_path", ""))
        source_record_id = str(record.get("source_record_id", "")).strip()
        source_record_sha = str(record.get("source_record_sha256", ""))
        if not source_record_path or not source_record_id:
            raise ValueError(
                f"Timestamp evidence for {listing_id} requires source_record_path "
                "and source_record_id"
            )
        if not _SHA256_RE.fullmatch(source_record_sha):
            raise ValueError(
                f"Timestamp evidence for {listing_id} requires a SHA256 "
                "source_record_sha256"
            )

        acquired_at = record.get("acquired_at")
        if not isinstance(acquired_at, str) or not acquired_at.strip():
            raise ValueError(f"Timestamp evidence for {listing_id} has no acquired_at")
        try:
            parsed_at = datetime.fromisoformat(
                acquired_at.strip().replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid acquired_at for timestamp evidence listing {listing_id}"
            ) from exc
        if parsed_at.tzinfo is None or parsed_at.utcoffset() is None:
            raise ValueError(
                f"Timestamp evidence acquired_at for {listing_id} must include timezone"
            )

        by_listing[listing_id] = {
            "listing_id": listing_id,
            "snapshot_path": snapshot_path,
            "snapshot_sha256": expected_sha.lower(),
            "acquired_at": acquired_at.strip(),
            "acquired_at_utc": parsed_at.astimezone(UTC).isoformat(),
            "evidence_source": evidence_source,
            "source_record_path": source_record_path,
            "source_record_id": source_record_id,
            "source_record_sha256": source_record_sha.lower(),
        }
    return by_listing


def _contained_artifact_path(
    relative_path: str,
    *,
    workspace_root: Path,
    allowed_root: Path,
    suffix: str,
) -> Path:
    candidate = Path(relative_path.replace("\\", "/"))
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("Artifact path must be workspace-relative")
    root = (workspace_root / allowed_root).resolve()
    resolved = (workspace_root / candidate).resolve()
    if not resolved.is_relative_to(root) or resolved.suffix.lower() != suffix:
        raise ValueError("Artifact path is outside its allowed source directory")
    return resolved


def _unsafe_source_label(value: str) -> bool:
    folded = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    prohibited = (
        "mtime",
        "modification_time",
        "posting_date",
        "batch_time",
        "batch_timestamp",
        "operator_supplied",
        "operator_guess",
        "manual_entry",
        "manual_guess",
        "estimated",
        "inferred",
    )
    return any(marker in folded for marker in prohibited)


def _verify_source_record(
    evidence: dict[str, Any],
    *,
    workspace_root: Path,
) -> tuple[str, dict[str, Any] | None]:
    if _unsafe_source_label(evidence["evidence_source"]):
        return "source_not_independent", None
    try:
        record_path = _contained_artifact_path(
            evidence["source_record_path"],
            workspace_root=workspace_root,
            allowed_root=Path("data/metadata"),
            suffix=".json",
        )
    except ValueError:
        try:
            record_path = _contained_artifact_path(
                evidence["source_record_path"],
                workspace_root=workspace_root,
                allowed_root=Path("data/quality"),
                suffix=".json",
            )
        except ValueError:
            return "source_record_path_unsafe", None
    if not record_path.is_file():
        return "source_record_missing", None
    source_bytes, actual_sha = stable_read(record_path)
    if actual_sha != evidence["source_record_sha256"]:
        return "source_record_hash_mismatch", None
    try:
        payload = json.loads(source_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "source_record_invalid", None
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return "source_record_invalid", None
    matches = [
        record
        for record in records
        if isinstance(record, dict)
        and str(record.get("record_id", "")) == evidence["source_record_id"]
    ]
    if len(matches) != 1:
        return "source_record_id_missing_or_duplicate", None
    source_record = matches[0]
    try:
        source_time_utc = _utc_time(
            source_record.get("acquired_at"),
            listing_id=evidence["listing_id"],
            source="source record acquired_at",
        )
    except ValueError:
        return "source_record_invalid_timestamp", None
    same_record = (
        str(source_record.get("listing_id", "")) == evidence["listing_id"]
        and str(source_record.get("snapshot_path", "")) == evidence["snapshot_path"]
        and str(source_record.get("snapshot_sha256", "")).lower()
        == evidence["snapshot_sha256"]
        and source_time_utc == evidence["acquired_at_utc"]
        and str(source_record.get("evidence_source", "")).strip()
        == evidence["evidence_source"]
    )
    return ("verified" if same_record else "source_record_mismatch"), source_record


def _utc_time(value: object, *, listing_id: str, source: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {source} for listing {listing_id}")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid {source} for listing {listing_id}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Naive {source} for listing {listing_id}")
    return parsed.astimezone(UTC).isoformat()


def evaluate_timestamp_evidence(
    raw_by_id: dict[str, dict[str, Any]],
    evidence_by_listing: dict[str, dict[str, Any]],
    *,
    workspace_root: Path,
    strict_unknown_ids: bool = True,
) -> dict[str, dict[str, Any]]:
    """Check evidence against raw listing identity, path, HTML hash, and crawl time.

    Mismatches are returned as explicit statuses for audits. Dataset builders must
    reject any status other than ``verified`` or ``crawler_time_agrees``.
    """

    unknown_ids = set(evidence_by_listing) - set(raw_by_id)
    if unknown_ids and strict_unknown_ids:
        raise ValueError(
            f"Timestamp evidence references listing IDs outside raw input: "
            f"{sorted(unknown_ids)[:5]}"
        )

    results: dict[str, dict[str, Any]] = {
        listing_id: {
            "status": "listing_id_not_in_raw",
            "listing_id": listing_id,
            "evidence_source": evidence_by_listing[listing_id]["evidence_source"],
            "evidence_snapshot_path": evidence_by_listing[listing_id]["snapshot_path"],
            "snapshot_sha256": evidence_by_listing[listing_id]["snapshot_sha256"],
            "acquired_at": evidence_by_listing[listing_id]["acquired_at"],
            "source_record_path": evidence_by_listing[listing_id]["source_record_path"],
            "source_record_id": evidence_by_listing[listing_id]["source_record_id"],
            "source_record_sha256": evidence_by_listing[listing_id][
                "source_record_sha256"
            ],
        }
        for listing_id in unknown_ids
    }
    for listing_id, evidence in evidence_by_listing.items():
        raw = raw_by_id[listing_id]
        raw_path_value = raw.get("_snapshot_path")
        raw_path = str(raw_path_value) if raw_path_value else ""
        result: dict[str, Any] = {
            "status": "snapshot_path_mismatch",
            "listing_id": listing_id,
            "evidence_source": evidence["evidence_source"],
            "evidence_snapshot_path": evidence["snapshot_path"],
            "raw_snapshot_path": raw_path or None,
            "snapshot_sha256": evidence["snapshot_sha256"],
            "acquired_at": evidence["acquired_at"],
            "acquired_at_utc": evidence["acquired_at_utc"],
            "source_record_path": evidence["source_record_path"],
            "source_record_id": evidence["source_record_id"],
            "source_record_sha256": evidence["source_record_sha256"],
        }
        if evidence["snapshot_path"] != raw_path:
            results[listing_id] = result
            continue

        try:
            snapshot_file = _contained_artifact_path(
                raw_path,
                workspace_root=workspace_root,
                allowed_root=Path("data/raw"),
                suffix=".html",
            )
        except ValueError:
            result["status"] = "snapshot_path_unsafe"
            results[listing_id] = result
            continue
        if not snapshot_file.is_file():
            result["status"] = "snapshot_missing"
            results[listing_id] = result
            continue
        _, actual_sha = stable_read(snapshot_file)
        result["actual_snapshot_sha256"] = actual_sha
        if actual_sha != evidence["snapshot_sha256"]:
            result["status"] = "snapshot_hash_mismatch"
            results[listing_id] = result
            continue

        source_status, _source_record = _verify_source_record(
            evidence, workspace_root=workspace_root
        )
        if source_status != "verified":
            result["status"] = source_status
            results[listing_id] = result
            continue

        crawl_time = raw.get("crawl_time")
        if crawl_time:
            crawler_time_utc = _utc_time(
                crawl_time, listing_id=listing_id, source="crawl_time"
            )
            result["crawler_time_utc"] = crawler_time_utc
            if crawler_time_utc != evidence["acquired_at_utc"]:
                result["status"] = "crawler_time_conflict"
            else:
                result["status"] = "crawler_time_agrees"
        else:
            result["status"] = "verified"
        results[listing_id] = result
    return results


def timestamp_evidence_summary(
    rows: list[dict[str, Any]], *, evidence_sha256: str | None
) -> dict[str, Any]:
    """Summarize evidence resolution over observations lacking crawler time."""

    provisional = [
        row
        for row in rows
        if row.get("observed_at_provenance") == "snapshot_file_mtime_provisional"
    ]
    resolved = [
        row
        for row in rows
        if row.get("observed_at_provenance") == VERIFIED_TIMESTAMP_PROVENANCE
    ]
    targeted = provisional + resolved
    source_records: dict[tuple[str, str], set[str]] = {}
    evidence_sources: set[str] = set()
    for row in targeted:
        evidence = row.get("provenance", {}).get("timestamp_evidence") or {}
        source = evidence.get("evidence_source")
        source_path = evidence.get("source_record_path")
        source_sha = evidence.get("source_record_sha256")
        source_record_id = evidence.get("source_record_id")
        if source:
            evidence_sources.add(str(source))
        if source_path and source_sha:
            key = (str(source_path), str(source_sha))
            source_records.setdefault(key, set())
            if source_record_id:
                source_records[key].add(str(source_record_id))
    return {
        "evidence_sha256": evidence_sha256,
        "evidence_provided": evidence_sha256 is not None,
        "target_observation_rows": len(targeted),
        "target_listing_ids": len({row["source_listing_id"] for row in targeted}),
        "resolved_observation_rows": len(resolved),
        "resolved_listing_ids": len({row["source_listing_id"] for row in resolved}),
        "unresolved_observation_rows": len(provisional),
        "unresolved_listing_ids": len(
            {row["source_listing_id"] for row in provisional}
        ),
        "evidence_sources": sorted(evidence_sources),
        "source_record_inputs": [
            {
                "source_record_path": source_path,
                "source_record_sha256": source_sha,
                "source_record_ids": sorted(record_ids),
            }
            for (source_path, source_sha), record_ids in sorted(source_records.items())
        ],
        "evidence_status_counts": {
            status: count
            for status, count in sorted(
                Counter(
                    str(row.get("timestamp_evidence_status", "not_provided"))
                    for row in targeted
                ).items()
            )
        },
    }
