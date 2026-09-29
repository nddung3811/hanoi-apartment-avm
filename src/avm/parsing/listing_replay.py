"""Offline, versioned replay of the frozen Batdongsan listing snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from avm.parsing.batdongsan import PARSER_VERSION, BatdongsanDetailParser

SCHEMA_VERSION = "batdongsan-listing-revision-v1"
SNAPSHOT_ID = "snapshot-cfe61c7dad6e"
EXPECTED_LISTINGS = 10_483
EXPECTED_OBSERVATIONS = 10_534

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SNAPSHOT_DIR = (
    _REPO_ROOT / "data" / "quality" / "national_quality" / SNAPSHOT_ID
)
DEFAULT_OUTPUT_PATH = (
    _REPO_ROOT
    / "data"
    / "processed"
    / "batdongsan_listing_revisions"
    / f"{SCHEMA_VERSION}__{SNAPSHOT_ID}__{PARSER_VERSION}.json"
)
_LISTING_ID_RE = re.compile(r"-pr(?P<id>\d+)(?:\.html)?/?(?:$|[?#])", re.I)
_ACQUISITION_TIME_FIELDS = ("crawl_time", "acquired_at_utc", "fetched_at_utc")


def replay_listing_snapshot(
    snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
    *,
    project_root: Path = _REPO_ROOT,
    output_path: Path | None = None,
    expected_listing_count: int | None = None,
    expected_observation_count: int | None = None,
) -> dict[str, Any]:
    """Replay every listing in the frozen quality snapshot and write one revision.

    The source HTML is read only. Missing files, changed IDs, or inconsistent frozen
    layers abort before the output is written. Parser errors are retained as explicit
    per-listing failure rows so coverage stays reconcilable.
    """

    root = project_root.resolve(strict=True)
    frozen_dir = snapshot_dir.resolve(strict=True)
    if not frozen_dir.is_relative_to(root):
        raise ValueError("Snapshot directory must be under project_root")
    snapshot_id = frozen_dir.name
    if (
        frozen_dir.parent != root / "data" / "quality" / "national_quality"
        or re.fullmatch(r"snapshot-[0-9a-f]{12,}", snapshot_id) is None
    ):
        raise ValueError("Snapshot must be a versioned national quality directory")
    if output_path is None:
        output_path = (
            root / "data" / "processed" / "batdongsan_listing_revisions"
            / f"{SCHEMA_VERSION}__{snapshot_id}__{PARSER_VERSION}.json"
        )
    target = output_path.resolve(strict=False)
    _guard_output_path(target, root, frozen_dir)

    file_names = (
        "raw.json",
        "checkpoint.json",
        "quality_listing.json",
        "quality_observation.json",
        "report.json",
    )
    frozen: dict[str, Any] = {}
    frozen_hashes: dict[str, dict[str, str]] = {}
    for name in file_names:
        path = frozen_dir / name
        value, digest = _stable_json(path)
        frozen[name] = value
        frozen_hashes[name] = {
            "path": _relative_path(path, root),
            "sha256": digest,
        }

    raw_rows = _records(frozen["raw.json"], "raw.json")
    checkpoint = frozen["checkpoint.json"]
    checkpoint_rows = _records(checkpoint, "checkpoint.json", key="records")
    quality_listing_rows = _records(
        frozen["quality_listing.json"], "quality_listing.json"
    )
    observation_rows = _records(
        frozen["quality_observation.json"], "quality_observation.json"
    )
    report = frozen["report.json"]
    if not isinstance(report, dict):
        raise ValueError("report.json must contain an object")
    _validate_report_counts(report, raw_rows, quality_listing_rows, observation_rows)

    raw_by_id = _unique_rows(raw_rows, "raw.json")
    quality_by_id = _unique_rows(quality_listing_rows, "quality_listing.json")
    checkpoint_ids = _ids(checkpoint_rows, "checkpoint.json records")
    checkpoint_success_ids = _id_list(
        checkpoint.get("global_parser_success_ids"),
        "checkpoint.json global_parser_success_ids",
    )
    if set(raw_by_id) != set(quality_by_id):
        raise ValueError("raw listing IDs disagree with quality_listing IDs")
    if set(raw_by_id) != checkpoint_ids:
        raise ValueError("raw listing IDs disagree with checkpoint record IDs")
    if set(raw_by_id) != checkpoint_success_ids:
        raise ValueError("raw listing IDs disagree with checkpoint parser successes")

    observation_ids = _ids(observation_rows, "quality_observation.json")
    if not observation_ids.issubset(raw_by_id):
        raise ValueError("quality observations contain IDs outside the raw listing set")
    if expected_listing_count is not None and len(raw_rows) != expected_listing_count:
        raise ValueError(
            f"Expected {expected_listing_count} raw listings; found {len(raw_rows)}"
        )
    if (
        expected_observation_count is not None
        and len(observation_rows) != expected_observation_count
    ):
        raise ValueError(
            "Expected "
            f"{expected_observation_count} observations; found {len(observation_rows)}"
        )

    checkpoint_record_index = _row_index(checkpoint_rows)
    attempt_rows = checkpoint.get("detail_attempts")
    if not isinstance(attempt_rows, list):
        raise ValueError("checkpoint.json detail_attempts must be a list")
    attempt_index = _attempt_index(attempt_rows)

    parser = BatdongsanDetailParser()
    records: list[dict[str, Any]] = []
    field_coverage: Counter[str] = Counter()
    parser_warnings: Counter[str] = Counter()
    failure_reasons: Counter[str] = Counter()
    semantic_counts: Counter[str] = Counter()
    acquisition_sources: Counter[str] = Counter()
    attempt_matched_ids: set[str] = set()
    acquisition_timestamp_count = 0
    acquisition_timestamp_checkpoint_recovered = 0

    for listing_id in sorted(raw_by_id, key=lambda value: (int(value), value)):
        source = raw_by_id[listing_id]
        url = source.get("url")
        if not isinstance(url, str) or not url.strip():
            raise ValueError(f"Raw listing {listing_id} has no source URL")
        _validate_listing_url(url, listing_id)
        relative_snapshot = source.get("_snapshot_path")
        if not isinstance(relative_snapshot, str) or not relative_snapshot.strip():
            raise ValueError(f"Raw listing {listing_id} has no snapshot path")
        normalized_snapshot = relative_snapshot.replace("\\", "/")
        source_rows = checkpoint_record_index.get(listing_id, [])
        matched_checkpoint_rows = [
            row
            for row in source_rows
            if row.get("url") == url
            and str(row.get("_snapshot_path", "")).replace("\\", "/")
            == normalized_snapshot
        ]
        if not matched_checkpoint_rows:
            raise ValueError(
                f"Checkpoint source record disagrees for listing {listing_id}"
            )

        attempt_matches = [
            attempt
            for attempt in attempt_index.get(listing_id, [])
            if attempt.get("parse_success") is True
            and attempt.get("url") == url
            and str(attempt.get("snapshot_path", "")).replace("\\", "/")
            == normalized_snapshot
        ]
        if attempt_matches:
            attempt_matched_ids.add(listing_id)

        html_path = (root / normalized_snapshot).resolve(strict=True)
        if not html_path.is_relative_to(root) or html_path.suffix.lower() != ".html":
            raise ValueError(
                f"Listing snapshot must be an HTML file under project_root: "
                f"{normalized_snapshot}"
            )
        body = _stable_bytes(html_path)
        snapshot_digest = hashlib.sha256(body).hexdigest()
        acquired_at, acquisition_source = _acquisition_time(
            source, matched_checkpoint_rows, attempt_matches
        )
        if acquired_at is not None:
            acquisition_timestamp_count += 1
            acquisition_sources[acquisition_source or "unknown"] += 1
            if (
                not _has_acquisition_time(source)
                and acquisition_source is not None
                and acquisition_source.startswith("checkpoint.records.")
            ):
                acquisition_timestamp_checkpoint_recovered += 1
        else:
            acquisition_sources["not_recorded_in_frozen_inputs"] += 1

        provenance = {
            "snapshot_id": snapshot_id,
            "snapshot_path": normalized_snapshot,
            "snapshot_sha256": snapshot_digest,
            "acquired_at_utc": acquired_at,
            "acquisition_timestamp_source": acquisition_source,
            "acquisition_timestamp_status": (
                "recorded"
                if acquired_at is not None
                else "not_recorded_in_frozen_inputs"
            ),
        }
        try:
            parsed = parser.parse(body, url=url)
        except Exception as error:  # keep deterministic parser failures in coverage
            reason = f"{type(error).__name__}: {error}"
            failure_reasons[reason] += 1
            records.append(
                {
                    "listing_id": listing_id,
                    "status": "parse_failed",
                    "record": None,
                    "failure_reason": reason,
                    "provenance": provenance,
                }
            )
            continue

        if str(parsed.listing_id) != listing_id:
            raise ValueError(f"Parsed listing ID disagrees with source ID {listing_id}")
        if parsed.parser_version != parser.version:
            raise ValueError("Parser record version disagrees with parser version")
        parsed_record = asdict(parsed)
        for name, value in parsed_record.items():
            if (
                name
                not in {
                    "parser_version",
                    "listing_id",
                    "url",
                    "source_fields",
                    "multi_unit_evidence",
                    "parser_warnings",
                }
                and value is not None
            ):
                field_coverage[name] += 1
        parser_warnings.update(parsed.parser_warnings)
        semantic_counts[
            "unknown"
            if parsed.multi_unit_listing is None
            else str(parsed.multi_unit_listing).lower()
        ] += 1
        records.append(
            {
                "listing_id": listing_id,
                "status": "parsed",
                "record": parsed_record,
                "failure_reason": None,
                "provenance": provenance,
            }
        )

    parsed_count = sum(row["status"] == "parsed" for row in records)
    failed_count = len(records) - parsed_count
    reconciliation = {
        "raw_listing_rows": len(raw_rows),
        "raw_unique_listing_ids": len(raw_by_id),
        "quality_listing_rows": len(quality_listing_rows),
        "quality_listing_unique_ids": len(quality_by_id),
        "checkpoint_record_rows": len(checkpoint_rows),
        "checkpoint_record_unique_ids": len(checkpoint_ids),
        "checkpoint_parser_success_id_entries": len(
            checkpoint.get("global_parser_success_ids", [])
        ),
        "checkpoint_parser_success_unique_ids": len(checkpoint_success_ids),
        "quality_observation_rows": len(observation_rows),
        "quality_observation_unique_listing_ids": len(observation_ids),
        "detail_attempt_rows": len(attempt_rows),
        "detail_attempt_unique_listing_ids": len(
            _ids(attempt_rows, "checkpoint.json detail_attempts")
        ),
        "detail_attempt_exact_matches": len(attempt_matched_ids),
        "detail_attempt_metadata_missing": len(raw_by_id) - len(attempt_matched_ids),
        "acquisition_timestamp_recorded": acquisition_timestamp_count,
        "acquisition_timestamp_missing": len(raw_by_id) - acquisition_timestamp_count,
        "acquisition_timestamp_checkpoint_recovered": (
            acquisition_timestamp_checkpoint_recovered
        ),
        "acquisition_timestamp_sources": dict(sorted(acquisition_sources.items())),
    }
    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "revision_id": f"{snapshot_id}__{parser.version}",
        "snapshot_id": snapshot_id,
        "parser_version": parser.version,
        "network_used": False,
        "provenance": {
            "snapshot_path": _relative_path(frozen_dir, root),
            "snapshot_files": frozen_hashes,
            "quality_report_declared_source_sha256": report.get("input_sha256", {}),
            "acquisition_timestamp_policy": (
                "Use per-listing crawl_time, acquired_at_utc, or fetched_at_utc "
                "from raw or an exact URL/path checkpoint row; never infer from "
                "batch timestamps, file mtimes, or replay time."
            ),
        },
        "reconciliation": reconciliation,
        "coverage": {
            "requested_listings": len(raw_by_id),
            "revision_rows": len(records),
            "parsed": parsed_count,
            "parse_failed": failed_count,
            "field_non_null_counts": dict(sorted(field_coverage.items())),
            "parser_warning_counts": dict(sorted(parser_warnings.items())),
            "parse_failure_counts": dict(sorted(failure_reasons.items())),
            "multi_unit_classification_counts": dict(sorted(semantic_counts.items())),
        },
        "records": records,
    }
    _write_json_atomic(target, artifact)
    return artifact


def _stable_json(path: Path) -> tuple[Any, str]:
    body = _stable_bytes(path)
    try:
        value = json.loads(body)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid frozen JSON: {path}") from error
    return value, hashlib.sha256(body).hexdigest()


def _stable_bytes(path: Path) -> bytes:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"Frozen input is not a file: {path}")
    first = resolved.read_bytes()
    second = resolved.read_bytes()
    if hashlib.sha256(first).digest() != hashlib.sha256(second).digest():
        raise RuntimeError(f"Frozen input changed during read: {path}")
    return first


def _records(value: Any, name: str, *, key: str = "records") -> list[dict[str, Any]]:
    if not isinstance(value, dict) or not isinstance(value.get(key), list):
        raise ValueError(f"{name} must contain a {key} list")
    rows = value[key]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{name} contains a non-object row")
    return rows


def _unique_rows(rows: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        listing_id = _listing_id(row.get("listing_id"), source)
        if listing_id in result:
            raise ValueError(f"{source} contains duplicate listing ID {listing_id}")
        result[listing_id] = row
    return result


def _ids(rows: list[dict[str, Any]], source: str) -> set[str]:
    return {_listing_id(row.get("listing_id"), source) for row in rows}


def _id_list(values: Any, source: str) -> set[str]:
    if not isinstance(values, list):
        raise ValueError(f"{source} must be a list")
    return {_listing_id(value, source) for value in values}


def _listing_id(value: Any, source: str) -> str:
    listing_id = str(value) if value is not None else ""
    if not listing_id.isdigit():
        raise ValueError(f"{source} contains a missing or invalid listing ID")
    return listing_id


def _row_index(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        result.setdefault(
            _listing_id(row.get("listing_id"), "checkpoint records"), []
        ).append(row)
    return result


def _attempt_index(rows: list[Any]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("checkpoint detail_attempts contains a non-object row")
        listing_id = _listing_id(row.get("listing_id"), "checkpoint detail_attempts")
        result.setdefault(listing_id, []).append(row)
    return result


def _validate_report_counts(
    report: dict[str, Any],
    raw_rows: list[dict[str, Any]],
    quality_rows: list[dict[str, Any]],
    observation_rows: list[dict[str, Any]],
) -> None:
    expected = {
        "listing_rows": len(raw_rows),
        "observation_rows": len(observation_rows),
    }
    for key, actual in expected.items():
        if report.get(key) != actual:
            raise ValueError(f"report.json {key} disagrees with frozen records")
    if len(quality_rows) != len(raw_rows):
        raise ValueError("quality listing denominator disagrees with raw listings")
    source_hashes = report.get("input_sha256")
    if not isinstance(source_hashes, dict) or not all(
        isinstance(source_hashes.get(name), str)
        and re.fullmatch(r"[0-9a-f]{64}", source_hashes[name])
        for name in ("raw", "checkpoint")
    ):
        raise ValueError("report.json must carry raw and checkpoint SHA256 hashes")


def _validate_listing_url(url: str, listing_id: str) -> None:
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or (parsed.hostname or "").lower()
        not in {"batdongsan.com.vn", "www.batdongsan.com.vn"}
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(f"Listing {listing_id} has a non-Batdongsan source URL")
    match = _LISTING_ID_RE.search(parsed.path)
    if match is None or match.group("id") != listing_id:
        raise ValueError(f"Listing {listing_id} disagrees with its source URL")


def _acquisition_time(
    raw: dict[str, Any],
    checkpoint_rows: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    candidates = [(raw, "raw")]
    candidates.extend((row, "checkpoint.records") for row in checkpoint_rows)
    candidates.extend((attempt, "checkpoint.detail_attempts") for attempt in attempts)
    found: list[tuple[datetime, str]] = []
    for source, source_name in candidates:
        for field in _ACQUISITION_TIME_FIELDS:
            value = source.get(field)
            if value is None:
                continue
            if not isinstance(value, str):
                raise ValueError(f"Acquisition timestamp {field} must be a string")
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError(f"Invalid acquisition timestamp in {field}") from error
            if parsed.tzinfo is None:
                raise ValueError(f"Acquisition timestamp {field} needs a timezone")
            found.append((parsed.astimezone(UTC), f"{source_name}.{field}"))
    if not found:
        return None, None
    if len({timestamp for timestamp, _ in found}) > 1:
        raise ValueError(
            "Conflicting per-listing acquisition timestamps in frozen inputs"
        )
    timestamp, source = found[0]
    return timestamp.isoformat(), source


def _has_acquisition_time(source: dict[str, Any]) -> bool:
    return any(source.get(field) is not None for field in _ACQUISITION_TIME_FIELDS)


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"Path must be under project_root: {path}") from error


def _guard_output_path(path: Path, root: Path, frozen_dir: Path) -> None:
    if path.suffix.lower() != ".json":
        raise ValueError("Revision output must be a JSON file")
    protected = (frozen_dir, root / "data" / "raw")
    if any(path.is_relative_to(item.resolve(strict=False)) for item in protected):
        raise ValueError("Revision output cannot be written inside raw/frozen inputs")


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    normalized = json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Refusing to overwrite non-revision artifact: {path}"
            ) from error
        if (
            not isinstance(existing, dict)
            or existing.get("schema_version") != SCHEMA_VERSION
        ):
            raise ValueError(f"Refusing to overwrite unrelated artifact: {path}")
        if existing == normalized:
            return
        if existing.get("revision_id") != normalized.get("revision_id"):
            raise ValueError(f"Refusing to overwrite another revision: {path}")
        raise ValueError(
            "Refusing to replace immutable revision with changed "
            f"inputs or output: {path}"
        )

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
            json.dump(normalized, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
