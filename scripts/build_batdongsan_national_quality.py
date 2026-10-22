"""Freeze current crawler output and audit all downloaded listings offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import build_batdongsan_quality_audit as quality

from avm.parsing.batdongsan import PARSER_VERSION, BatdongsanDetailRecord
from avm.parsing.listing_replay import SCHEMA_VERSION as LISTING_REVISION_SCHEMA

ROOT = Path(__file__).resolve().parents[1]
QUALITY_RULE_VERSION = "batdongsan-national-quality-v20"
_LISTING_REVISION_ROW_FIELDS = {field.name for field in fields(BatdongsanDetailRecord)}


def _quality_version(
    raw_sha256: str,
    checkpoint_sha256: str,
    listing_revision_sha256: str | None = None,
    semantic_classification_sha256: str | None = None,
) -> str:
    version_input = (
        raw_sha256
        + checkpoint_sha256
        + QUALITY_RULE_VERSION
        + quality.NORMALIZER_VERSION
    )
    if listing_revision_sha256 is not None:
        version_input += listing_revision_sha256
    if semantic_classification_sha256 is not None:
        version_input += semantic_classification_sha256
    return hashlib.sha256(version_input.encode("ascii")).hexdigest()[:12]


def _stable(path: Path) -> tuple[dict, str]:
    first = path.read_bytes()
    second = path.read_bytes()
    digest = hashlib.sha256(first).hexdigest()
    if digest != hashlib.sha256(second).hexdigest():
        raise RuntimeError(f"Crawler artifact changed during read: {path}")
    return json.loads(first), digest


def _write(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _stable_file_sha256(path: Path) -> str:
    first = path.read_bytes()
    second = path.read_bytes()
    digest = hashlib.sha256(first).hexdigest()
    if digest != hashlib.sha256(second).hexdigest():
        raise RuntimeError(f"Frozen artifact changed during read: {path}")
    return digest


def _listing_revision_records(
    revision: dict[str, Any],
    *,
    revision_sha256: str,
    raw_sha256: str,
    checkpoint_sha256: str,
    records: list[dict[str, Any]],
    project_root: Path = ROOT,
) -> dict[str, dict[str, Any]]:
    """Validate revision provenance and return its parsed records by listing ID."""

    if revision.get("schema_version") != LISTING_REVISION_SCHEMA:
        raise ValueError("Listing revision schema_version is unsupported")
    snapshot_id = revision.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not re.fullmatch(
        r"snapshot-[0-9a-f]{12,}", snapshot_id
    ):
        raise ValueError("Listing revision has invalid snapshot_id")
    if revision.get("parser_version") != PARSER_VERSION:
        raise ValueError(
            f"Listing revision parser_version must be {PARSER_VERSION}"
        )
    expected_revision_id = f"{snapshot_id}__{PARSER_VERSION}"
    if revision.get("revision_id") != expected_revision_id:
        raise ValueError("Listing revision revision_id disagrees with snapshot/parser")

    root = project_root.resolve(strict=True)
    provenance = revision.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Listing revision provenance must be an object")
    snapshot_relative = provenance.get("snapshot_path")
    expected_relative = Path("data/quality/national_quality") / snapshot_id
    if snapshot_relative != expected_relative.as_posix():
        raise ValueError("Listing revision provenance targets a different snapshot")
    frozen_dir = (root / snapshot_relative).resolve(strict=True)
    if not frozen_dir.is_relative_to(root):
        raise ValueError("Listing revision snapshot path must stay under project_root")

    declared_source_hashes = provenance.get(
        "quality_report_declared_source_sha256"
    )
    if not isinstance(declared_source_hashes, dict):
        raise ValueError("Listing revision lacks declared source SHA256 hashes")
    frozen_report_path = frozen_dir / "report.json"
    frozen_report, _ = _stable(frozen_report_path)
    report_hashes = frozen_report.get("input_sha256")
    if declared_source_hashes != report_hashes:
        raise ValueError(
            "Listing revision source hashes disagree with frozen report declaration"
        )

    snapshot_files = provenance.get("snapshot_files")
    if not isinstance(snapshot_files, dict):
        raise ValueError("Listing revision lacks frozen snapshot file hashes")
    frozen_file_hashes: dict[str, str] = {}
    for name in (
        "raw.json",
        "checkpoint.json",
        "quality_listing.json",
        "quality_observation.json",
        "report.json",
    ):
        entry = snapshot_files.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"Listing revision lacks frozen hash for {name}")
        expected_path = (expected_relative / name).as_posix()
        if entry.get("path") != expected_path:
            raise ValueError(f"Listing revision frozen path disagrees for {name}")
        expected_hash = entry.get("sha256")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError(f"Listing revision has invalid SHA256 for {name}")
        frozen_file_path = (root / expected_path).resolve(strict=True)
        if not frozen_file_path.is_relative_to(root):
            raise ValueError("Listing revision frozen file path leaves project_root")
        actual_hash = _stable_file_sha256(frozen_file_path)
        if actual_hash != expected_hash:
            raise ValueError(f"Frozen snapshot {name} changed since listing replay")
        frozen_file_hashes[name] = actual_hash
    if raw_sha256 != frozen_file_hashes["raw.json"]:
        raise ValueError("--raw does not match the listing revision frozen raw.json")
    if checkpoint_sha256 != frozen_file_hashes["checkpoint.json"]:
        raise ValueError(
            "--checkpoint does not match the listing revision frozen checkpoint.json"
        )

    coverage = revision.get("coverage")
    revision_rows = revision.get("records")
    if not isinstance(coverage, dict) or not isinstance(revision_rows, list):
        raise ValueError("Listing revision must contain coverage and records")
    expected_ids = {str(row["listing_id"]) for row in records}
    if len(expected_ids) != len(records):
        raise ValueError("Quality input contains duplicate listing IDs")
    if coverage.get("requested_listings") != len(expected_ids):
        raise ValueError(
            "Listing revision requested listing count disagrees with input"
        )
    if coverage.get("revision_rows") != len(revision_rows):
        raise ValueError("Listing revision row count disagrees with coverage")
    if coverage.get("parse_failed") != 0:
        raise ValueError("Listing revision contains parse_failed rows")
    if coverage.get("parsed") != len(revision_rows):
        raise ValueError("Listing revision parsed count disagrees with coverage")
    if len(revision_rows) != len(expected_ids):
        raise ValueError("Listing revision row count disagrees with quality input")

    raw_by_id = {str(row["listing_id"]): row for row in records}
    result: dict[str, dict[str, Any]] = {}
    for row in revision_rows:
        if not isinstance(row, dict):
            raise ValueError("Listing revision contains a non-object row")
        listing_id = str(row.get("listing_id") or "")
        if not listing_id or listing_id in result:
            raise ValueError("Listing revision contains a missing or duplicate ID")
        if row.get("status") != "parsed":
            if row.get("status") == "parse_failed":
                raise ValueError(f"Listing revision parse_failed for ID {listing_id}")
            raise ValueError(
                f"Listing revision has unsupported status for ID {listing_id}"
            )
        parsed = row.get("record")
        source_provenance = row.get("provenance")
        if not isinstance(parsed, dict) or not isinstance(source_provenance, dict):
            raise ValueError(f"Listing revision row {listing_id} is incomplete")
        if str(parsed.get("listing_id")) != listing_id:
            raise ValueError(f"Listing revision record ID disagrees for {listing_id}")
        if parsed.get("parser_version") != PARSER_VERSION:
            raise ValueError(
                f"Listing revision record parser version disagrees for {listing_id}"
            )
        original = raw_by_id.get(listing_id)
        if original is None:
            raise ValueError(f"Listing revision contains an unknown ID {listing_id}")
        source_path = str(original.get("_snapshot_path") or "").replace("\\", "/")
        if source_provenance.get("snapshot_id") != snapshot_id:
            raise ValueError(
                f"Listing revision source snapshot disagrees for {listing_id}"
            )
        if source_provenance.get("snapshot_path") != source_path:
            raise ValueError(f"Listing revision source path disagrees for {listing_id}")
        html_path = (root / source_path).resolve(strict=True)
        if not html_path.is_relative_to(root) or html_path.suffix.lower() != ".html":
            raise ValueError(f"Listing revision HTML path is invalid for {listing_id}")
        expected_html_hash = source_provenance.get("snapshot_sha256")
        if (
            not isinstance(expected_html_hash, str)
            or _stable_file_sha256(html_path) != expected_html_hash
        ):
            raise ValueError(f"Listing revision HTML hash disagrees for {listing_id}")
        result[listing_id] = {
            "record": parsed,
            "provenance": source_provenance,
            "revision_id": expected_revision_id,
            "revision_sha256": revision_sha256,
            "parser_version": PARSER_VERSION,
        }
    if set(result) != expected_ids:
        missing = sorted(expected_ids - set(result))[:5]
        extra = sorted(set(result) - expected_ids)[:5]
        raise ValueError(
            "Listing revision IDs disagree with quality input; "
            f"missing={missing}, extra={extra}"
        )
    return result


def _merge_listing_revision(
    records: list[dict[str, Any]],
    revision_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    merged_records: list[dict[str, Any]] = []
    for raw in records:
        listing_id = str(raw["listing_id"])
        revision = revision_by_id[listing_id]
        source_provenance = revision["provenance"]
        merged = {
            key: value
            for key, value in raw.items()
            if key not in _LISTING_REVISION_ROW_FIELDS
        }
        merged.update(revision["record"])
        # These two values describe the frozen acquisition evidence, not a replay.
        merged["_snapshot_path"] = raw.get("_snapshot_path")
        if "crawl_time" in raw:
            merged["crawl_time"] = raw["crawl_time"]
        merged["_listing_revision_provenance"] = {
            "revision_id": revision["revision_id"],
            "revision_sha256": revision["revision_sha256"],
            "parser_version": revision["parser_version"],
            "snapshot_id": source_provenance.get("snapshot_id"),
            "snapshot_path": source_provenance.get("snapshot_path"),
            "snapshot_sha256": source_provenance.get("snapshot_sha256"),
            "acquired_at_utc": source_provenance.get("acquired_at_utc"),
            "acquisition_timestamp_source": source_provenance.get(
                "acquisition_timestamp_source"
            ),
            "acquisition_timestamp_status": source_provenance.get(
                "acquisition_timestamp_status"
            ),
        }
        merged_records.append(merged)
    return merged_records


def _validate_existing_output(
    output: Path,
    *,
    input_sha256: dict[str, str],
    listing_revision_sha256: str | None,
    expected_listings: int,
    expected_observations: int,
) -> dict[str, Any]:
    """Fail closed before reusing a partial or mismatched version directory."""

    required_files = (
        "raw.json",
        "raw_revision_history.json",
        "checkpoint.json",
        "quality_listing.json",
        "quality_observation.json",
        "report.json",
    )
    missing_files = [name for name in required_files if not (output / name).is_file()]
    if missing_files:
        raise RuntimeError(
            f"Incomplete quality output exists at {output}; missing={missing_files}"
        )
    try:
        raw, _ = _stable(output / "raw.json")
        history, _ = _stable(output / "raw_revision_history.json")
        checkpoint, _ = _stable(output / "checkpoint.json")
        listing, _ = _stable(output / "quality_listing.json")
        observations, _ = _stable(output / "quality_observation.json")
        report, _ = _stable(output / "report.json")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Existing quality output is invalid at {output}") from error

    if not all(
        isinstance(value, dict)
        for value in (raw, history, checkpoint, listing, observations, report)
    ):
        raise RuntimeError(f"Existing quality output is invalid at {output}")
    if report.get("quality_rule_version") != QUALITY_RULE_VERSION:
        raise RuntimeError(f"Existing quality output has a different rule at {output}")
    if report.get("input_sha256") != input_sha256:
        raise RuntimeError(
            f"Existing quality output has different input hashes at {output}"
        )
    revision = report.get("listing_revision")
    if listing_revision_sha256 is None:
        if revision is not None:
            raise RuntimeError(
                f"Existing quality output includes a listing revision at {output}"
            )
    elif (
        not isinstance(revision, dict)
        or revision.get("sha256") != listing_revision_sha256
        or revision.get("parser_version") != PARSER_VERSION
        or revision.get("parsed_rows") != expected_listings
    ):
        raise RuntimeError(
            f"Existing quality output has a different listing revision at {output}"
        )

    raw_rows = raw.get("records")
    history_rows = history.get("records")
    checkpoint_rows = checkpoint.get("records")
    listing_rows = listing.get("records")
    observation_rows = observations.get("records")
    if not all(
        isinstance(rows, list)
        for rows in (
            raw_rows,
            history_rows,
            checkpoint_rows,
            listing_rows,
            observation_rows,
        )
    ):
        raise RuntimeError(f"Existing quality output lacks record lists at {output}")
    if (
        report.get("listing_rows") != expected_listings
        or len(raw_rows) != expected_listings
        or len(listing_rows) != expected_listings
        or report.get("raw_revision_rows") != len(history_rows)
        or report.get("observation_rows") != expected_observations
        or len(observation_rows) != expected_observations
    ):
        raise RuntimeError(f"Existing quality output row counts disagree at {output}")
    if any(not isinstance(row, dict) for row in raw_rows + listing_rows):
        raise RuntimeError(
            f"Existing quality output has invalid listing rows at {output}"
        )
    raw_ids = [str(row.get("listing_id") or "") for row in raw_rows]
    listing_ids = [str(row.get("listing_id") or "") for row in listing_rows]
    if (
        any(not listing_id for listing_id in raw_ids + listing_ids)
        or len(set(raw_ids)) != expected_listings
        or set(raw_ids) != set(listing_ids)
    ):
        raise RuntimeError(f"Existing quality output listing IDs disagree at {output}")
    raw_id_set = set(raw_ids)
    if any(
        not isinstance(row, dict)
        or str(row.get("listing_id") or "") not in raw_id_set
        for row in observation_rows
    ):
        raise RuntimeError(
            f"Existing quality output observation IDs disagree at {output}"
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "data/raw/batdongsan_full_current_snapshot.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "data/quality/batdongsan_full_current_snapshot_checkpoint.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/quality/national_quality",
    )
    parser.add_argument(
        "--listing-revision",
        type=Path,
        help=(
            "Versioned offline listing replay; replaces all parsed fields "
            "fail-closed."
        ),
    )
    parser.add_argument(
        "--semantic-classification",
        type=Path,
        help="Reviewed listing semantics; missing fields remain downstream gates.",
    )
    args = parser.parse_args()
    raw, raw_hash = _stable(args.raw)
    checkpoint, checkpoint_hash = _stable(args.checkpoint)
    raw_records = raw.get("records")
    checkpoint_records = checkpoint.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError("Raw artifact has no records")
    if not isinstance(checkpoint_records, list):
        raise ValueError("Checkpoint has no parsed records")
    checkpoint_ids = {str(row["listing_id"]) for row in checkpoint_records}
    success_ids = set(map(str, checkpoint.get("global_parser_success_ids", [])))
    if checkpoint_ids != success_ids:
        raise ValueError("Checkpoint parsed records disagree with parser success IDs")
    if args.listing_revision is not None:
        # The replay is pinned to the cfe frozen raw rows, including their
        # original crawl_time and HTML snapshot path.
        all_records = raw_records
        source_records = "raw_frozen_snapshot"
    elif len(checkpoint_records) >= len(raw_records):
        all_records = checkpoint_records
        source_records = "checkpoint_records"
    else:
        all_records = raw_records
        source_records = "raw_aggregate"
    latest_by_id: dict[str, dict] = {}
    for row in all_records:
        listing_id = str(row["listing_id"])
        previous = latest_by_id.get(listing_id)
        if previous is None:
            latest_by_id[listing_id] = row
            continue

        def snapshot_mtime(item: dict) -> float:
            path = ROOT / str(item.get("_snapshot_path") or "").replace("\\", "/")
            return path.stat().st_mtime if path.is_file() else 0.0

        if snapshot_mtime(row) >= snapshot_mtime(previous):
            latest_by_id[listing_id] = row
    records = list(latest_by_id.values())
    listing_revision_hash: str | None = None
    listing_revision_id: str | None = None
    if args.listing_revision is not None:
        revision, listing_revision_hash = _stable(args.listing_revision)
        revision_by_id = _listing_revision_records(
            revision,
            revision_sha256=listing_revision_hash,
            raw_sha256=raw_hash,
            checkpoint_sha256=checkpoint_hash,
            records=records,
        )
        records = _merge_listing_revision(records, revision_by_id)
        listing_revision_id = str(revision["revision_id"])
    ids = [str(row["listing_id"]) for row in records]
    city_by_id = quality._city_by_listing_id(checkpoint)
    missing_city = set(ids) - city_by_id.keys()
    if missing_city:
        raise ValueError(f"Missing city partition for {sorted(missing_city)[:5]}")
    counts, dimensions = quality._coordinate_duplicate_metadata(records, city_by_id)
    default_pairs = quality._default_coordinate_pairs(counts, dimensions)
    default_coordinate = (
        max(default_pairs, key=lambda pair: counts[pair])
        if default_pairs
        else (0.0, 0.0)
    )
    semantic_classification_hash: str | None = None
    semantic_decisions: dict[str, dict[str, Any]] = {}
    if args.semantic_classification is not None:
        semantic_payload, semantic_classification_hash = _stable(
            args.semantic_classification
        )
        semantic_records = semantic_payload.get("records")
        if not isinstance(semantic_records, list):
            raise ValueError("Semantic classification artifact has no records")
        for decision in semantic_records:
            listing_id = str(decision.get("listing_id") or "")
            if not listing_id or listing_id in semantic_decisions:
                raise ValueError(
                    f"Invalid or duplicate semantic decision ID: {listing_id}"
                )
            semantic_decisions[listing_id] = decision
        unknown_decisions = semantic_decisions.keys() - set(ids)
        if unknown_decisions:
            raise ValueError(
                "Semantic decisions reference unknown listing IDs: "
                f"{sorted(unknown_decisions)[:5]}"
            )
    normalizer = quality._load_normalizer()
    listing_rows, observation_rows = quality._build_two_layer(
        records, normalizer, semantic_decisions
    )
    listing_quality, observation_quality = quality._build_quality_layers(
        records,
        listing_rows,
        observation_rows,
        city_by_id,
        counts,
        default_pairs,
        default_coordinate,
    )
    if len(listing_quality) != len(records):
        raise RuntimeError("Listing quality denominator mismatch")
    version = _quality_version(
        raw_hash,
        checkpoint_hash,
        listing_revision_hash,
        semantic_classification_hash,
    )
    output = args.output_dir / f"snapshot-{version}"
    input_sha256 = {
        "raw": raw_hash,
        "checkpoint": checkpoint_hash,
        **(
            {"listing_revision": listing_revision_hash}
            if listing_revision_hash is not None
            else {}
        ),
        **(
            {"semantic_classification": semantic_classification_hash}
            if semantic_classification_hash is not None
            else {}
        ),
    }
    if output.exists():
        report = _validate_existing_output(
            output,
            input_sha256=input_sha256,
            listing_revision_sha256=listing_revision_hash,
            expected_listings=len(records),
            expected_observations=len(observation_quality),
        )
        print(json.dumps({"output": str(output), **report}, ensure_ascii=True))
        return 0
    cities = sorted(set(city_by_id.values()))
    report = {
        "schema_version": QUALITY_RULE_VERSION,
        "quality_rule_version": QUALITY_RULE_VERSION,
        "normalizer_version": normalizer.NORMALIZER_VERSION,
        "semantic_classification": (
            {
                "path": str(args.semantic_classification),
                "sha256": semantic_classification_hash,
                "records": len(semantic_decisions),
            }
            if args.semantic_classification is not None
            else None
        ),
        "source_records": source_records,
        "raw_aggregate_rows": len(raw_records),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "listing_rows": len(records),
        "raw_revision_rows": len(all_records),
        "repeated_listing_ids": len(all_records) - len(records),
        "observation_rows": len(observation_quality),
        "coordinate_quality_counts": dict(
            Counter(row["coordinate_quality"] for row in observation_quality)
        ),
        "coordinate_quarantine_reason_counts": dict(
            Counter(
                row["coordinate_quarantine_reason"]
                for row in observation_quality
                if row["coordinate_quarantine_reason"] is not None
            )
        ),
        "cities": {
            city: {
                "listings": sum(city_by_id[item] == city for item in ids),
                "eligibility": dict(
                    Counter(
                        row["eligibility"]
                        for row in observation_quality
                        if row["city"] == city
                    )
                ),
                "coordinate_quality": dict(
                    Counter(
                        row["coordinate_quality"]
                        for row in observation_quality
                        if row["city"] == city
                    )
                ),
                "coordinate_quarantine_reason": dict(
                    Counter(
                        row["coordinate_quarantine_reason"]
                        for row in observation_quality
                        if row["city"] == city
                        and row["coordinate_quarantine_reason"] is not None
                    )
                ),
                "target_status": dict(
                    Counter(
                        row["target_status"]
                        for row in observation_quality
                        if row["city"] == city
                    )
                ),
            }
            for city in cities
        },
        "default_coordinate_pairs": [list(pair) for pair in sorted(default_pairs)],
        "field_completeness": quality._field_completeness(records, city_by_id),
        "parser_replay_sample": quality._replay(
            records[:: max(1, len(records) // 50)][:50]
        ),
        "input_sha256": input_sha256,
        "listing_revision": (
            {
                "revision_id": listing_revision_id,
                "parser_version": PARSER_VERSION,
                "sha256": listing_revision_hash,
                "parsed_rows": len(records),
                "source_snapshot_id": revision["snapshot_id"],
            }
            if listing_revision_hash is not None
            else None
        ),
        "network_used": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{output.name}.tmp-", dir=args.output_dir
    ) as temporary:
        staging = Path(temporary)
        _write(staging / "raw.json", {"records": records})
        _write(staging / "raw_revision_history.json", {"records": all_records})
        _write(staging / "checkpoint.json", checkpoint)
        _write(staging / "quality_listing.json", {"records": listing_quality})
        _write(staging / "quality_observation.json", {"records": observation_quality})
        _write(staging / "report.json", report)
        _validate_existing_output(
            staging,
            input_sha256=input_sha256,
            listing_revision_sha256=listing_revision_hash,
            expected_listings=len(records),
            expected_observations=len(observation_quality),
        )
        if output.exists():
            raise RuntimeError(f"Quality output appeared while building: {output}")
        staging.replace(output)
    print(json.dumps({"output": str(output), **report}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
