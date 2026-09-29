"""Offline quality audit for the persisted 2,849-listing Batdongsan snapshot."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from avm.parsing.batdongsan import BatdongsanDetailParser  # noqa: E402

CHECKPOINT = ROOT / "data/quality/batdongsan_full_current_snapshot_checkpoint.json"
RAW = ROOT / "data/raw/batdongsan_full_current_snapshot.json"
LISTING_LAYER = (
    ROOT / "data/processed/batdongsan_full_current_snapshot_listing_layer.json"
)
OBSERVATIONS = (
    ROOT / "data/processed/batdongsan_full_current_snapshot_observations.json"
)
REPORT = ROOT / "data/quality/batdongsan_quality_audit_2849.json"
MANIFEST = ROOT / "data/quality/batdongsan_quality_audit_2849_manifest.json"

EXPECTED_DENOMINATOR = 2_849
PARSER_FIELDS = (
    "parser_version",
    "listing_id",
    "url",
    "title",
    "asking_price_vnd",
    "price_text",
    "area_m2",
    "bedrooms",
    "bathrooms",
    "project",
    "district",
    "ward",
    "full_location",
    "floor",
    "building_tower",
    "legal_status",
    "furniture",
    "house_orientation",
    "balcony_orientation",
    "description",
    "posting_date",
    "latitude",
    "longitude",
    "multi_unit_listing",
    "multi_unit_evidence",
    "parser_warnings",
    "source_fields",
)
FIELD_MAP = {
    "title": "title",
    "price": "asking_price_vnd",
    "area": "area_m2",
    "bedrooms": "bedrooms",
    "bathrooms": "bathrooms",
    "project": "project",
    "district": "district",
    "ward": "ward",
    "floor": "floor",
    "building_tower": "building_tower",
    "legal": "legal_status",
    "furniture": "furniture",
    "house_orientation": "house_orientation",
    "balcony_orientation": "balcony_orientation",
    "description": "description",
    "posting_date": "posting_date",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _present(value: Any) -> bool:
    return value is not None and value != ""


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _parser_record(
    record: dict[str, Any], parser: BatdongsanDetailParser
) -> dict[str, Any]:
    path = ROOT / str(record["_snapshot_path"])
    return _jsonable(asdict(parser.parse(path.read_bytes(), url=record["url"])))


def _replay_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    parser = BatdongsanDetailParser()
    failures: list[dict[str, str]] = []
    mismatches: list[dict[str, Any]] = []
    warning_reasons: Counter[str] = Counter()
    replay_success = 0
    for record in records:
        for warning in record.get("parser_warnings") or []:
            warning_reasons[str(warning)] += 1
        try:
            actual = _parser_record(record, parser)
        except Exception as error:  # pragma: no cover - exercised by real artifacts
            failures.append(
                {
                    "listing_id": str(record.get("listing_id")),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            continue
        expected = {field: _jsonable(record.get(field)) for field in PARSER_FIELDS}
        differing = {
            field: {"stored": expected[field], "replayed": actual.get(field)}
            for field in PARSER_FIELDS
            if expected[field] != actual.get(field)
        }
        if differing:
            mismatches.append(
                {"listing_id": str(record.get("listing_id")), "fields": differing}
            )
        else:
            replay_success += 1
    return {
        "attempted": len(records),
        "deterministic_success": replay_success,
        "deterministic_failures": len(failures),
        "semantic_mismatches": len(mismatches),
        "fatal_failures": failures,
        "mismatch_examples": mismatches[:20],
        "warning_counts": dict(warning_reasons.most_common()),
    }


def _field_completeness(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for output_name, input_name in FIELD_MAP.items():
        count = sum(_present(row.get(input_name)) for row in records)
        result[output_name] = {
            "present": count,
            "total": len(records),
            "percentage": round(100 * count / len(records), 2),
            "source_field": input_name,
        }
    coordinate_count = sum(
        _present(row.get("latitude")) and _present(row.get("longitude"))
        for row in records
    )
    result["coordinates"] = {
        "present": coordinate_count,
        "total": len(records),
        "percentage": round(100 * coordinate_count / len(records), 2),
        "source_fields": ["latitude", "longitude"],
    }
    return result


def _price_target(observations: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    reasons: Counter[str] = Counter()
    for row in observations:
        value = row.get("price_vnd")
        eligibility = str(row.get("eligibility") or "").lower()
        if value is None:
            label = "missing"
            reasons["no numeric total price"] += 1
        elif not isinstance(value, (int, float)) or value <= 0:
            label = "unusable"
            reasons["non-positive or non-numeric price"] += 1
        elif eligibility == "clean":
            label = "usable"
        else:
            label = "questionable"
            reasons[f"{eligibility or 'unknown'} eligibility"] += 1
        counts[label] += 1
    return {
        "counts": dict(counts),
        "denominator": len(observations),
        "definitions": {
            "usable": "positive numeric total asking price on clean observation",
            "questionable": "positive numeric price on proxy/quarantine observation",
            "unusable": "non-numeric or non-positive price",
            "missing": "price_vnd is null",
        },
        "reason_counts": dict(reasons.most_common()),
    }


def main() -> None:
    checkpoint = _load(CHECKPOINT)
    raw = _load(RAW)
    listing_layer = _load(LISTING_LAYER)
    observation_layer = _load(OBSERVATIONS)
    records = list(raw["records"])
    listings = list(listing_layer["records"])
    observations = list(observation_layer["records"])
    if len(records) != EXPECTED_DENOMINATOR:
        raise RuntimeError(
            f"Expected exactly {EXPECTED_DENOMINATOR} raw listings, got {len(records)}"
        )
    if len(listings) != EXPECTED_DENOMINATOR:
        raise RuntimeError(
            f"Listing-layer denominator mismatch: {len(listings)}"
        )

    replay = _replay_audit(records)
    warnings = Counter()
    for row in records:
        warnings.update(str(item) for item in (row.get("parser_warnings") or []))
    semantics = Counter(
        str(row.get("listing_semantics") or "uncertain") for row in listings
    )
    observation_sources = Counter(
        str(row.get("observation_type") or "unknown") for row in observations
    )
    listing_eligibility = Counter(
        str(row.get("avm_eligibility") or "unknown").lower() for row in listings
    )
    observation_eligibility = Counter(
        str(row.get("eligibility") or "unknown").lower() for row in observations
    )
    multi_unit = Counter(
        "true"
        if row.get("multi_unit_listing") is True
        else "false"
        if row.get("multi_unit_listing") is False
        else "uncertain"
        for row in records
    )
    evidence = Counter()
    for row in records:
        evidence.update(str(item) for item in (row.get("multi_unit_evidence") or []))
    fatal_reasons = Counter(item["error_type"] for item in replay["fatal_failures"])

    generated_at = datetime.now(UTC).isoformat()
    input_files = [CHECKPOINT, RAW, LISTING_LAYER, OBSERVATIONS]
    manifest = {
        "manifest_version": "batdongsan-quality-audit-manifest-v1",
        "generated_at_utc": generated_at,
        "denominator": EXPECTED_DENOMINATOR,
        "source_listing_ids": len({str(row["listing_id"]) for row in records}),
        "input_snapshot": str(RAW.relative_to(ROOT)),
        "input_checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "input_artifacts": [str(path.relative_to(ROOT)) for path in input_files],
        "input_sha256": {
            str(path.relative_to(ROOT)): _sha256(path) for path in input_files
        },
        "parser_version": BatdongsanDetailParser.version,
        "listing_layer_schema": listing_layer.get("schema_version"),
        "observation_layer_schema": observation_layer.get("schema_version"),
        "fixed_at_start": True,
        "network_used": False,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report = {
        "schema_version": "batdongsan-quality-audit-2849-v1",
        "generated_at_utc": generated_at,
        "input_manifest": str(MANIFEST.relative_to(ROOT)),
        "input_snapshot": str(RAW.relative_to(ROOT)),
        "input_checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "parser_version": BatdongsanDetailParser.version,
        "denominator": {
            "listing_rows": len(records),
            "listing_layer_rows": len(listings),
            "observation_rows": len(observations),
            "definition": (
                "one raw/parsed listing row per source listing ID at audit start"
            ),
            "fixed_expected_listing_count": EXPECTED_DENOMINATOR,
        },
        "checkpoint_state": {
            "run_id": checkpoint.get("run_id"),
            "phase": checkpoint.get("current_phase"),
            "partition": checkpoint.get("current_partition"),
            "page": checkpoint.get("current_page"),
            "stop_reason": checkpoint.get("stop_reason"),
            "discovered_ids": len(checkpoint.get("global_discovered_listing_ids", [])),
            "attempted_ids": len(checkpoint.get("global_detail_attempted_ids", [])),
            "parsed_ids": len(checkpoint.get("global_parser_success_ids", [])),
            "snapshots": len(checkpoint.get("global_snapshots", [])),
        },
        "field_completeness": _field_completeness(records),
        "parser_quality": {
            "stored_warning_occurrences": sum(warnings.values()),
            "stored_warning_listing_count": sum(
                bool(row.get("parser_warnings")) for row in records
            ),
            "warning_counts": dict(warnings.most_common()),
            "fatal_replay_failures": replay["deterministic_failures"],
            "fatal_failure_reasons": dict(fatal_reasons),
            "deterministic_replay": replay,
        },
        "listing_semantics": {
            "denominator": len(listings),
            "counts": dict(semantics),
        },
        "observation_source": {
            "denominator": len(observations),
            "counts": dict(observation_sources),
        },
        "eligibility": {
            "listing_layer_denominator": len(listings),
            "listing_layer_counts": dict(listing_eligibility),
            "observation_layer_denominator": len(observations),
            "observation_layer_counts": dict(observation_eligibility),
        },
        "price_target": _price_target(observations),
        "multi_unit": {
            "denominator": len(records),
            "classification_counts": dict(multi_unit),
            "evidence_counts": dict(evidence.most_common()),
        },
        "artifacts": {
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "report": str(REPORT.relative_to(ROOT)),
            "raw": str(RAW.relative_to(ROOT)),
            "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "listing_layer": str(LISTING_LAYER.relative_to(ROOT)),
            "observation_layer": str(OBSERVATIONS.relative_to(ROOT)),
        },
        "limitations": [
            "No network access was used.",
            "The report audits persisted records and does not reinterpret raw values.",
            (
                "Price target labels use observation eligibility; they do not claim "
                "transaction value."
            ),
            "No crawler, raw snapshot, or parser code was modified by this audit.",
        ],
    }
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(REPORT.relative_to(ROOT)),
                "manifest": str(MANIFEST.relative_to(ROOT)),
                "denominator": EXPECTED_DENOMINATOR,
                "replay_success": replay["deterministic_success"],
                "replay_failures": replay["deterministic_failures"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
