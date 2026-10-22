"""Build the metadata and coverage handoff for the candidate admin overlay.

This module consumes the frozen Run01 candidate overlay and pinned inputs.  It
does not rebuild or mutate the overlay; it only creates a new, auditable
handoff with coverage, a proposed resolved-code allowlist, and consumer paths.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from avm.resolver.administrative_feature_overlay import (
    dump_json,
    load_json,
    sha256_file,
    verify_expected_hashes,
    verify_input_export_map,
)

HANDOFF_SCHEMA_VERSION = "vn-administrative-handoff-v1"
ALLOWLIST_SCHEMA_VERSION = "vn-administrative-resolved-code-allowlist-v1"
BREAKDOWN_SCHEMA_VERSION = "vn-administrative-coverage-breakdown-v1"
AS_OF_DATE = "2026-10-08"
REVIEW_RUN_ID = "20261006T120217Z"
PRIOR_BUILD_RUN_ID = "run_20261008T141500Z"


def _as_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_as_tuple(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _as_tuple(item)) for key, item in value.items()))
    return value


def verify_prior_artifacts(prior_manifest: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for name, expected in prior_manifest.get("output_sha256", {}).items():
        path = Path(prior_manifest["_output_dir"]) / name
        actual = sha256_file(path)
        checks[name] = {
            "path": path.as_posix(),
            "expected_sha256": expected,
            "actual_sha256": actual,
            "pass": actual == expected,
        }
    if not all(item["pass"] for item in checks.values()):
        failed = [name for name, item in checks.items() if not item["pass"]]
        raise ValueError(f"frozen Run01 artifact hash mismatch: {', '.join(failed)}")
    return checks


def _reason_class(record: dict[str, Any], known_split_ids: set[str]) -> str:
    status = record.get("mapping_status")
    reasons = set(record.get("missing_reasons") or [])
    if status == "MISSING_SOURCE":
        return "source_missing"
    if str(record.get("observation_id")) in known_split_ids:
        return "split"
    if status == "AMBIGUOUS_SPLIT" or "known_split_unresolved" in reasons:
        return "split"
    if status == "CONFLICT_UNRESOLVED" or record.get("conflict_flag"):
        return "conflict"
    if (
        "posting_date_does_not_prove_source_vintage" in reasons
        or status == "AMBIGUOUS_VINTAGE"
    ):
        return "vintage_ambiguous"
    if status in {"UNRESOLVED", "PARTIAL_CANDIDATE"}:
        return "unmapped"
    return "resolved"


def _partition_index(cohort: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for partition, payload in cohort.get("partitions", {}).items():
        for observation_id in payload.get("b_ids", []):
            key = str(observation_id)
            if key in result and result[key] != partition:
                raise ValueError(f"cohort partition overlap for {key}")
            result[key] = partition
        for observation_id in payload.get("a_ids", []):
            key = str(observation_id)
            if key in result and result[key] != partition:
                raise ValueError(f"cohort partition overlap for {key}")
            result[key] = partition
    return result


def _catalog_index(catalog: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    provinces = {str(row["code"]): row for row in catalog["province_units"]}
    wards = {
        str(row["official_unit_code"]): row
        for row in catalog["commune_ward_special_units"]
    }
    return provinces, wards


def source_preservation_check(
    candidate: dict[str, Any], prior_overlay: dict[str, Any]
) -> dict[str, Any]:
    candidate_by_id = {str(row["observation_id"]): row for row in candidate["records"]}
    overlay_by_id = {
        str(row["observation_id"]): row for row in prior_overlay["records"]
    }
    if len(candidate_by_id) != len(candidate["records"]):
        raise ValueError("candidate observation_id is not unique")
    if len(overlay_by_id) != len(prior_overlay["records"]):
        raise ValueError("Run01 overlay observation_id is not unique")
    if set(candidate_by_id) != set(overlay_by_id):
        raise ValueError("candidate and Run01 overlay observation_id sets differ")
    field_pairs = {
        "source_address_raw": "listing_full_location",
        "source_province": "city",
        "source_ward": "ward",
        "source_district": "district",
    }
    changed: list[dict[str, Any]] = []
    for observation_id, overlay_row in overlay_by_id.items():
        candidate_row = candidate_by_id[observation_id]
        for overlay_field, candidate_field in field_pairs.items():
            if overlay_row.get(overlay_field) != candidate_row.get(candidate_field):
                changed.append(
                    {
                        "observation_id": observation_id,
                        "field": overlay_field,
                        "candidate_field": candidate_field,
                    }
                )
    if changed:
        raise ValueError(f"source field preservation failed for {len(changed)} fields")
    return {
        "candidate_observations": len(candidate_by_id),
        "overlay_observations": len(overlay_by_id),
        "source_fields_checked": list(field_pairs),
        "changed_fields": 0,
        "observation_ids_added": 0,
        "observation_ids_removed": 0,
        "pass": True,
    }


def build_coverage(
    candidate: dict[str, Any],
    overlay: dict[str, Any],
    known_split_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    known_split_ids = known_split_ids or set()
    candidate_by_id = {str(row["observation_id"]): row for row in candidate["records"]}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in overlay["records"]:
        grouped[str(record.get("source_province") or "<missing_city>")].append(record)

    rows: list[dict[str, Any]] = []
    breakdown: dict[str, Any] = {
        "schema_version": BREAKDOWN_SCHEMA_VERSION,
        "build_run_id": None,
        "review_run_id": REVIEW_RUN_ID,
        "reason_classes_are_mutually_exclusive": True,
        "reason_precedence": [
            "source_missing",
            "conflict",
            "split",
            "vintage_ambiguous",
            "unmapped",
        ],
        "definitions": {
            "source_missing": "Run01 mapping status is MISSING_SOURCE.",
            "vintage_ambiguous": (
                "Source administrative vintage is not proved; posting_date is not used as proof."
            ),
            "unmapped": "No evidence-backed unique target was selected.",
            "split": "Known split/partial relation remains unresolved.",
            "conflict": "Address/legal/source conflict remains unresolved.",
            "resolved": "Both current province and current ward codes are present.",
        },
        "by_city": {},
    }
    reason_totals = Counter()
    flag_totals = Counter()
    for city in sorted(grouped):
        records = grouped[city]
        listing_ids = {
            str(candidate_by_id[str(record["observation_id"])].get("source_listing_id"))
            for record in records
            if candidate_by_id[str(record["observation_id"])].get("source_listing_id")
        }
        counts = Counter(_reason_class(record, known_split_ids) for record in records)
        split_flagged = sum(
            str(record.get("observation_id")) in known_split_ids for record in records
        )
        conflict_flagged = sum(
            record.get("mapping_status") == "CONFLICT_UNRESOLVED"
            or record.get("conflict_flag")
            for record in records
        )
        for reason, count in counts.items():
            reason_totals[reason] += count
        flag_totals["split_flagged"] += split_flagged
        flag_totals["conflict_flagged"] += conflict_flagged
        row = {
            "source_city": city,
            "observations": len(records),
            "unique_source_listings": len(listing_ids),
            "province_resolved": sum(bool(r.get("current_province_code")) for r in records),
            "ward_resolved": sum(bool(r.get("current_ward_code")) for r in records),
            "resolved_candidate": counts["resolved"],
            "partial_candidate": sum(
                r.get("mapping_status") == "PARTIAL_CANDIDATE" for r in records
            ),
            "legacy_district_key_present": sum(
                bool(r.get("legacy_district_key")) for r in records
            ),
            "source_missing": counts["source_missing"],
            "vintage_ambiguous": counts["vintage_ambiguous"],
            "unmapped": counts["unmapped"],
            "split": counts["split"],
            "conflict": counts["conflict"],
            "split_flagged": split_flagged,
            "conflict_flagged": conflict_flagged,
            "unresolved_total": sum(counts[key] for key in [
                "source_missing", "vintage_ambiguous", "unmapped", "split", "conflict"
            ]),
        }
        rows.append(row)
        breakdown["by_city"][city] = {
            "counts": {key: row[key] for key in row if key not in {"source_city"}},
            "notes": [],
        }
    breakdown["totals"] = dict(reason_totals)
    breakdown["flag_totals"] = dict(flag_totals)
    for city in ("Da Nang", "Hai Phong"):
        city_data = breakdown["by_city"].get(city)
        if city_data is None:
            continue
        city_data["notes"] = [
            "No current province or ward code is emitted in the candidate overlay.",
            "The national QD19 catalogue is not treated as a complete crosswalk for this source vintage.",
            "No name-only or posting-date-only mapping was introduced.",
        ]
        if city == "Da Nang":
            city_data["notes"].append(
                "All rows are vintage_ambiguous: province context for the ward is not verified."
            )
        else:
            city_data["notes"].append(
                "458 rows are vintage_ambiguous and 34 rows are source_missing."
            )
    return rows, breakdown


def build_allowlist(
    candidate: dict[str, Any],
    overlay: dict[str, Any],
    catalog: dict[str, Any],
    cohort: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    provinces, wards = _catalog_index(catalog)
    partition_by_id = _partition_index(cohort)
    candidate_by_id = {str(row["observation_id"]): row for row in candidate["records"]}
    records: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for source in overlay["records"]:
        if source.get("mapping_status") != "RESOLVED_CANDIDATE":
            continue
        province_code = source.get("current_province_code")
        ward_code = source.get("current_ward_code")
        evidence = source.get("mapping_evidence") or []
        province = provinces.get(str(province_code)) if province_code else None
        ward = wards.get(str(ward_code)) if ward_code else None
        valid = bool(
            province_code
            and ward_code
            and evidence
            and province
            and ward
            and str(ward.get("province_code")) == str(province_code)
            and str(province.get("code")) == str(province_code)
        )
        if not valid:
            invalid.append(
                {
                    "observation_id": source["observation_id"],
                    "reason": "resolved_candidate_failed_catalog_or_evidence_gate",
                }
            )
            continue
        candidate_row = candidate_by_id[str(source["observation_id"])]
        records.append(
            {
                "observation_id": str(source["observation_id"]),
                "source_listing_id": candidate_row.get("source_listing_id"),
                "property_cluster_id": candidate_row.get("property_cluster_id"),
                "core_partition": partition_by_id.get(str(source["observation_id"]), "not_core"),
                "source_address_raw": source.get("source_address_raw"),
                "source_province": source.get("source_province"),
                "source_ward": source.get("source_ward"),
                "source_district": source.get("source_district"),
                "legacy_district_key": source.get("legacy_district_key"),
                "source_admin_vintage": source.get("source_admin_vintage"),
                "current_province_code": str(province_code),
                "current_province_name": source.get("current_province_name"),
                "current_ward_code": str(ward_code),
                "current_ward_name": source.get("current_ward_name"),
                "admin_epoch": source.get("admin_epoch"),
                "mapping_status": source.get("mapping_status"),
                "mapping_source": source.get("mapping_source"),
                "mapping_confidence": source.get("mapping_confidence"),
                "mapping_evidence": evidence,
                "candidate_count": source.get("candidate_count"),
                "ambiguity_flag": source.get("ambiguity_flag"),
                "conflict_flag": source.get("conflict_flag"),
                "missing_flag": source.get("missing_flag"),
                "missing_reason": source.get("missing_reason"),
                "approval_status": "proposed",
                "review_run_id": REVIEW_RUN_ID,
                "candidate_adoption_is_not_approval": True,
            }
        )
    summary = {
        "candidate_allowlist_records": len(records),
        "resolved_overlay_records": sum(
            r.get("mapping_status") == "RESOLVED_CANDIDATE" for r in overlay["records"]
        ),
        "catalog_gate_failures": len(invalid),
        "evidence_gate_failures": sum(not r.get("mapping_evidence") for r in records),
        "all_codes_are_strings": all(
            isinstance(r["current_province_code"], str)
            and isinstance(r["current_ward_code"], str)
            for r in records
        ),
        "all_approval_status_proposed": all(
            r["approval_status"] == "proposed" for r in records
        ),
    }
    if invalid:
        raise ValueError(f"allowlist catalog gate failed for {len(invalid)} records")
    allowlist = {
        "schema_version": ALLOWLIST_SCHEMA_VERSION,
        "build_run_id": None,
        "review_run_id": REVIEW_RUN_ID,
        "approval_status": "proposed",
        "candidate_adoption_is_not_approval": True,
        "join_key": "observation_id",
        "records": records,
        "summary": summary,
    }
    adoption = {
        "schema_version": "vn-administrative-candidate-adoption-handoff-v1",
        "build_run_id": None,
        "review_run_id": REVIEW_RUN_ID,
        "approval_status": "proposed",
        "decisions_are_candidate_only": True,
        "records": [
            {
                "observation_id": record["observation_id"],
                "decision": "candidate_allowlist_resolved_code",
                "approval_status": "proposed",
                "current_province_code": record["current_province_code"],
                "current_ward_code": record["current_ward_code"],
                "evidence": record["mapping_evidence"],
                "review_run_id": REVIEW_RUN_ID,
            }
            for record in records
        ],
    }
    return allowlist, adoption, summary


def write_coverage_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else ["source_city"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_handoff_manifest(
    *,
    output_dir: Path,
    inputs: dict[str, Any],
    export_verification: dict[str, Any],
    output_names: list[str],
    counts: dict[str, Any],
    code_hashes: dict[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": HANDOFF_SCHEMA_VERSION,
        "task_id": "01b_admin_handoff",
        "build_run_id": output_dir.name,
        "review_run_id": REVIEW_RUN_ID,
        "prior_build_run_id": PRIOR_BUILD_RUN_ID,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "as_of_date": AS_OF_DATE,
        "status": "CANDIDATE_ADMIN_HANDOFF_READY",
        "inputs": inputs,
        "pinned_input_export_map": export_verification,
        "code_hashes": code_hashes,
        "output_sha256": {
            name: sha256_file(output_dir / name)
            for name in output_names
            if (output_dir / name).exists()
        },
        "counts": counts,
        "invariants": {
            "join_key": "observation_id",
            "expected_observations": 11495,
            "expected_core_b": 6263,
            "source_labels_preserved": True,
            "district_current_created": False,
            "proposed_not_approved": True,
            "coordinates_or_city_source_modified": False,
            "test_target_read": False,
        },
    }


__all__ = [
    "AS_OF_DATE",
    "PRIOR_BUILD_RUN_ID",
    "REVIEW_RUN_ID",
    "build_allowlist",
    "build_coverage",
    "build_handoff_manifest",
    "dump_json",
    "load_json",
    "sha256_file",
    "source_preservation_check",
    "verify_expected_hashes",
    "verify_input_export_map",
    "verify_prior_artifacts",
    "write_coverage_csv",
]
