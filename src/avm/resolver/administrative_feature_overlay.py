"""Build an auditable, candidate-only administrative feature overlay.

The resolver deliberately does not rewrite the candidate dataset.  It consumes
the pinned administrative review and national 2025 unit catalogue, retains raw
labels, and only emits current codes when the evidence satisfies the task
contract.  Every decision remains ``proposed`` because the source review was
not an approval gate.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "vn-administrative-feature-overlay-v1"
ADOPTION_SCHEMA_VERSION = "vn-administrative-candidate-adoption-v1"
RUN_MANIFEST_SCHEMA_VERSION = "vn-luna-admin-run-manifest-v1"
AS_OF_DATE = "2026-10-08"
CURRENT_EPOCH = "2025-07-01"
CURRENT_PROVINCE_EPOCH = "VN_PROVINCE_2025-07-01"
CURRENT_WARD_EPOCH = "VN_COMMUNE_WARD_2025-07-01"
LEGACY_DISTRICT_EPOCH = "VN_DISTRICT_PRE_2025-07-01"


@dataclass(frozen=True, slots=True)
class Paths:
    candidate_dataset: Path
    candidate_manifest: Path
    prior_crosswalk: Path
    prior_overlay: Path
    prior_unresolved: Path
    review_decisions: Path
    corrected_crosswalk: Path
    overlay_correction: Path
    official_catalog: Path
    temporal_manifest: Path
    geo_overlay: Path
    geo_dataset: Path
    geo_report: Path
    research_notes: Path
    modeling_view: Path
    snapshot_cohort: Path
    adapted_view: Path
    baseline_selection_lock: Path
    input_export_map: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    try:
        import orjson

        return orjson.loads(path.read_bytes())
    except ImportError:
        return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def normalized_full_name(value: str | None) -> str:
    if not value:
        return ""
    folded = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", folded).strip()


def unit_type(value: str | None) -> str | None:
    tokens = normalized_full_name(value).split()
    if tokens[:2] == ["thi", "tran"]:
        return "thi tran"
    return tokens[0] if tokens and tokens[0] in {"phuong", "xa"} else None


def compact_ref(ref: dict[str, Any]) -> dict[str, Any]:
    keep = {
        key: ref[key]
        for key in ("source_id", "locator", "snapshot_sha256", "source_family")
        if ref.get(key) is not None
    }
    return keep or {"source_id": "unstructured_review_evidence"}


def unique_refs(*ref_groups: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for group in ref_groups:
        for ref in group:
            if not isinstance(ref, dict):
                continue
            item = compact_ref(ref)
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                result.append(item)
    return result


def confidence_min(values: Iterable[str | None]) -> str:
    order = {"high": 0, "medium": 1, "low": 2, "none": 3}
    usable = [value for value in values if value]
    return min(usable, key=lambda value: order.get(value, 3)) if usable else "none"


def verify_expected_hashes(
    paths_and_expected: dict[str, tuple[Path, str]],
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for name, (path, expected) in paths_and_expected.items():
        actual = sha256_file(path)
        checks[name] = {
            "path": path.as_posix(),
            "expected_sha256": expected,
            "actual_sha256": actual,
            "pass": actual == expected,
        }
    if not all(item["pass"] for item in checks.values()):
        failed = [name for name, item in checks.items() if not item["pass"]]
        raise ValueError(f"pinned input hash mismatch: {', '.join(failed)}")
    return checks


def verify_input_export_map(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    checks: dict[str, Any] = {}
    for source, item in payload.get("exports", {}).items():
        export_path = Path(item["export_path"])
        actual = sha256_file(export_path)
        checks[source] = {
            "export_path": export_path.as_posix(),
            "expected_sha256": item["sha256"],
            "actual_sha256": actual,
            "pass": actual == item["sha256"],
        }
    if not all(item["pass"] for item in checks.values()):
        failed = [name for name, item in checks.items() if not item["pass"]]
        raise ValueError(f"pinned export hash mismatch: {', '.join(failed)}")
    return {
        "path": path.as_posix(),
        "sha256": sha256_file(path),
        "schema_version": payload.get("schema_version"),
        "checks": checks,
    }


def _index_mappings(crosswalk: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for mapping in crosswalk.get("mappings", []):
        key = (str(mapping["observation_id"]), str(mapping["administrative_level"]))
        if key in result:
            raise ValueError(f"duplicate administrative mapping {key}")
        result[key] = mapping
    return result


def _index_catalog(
    catalog: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]]]:
    provinces = {str(row["code"]): row for row in catalog["province_units"]}
    wards: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in catalog["commune_ward_special_units"]:
        code = str(row["official_unit_code"])
        row = {**row, "official_unit_code": code}
        wards[
            (str(row["province_code"]), normalized_full_name(row["official_name"]))
        ].append(row)
    return provinces, wards


def _review_conflict_ids(unresolved: dict[str, Any]) -> tuple[set[str], set[str]]:
    province = {
        str(row["observation_id"]) for row in unresolved.get("province_conflicts", [])
    }
    ward = {
        str(row["observation_id"])
        for row in unresolved.get("ward_address_or_legal_conflicts", [])
    }
    return province, ward


def _source_vintage(mapping: dict[str, Any] | None) -> str:
    if not mapping:
        return "unknown_not_inferred"
    return str(mapping.get("source_label_vintage") or "unknown_not_inferred")


def _candidate_ward_from_correction(
    correction: dict[str, Any],
    provinces: dict[str, dict[str, Any]],
    ward_lookup: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[dict[str, Any] | None, str | None]:
    evidence = correction.get("legal_code_evidence") or {}
    catalog_entry = evidence.get("catalog_entry") or {}
    province_code = str(catalog_entry.get("province_code") or "")
    ward_code = str(correction.get("proposed_official_code") or "")
    proposed_name = correction.get("proposed_value")
    if province_code not in provinces or not ward_code or not proposed_name:
        return None, "correction_missing_registry_context"
    matches = [
        row
        for row in ward_lookup.get(
            (province_code, normalized_full_name(proposed_name)), []
        )
        if str(row.get("official_unit_code")) == ward_code
        and unit_type(row.get("official_name")) == unit_type(proposed_name)
    ]
    if len(matches) != 1:
        return None, "correction_registry_match_not_unique"
    return matches[0], None


def _adopt_province(
    mapping: dict[str, Any] | None,
    conflict: bool,
    provinces: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if mapping is None or not mapping.get("raw_value"):
        return {
            "code": None,
            "name": None,
            "status": "MISSING_SOURCE",
            "confidence": "none",
            "reason": "province_source_missing",
            "refs": [],
        }
    refs = mapping.get("evidence_refs", [])
    code = str(mapping.get("canonical_key") or "")
    if conflict or mapping.get("source_conflict"):
        return {
            "code": None,
            "name": None,
            "status": "CONFLICT_UNRESOLVED",
            "confidence": "low",
            "reason": "source_province_conflict",
            "refs": refs,
        }
    if mapping.get("resolution_status") != "proposed_deterministic":
        return {
            "code": None,
            "name": None,
            "status": "UNRESOLVED",
            "confidence": str(mapping.get("confidence") or "low"),
            "reason": "province_review_not_deterministic",
            "refs": refs,
        }
    if (
        mapping.get("source_label_vintage")
        == "retained_name_or_current_target_vintage_ambiguous"
    ):
        return {
            "code": None,
            "name": None,
            "status": "AMBIGUOUS_VINTAGE",
            "confidence": "low",
            "reason": "posting_date_does_not_prove_source_vintage",
            "refs": refs,
        }
    if code not in provinces:
        return {
            "code": None,
            "name": None,
            "status": "UNRESOLVED",
            "confidence": "low",
            "reason": "province_code_not_in_current_registry",
            "refs": refs,
        }
    relation = mapping.get("mapping_relation")
    if relation not in {"spelling_alias", "merged", "renamed"}:
        return {
            "code": None,
            "name": None,
            "status": "UNRESOLVED",
            "confidence": "low",
            "reason": "province_relation_not_supported",
            "refs": refs,
        }
    return {
        "code": code,
        "name": provinces[code]["name"],
        "status": "RESOLVED_CANDIDATE",
        "confidence": str(mapping.get("confidence") or "medium"),
        "reason": "candidate_adoption_of_pinned_province_review",
        "relation": relation,
        "refs": refs,
    }


def _adopt_ward(
    row: dict[str, Any],
    mapping: dict[str, Any] | None,
    correction: dict[str, Any] | None,
    withdrawn: bool,
    province: dict[str, Any],
    conflict: bool,
    provinces: dict[str, dict[str, Any]],
    ward_lookup: dict[tuple[str, str], list[dict[str, Any]]],
) -> dict[str, Any]:
    raw = row.get("ward")
    refs = mapping.get("evidence_refs", []) if mapping else []
    if not raw:
        return {
            "code": None,
            "name": None,
            "status": "MISSING_SOURCE",
            "confidence": "none",
            "reason": "ward_source_missing",
            "candidate_count": 0,
            "refs": refs,
        }
    if conflict or withdrawn:
        return {
            "code": None,
            "name": None,
            "status": "CONFLICT_UNRESOLVED",
            "confidence": "low",
            "reason": "ward_address_or_legal_conflict_or_withdrawal",
            "candidate_count": 0,
            "refs": refs,
        }
    if correction is not None:
        unit, error = _candidate_ward_from_correction(
            correction, provinces, ward_lookup
        )
        if unit is not None:
            code = str(unit["official_unit_code"])
            correction_refs = [
                correction.get("source_html", {}),
                correction.get("legal_code_evidence", {}),
            ]
            return {
                "code": code,
                "name": unit["official_name"],
                "status": "RESOLVED_CANDIDATE",
                "confidence": str(correction.get("confidence") or "medium"),
                "reason": (
                    "NEW_EXPLICIT_exact_type_name_and_province_from_"
                    "candidate_correction"
                ),
                "relation": "NEW_EXPLICIT",
                "candidate_count": 1,
                "refs": unique_refs(
                    refs,
                    correction.get("prior_evidence_refs_reviewed", []),
                    correction_refs,
                ),
                "correction_id": correction.get("observation_id"),
            }
        return {
            "code": None,
            "name": None,
            "status": "UNRESOLVED",
            "confidence": "low",
            "reason": error or "candidate_correction_failed_registry_gate",
            "candidate_count": 0,
            "refs": refs,
        }
    if mapping is None:
        return {
            "code": None,
            "name": None,
            "status": "UNRESOLVED",
            "confidence": "low",
            "reason": "ward_mapping_missing",
            "candidate_count": 0,
            "refs": [],
        }
    relation = mapping.get("mapping_relation")
    if str(relation or "").startswith("split") or "split" in str(
        mapping.get("resolution_status")
    ):
        return {
            "code": None,
            "name": None,
            "status": "AMBIGUOUS_SPLIT",
            "confidence": "low",
            "reason": "known_split_not_resolved_without_verified_boundary_gate",
            "candidate_count": 2,
            "refs": refs,
        }
    if mapping.get("resolution_status") in {
        "unresolved_no_official_match",
        "candidate_non_administrative_label",
        "unresolved_source_conflict",
    }:
        return {
            "code": None,
            "name": None,
            "status": "UNRESOLVED",
            "confidence": str(mapping.get("confidence") or "low"),
            "reason": str(mapping.get("reason") or "ward_review_unresolved"),
            "candidate_count": 0,
            "refs": refs,
        }
    code = str(mapping.get("canonical_key") or "")
    province_code = str(province.get("code") or "")
    if not province_code or code == "":
        return {
            "code": None,
            "name": None,
            "status": "UNRESOLVED",
            "confidence": "low",
            "reason": "province_context_missing_for_ward",
            "candidate_count": 0,
            "refs": refs,
        }
    catalog_rows = [
        unit
        for unit in ward_lookup.get((province_code, normalized_full_name(raw)), [])
        if unit_type(unit.get("official_name")) == unit_type(raw)
    ]
    if (
        relation == "unchanged_or_spelling_alias"
        and len(catalog_rows) == 1
        and str(catalog_rows[0]["official_unit_code"]) == code
    ):
        return {
            "code": code,
            "name": catalog_rows[0]["official_name"],
            "status": "RESOLVED_CANDIDATE",
            "confidence": str(mapping.get("confidence") or "medium"),
            "reason": "NEW_EXPLICIT_exact_type_name_and_province_from_pinned_catalog",
            "relation": "NEW_EXPLICIT",
            "candidate_count": 1,
            "refs": refs,
        }
    if (
        relation == "merged"
        and mapping.get("source_valid_to")
        and mapping.get("canonical_value")
    ):
        if (
            mapping.get("resolution_status")
            != "proposed_deterministic_legal_ward_merge"
        ):
            return {
                "code": None,
                "name": None,
                "status": "UNRESOLVED",
                "confidence": "low",
                "reason": "old_relation_not_fully_verified",
                "candidate_count": 1,
                "refs": refs,
            }
        return {
            "code": code,
            "name": mapping.get("canonical_value"),
            "status": "RESOLVED_CANDIDATE",
            "confidence": str(mapping.get("confidence") or "medium"),
            "reason": "OLD_UNIQUE_FULL_full_predecessor_relation_in_pinned_review",
            "relation": "OLD_UNIQUE_FULL",
            "candidate_count": 1,
            "refs": refs,
        }
    return {
        "code": None,
        "name": None,
        "status": "UNRESOLVED",
        "confidence": "low",
        "reason": "ward_relation_failed_epoch_or_registry_gate",
        "candidate_count": len(catalog_rows),
        "refs": refs,
    }


def _adopt_district(
    row: dict[str, Any], mapping: dict[str, Any] | None
) -> dict[str, Any]:
    if not row.get("district"):
        return {
            "key": None,
            "status": "MISSING_SOURCE",
            "reason": "district_source_missing",
        }
    return {
        "key": (mapping or {}).get("legacy_district_key"),
        "status": "LEGACY_SOURCE_ONLY"
        if (mapping or {}).get("legacy_district_key")
        else "UNRESOLVED",
        "reason": "district_tier_is_legacy_and_no_current_district_is_created",
    }


def _mapping_status(
    province: dict[str, Any],
    ward: dict[str, Any],
    district: dict[str, Any],
    conflict: bool,
) -> str:
    if (
        conflict
        or province["status"] == "CONFLICT_UNRESOLVED"
        or ward["status"] == "CONFLICT_UNRESOLVED"
    ):
        return "CONFLICT_UNRESOLVED"
    if ward["status"] == "AMBIGUOUS_SPLIT":
        return "AMBIGUOUS_SPLIT"
    if (
        province["status"] == "RESOLVED_CANDIDATE"
        and ward["status"] == "RESOLVED_CANDIDATE"
    ):
        return "RESOLVED_CANDIDATE"
    if (
        province["status"] == "RESOLVED_CANDIDATE"
        or ward["status"] == "RESOLVED_CANDIDATE"
    ):
        return "PARTIAL_CANDIDATE"
    if any(item["status"] == "MISSING_SOURCE" for item in (province, ward, district)):
        return "MISSING_SOURCE"
    return "UNRESOLVED"


def build_overlay(
    *,
    candidate: dict[str, Any],
    crosswalk: dict[str, Any],
    unresolved: dict[str, Any],
    corrections: dict[str, Any],
    catalog: dict[str, Any],
    geo_overlay: dict[str, Any],
    cohort: dict[str, Any],
    geo_overlay_sha256: str,
    review_run_id: str,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
]:
    records = candidate.get("records", [])
    if len(records) != 11495:
        raise ValueError(f"candidate observation count changed: {len(records)}")
    by_mapping = _index_mappings(crosswalk)
    if len(by_mapping) != len(records) * 3:
        raise ValueError(
            "administrative review does not contain exactly 3 mappings per observation"
        )
    provinces, ward_lookup = _index_catalog(catalog)
    province_conflicts, ward_conflicts = _review_conflict_ids(unresolved)
    correction_by_id = {
        str(item["observation_id"]): item
        for item in corrections.get("proposed_mapping_corrections", [])
    }
    withdrawn_ids = {
        str(item["observation_id"])
        for item in corrections.get("rejected_or_withdrawn_prior_ward_proposals", [])
    }
    geo_by_id = {
        str(item["observation_id"]): item for item in geo_overlay.get("records", [])
    }
    core_ids = {
        str(observation_id)
        for partition in cohort.get("partitions", {}).values()
        for observation_id in partition.get("b_ids", [])
    }
    split_ids = {
        str(observation_id)
        for (observation_id, level), mapping in by_mapping.items()
        if level == "ward"
        and (
            str(mapping.get("mapping_relation", "")).startswith("split")
            or "split" in str(mapping.get("resolution_status"))
        )
    }
    output_records: list[dict[str, Any]] = []
    adoption_records: list[dict[str, Any]] = []
    queue: list[dict[str, Any]] = []
    city_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in records:
        observation_id = str(row["observation_id"])
        pmap = by_mapping[(observation_id, "province")]
        wmap = by_mapping[(observation_id, "ward")]
        dmap = by_mapping[(observation_id, "district")]
        province = _adopt_province(
            pmap, observation_id in province_conflicts, provinces
        )
        ward = _adopt_ward(
            row,
            wmap,
            correction_by_id.get(observation_id),
            observation_id in withdrawn_ids,
            province,
            observation_id in ward_conflicts,
            provinces,
            ward_lookup,
        )
        # The source city of a correction carries the province context from its
        # official catalogue entry. This is still candidate evidence, not approval.
        if province["code"] is None and ward.get("code"):
            correction = correction_by_id.get(observation_id)
            if correction:
                catalog_entry = (correction.get("legal_code_evidence") or {}).get(
                    "catalog_entry"
                ) or {}
                code = str(catalog_entry.get("province_code") or "")
                if code in provinces:
                    province = {
                        **province,
                        "code": code,
                        "name": provinces[code]["name"],
                        "status": "RESOLVED_CANDIDATE",
                        "confidence": "medium",
                        "reason": (
                            "province_context_from_same_candidate_correction_registry"
                        ),
                        "relation": "NEW_EXPLICIT",
                        "refs": unique_refs(
                            province.get("refs", []),
                            correction.get("prior_evidence_refs_reviewed", []),
                            [catalog_entry],
                        ),
                    }
        district = _adopt_district(row, dmap)
        conflict = (
            observation_id in province_conflicts or observation_id in ward_conflicts
        )
        status = _mapping_status(province, ward, district, conflict)
        missing_reasons: list[str] = []
        if province["code"] is None:
            missing_reasons.append(str(province["reason"]))
        if ward["code"] is None:
            missing_reasons.append(str(ward["reason"]))
        if ward["status"] == "AMBIGUOUS_SPLIT":
            missing_reasons.append("known_split_unresolved")
        if conflict:
            missing_reasons.append("source_conflict_unresolved")
        source_vintage = {
            "province": _source_vintage(pmap),
            "ward": _source_vintage(wmap),
            "district": LEGACY_DISTRICT_EPOCH
            if row.get("district")
            else "unknown_not_inferred",
        }
        epochs = {
            "province": CURRENT_PROVINCE_EPOCH if province["code"] else None,
            "ward": CURRENT_WARD_EPOCH if ward["code"] else None,
            "district": LEGACY_DISTRICT_EPOCH if row.get("district") else None,
        }
        mapping_refs = unique_refs(
            province.get("refs", []),
            ward.get("refs", []),
            dmap.get("evidence_refs", []),
        )
        source_address = row.get("listing_full_location") or row.get("project_address")
        record = {
            "observation_id": observation_id,
            "source_address_raw": source_address,
            "source_address_raw_field": "listing_full_location"
            if row.get("listing_full_location")
            else "project_address",
            "source_province": row.get("city"),
            "source_ward": row.get("ward"),
            "source_district": row.get("district"),
            "legacy_district_key": district["key"],
            "source_admin_vintage": source_vintage,
            "current_province_code": province["code"],
            "current_province_name": province["name"],
            "current_ward_code": ward["code"],
            "current_ward_name": ward["name"],
            "admin_epoch": epochs,
            "mapping_status": status,
            "mapping_source": [
                "pinned_admin_location_review",
                "QD19_2025_catalog"
                if province["code"] or ward["code"]
                else "source_review_only",
            ],
            "mapping_confidence": confidence_min(
                [
                    province["confidence"],
                    ward["confidence"],
                    "medium" if district["key"] else None,
                ]
            ),
            "mapping_evidence": mapping_refs,
            "candidate_count": max(
                int(ward.get("candidate_count", 0)), 1 if province["code"] else 0
            ),
            "ambiguity_flag": status == "AMBIGUOUS_SPLIT"
            or province["status"] == "AMBIGUOUS_VINTAGE"
            or int(ward.get("candidate_count", 0)) > 1,
            "conflict_flag": conflict,
            "missing_flag": bool(missing_reasons),
            "missing_reason": ";".join(dict.fromkeys(missing_reasons)) or None,
            "missing_reasons": list(dict.fromkeys(missing_reasons)),
            "approval_status": "proposed",
            "review_run_id": review_run_id,
            "core_membership": "B" if observation_id in core_ids else "not_core_B",
        }
        output_records.append(record)
        adoption_records.append(
            {
                "observation_id": observation_id,
                "province": {
                    "action": "ADOPT_CANDIDATE"
                    if province["code"]
                    else "KEEP_UNRESOLVED",
                    "status": province["status"],
                    "code": province["code"],
                    "relation": province.get("relation"),
                    "reason": province["reason"],
                },
                "ward": {
                    "action": "ADOPT_CANDIDATE" if ward["code"] else "KEEP_UNRESOLVED",
                    "status": ward["status"],
                    "code": ward["code"],
                    "relation": ward.get("relation"),
                    "correction_id": ward.get("correction_id"),
                    "reason": ward["reason"],
                },
                "district": {
                    "action": "RETAIN_LEGACY_ONLY"
                    if district["key"]
                    else "KEEP_UNRESOLVED",
                    "status": district["status"],
                    "legacy_district_key": district["key"],
                    "reason": district["reason"],
                },
                "candidate_adoption_status": "candidate_overlay_only",
                "approval_status": "proposed",
                "historical_review_status": {
                    "province": pmap.get("resolution_status"),
                    "ward": wmap.get("resolution_status"),
                    "district": dmap.get("resolution_status"),
                },
                "evidence": mapping_refs,
            }
        )
        city = str(row.get("city") or "UNKNOWN")
        city_counts[city]["observations"] += 1
        city_counts[city]["province_resolved"] += province["code"] is not None
        city_counts[city]["ward_resolved"] += ward["code"] is not None
        city_counts[city]["legacy_district_key_present"] += district["key"] is not None
        city_counts[city]["unresolved"] += status != "RESOLVED_CANDIDATE"
        city_counts[city]["split_unresolved"] += observation_id in split_ids
        city_counts[city]["conflict_unresolved"] += conflict
        if status != "RESOLVED_CANDIDATE" or conflict or observation_id in split_ids:
            queue.append(
                {
                    "observation_id": observation_id,
                    "source_province": row.get("city"),
                    "source_ward": row.get("ward"),
                    "source_district": row.get("district"),
                    "mapping_status": status,
                    "current_province_code": province["code"],
                    "current_ward_code": ward["code"],
                    "candidate_count": record["candidate_count"],
                    "ambiguity_flag": record["ambiguity_flag"],
                    "conflict_flag": conflict,
                    "missing_reason": record["missing_reason"],
                    "evidence": mapping_refs,
                    "approval_status": "proposed",
                }
            )
    city_rows = []
    for city in sorted(city_counts):
        counts = city_counts[city]
        city_rows.append({"source_city": city, **dict(counts)})
    geo_missing = []
    output_by_id = {row["observation_id"]: row for row in output_records}
    for observation_id, geo in sorted(geo_by_id.items()):
        if observation_id not in core_ids:
            continue
        coordinate = geo.get("geo_coordinate") or {}
        if coordinate.get("coordinate_resolution_status") == "listing_valid":
            continue
        admin = output_by_id[observation_id]
        geo_missing.append(
            {
                "observation_id": observation_id,
                "source_city": admin["source_province"],
                "admin_mapping_status": admin["mapping_status"],
                "current_province_code": admin["current_province_code"],
                "current_ward_code": admin["current_ward_code"],
                "admin_missing_flag": admin["missing_flag"],
                "admin_missing_reason": admin["missing_reason"],
                "admin_change_candidate": bool(
                    admin["missing_flag"]
                    or admin["mapping_status"] == "PARTIAL_CANDIDATE"
                ),
                "geo_missing_reason": coordinate.get("coordinate_resolution_status")
                or "geo_record_missing",
                "geo_source_snapshot": "vietnam-260916-geo-v4",
                "geo_overlay_sha256": geo_overlay_sha256,
                "coordinate_action": "NOT_MODIFIED",
            }
        )
    if len(geo_missing) != 829:
        raise ValueError(
            f"core GEO-missing intersection expected 829, got {len(geo_missing)}"
        )
    feature_dictionary = {
        "schema_version": "vn-administrative-feature-dictionary-v1",
        "candidate_only": True,
        "model_integration_status": "deferred_to_agent07",
        "fields": {
            "current_province_code": {
                "dtype": "categorical_string",
                "code_width": 2,
                "scope": "current_province_2025-07-01",
                "missing_policy": "keep_missing_with_flag",
            },
            "current_ward_code": {
                "dtype": "categorical_string",
                "code_width": 5,
                "scope": "current_commune_ward_2025-07-01",
                "missing_policy": "keep_missing_with_flag",
            },
            "legacy_district_key": {
                "dtype": "categorical_string",
                "scope": "legacy_pre_2025-07-01",
                "feature_name": "legacy_district_key",
                "missing_policy": "keep_missing_with_flag",
            },
            "admin_epoch": {
                "dtype": "categorical_object",
                "scope": "per_level_epoch",
                "missing_policy": "retain_unknown_not_inferred",
            },
            "mapping_status": {
                "dtype": "categorical_string",
                "scope": "candidate_provenance",
                "missing_policy": "never_impute_truth",
            },
            "mapping_confidence": {
                "dtype": "categorical_string",
                "scope": "candidate_provenance",
                "missing_policy": "preserve",
            },
            "candidate_count": {
                "dtype": "integer",
                "scope": "candidate_resolution",
                "missing_policy": "zero_when_no_candidate",
            },
            "ambiguity_flag": {
                "dtype": "boolean",
                "scope": "candidate_resolution",
                "missing_policy": "false_only_when_checked",
            },
            "conflict_flag": {
                "dtype": "boolean",
                "scope": "source_conflict",
                "missing_policy": "false_only_when_checked",
            },
            "missing_flag": {
                "dtype": "boolean",
                "scope": "candidate_resolution",
                "missing_policy": "preserve",
            },
            "missing_reason": {
                "dtype": "categorical_string_or_list",
                "scope": "candidate_resolution",
                "missing_policy": "preserve_reason_not_impute",
            },
        },
        "forbidden": [
            "district_current",
            "coordinate_rewrite",
            "city_source_rewrite",
            "target_derived_reference",
        ],
        "source": "pinned review + QD19 catalog; review decisions remain proposed",
    }
    overlay = {
        "schema_version": SCHEMA_VERSION,
        "task_id": "01_admin",
        "run_id": review_run_id,
        "as_of_date": AS_OF_DATE,
        "join_key": "observation_id",
        "record_count": len(output_records),
        "source_labels_preserved": True,
        "district_current_created": False,
        "target": "asking_price_vnd",
        "candidate_adoption_is_not_approval": True,
        "feature_dictionary": feature_dictionary,
        "records": output_records,
    }
    summary = {
        "schema_version": "vn-luna-admin-summary-v1",
        "task_id": "01_admin",
        "run_id": review_run_id,
        "status": "CANDIDATE_OVERLAY_BUILT_FOR_REVIEW",
        "counts": {
            "observations": len(output_records),
            "resolved_candidate": sum(
                row["mapping_status"] == "RESOLVED_CANDIDATE" for row in output_records
            ),
            "partial_candidate": sum(
                row["mapping_status"] == "PARTIAL_CANDIDATE" for row in output_records
            ),
            "unresolved": sum(
                row["mapping_status"] in {"UNRESOLVED", "MISSING_SOURCE"}
                for row in output_records
            ),
            "ambiguous_split_status": sum(
                row["mapping_status"] == "AMBIGUOUS_SPLIT" for row in output_records
            ),
            "conflict_unresolved": sum(
                row["mapping_status"] == "CONFLICT_UNRESOLVED" for row in output_records
            ),
            "province_code_present": sum(
                row["current_province_code"] is not None for row in output_records
            ),
            "ward_code_present": sum(
                row["current_ward_code"] is not None for row in output_records
            ),
            "legacy_district_key_present": sum(
                row["legacy_district_key"] is not None for row in output_records
            ),
            "correction_proposals_applied_candidate_only": sum(
                row["ward"].get("correction_id") is not None for row in adoption_records
            ),
            "known_split_ids_kept_unresolved": len(split_ids),
            "core_geo_missing": len(geo_missing),
        },
        "coverage_by_city": city_rows,
        "review_provenance": {
            "review_run_id": review_run_id,
            "approval_status": "proposed",
            "proposed_changes_are_not_approved": True,
            "historical_ward_corrections_proposed": len(correction_by_id),
            "withdrawn_ward_proposals_kept_unresolved": len(withdrawn_ids),
            "province_conflict_ids": len(province_conflicts),
            "ward_conflict_ids": len(ward_conflicts),
            "split_ids": len(split_ids),
        },
        "feature_dictionary_ref": "embedded_in_administrative_feature_overlay.json",
        "research_note": (
            "Literature is a hypothesis source; it does not guarantee "
            "effectiveness in Vietnam."
        ),
    }
    return overlay, summary, adoption_records, queue, feature_dictionary, geo_missing


def write_city_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "source_city",
        "observations",
        "province_resolved",
        "ward_resolved",
        "legacy_district_key_present",
        "unresolved",
        "split_unresolved",
        "conflict_unresolved",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_geo_admin_intersection(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "observation_id",
        "source_city",
        "admin_mapping_status",
        "current_province_code",
        "current_ward_code",
        "admin_missing_flag",
        "admin_missing_reason",
        "admin_change_candidate",
        "geo_missing_reason",
        "geo_source_snapshot",
        "geo_overlay_sha256",
        "coordinate_action",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_manifest(
    *,
    output_dir: Path,
    paths: Paths,
    input_hashes: dict[str, Any],
    export_verification: dict[str, Any],
    output_names: list[str],
    counts: dict[str, Any],
    code_hashes: dict[str, str],
) -> dict[str, Any]:
    output_hashes = {
        name: sha256_file(output_dir / name)
        for name in output_names
        if (output_dir / name).exists()
    }
    return {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "task_id": "01_admin",
        "run_id": output_dir.name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "as_of_date": AS_OF_DATE,
        "status": "CANDIDATE_OVERLAY_BUILT_FOR_REVIEW",
        "inputs": input_hashes,
        "pinned_input_export_map": export_verification,
        "code_hashes": code_hashes,
        "output_sha256": output_hashes,
        "counts": counts,
        "invariants": {
            "join_key": "observation_id",
            "expected_observations": 11495,
            "expected_core_b": 6263,
            "expected_core_geo_missing": 829,
            "source_labels_preserved": True,
            "district_current_created": False,
            "proposed_not_approved": True,
            "coordinates_or_city_source_modified": False,
        },
        "current_source_check": {
            "checked_on": AS_OF_DATE,
            "status": "OFFICIAL_RECORD_CHECKED_NO_AMENDMENT_OR_CORRECTION_LISTED",
            "sources": [
                {
                    "url": "https://vanban.chinhphu.vn/?classid=1&docid=214409&orggroupid=3&pageid=27160",
                    "document": "19/2025/QD-TTg",
                    "observed_effective_date": "2025-07-01",
                    "official_record_has_attachment": True,
                    "amendment_or_correction_text_found": False,
                },
                {
                    "url": "https://www.nso.gov.vn/wp-content/uploads/2025/06/Danh-sach-va-ma-so-cac-don-vi-hanh-chinh-cap-xa.pdf",
                    "document": "1027/CTK-CSCL current commune catalogue",
                    "pinned_snapshot_used": True,
                },
            ],
            "caveat": (
                "Absence from the official record page is not proof that no "
                "later legal instrument exists; the pinned review remains "
                "proposed."
            ),
        },
    }


__all__ = [
    "Paths",
    "build_manifest",
    "build_overlay",
    "dump_json",
    "load_json",
    "sha256_file",
    "verify_expected_hashes",
    "verify_input_export_map",
    "write_city_csv",
    "write_geo_admin_intersection",
]
