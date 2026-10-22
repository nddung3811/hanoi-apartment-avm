"""Pinned, target-safe stage reader for the Phase 2D field lineage audit."""

from __future__ import annotations

import json
import math
import mmap
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from avm.diagnostics.phase2d_data import (
    _decode,
    _json_string,
    _records_start,
    _value_end,
    _ws,
    canonical_ids_sha256,
    sha256_file,
)

STAGE_INPUTS = {
    "structured_source_candidate": (
        "data/processed/national_avm_v0434_candidate/"
        "batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json",
        "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    ),
    "parsed_F1_candidate": (
        "reports/avm/coordination_v115/feature_f1/"
        "run_20261006T102009Z/feature_view.json",
        "5f4c8a5265762a62109209352737cdff4d731cfd1a19b18af59eaad1f8a4aeb4",
    ),
    "approved_F1": (
        "reports/avm/coordination_v115/feature_f1_integration/"
        "run_20261006T120231Z/adapted_modeling_view.json",
        "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    ),
    "corrected_TASK24": (
        "reports/avm/coordination_v115/luna_delivery/24_full_feature_version/"
        "run_task24_full_feature_v1_luna/observations.json",
        "b401776128e2be450705ed758f3c870c5adf172aa2feb806c17ca5697f85a5a4",
    ),
    "strict_GEO_overlay": (
        "mentor_submission/avm_research_v1/data/versions/u0/strict_geo.json",
        "e780410857226cb09e2f6919efd27b6c42a4e93cd55ee89571e1d132fb0b195f",
    ),
}
TASK25_SOURCE = (
    "src/avm/modeling/luna_25_final_evaluation.py",
    "8240fc7054fdbaa6ac46af73f8549fd21a2856323f87587c9a279a4dcc86b73a",
)
SEAL_INPUTS_PATH = (
    "reports/avm/coordination_v115/phase0_research_foundation/"
    "run_20261011_phase0_seal/seal_inputs.json"
)
CONSUMPTION_CONTRACT_PATH = (
    "reports/avm/coordination_v115/phase0_research_foundation/"
    "run_20261011_phase0_seal/feature_consumption_contract.json"
)
TARGET_KEYS = {
    "asking_price_vnd",
    "asking_price",
    "target_vnd",
    "asking_price_log",
    "price_m2",
    "price_per_m2",
    "target_price",
    "target_price_vnd",
    "target",
    "label",
    "y",
    "price",
    "price_vnd",
    "listing_price",
    "listing_price_vnd",
    "total_price",
    "total_price_vnd",
    "unit_price",
    "unit_price_vnd",
    "price_per_sqm",
    "price_per_sqm_vnd",
}
FIELD_ALIASES = {
    "area_basis": "area_basis",
    "listing_floor_claim": "listing_floor",
    "listing_furnishing_claim": "listing_furniture",
    "listing_legal_claim": "listing_legal_status_claim",
    "listing_entrance_orientation": "listing_house_orientation",
    "listing_balcony_orientation": "listing_balcony_orientation",
    "project_building_tower_key": "listing_building_tower",
    "listing_floor": "listing_floor",
    "listing_furniture": "listing_furniture",
    "listing_legal_status": "listing_legal_status_claim",
    "listing_house_orientation": "listing_house_orientation",
    "listing_building_tower": "listing_building_tower",
}
_ID_KEYS = {"observation_id", "source_listing_id", "property_cluster_id", "partition"}


@dataclass(frozen=True)
class Phase2DStageAudit:
    schema_version: str
    field_stage_coverage: dict[str, Any]
    stage_coverage: dict[str, Any]
    task25_adapter_evidence: dict[str, Any]
    target_sanitization: dict[str, Any]


def _read_json_value(data: Any, start: int, skipped: Counter[str]) -> tuple[Any, int]:
    start = _ws(data, start)
    if start >= len(data):
        raise ValueError("Unexpected end of stage JSON")
    first = data[start]
    if first == ord("{"):
        return _read_json_object(data, start, skipped)
    if first == ord("["):
        values = []
        i = _ws(data, start + 1)
        while data[i] != ord("]"):
            value, i = _read_json_value(data, i, skipped)
            values.append(value)
            i = _ws(data, i)
            if data[i] == ord(","):
                i = _ws(data, i + 1)
            elif data[i] != ord("]"):
                raise ValueError("Expected comma or end of stage JSON array")
        return values, i + 1
    end = _value_end(data, start)
    return _decode(data, start, end), end


def _read_json_object(
    data: Any, start: int, skipped: Counter[str]
) -> tuple[dict[str, Any], int]:
    values: dict[str, Any] = {}
    i = _ws(data, start + 1)
    while data[i] != ord("}"):
        key, i = _json_string(data, i)
        i = _ws(data, i)
        if data[i] != ord(":"):
            raise ValueError("Expected colon in stage JSON object")
        value_start = _ws(data, i + 1)
        if key.casefold() in TARGET_KEYS:
            skipped[key] += 1
            i = _value_end(data, value_start)
        else:
            values[key], i = _read_json_value(data, value_start, skipped)
        i = _ws(data, i)
        if data[i] == ord(","):
            i = _ws(data, i + 1)
        elif data[i] != ord("}"):
            raise ValueError("Expected comma or end of stage JSON object")
    return values, i + 1


def iter_target_safe_records(path: Path, skipped: Counter[str]):
    """Yield covariate-only records; known target values are never decoded."""
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        i = _ws(data, _records_start(data))
        while data[i] != ord("]"):
            if data[i] != ord("{"):
                raise ValueError("Stage record must be a JSON object")
            record, i = _read_json_object(data, i, skipped)
            if any(key.casefold() in TARGET_KEYS for key in record):
                raise ValueError("Target key survived the stage sanitizer")
            yield record
            i = _ws(data, i)
            if data[i] == ord(","):
                i = _ws(data, i + 1)
            elif data[i] != ord("]"):
                raise ValueError("Expected comma or end of records array")


def read_target_safe_records(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Convenience wrapper for small inputs and unit tests."""
    skipped: Counter[str] = Counter()
    records = list(iter_target_safe_records(path, skipped))
    return records, dict(sorted(skipped.items()))


def _stage_scalar_values(row: dict[str, Any]) -> dict[str, list[tuple[str, Any]]]:
    values: dict[str, list[tuple[str, Any]]] = defaultdict(list)

    def walk(value: Any, path: tuple[str, ...]) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                if key.casefold() in TARGET_KEYS or key in _ID_KEYS:
                    continue
                walk(nested, (*path, str(key)))
            return
        if isinstance(value, list):
            if all(not isinstance(item, (dict, list)) for item in value):
                if path:
                    key_index = len(path) - 1
                    if path[key_index] == "value" and key_index > 0:
                        key_index -= 1
                    while key_index > 0 and path[key_index].isdigit():
                        key_index -= 1
                    key = path[key_index]
                    field_name = FIELD_ALIASES.get(key, key)
                    values[field_name].append((".".join(path), value))
            else:
                for index, nested in enumerate(value):
                    walk(nested, (*path, str(index)))
            return
        if path:
            key_index = len(path) - 1
            if path[key_index] == "value" and key_index > 0:
                key_index -= 1
            while key_index > 0 and path[key_index].isdigit():
                key_index -= 1
            key = path[key_index]
            field_name = FIELD_ALIASES.get(key, key)
            values[field_name].append((".".join(path), value))

    for key, value in row.items():
        if key in _ID_KEYS or key.casefold() in TARGET_KEYS:
            continue
        walk(value, (str(key),))
    return values


def _record_id(row: dict[str, Any]) -> str | None:
    value = row.get("observation_id")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _reason_for_row(
    field: str,
    row_stages: dict[str, dict[str, Any]],
    *,
    task25_fields: set[str],
    structurally_absent_fields: set[str],
) -> tuple[str, str]:
    ordered = (
        "structured_source_candidate",
        "parsed_F1_candidate",
        "approved_F1",
        "corrected_TASK24",
    )
    evidence = [row_stages.get(stage) for stage in ordered]
    available = [item for item in evidence if item is not None]
    for item in available:
        if item.get("value_state") == "SEMANTICALLY_UNKNOWN":
            return "SEMANTICALLY_UNKNOWN", "id_linked_value"
    upstream_nonmissing = any(item.get("value_state") == "KNOWN" for item in available)
    if field in task25_fields and upstream_nonmissing:
        return "LOST_IN_ADAPTER", "adapter_code_rule_plus_id_linked_upstream"
    if any(item.get("policy_filtered") is True for item in available):
        return "POLICY_FILTERED", "id_linked_policy_trace"
    if any(item.get("parser_failed") is True for item in available):
        return "PARSER_FAILED", "id_linked_parser_trace"
    if field in structurally_absent_fields:
        return "STRUCTURALLY_ABSENT", "structured_stage_schema"
    first = next((item for item in available if item.get("stage") == ordered[0]), None)
    if (
        first is not None
        and first.get("key_present")
        and first.get("value_state") == "SOURCE_MISSING"
    ):
        return "SOURCE_MISSING", "id_linked_source_field"
    return "UNKNOWN_UNRESOLVED", "unresolved_stage_reason"


def _value_profile(values: list[Any]) -> dict[str, Any]:
    nonmissing = [
        value
        for value in values
        if value is not None and not (isinstance(value, str) and value.strip() == "")
    ]
    categories = Counter(
        str(value) for value in nonmissing if not isinstance(value, (int, float, bool))
    )
    numeric = [
        float(value)
        for value in nonmissing
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ]
    unknown = sum(
        isinstance(value, str)
        and value.strip().casefold() in {"unknown", "unknown_unresolved"}
        for value in nonmissing
    )
    return {
        "n_nonmissing": len(nonmissing),
        "n_explicit_null_or_empty": len(values) - len(nonmissing),
        "semantic_unknown_n": unknown,
        "cardinality": len(set(map(str, nonmissing))),
        "numeric_range": {"min": min(numeric), "max": max(numeric)}
        if numeric
        else None,
        "top_categories": [
            {"value": value, "n": count} for value, count in categories.most_common(30)
        ],
    }


def load_phase2d_stage_audit(
    *,
    repo_root: Path,
    corrected_rows: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    logical_fields: set[str] | frozenset[str] = frozenset(),
    checkpoint_path: Path | None = None,
) -> Phase2DStageAudit:
    """Join pinned source stages to the corrected cohort by observation ID."""
    root = repo_root.resolve()
    corrected_by_id: dict[str, dict[str, Any]] = {}
    for row in corrected_rows:
        obs_id = _record_id(row)
        if obs_id is None or obs_id in corrected_by_id:
            raise ValueError(
                "Corrected cohort has missing or duplicate observation IDs"
            )
        corrected_by_id[obs_id] = row
    corrected_ids = set(corrected_by_id)

    seal_inputs_path = root / SEAL_INPUTS_PATH
    seal_inputs = json.loads(seal_inputs_path.read_text(encoding="utf-8"))
    declared = {
        (item.get("path"), item.get("sha256")) for item in seal_inputs.get("inputs", [])
    }
    consumption_path = root / CONSUMPTION_CONTRACT_PATH
    consumption = json.loads(consumption_path.read_text(encoding="utf-8"))
    if consumption.get("anchor") != "corrected_t00_20261010":
        raise ValueError("Phase0 field contract anchor mismatch")
    task25_path, task25_sha = TASK25_SOURCE
    if sha256_file(root / task25_path) != task25_sha:
        raise ValueError("Pinned TASK25 adapter source hash mismatch")

    # Validate every declaration, file path and digest before parsing any source.
    preflight: dict[str, dict[str, str]] = {}
    for stage, (relative_path, expected_sha) in STAGE_INPUTS.items():
        if (relative_path, expected_sha) not in declared:
            raise ValueError(f"Stage source is not declared in Phase0 seal: {stage}")
        path = root / relative_path
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise ValueError(f"Pinned source hash mismatch for stage {stage}")
        preflight[stage] = {"path": relative_path, "sha256": actual_sha}

    stage_coverage: dict[str, Any] = {}
    target_skip_counts: dict[str, dict[str, int]] = {}
    all_stage_fields: set[str] = set()
    stage_records_by_id: dict[str, dict[str, dict[str, Any]]] = {}
    field_profiles: dict[str, dict[str, Any]] = {}
    detailed_fields = {
        item.get("field") for item in consumption.get("fields", []) if item.get("field")
    }
    corrected_partition = {
        str(row["observation_id"]): str(row.get("partition", "unknown"))
        for row in corrected_rows
    }

    for stage, (relative_path, _expected_sha) in STAGE_INPUTS.items():
        path = root / relative_path
        actual_sha = preflight[stage]["sha256"]
        skipped: Counter[str] = Counter()
        record_count = 0
        ids: list[str] = []
        duplicate_ids: Counter[str] = Counter()
        raw_values_by_field: dict[str, list[Any]] = defaultdict(list)
        field_ids_by_field: dict[str, set[str]] = defaultdict(set)
        field_paths: dict[str, set[str]] = defaultdict(set)
        row_values_by_id: dict[str, dict[str, dict[str, Any]]] = {}
        for record in iter_target_safe_records(path, skipped):
            record_count += 1
            flattened = _stage_scalar_values(record)
            all_stage_fields.update(flattened)
            obs_id = _record_id(record)
            if obs_id is None:
                continue
            ids.append(obs_id)
            duplicate_ids[obs_id] += 1
            if duplicate_ids[obs_id] > 1 or obs_id not in corrected_ids:
                continue
            values_for_id = {}
            for field, path_values in flattened.items():
                field_paths[field].update(path for path, _ in path_values)
                for _, value in path_values:
                    raw_values_by_field[field].append(value)
                    field_ids_by_field[field].add(obs_id)
                unique_values = {
                    json.dumps(value, ensure_ascii=False, sort_keys=True)
                    for _, value in path_values
                }
                conflict = len(unique_values) > 1
                chosen = path_values[0][1] if not conflict else None
                if not conflict:
                    values_for_id[field] = {
                        "value": chosen,
                        "value_state": (
                            "SOURCE_MISSING"
                            if chosen is None
                            or (isinstance(chosen, str) and chosen.strip() == "")
                            else "SEMANTICALLY_UNKNOWN"
                            if isinstance(chosen, str)
                            and chosen.strip().casefold()
                            in {"unknown", "unknown_unresolved"}
                            else "KNOWN"
                        ),
                        "key_present": True,
                        "field_paths": [path for path, _ in path_values],
                        "stage": stage,
                    }
                else:
                    values_for_id[field] = {
                        "value": None,
                        "value_state": "UNKNOWN_UNRESOLVED",
                        "key_present": True,
                        "field_paths": [path for path, _ in path_values],
                        "stage": stage,
                        "conflicting_paths": True,
                    }
            row_values_by_id[obs_id] = {
                field: value
                for field, value in values_for_id.items()
                if field in detailed_fields
            }

        unique_ids = set(ids)
        overlap = unique_ids & corrected_ids
        missing = corrected_ids - unique_ids
        duplicated = {obs_id for obs_id, count in duplicate_ids.items() if count > 1}
        for obs_id in duplicated:
            row_values_by_id.pop(obs_id, None)
        target_skip_counts[stage] = dict(sorted(skipped.items()))
        stage_records_by_id[stage] = row_values_by_id
        stage_coverage[stage] = {
            "path": relative_path,
            "sha256": actual_sha,
            "phase0_seal_declared": True,
            "artifact_record_count": record_count,
            "unique_observation_id_count": len(unique_ids),
            "missing_observation_id_count": record_count - len(ids),
            "duplicate_observation_id_count": len(duplicated),
            "corrected_cohort_denominator": len(corrected_ids),
            "cohort_id_overlap_count": len(overlap),
            "cohort_id_overlap_pct": 100 * len(overlap) / len(corrected_ids)
            if corrected_ids
            else None,
            "cohort_ids_unavailable_count": len(missing),
            "cohort_id_overlap_sha256": canonical_ids_sha256(overlap),
            "cohort_ids_unavailable_sha256": canonical_ids_sha256(missing),
            "stage_partition_overlap_counts": dict(
                Counter(corrected_partition[obs_id] for obs_id in overlap)
            ),
            "target_keys_skipped_without_decode": dict(sorted(skipped.items())),
            "status": "verified_hash_and_id_join"
            if not duplicated
            else "verified_hash_duplicate_ids_present",
        }
        field_profiles[stage] = {}
        for field, values in raw_values_by_field.items():
            profile = _value_profile(values)
            profile.update(
                {
                    "field_paths": sorted(field_paths[field]),
                    "stage_rows_with_key_count": len(field_ids_by_field[field]),
                    "n_key_present_ids": len(field_ids_by_field[field]),
                    "stage_observation_id_overlap_count": len(
                        field_ids_by_field[field]
                    ),
                    "cohort_denominator": len(corrected_ids),
                    "available_corrected_cohort_ids_missing_key_count": max(
                        0, len(overlap) - len(field_ids_by_field[field])
                    ),
                }
            )
            field_profiles[stage][field] = profile
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "schema_version": "phase2d-stage-scope-checkpoint.v1",
                "latest_completed_stage": stage,
                "preflight_all_sources_complete": True,
                "stage_coverage": stage_coverage,
                "source_hashes_verified": {
                    name: value["sha256"] for name, value in preflight.items()
                },
                "row_reason_counts_not_final": True,
            }
            checkpoint_path.write_text(
                json.dumps(
                    checkpoint,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(
                f"Stage {stage}: records={record_count}, ids={len(unique_ids)}, "
                f"cohort_overlap={len(overlap)}/{len(corrected_ids)}",
                flush=True,
            )

    # Reuse corrected target-free rows already loaded by the shared Phase 2D loader.
    # This gives an exact row-level link while reusing its input pin verification.
    corrected_stage: dict[str, dict[str, Any]] = {}
    corrected_raw_by_id = {}
    for row in corrected_rows:
        obs_id = _record_id(row)
        flattened = _stage_scalar_values(row)
        values_for_id = {}
        for field, path_values in flattened.items():
            all_stage_fields.add(field)
            field_paths.setdefault(field, set()).update(path for path, _ in path_values)
            value = path_values[-1][1]
            values_for_id[field] = {
                "value": value,
                "value_state": (
                    "SOURCE_MISSING"
                    if value is None or (isinstance(value, str) and value.strip() == "")
                    else "SEMANTICALLY_UNKNOWN"
                    if isinstance(value, str)
                    and value.strip().casefold() in {"unknown", "unknown_unresolved"}
                    else "KNOWN"
                ),
                "key_present": True,
                "field_paths": [path for path, _ in path_values],
                "stage": "corrected_TASK24",
            }
        corrected_stage[obs_id] = values_for_id
        corrected_raw_by_id[obs_id] = row
    stage_records_by_id["corrected_TASK24"] = corrected_stage

    # Convert source artifact profiles to all-cohort denominators and include fields
    # that are absent from a stage as N/A rather than fabricating zero source coverage.
    fields = sorted(all_stage_fields | set(logical_fields))
    field_stage_coverage: dict[str, Any] = {}
    contract_fields = {
        item.get("field"): item for item in consumption.get("fields", [])
    }
    for field in fields:
        by_stage = {}
        for stage in STAGE_INPUTS:
            stage_profile = field_profiles[stage].get(field)
            if stage_profile is None:
                by_stage[stage] = {
                    "status": "N_A_FIELD_NOT_IN_STAGE_SCHEMA_OR_NO_MATCHED_ROW",
                    "cohort_denominator": len(corrected_ids),
                    "stage_row_count": stage_coverage[stage]["artifact_record_count"],
                    "stage_cohort_id_overlap_count": stage_coverage[stage][
                        "cohort_id_overlap_count"
                    ],
                    "n_key_present_ids": None,
                    "n_nonmissing": None,
                }
            else:
                by_stage[stage] = {
                    "status": "OBSERVED",
                    **stage_profile,
                }
        field_stage_coverage[field] = {
            "field": field,
            "stage_coverage": by_stage,
            "phase0_field_contract": contract_fields.get(field),
            "logical_model_field": field in logical_fields,
        }

    task25_fields = {
        item.get("field") for item in consumption.get("fields", []) if item.get("field")
    }
    structurally_absent_fields = {
        item.get("field")
        for item in consumption.get("fields", [])
        if item.get("field")
        and isinstance(item.get("structured_source"), dict)
        and item["structured_source"].get("field_path") is None
        and "absent" in str(item["structured_source"].get("definition", "")).casefold()
    }
    reason_counts = {}
    for field in fields:
        counts: Counter[tuple[str, str, str]] = Counter()
        for obs_id in sorted(corrected_ids):
            statuses = {
                stage: stage_records_by_id.get(stage, {}).get(obs_id, {})
                for stage in (
                    "structured_source_candidate",
                    "parsed_F1_candidate",
                    "approved_F1",
                    "corrected_TASK24",
                )
            }
            stage_evidence = {
                stage: values[field]
                for stage, values in statuses.items()
                if field in values
            }
            if not stage_evidence:
                reason = "UNKNOWN_UNRESOLVED"
                evidence_level = "unresolved_no_stage_value"
            else:
                reason, evidence_level = _reason_for_row(
                    field,
                    stage_evidence,
                    task25_fields=task25_fields,
                    structurally_absent_fields=structurally_absent_fields,
                )
            counts[(corrected_partition[obs_id], reason, evidence_level)] += 1
        reason_counts[field] = [
            {
                "partition": partition,
                "reason": reason,
                "evidence_level": evidence_level,
                "n_rows": count,
            }
            for (partition, reason, evidence_level), count in sorted(counts.items())
        ]

    return Phase2DStageAudit(
        schema_version="phase2d-stage-audit.v1",
        field_stage_coverage={
            "fields": field_stage_coverage,
            "row_reason_counts": reason_counts,
            "cohort_denominator": len(corrected_ids),
        },
        stage_coverage={
            **stage_coverage,
            "phase0_seal_inputs_path": SEAL_INPUTS_PATH,
            "phase0_seal_inputs_sha256": sha256_file(seal_inputs_path),
            "task25_adapter": {
                "path": task25_path,
                "sha256": task25_sha,
                "scope_note": (
                    "Code-path evidence only; original pipeline absent and the full "
                    "encoded fit matrix was not persisted."
                ),
            },
            "raw_HTML": {
                "status": "NOT_AVAILABLE_NOT_REPLAYED",
                "source_depth_contract": consumption.get("source_depth", {}),
            },
        },
        task25_adapter_evidence={
            "consumption_contract_path": CONSUMPTION_CONTRACT_PATH,
            "consumption_contract_sha256": sha256_file(consumption_path),
            "fields": consumption.get("fields", []),
            "full_encoded_fit_matrix": "absent",
            "adapter_source_sha256": task25_sha,
        },
        target_sanitization={
            "target_keys_never_decoded": sorted(TARGET_KEYS),
            "skipped_target_key_counts_by_stage": target_skip_counts,
            "target_values_in_stage_rows": False,
        },
    )
