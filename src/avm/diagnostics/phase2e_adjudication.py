"""Build Phase 2E seven-field ledgers from the shared target-free cache."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

FIELDS = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)
F1_PATHS = {
    "area_basis": ("area_basis",),
    "listing_floor": ("listing_floor_claim",),
    "listing_furniture": ("listing_furnishing_claim",),
    "listing_legal_status_claim": ("listing_legal_claim",),
    "listing_house_orientation": ("listing_entrance_orientation",),
    "listing_balcony_orientation": ("listing_balcony_orientation",),
    "listing_building_tower": ("project_building_tower_key",),
}
STAGES = (
    "structured_source_candidate",
    "parsed_F1_candidate",
    "approved_F1",
    "corrected_TASK24",
)
REASONS = (
    "SOURCE_MISSING",
    "PARSER_FAILED",
    "PARSER_AMBIGUOUS",
    "POLICY_FILTERED",
    "SEMANTICALLY_UNKNOWN",
    "STRUCTURALLY_ABSENT",
    "CORRECTED_VALUE_AVAILABLE",
    "LOST_IN_ADAPTER",
    "UNKNOWN_UNRESOLVED",
)


def _key_value(trace: dict[str, Any]) -> tuple[bool, Any]:
    evidence = trace.get("evidence")
    if isinstance(evidence, dict):
        for key in (
            "value",
            "raw_value",
            "canonical_value",
            "normalized_value",
            "selected_value",
        ):
            if key in evidence:
                return True, evidence[key]
        return False, None
    if "evidence" in trace:
        return True, evidence
    return False, None


def _known(value: Any) -> bool:
    return value is not None and not (isinstance(value, str) and not value.strip())


def _normal(value: Any) -> str | None:
    if not _known(value):
        return None
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list)):
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    return str(value).strip()


def _f1_value(corrected: dict[str, Any], field: str) -> Any:
    values = corrected.get("f1_values")
    if not isinstance(values, dict):
        return None
    for key in F1_PATHS[field]:
        if key in values:
            return values[key]
    return None


def _row_reason(row: dict[str, Any], field: str, value: Any) -> tuple[str, str]:
    """Use only the canonical corrected field and explicit row provenance."""
    if _known(value):
        return "LOST_IN_ADAPTER", "corrected_f1_value_plus_pinned_zero_input_contract"
    aliases = F1_PATHS[field]
    provenance = row.get("corrected_covariates", {}).get("f1_provenance", {})
    item = next((provenance[key] for key in aliases if key in provenance), {})
    status = str(item.get("resolution_status", "")).casefold()
    adaptation = row.get("corrected_covariates", {}).get("f1_adaptation", {})
    adaptation_item = next(
        (adaptation[key] for key in aliases if key in adaptation), {}
    )
    if (
        field == "listing_floor"
        and status == "source_listing_qualitative_floor_band"
        and adaptation_item.get("treatment") == "policy_filtered"
    ):
        traces = (
            row.get("seven_fields", {})
            .get(field, {})
            .get("source_to_adapter_traces", {})
            .get("parsed_F1_candidate", [])
        )
        exact_bands = {"low_unspecified", "middle_unspecified", "high_unspecified"}
        for trace in traces:
            evidence = trace.get("evidence")
            candidate = (
                evidence.get("value") if isinstance(evidence, dict) else evidence
            )
            if candidate in exact_bands:
                return "POLICY_FILTERED", "row_level_parser_band_plus_adapter_policy"
    if status in {
        "missing_source_value",
        "no_explicit_area_basis_for_observation_area",
    }:
        return "SOURCE_MISSING", "row_level_pinned_f1_provenance"
    if status.startswith("unresolved_"):
        return "SEMANTICALLY_UNKNOWN", "row_level_pinned_f1_provenance"
    if "ambiguous" in status or "conflicting" in status:
        return "PARSER_AMBIGUOUS", "row_level_pinned_f1_provenance"
    if status in {"unsupported_or_unresolved", "semantically_unknown"}:
        return "SEMANTICALLY_UNKNOWN", "row_level_pinned_f1_provenance"
    return "UNKNOWN_UNRESOLVED", "no_row_level_reason_evidence"


def _source_context(row: dict[str, Any]) -> str | None:
    corrected = row.get("corrected_covariates", {})
    for key in ("source", "source_site", "source_name", "source_id"):
        value = corrected.get(key)
        if value not in (None, ""):
            return str(value)
    for stage_rows in row.get("stage_evidence", {}).values():
        for stage_row in stage_rows:
            for item in stage_row.get("metadata_evidence", []):
                if item.get("path") in {
                    "source",
                    "source_site",
                    "source_name",
                    "source_id",
                }:
                    if item.get("value") not in (None, ""):
                        return str(item["value"])
    return None


def _project_id(row: dict[str, Any]) -> str | None:
    """Use verified F1 project identity when the cache-level field is empty."""
    value = row.get("project_id")
    if value not in (None, ""):
        return str(value)
    f1_values = row.get("corrected_covariates", {}).get("f1_values", {})
    value = f1_values.get("project_id") if isinstance(f1_values, dict) else None
    return str(value) if value not in (None, "") else None


def _stage_field(cache_row: dict[str, Any], stage: str, field: str) -> dict[str, Any]:
    trace_rows = cache_row["seven_fields"][field]["source_to_adapter_traces"].get(
        stage, []
    )
    field_data = cache_row["seven_fields"][field]
    contract = field_data.get("adapter_evidence", {}).get("contract", {})
    contract_key = {
        "structured_source_candidate": "structured_source",
        "parsed_F1_candidate": "parsed_F1_candidate",
        "approved_F1": "approved_F1",
        "corrected_TASK24": "corrected_TASK24",
    }[stage]
    expected = contract.get(contract_key, {}).get("field_path")
    if expected:
        expected = expected.removeprefix("records[].").removesuffix(".value")
        trace_rows = [trace for trace in trace_rows if trace.get("path") == expected]
    else:
        trace_rows = []
    paths = [trace.get("path") for trace in trace_rows]
    candidates = []
    for trace in trace_rows:
        present, value = _key_value(trace)
        if present:
            candidates.append({"path": trace.get("path"), "value": value})
    nonmissing = [item for item in candidates if _known(item["value"])]
    return {
        "key_or_alias_paths": paths,
        "key_present": bool(trace_rows),
        "explicit_null_or_empty": bool(candidates) and not nonmissing,
        "nonmissing_values": nonmissing,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def build_seven_field_outputs(cache_path: Path, output_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {
        field: {
            "rows": 0,
            "partition_counts": Counter(),
            "nonmissing_by_partition": Counter(),
            "reason_counts": Counter(),
            "reason_by_partition": defaultdict(Counter),
            "provenance_status_counts": Counter(),
            "stage": {
                stage: {"key_present": 0, "explicit_null_or_empty": 0, "nonmissing": 0}
                for stage in STAGES
            },
            "stage_categories": {stage: Counter() for stage in STAGES},
            "stage_category_context": {
                stage: defaultdict(
                    lambda: {
                        "rows": 0,
                        "clusters": set(),
                        "sources": Counter(),
                        "cities": Counter(),
                        "districts": Counter(),
                        "projects": Counter(),
                    }
                )
                for stage in STAGES
            },
            "source_to_canonical_mappings": defaultdict(Counter),
            "categories": Counter(),
            "category_context": defaultdict(
                lambda: {
                    "rows": 0,
                    "clusters": set(),
                    "sources": Counter(),
                    "cities": Counter(),
                    "districts": Counter(),
                    "projects": Counter(),
                }
            ),
        }
        for field in FIELDS
    }
    ledger_path = output_dir / "provenance" / "seven_field_row_ledger.jsonl"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    with (
        cache_path.open("r", encoding="utf-8") as source,
        ledger_path.open("w", encoding="utf-8", newline="\n") as ledger,
    ):
        for line in source:
            row = json.loads(line)
            row_count += 1
            corrected = row.get("corrected_covariates", {})
            partition = row.get("partition", "UNKNOWN")
            project_id = _project_id(row)
            field_rows = {}
            for field in FIELDS:
                current = summary[field]
                current["rows"] += 1
                current["partition_counts"][partition] += 1
                field_data = row["seven_fields"][field]
                canonical = _f1_value(corrected, field)
                reason, reason_evidence = _row_reason(row, field, canonical)
                current["reason_counts"][
                    reason if reason in REASONS else "UNKNOWN_UNRESOLVED"
                ] += 1
                current["reason_by_partition"][partition][reason] += 1
                provenance = corrected.get("f1_provenance", {})
                provenance_item = next(
                    (provenance[key] for key in F1_PATHS[field] if key in provenance),
                    {},
                )
                current["provenance_status_counts"][
                    str(provenance_item.get("resolution_status", "<no status>"))
                ] += 1
                if _known(canonical):
                    current["nonmissing_by_partition"][partition] += 1
                stage_info = {
                    stage: _stage_field(row, stage, field) for stage in STAGES
                }
                source_name = _source_context(row)
                for stage, info in stage_info.items():
                    current["stage"][stage]["key_present"] += int(info["key_present"])
                    current["stage"][stage]["explicit_null_or_empty"] += int(
                        info["explicit_null_or_empty"]
                    )
                    current["stage"][stage]["nonmissing"] += int(
                        bool(info["nonmissing_values"])
                    )
                    observed_stage_values = {
                        _normal(item["value"]) for item in info["nonmissing_values"]
                    } - {None}
                    for category in observed_stage_values:
                        current["stage_categories"][stage][category] += 1
                        context = current["stage_category_context"][stage][category]
                        context["rows"] += 1
                        cluster = row.get("property_cluster_id")
                        if cluster not in (None, ""):
                            context["clusters"].add(str(cluster))
                        if source_name:
                            context["sources"][source_name] += 1
                        for key, bucket in (
                            ("city", "cities"),
                            ("district", "districts"),
                        ):
                            value = row.get(key)
                            if value not in (None, ""):
                                context[bucket][str(value)] += 1
                        if project_id:
                            context["projects"][project_id] += 1
                norm = _normal(canonical)
                if norm is not None:
                    current["categories"][norm] += 1
                    context = current["category_context"][norm]
                    context["rows"] += 1
                    cluster = row.get("property_cluster_id")
                    if cluster not in (None, ""):
                        context["clusters"].add(str(cluster))
                    if source_name:
                        context["sources"][source_name] += 1
                    for key, bucket in (
                        ("city", "cities"),
                        ("district", "districts"),
                    ):
                        value = row.get(key)
                        if value not in (None, ""):
                            context[bucket][str(value)] += 1
                    if project_id:
                        context["projects"][project_id] += 1
                    raw_values = stage_info["structured_source_candidate"][
                        "nonmissing_values"
                    ] or stage_info["parsed_F1_candidate"]["nonmissing_values"]
                    for raw_item in raw_values:
                        raw_norm = _normal(raw_item["value"])
                        if raw_norm is not None:
                            current["source_to_canonical_mappings"][raw_norm][norm] += 1
                field_rows[field] = {
                    "reason": reason,
                    "evidence_level": reason_evidence,
                    "raw_html_content_read": False,
                    "row_level_f1_provenance": next(
                        (
                            corrected.get("f1_provenance", {})[key]
                            for key in F1_PATHS[field]
                            if key in corrected.get("f1_provenance", {})
                        ),
                        None,
                    ),
                    "source_to_adapter": stage_info,
                    "corrected_f1_value": canonical,
                    "model_adapter": {
                        "contract_path": field_data.get("adapter_evidence", {}).get(
                            "path"
                        ),
                        "contract_sha256": field_data.get("adapter_evidence", {}).get(
                            "sha256"
                        ),
                        "TASK25_input": field_data.get("adapter_evidence", {})
                        .get("contract", {})
                        .get("TASK25_input"),
                    },
                }
            record = {
                "observation_id": row["observation_id"],
                "partition": partition,
                "source_listing_id": row.get("source_listing_id"),
                "property_cluster_id": row.get("property_cluster_id"),
                "city": row.get("city"),
                "district": row.get("district"),
                "project_id": project_id,
                "fields": field_rows,
                "target_values_included": False,
            }
            ledger.write(
                json.dumps(
                    record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            )
    fields_output = {}
    for field, values in summary.items():
        categories = []
        for category, count in sorted(
            values["categories"].items(), key=lambda item: (-item[1], item[0])
        ):
            context = values["category_context"][category]
            categories.append(
                {
                    "value": category,
                    "rows": count,
                    "property_cluster_support": len(context["clusters"]),
                    "source_support": dict(context["sources"].most_common()),
                    "city_support": dict(context["cities"].most_common()),
                    "district_support": dict(context["districts"].most_common()),
                    "project_support": dict(context["projects"].most_common()),
                    "disposition": "REVIEW_REQUIRED",
                    "merge_applied": False,
                }
            )
        fields_output[field] = {
            "denominator": values["rows"],
            "partition_counts": dict(values["partition_counts"]),
            "nonmissing_by_partition": dict(values["nonmissing_by_partition"]),
            "reason_counts": dict(values["reason_counts"]),
            "reason_by_partition": {
                partition: dict(counts)
                for partition, counts in values["reason_by_partition"].items()
            },
            "provenance_status_counts": dict(values["provenance_status_counts"]),
            "stage_value_coverage": values["stage"],
            "stage_categories": {
                stage: [
                    {
                        "value": category,
                        "rows": count,
                        "property_cluster_support": len(
                            values["stage_category_context"][stage][category][
                                "clusters"
                            ]
                        ),
                        "source_support": dict(
                            values["stage_category_context"][stage][category][
                                "sources"
                            ].most_common()
                        ),
                        "city_support": dict(
                            values["stage_category_context"][stage][category][
                                "cities"
                            ].most_common()
                        ),
                        "district_support": dict(
                            values["stage_category_context"][stage][category][
                                "districts"
                            ].most_common()
                        ),
                        "project_support": dict(
                            values["stage_category_context"][stage][category][
                                "projects"
                            ].most_common()
                        ),
                    }
                    for category, count in sorted(
                        values["stage_categories"][stage].items(),
                        key=lambda item: (-item[1], item[0]),
                    )
                ]
                for stage in STAGES
            },
            "observed_corrected_categories": categories,
            "source_to_canonical_mappings": [
                {
                    "source_value": raw_value,
                    "canonical_value_counts": dict(canonical_counts),
                    "row_count": sum(canonical_counts.values()),
                    "disposition": "REVIEW_REQUIRED",
                    "normalization_applied_in_phase2e": False,
                }
                for raw_value, canonical_counts in sorted(
                    values["source_to_canonical_mappings"].items(),
                    key=lambda item: (-sum(item[1].values()), item[0]),
                )
            ],
            "universal_rare_threshold_applied": False,
        }
    summary_path = output_dir / "categories" / "seven_field_category_support.json"
    _write_json(
        summary_path,
        {
            "schema_version": "phase2e-seven-field-category-support.v1",
            "cache_path": str(cache_path),
            "cache_rows_read": row_count,
            "target_values_read": False,
            "fields": fields_output,
        },
    )
    return {
        "cache_rows_read": row_count,
        "row_ledger": str(ledger_path),
        "category_summary": str(summary_path),
    }
