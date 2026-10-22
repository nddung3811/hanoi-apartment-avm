"""Phase 2D field inventory, missingness, categorical support and decision tables.

These helpers are descriptive only. They never fit estimators and accept labels
as a separate train-only mapping rather than reading targets from covariate rows.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MISSING_REASON_CLASSES = (
    "SOURCE_MISSING",
    "PARSER_FAILED",
    "POLICY_FILTERED",
    "SEMANTICALLY_UNKNOWN",
    "STRUCTURALLY_ABSENT",
    "LOST_IN_ADAPTER",
    "UNKNOWN_UNRESOLVED",
)
SEVEN_FIELDS = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)
METADATA_FIELDS = {
    "observation_id",
    "property_cluster_id",
    "source_listing_id",
    "partition",
    "anchor_id",
    "row_role",
}
CAT_FIELDS = {
    "city",
    "district",
    "project_id",
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
    "reference_fallback_level",
}
_STAGES = (
    "raw_covariates",
    "f1_values",
    "geo.geo_values",
)
_FIELD_ALIASES = {
    "area_basis": ("area_basis",),
    "listing_floor": ("listing_floor_claim", "listing_floor"),
    "listing_furniture": ("listing_furnishing_claim", "listing_furniture"),
    "listing_legal_status_claim": (
        "listing_legal_claim",
        "listing_legal_status",
    ),
    "listing_house_orientation": (
        "listing_entrance_orientation",
        "listing_house_orientation",
    ),
    "listing_balcony_orientation": ("listing_balcony_orientation",),
    "listing_building_tower": (
        "project_building_tower_key",
        "listing_building_tower",
    ),
}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, float):
        return not math.isfinite(value)
    return False


def _is_semantic_unknown(value: Any) -> bool:
    return isinstance(value, str) and value.strip().casefold() in {
        "unknown",
        "unknown_unresolved",
    }


def classify_row_missing_reason(stage_evidence: dict[str, Any]) -> dict[str, str]:
    """Classify a missing final value only from explicit ID-linked stage facts."""
    if stage_evidence.get("semantic_unknown") is True:
        return {
            "reason": "SEMANTICALLY_UNKNOWN",
            "evidence_level": "id_linked_value",
        }
    if (
        stage_evidence.get("adapter_lost") is True
        and stage_evidence.get("upstream_nonmissing") is True
    ):
        return {
            "reason": "LOST_IN_ADAPTER",
            "evidence_level": "id_linked_stage_transition",
        }
    if stage_evidence.get("policy_filtered") is True:
        return {
            "reason": "POLICY_FILTERED",
            "evidence_level": "id_linked_policy_trace",
        }
    if stage_evidence.get("parser_failed") is True:
        return {
            "reason": "PARSER_FAILED",
            "evidence_level": "id_linked_parser_trace",
        }
    if stage_evidence.get("structured_field_absent") is True:
        return {
            "reason": "STRUCTURALLY_ABSENT",
            "evidence_level": "stage_schema",
        }
    if (
        stage_evidence.get("source_key_present") is True
        and stage_evidence.get("source_value_missing") is True
    ):
        return {"reason": "SOURCE_MISSING", "evidence_level": "id_linked_source"}
    return {
        "reason": "UNKNOWN_UNRESOLVED",
        "evidence_level": "unresolved",
    }


def _flat_values(row: dict[str, Any], field: str) -> list[tuple[str, Any]]:
    values: list[tuple[str, Any]] = []
    aliases = _FIELD_ALIASES.get(field, (field,))
    for stage in _STAGES:
        node: Any = row
        for part in stage.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            for alias in aliases:
                if alias in node:
                    values.append((stage, node[alias]))
                    break
    if field in row and field not in {"asking_price_vnd", "target_vnd"}:
        values.append(("corrected_TASK24_top_level", row[field]))
    elif field in _FIELD_ALIASES:
        for alias in aliases:
            if alias in row:
                values.append(("corrected_TASK24_top_level", row[alias]))
                break
    return values


def _representative_value(row: dict[str, Any], field: str) -> Any:
    """Use explicit model/canonical field first, otherwise latest observed stage."""
    if field in row and field not in {"asking_price_vnd", "target_vnd"}:
        return row[field]
    for alias in _FIELD_ALIASES.get(field, ()):
        if alias in row:
            return row[alias]
    stages = _flat_values(row, field)
    return stages[-1][1] if stages else None


def _q(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _numeric_summary(values: list[Any]) -> dict[str, Any]:
    numeric = [
        float(value)
        for value in values
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ]
    return {
        "n": len(numeric),
        "min": min(numeric) if numeric else None,
        "p01": _q(numeric, 0.01),
        "p25": _q(numeric, 0.25),
        "median": _q(numeric, 0.50),
        "p75": _q(numeric, 0.75),
        "p99": _q(numeric, 0.99),
        "max": max(numeric) if numeric else None,
        "distinct": len(set(numeric)),
    }


def _stage_reason(item: dict[str, Any]) -> tuple[str, list[str]]:
    """Classify only where the sealed evidence explicitly supports a reason."""
    evidence = item.get("stage_evidence") or {}
    source = evidence.get("structured_source") or {}
    text = str(item.get("source_or_missing_reason", "")).casefold()
    classes: list[str] = []
    if any(
        token in text
        for token in (
            "policy_filtered",
            "filtered",
            "withheld",
            "unsupported",
            "conflicting",
        )
    ):
        classes.append("POLICY_FILTERED")
    if "parser" in text or "parse failed" in text:
        classes.append("PARSER_FAILED")
    if any(
        token in text
        for token in ("semantically", "ambiguous", "not verified", "differs from")
    ):
        classes.append("SEMANTICALLY_UNKNOWN")
    if (
        source.get("field_path") is None
        and "absent" in str(source.get("definition", "")).casefold()
    ):
        classes.append("STRUCTURALLY_ABSENT")
    task25 = (item.get("stage_status") or {}).get("TASK25_input")
    if item.get("field") in SEVEN_FIELDS and task25 in {
        "CONSTANT_UNKNOWN",
        "CONSTANT_UNKNOWN_COLUMN",
    }:
        # Historical TASK25 adapter is explicitly pinned to None for these fields.
        classes.append("LOST_IN_ADAPTER")
    if not classes and source.get("n_nonmissing") == 0:
        classes.append("SOURCE_MISSING")
    if not classes:
        classes.append("UNKNOWN_UNRESOLVED")
    return classes[0], classes


def _field_values(
    rows: tuple[dict[str, Any], ...] | list[dict[str, Any]], field: str
) -> list[Any]:
    return [_representative_value(row, field) for row in rows]


def _train_target_summaries(
    rows: list[dict[str, Any]], labels: dict[str, float], field: str
) -> dict[str, Any]:
    by_missing: dict[str, list[float]] = {"missing": [], "known": []}
    city_district_project: dict[tuple[str, str, str, str], list[float]] = defaultdict(
        list
    )
    for row in rows:
        obs_id = str(row.get("observation_id"))
        if obs_id not in labels:
            continue
        y = float(labels[obs_id])
        if not math.isfinite(y):
            raise ValueError("Nonfinite training target in labels map")
        is_missing = _is_missing(_representative_value(row, field))
        by_missing["missing" if is_missing else "known"].append(y)
        key = (
            str(row.get("city") or "UNKNOWN"),
            str(row.get("district") or "UNKNOWN"),
            str(row.get("project_id") or "UNKNOWN"),
            "missing" if is_missing else "known",
        )
        city_district_project[key].append(y)
    result = {}
    for name, values in by_missing.items():
        result[name] = {
            "n": len(values),
            "median": _q(values, 0.5),
            "p25": _q(values, 0.25),
            "p75": _q(values, 0.75),
            "p90": _q(values, 0.90),
            "mean": sum(values) / len(values) if values else None,
        }
    result["city_district_project_descriptive"] = [
        {
            "city": city,
            "district": district,
            "field_status": status,
            "n": len(values),
            "target_median": _q(values, 0.5),
        }
        for (city, district, project, status), values in sorted(
            city_district_project.items()
        )
    ]
    result["interpretation"] = "descriptive_train_only_not_causal"
    return result


def _location_missingness(
    rows: list[dict[str, Any]], field: str
) -> list[dict[str, Any]]:
    strata: dict[tuple[str, str, str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        key = (
            str(row.get("partition", "unknown")),
            str(row.get("city") or "UNKNOWN"),
            str(row.get("district") or "UNKNOWN"),
            str(row.get("project_id") or "UNKNOWN"),
        )
        value = _representative_value(row, field)
        strata[key]["n"] += 1
        if _is_missing(value):
            strata[key]["missing"] += 1
        elif _is_semantic_unknown(value):
            strata[key]["semantic_unknown"] += 1
        else:
            strata[key]["known"] += 1
    output = [
        {
            "partition": key[0],
            "city": key[1],
            "district": key[2],
            "project_id": key[3],
            **dict(counts),
        }
        for key, counts in sorted(strata.items())
    ]
    return output


def _co_missing_patterns(
    rows: list[dict[str, Any]], fields: list[str]
) -> dict[str, Any]:
    modeling_fields = [field for field in fields if field not in METADATA_FIELDS]
    result = {}
    for partition in ("train", "validation", "test"):
        subset = [row for row in rows if row.get("partition") == partition]
        patterns = Counter(
            tuple(
                field
                for field in modeling_fields
                if _is_missing(_representative_value(row, field))
            )
            for row in subset
        )
        result[partition] = {
            "row_denominator": len(subset),
            "any_model_field_missing_n": sum(
                count for pattern, count in patterns.items() if pattern
            ),
            "any_model_field_missing_pct": (
                100
                * sum(count for pattern, count in patterns.items() if pattern)
                / len(subset)
                if subset
                else None
            ),
            "fully_observed_n": patterns.get((), 0),
            "patterns": [
                {"missing_fields": list(pattern), "n_rows": count}
                for pattern, count in patterns.most_common(50)
            ],
            "unique_pattern_count": len(patterns),
            "rows_in_patterns_not_shown": max(
                0,
                sum(patterns.values())
                - sum(count for _, count in patterns.most_common(50)),
            ),
            "field_count": len(modeling_fields),
            "metadata_excluded": sorted(METADATA_FIELDS),
            "semantic_UNKNOWN_is_not_counted_as_null_missing": True,
            "sparse_field_warning": (
                "Near-universal any-missing share can be driven by sparse fields; "
                "read patterns and per-field denominators."
                if subset
                and sum(count for pattern, count in patterns.items() if pattern)
                / len(subset)
                >= 0.9
                else None
            ),
        }
    return result


def _categorical_tables(
    rows: list[dict[str, Any]], fields: list[str]
) -> dict[str, Any]:
    partitions = ("train", "validation", "test")
    out: dict[str, Any] = {}
    for field in fields:
        values_by_partition: dict[str, list[tuple[str, str, str]]] = {
            part: [] for part in partitions
        }
        for row in rows:
            part = str(row.get("partition", "unknown"))
            value = _representative_value(row, field)
            if part in values_by_partition and not _is_missing(value):
                values_by_partition[part].append(
                    (
                        str(value),
                        str(row.get("property_cluster_id") or ""),
                        str(row.get("observation_id") or ""),
                    )
                )
        train_values = {value for value, _, _ in values_by_partition["train"]}
        table = {}
        for part in partitions:
            counts = Counter(value for value, _, _ in values_by_partition[part])
            cluster_counts: dict[str, set[str]] = defaultdict(set)
            city_counts: dict[str, Counter[str]] = defaultdict(Counter)
            project_counts: dict[str, Counter[str]] = defaultdict(Counter)
            source_counts: dict[str, Counter[str]] = defaultdict(Counter)
            for value, cluster, _ in values_by_partition[part]:
                if cluster:
                    cluster_counts[value].add(cluster)
            for row in rows:
                if row.get("partition") != part:
                    continue
                value = _representative_value(row, field)
                if _is_missing(value):
                    continue
                label = str(value)
                city = row.get("city")
                project = row.get("project_id")
                source = (
                    row.get("source")
                    or row.get("source_site")
                    or row.get("source_name")
                )
                if city is not None:
                    city_counts[label][str(city)] += 1
                if project is not None:
                    project_counts[label][str(project)] += 1
                if source is not None:
                    source_counts[label][str(source)] += 1
            n = len(values_by_partition[part])
            categories = [
                {
                    "value": value,
                    "n_rows": count,
                    "row_share": count / n if n else None,
                    "n_property_clusters": len(cluster_counts[value]),
                    "top_cities": city_counts[value].most_common(5),
                    "top_projects": project_counts[value].most_common(5),
                    "top_sources": source_counts[value].most_common(5),
                    "rare_lt_5_rows": count < 5,
                    "novel_vs_train": part != "train" and value not in train_values,
                }
                for value, count in sorted(
                    counts.items(), key=lambda item: (-item[1], item[0])
                )
            ]
            table[part] = {
                "n_nonmissing": n,
                "missing_n": sum(
                    1
                    for row in rows
                    if row.get("partition") == part
                    and _is_missing(_representative_value(row, field))
                ),
                "cardinality": len(counts),
                "categories": categories,
                "novel_category_count_vs_train": sum(
                    item["novel_vs_train"] for item in categories
                ),
            }
        all_counts = Counter(
            value for part in partitions for value, _, _ in values_by_partition[part]
        )
        out[field] = {
            "partitions": table,
            "pooled_cardinality": len(all_counts),
            "rare_tail_rows_lt5": sum(
                count for count in all_counts.values() if count < 5
            ),
            "target_encoding_performed": False,
        }
    return out


def _decision_templates(
    missingness: dict[str, Any], seven: dict[str, Any]
) -> list[dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    for field in sorted(missingness):
        entry = missingness[field]
        decisions.append(
            {
                "id": f"FIELD-{field}",
                "question": (
                    f"Field `{field}`: what explains observed missingness and does "
                    "the known subset have adequate provenance/support?"
                ),
                "evidence": {
                    "missingness_artifact_field": field,
                    "stage_evidence": entry["stage_evidence"],
                },
                "observation": {
                    "partition_counts": entry["by_partition"],
                    "row_missing_reason": entry["row_missing_reason"],
                    "stage_reason_classes_supported": entry[
                        "stage_reason_classes_supported"
                    ],
                },
                "possible_explanations": entry["source_reason_texts"]
                or [
                    "Unknown; current evidence cannot separate source, parser, policy, "
                    "or adapter causes."
                ],
                "confounders": [
                    "source/city/project composition",
                    "semantic coverage",
                    "selection into corrected cohort",
                ],
                "possible_actions": [
                    "retain missing state",
                    "trace source/parser/policy stage",
                    "consider recovery only after provenance review",
                ],
                "controlled_experiment": (
                    "After EDA review, compare one predeclared handling choice with "
                    "the frozen group-safe train-only protocol; not run in Phase 2D."
                ),
                "metric": (
                    "Paired outer Group-OOF log error and raw-price MAE, with coverage "
                    "and subgroup guardrails."
                ),
                "leakage_risk": (
                    "Use only training labels for development; no validation/test "
                    "target in decision formation."
                ),
                "what_not_to_conclude": (
                    "Descriptive association is not causal; missingness does not "
                    "establish value or permission to enable a field."
                ),
            }
        )
    return decisions


def analyze_phase2d_fields(
    data: Any, train_labels: Any | None = None, *, stage_audit: Any | None = None
) -> dict[str, Any]:
    """Build field-level evidence tables from Phase2DData and optional train labels."""
    rows = list(data.corrected_rows)
    u0_rows = list(data.u0_rows)
    if any("asking_price_vnd" in row or "target_vnd" in row for row in rows):
        raise ValueError("Covariate rows must not contain target fields")
    train_rows = [row for row in rows if row.get("partition") == "train"]
    labels: dict[str, float] = {}
    if train_labels is not None:
        if getattr(train_labels, "target_field", None) != "asking_price_vnd":
            raise ValueError("Unexpected train label target field")
        labels = dict(train_labels.labels)
        train_ids = {str(row.get("observation_id")) for row in train_rows}
        if set(labels) != train_ids:
            raise ValueError("Train labels must cover exactly the corrected train IDs")
        if any(
            row.get("partition") != "train"
            for row in rows
            if str(row.get("observation_id")) in labels
        ):
            raise ValueError("A nontrain observation is present in the label map")

    inventory = [dict(item) for item in data.field_inventory]
    fields = sorted({str(item.get("field")) for item in inventory if item.get("field")})
    row_fields = set()
    for row in [*rows, *u0_rows]:
        row_fields.update(
            key for key in row if key not in {"asking_price_vnd", "target_vnd"}
        )
        for path in _STAGES:
            node: Any = row
            for part in path.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            if isinstance(node, dict):
                row_fields.update(
                    key for key in node if key not in {"asking_price_vnd", "target_vnd"}
                )
    fields = sorted(set(fields) | row_fields)
    inventory_by_field = {str(item["field"]): item for item in inventory}
    stage_field_map = (
        stage_audit.field_stage_coverage.get("fields", {})
        if stage_audit is not None
        else {}
    )
    if stage_audit is not None:
        fields = sorted(set(fields) | set(stage_field_map))
    for field in fields:
        inventory_by_field.setdefault(
            field,
            {
                "field": field,
                "observed_values_in_corrected_artifact_stages": [],
                "stage_status": {
                    stage: "UNKNOWN_UNRESOLVED"
                    for stage in (
                        "structured_source_candidate",
                        "parsed_F1_candidate",
                        "approved_F1",
                        "corrected_TASK24",
                        "TASK25_input",
                        "encoded_matrix",
                        "booster_split_use",
                    )
                },
                "source_or_missing_reason": "UNKNOWN_UNRESOLVED",
                "consumption_status": "NOT_CONSUMED",
                "logical_model_field": False,
                "stage_evidence": None,
                "reason_provenance": "not_evidenced",
            },
        )
        inventory_by_field[field].setdefault(
            "field_role",
            "identifier_or_partition_metadata"
            if field in METADATA_FIELDS
            else "source_or_modeling_candidate",
        )
        inventory_by_field[field]["field_role"] = (
            "identifier_or_partition_metadata"
            if field in METADATA_FIELDS
            else "source_or_modeling_candidate"
        )
        inventory_by_field[field]["anchor_availability"] = {
            "corrected_t00_covariates": any(
                not _is_missing(_representative_value(row, field)) for row in rows
            ),
            "u0_historical_covariates": any(
                not _is_missing(_representative_value(row, field)) for row in u0_rows
            ),
        }
        inventory_by_field[field]["field_role_exclusion_reason"] = (
            "Identifier, partition or provenance metadata; excluded from feature "
            "analysis."
            if field in METADATA_FIELDS
            else None
        )
        inventory_by_field[field].setdefault(
            "excluded_from_modeling_reason",
            "identifier/partition/provenance metadata; never a model feature"
            if field in METADATA_FIELDS
            else None,
        )
        if field in stage_field_map:
            inventory_by_field[field]["stage_level_observed_coverage"] = (
                stage_field_map[field]
            )
            inventory_by_field[field]["row_missing_reason_counts"] = (
                stage_audit.field_stage_coverage.get("row_reason_counts", {}).get(
                    field, []
                )
            )
        logical_contract_present = field in {
            name
            for name, details in stage_field_map.items()
            if details.get("logical_model_field")
        }
        inventory_by_field[field]["logical_contract_presence"] = (
            "PRESENT_IN_34_FIELD_ANCHOR_ORDER"
            if logical_contract_present
            else "NOT_IN_LOGICAL_FEATURE_ORDER"
        )
        inventory_by_field[field]["source_information_consumption_status"] = (
            "NOT_CONSUMED_CONSTANT_UNKNOWN"
            if field in SEVEN_FIELDS
            else "MODEL_MATRIX_PRESENCE_DOES_NOT_PROVE_ESTIMATOR_SPLIT_USE"
            if logical_contract_present
            else "NOT_A_LOGICAL_MODEL_FIELD"
        )
        inventory_by_field[field]["estimator_split_use_status"] = (
            "ZERO_SPLITS_PINNED"
            if field in SEVEN_FIELDS
            and (inventory_by_field[field].get("stage_status") or {}).get(
                "booster_split_use"
            )
            == "ZERO_SPLITS"
            else "UNKNOWN_UNRESOLVED_FROM_AVAILABLE_PINNED_EVIDENCE"
            if logical_contract_present
            else "NOT_APPLICABLE"
        )

    missingness: dict[str, Any] = {}
    for field in fields:
        item = inventory_by_field[field]
        by_partition: dict[str, Any] = {}
        stage_reason_classes = _stage_reason(item)[1]
        for part in ("train", "validation", "test"):
            subset = [row for row in rows if row.get("partition") == part]
            vals = [_representative_value(row, field) for row in subset]
            missing_n = sum(_is_missing(value) for value in vals)
            observed_stage = Counter(
                stage
                for row in subset
                for stage, value in _flat_values(row, field)
                if not _is_missing(value)
            )
            known = [value for value in vals if not _is_missing(value)]
            by_partition[part] = {
                "n": len(subset),
                "missing_n": missing_n,
                "missing_pct": 100 * missing_n / len(subset) if subset else None,
                "known_n": len(known),
                "semantic_unknown_n": sum(
                    _is_semantic_unknown(value) for value in vals
                ),
                "known_pct": 100 * len(known) / len(subset) if subset else None,
                "observed_stage_nonmissing_counts": dict(
                    sorted(observed_stage.items())
                ),
                "stage_reason_counts": (
                    [
                        item
                        for item in stage_audit.field_stage_coverage.get(
                            "row_reason_counts", {}
                        ).get(field, [])
                        if item["partition"] == part
                    ]
                    if stage_audit is not None
                    else []
                ),
            }
        u0_by_partition = {}
        for part in ("train", "validation"):
            subset = [row for row in u0_rows if row.get("partition") == part]
            vals = [_representative_value(row, field) for row in subset]
            missing_n = sum(_is_missing(value) for value in vals)
            u0_by_partition[part] = {
                "n": len(subset),
                "missing_n": missing_n,
                "missing_pct": 100 * missing_n / len(subset) if subset else None,
                "semantic_unknown_n": sum(
                    _is_semantic_unknown(value) for value in vals
                ),
                "known_n": sum(not _is_missing(value) for value in vals),
            }
        all_values = [_representative_value(row, field) for row in rows]
        nonmissing = [value for value in all_values if not _is_missing(value)]
        numeric = _numeric_summary(nonmissing)
        categories = Counter(str(value) for value in nonmissing)
        missingness[field] = {
            "field": field,
            "semantic_type_observed": "numeric"
            if numeric["n"] == len(nonmissing) and numeric["n"]
            else ("categorical" if nonmissing else "unknown"),
            "by_partition": by_partition,
            "u0_historical_covariate_coverage_by_partition": u0_by_partition,
            "stage_evidence": item.get("stage_evidence"),
            "stage_reason_classes_supported": stage_reason_classes,
            "row_missing_reason": "UNKNOWN_UNRESOLVED",
            "source_reason_texts": [item.get("source_or_missing_reason")]
            if item.get("source_or_missing_reason") not in (None, "UNKNOWN_UNRESOLVED")
            else [],
            "known_value_numeric_summary": numeric if numeric["n"] else None,
            "semantic_unknown_n": sum(
                _is_semantic_unknown(value) for value in all_values
            ),
            "known_value_cardinality": len(categories),
            "missingness_by_city_district_project": _location_missingness(rows, field),
            "known_value_top_categories": [
                {"value": value, "n": n} for value, n in categories.most_common(30)
            ]
            if numeric["n"] != len(nonmissing)
            else [],
            "consumption_status": item.get("consumption_status", "NOT_CONSUMED"),
            "model_consumption_detail": (
                "logical_matrix_input_constant_unknown_no_booster_splits"
                if item.get("field") in SEVEN_FIELDS
                and (item.get("stage_status") or {}).get("booster_split_use")
                == "ZERO_SPLITS"
                else item.get("consumption_status", "NOT_CONSUMED")
            ),
            "target_summary_train_only": _train_target_summaries(
                train_rows, labels, field
            )
            if labels
            else None,
            "target_summary_by_row_missing_reason_train_only": (
                {
                    "UNKNOWN_UNRESOLVED": {
                        "target_summary": _train_target_summaries(
                            train_rows, labels, field
                        )["missing"],
                        "reason_note": (
                            "Null rows lack row-level stage provenance; no source, "
                            "parser or policy reason is assigned per observation."
                        ),
                    }
                }
                if labels
                else None
            ),
            "target_summary_scope": "train_only"
            if labels
            else "not_computed_labels_not_loaded",
            "reason_note": (
                "Per-row missing reason is UNKNOWN_UNRESOLVED unless an ID-linked "
                "stage trace exists; listed stage classes are global pinned evidence."
            ),
        }

    seven: dict[str, Any] = {}
    for field in SEVEN_FIELDS:
        item = inventory_by_field.get(field, {})
        vals_by_stage: dict[str, list[Any]] = defaultdict(list)
        for row in rows:
            for stage, value in _flat_values(row, field):
                vals_by_stage[stage].append(value)
        counts = {
            stage: {
                "n_rows_with_stage_key": len(values),
                "n_nonmissing": sum(not _is_missing(value) for value in values),
                "n_missing_or_unknown": sum(_is_missing(value) for value in values),
                "cardinality": len(
                    {str(value) for value in values if not _is_missing(value)}
                ),
                "top_values": [
                    {"value": value, "n": n}
                    for value, n in Counter(
                        str(v) for v in values if not _is_missing(v)
                    ).most_common(25)
                ],
            }
            for stage, values in sorted(vals_by_stage.items())
        }
        audit_classes = (
            _stage_reason(item)
            if item
            else ("UNKNOWN_UNRESOLVED", ["UNKNOWN_UNRESOLVED"])
        )
        seven[field] = {
            "source_to_model_stage_evidence": item.get("stage_evidence"),
            "observed_corrected_artifact_stages": counts,
            "pinned_stage_status": item.get("stage_status", {}),
            "missing_reason_classes_supported": audit_classes[1],
            "missing_reason_text": item.get(
                "source_or_missing_reason", "UNKNOWN_UNRESOLVED"
            ),
            "known_subset_sufficient_for_modeling_research": (
                "not_decided_in_data_eda_only; compare provenance, support and "
                "cohort breadth before future review"
            ),
            "recoverability": (
                "Potentially recoverable only where source-stage evidence exists; "
                "no parser replay or field enabling performed."
            ),
            "semantic_consistency": (
                "Unverified unless a pinned semantic adjudication is present; "
                "listing claims are not treated as verified facts."
            ),
            "source_html_census_available": False,
            "historical_adapter_behavior": (
                "TASK25 model adapter maps this field to None; historical intent "
                "before adapter is unknown."
            ),
            "effective_tree_use": (item.get("stage_status") or {}).get(
                "booster_split_use", "UNKNOWN_UNRESOLVED"
            ),
        }

    cat_fields = sorted(
        (
            (set(fields) & CAT_FIELDS)
            | {
                field
                for field in fields
                if missingness[field]["semantic_type_observed"] == "categorical"
            }
            | set(SEVEN_FIELDS)
        )
        - METADATA_FIELDS
    )
    categories = _categorical_tables(rows, cat_fields)
    for field, audit in seven.items():
        known_rows = [
            row
            for row in train_rows
            if not _is_missing(_representative_value(row, field))
        ]
        known_clusters = {
            str(row.get("property_cluster_id"))
            for row in known_rows
            if row.get("property_cluster_id") not in (None, "")
        }
        known_cities = Counter(str(row.get("city") or "UNKNOWN") for row in known_rows)
        known_projects = Counter(
            str(row.get("project_id") or "UNKNOWN") for row in known_rows
        )
        values = Counter(str(_representative_value(row, field)) for row in known_rows)
        largest_category = max(values.values(), default=0)
        train_known_n = len(known_rows)
        if field in {"listing_furniture", "listing_legal_status_claim"}:
            judgment = (
                "exploratory_research_possible_for_observed_supported_categories; "
                "broad observed coverage does not authorize model adoption; verify "
                "claim semantics and source/city/project representativeness"
            )
        elif field == "area_basis":
            judgment = (
                "exploratory_only_sparse_two_category_subset; not representative "
                "evidence for adoption; semantics and source coverage unresolved"
            )
        else:
            judgment = (
                "limited_coverage_exploratory_only; insufficient to support rare "
                "category or semantic claims; no universal minimum-N asserted"
            )
        audit["known_subset_sufficiency"] = judgment
        audit["train_known_support"] = {
            "train_denominator": len(train_rows),
            "known_rows": train_known_n,
            "known_row_share": train_known_n / len(train_rows) if train_rows else None,
            "property_clusters": len(known_clusters),
            "distinct_observed_values": len(values),
            "largest_category_rows": largest_category,
            "largest_category_share_of_known": (
                largest_category / train_known_n if train_known_n else None
            ),
            "top_cities_by_known_rows": known_cities.most_common(10),
            "top_projects_by_known_rows": known_projects.most_common(10),
            "support_limit": (
                "Descriptive support only; no universal minimum-N or independent "
                "cluster threshold is asserted. Rare categories and semantic validity "
                "remain unverified."
            ),
        }
        audit["known_subset_sufficient_for_modeling_research"] = judgment
    gaps = []
    for field in fields:
        item = inventory_by_field[field]
        gap_class = (
            "G_COMPARABLE_REFERENCE"
            if "reference" in field
            else (
                "D_SPATIAL_GEO"
                if any(
                    token in field
                    for token in (
                        "distance_",
                        "poi_",
                        "road_",
                        "parks_",
                        "schools_",
                        "hospitals_",
                        "malls_",
                        "river",
                        "lake",
                        "coast",
                    )
                )
                else (
                    "C_ADMINISTRATIVE"
                    if field in {"city", "district", "district_missing"}
                    else (
                        "B_PROJECT_BUILDING"
                        if field
                        in {
                            "project_id",
                            "listing_building_tower",
                            "project_cluster_count_log1p",
                        }
                        else (
                            "E_MISSING_RELIABILITY"
                            if field in SEVEN_FIELDS or "missing" in field
                            else (
                                "F_DERIVED_STRUCTURAL"
                                if field
                                in {
                                    "area_log",
                                    "area_times_reference_price_log",
                                    "reference_support_clusters_log1p",
                                }
                                else "A_UNIT_LEVEL"
                            )
                        )
                    )
                )
            )
        )
        gaps.append(
            {
                "field_or_information": field,
                "opportunity_group": gap_class,
                "available_raw_information": item.get(
                    "observed_values_in_corrected_artifact_stages", []
                ),
                "parsed": item.get("stage_status", {}).get(
                    "parsed_F1_candidate", "UNKNOWN_UNRESOLVED"
                ),
                "canonical": item.get("stage_status", {}).get(
                    "approved_F1", "UNKNOWN_UNRESOLVED"
                ),
                "corrected": item.get("stage_status", {}).get(
                    "corrected_TASK24", "UNKNOWN_UNRESOLVED"
                ),
                "currently_consumed": item.get("consumption_status", "NOT_CONSUMED"),
                "lost_in_pipeline": "LOST_IN_ADAPTER" in _stage_reason(item)[1],
                "engineerable_from_current_data": (
                    "Proposal only; requires evidence review."
                ),
                "needs_new_data": (
                    "Unknown until source completeness and approved provenance are "
                    "established."
                ),
                "leakage_risk": (
                    "Check collection/availability timestamp and target derivation "
                    "before any future use."
                ),
                "domain_hypothesis": "Unresolved; see field-specific decision row.",
                "proposed_experiment": (
                    "None in Phase 2D; defer until user review and a predeclared "
                    "protocol."
                ),
            }
        )

    decisions = _decision_templates(missingness, seven)
    preprocessing = [
        {
            "rank": rank,
            "proposal": proposal,
            "evidence": evidence,
            "information_gain": "unknown until controlled comparison",
            "complexity": complexity,
            "risk": risk,
            "status": "proposal_only_not_run",
        }
        for rank, proposal, evidence, complexity, risk in [
            (
                1,
                "Trace seven-field source/parser/policy/adapter stage transitions",
                "Pinned Phase0 stage contract; seven final fields map to UNKNOWN",
                "medium",
                "semantic/provenance risk",
            ),
            (
                2,
                "Compare native missing state with explicit missing indicators",
                "Full per-field and train-only missingness tables",
                "low",
                "may encode source/market proxy",
            ),
            (
                3,
                "Review semantic UNKNOWN versus source-missing labels",
                "Field reason classes and parser policy evidence",
                "medium",
                "conflating states creates misleading signal",
            ),
            (
                4,
                "Review rare-category handling versus current one-hot behavior",
                "Train support and validation/test novelty",
                "medium",
                "group support/novelty risk",
            ),
            (
                5,
                "Compare raw versus transformed numeric inputs only after "
                "semantic/range review",
                "Target/numeric EDA owned by B",
                "medium",
                "transformation may obscure legitimate tails",
            ),
            (
                6,
                "Review raw versus log target and robust objectives",
                "Train-only target distribution owned by B",
                "medium",
                "objective and calibration tradeoff",
            ),
            (
                7,
                "Consider scaling only for algorithms where it is relevant",
                "Numeric field ranges and fixed baseline preprocessing",
                "low",
                "algorithm dependence",
            ),
            (
                8,
                "Set source-based outlier review rules",
                "Quality/outlier evidence owned by B",
                "high",
                "deleting legitimate tails",
            ),
        ]
    ]
    feature_backlog = [
        {
            "rank": i,
            "proposal": p,
            "finding": f,
            "complexity": c,
            "risk": r,
            "status": "proposal_only_not_created",
        }
        for i, (p, f, c, r) in enumerate(
            [
                (
                    "Normalized categorical values with retained source audit",
                    "category normalization/novelty and source distinctions",
                    "medium",
                    "semantic collapse",
                ),
                (
                    "Coverage or confidence indicators for recovered claims",
                    "stage coverage differs across source/parser/approved artifacts",
                    "medium",
                    "proxy/source leakage",
                ),
                (
                    "Reason-specific missing indicators",
                    "field-level missingness reasons are not interchangeable",
                    "low",
                    "reason provenance may be unresolved",
                ),
                (
                    "Area per bedroom or structural regimes",
                    "area/room relationship requires B structural evidence",
                    "low",
                    "unstable small denominators",
                ),
                (
                    "Project-relative structural summaries",
                    "within-project support may be sparse; assess only after "
                    "project coverage",
                    "high",
                    "group leakage if computed across query rows",
                ),
            ],
            start=1,
        )
    ]
    return {
        "schema_version": "phase2d-field-audit.v1",
        "missing_reason_taxonomy": {
            "row_or_stage_reasons": list(MISSING_REASON_CLASSES),
            "consumption_status_is_orthogonal": True,
            "not_consumed_is_consumption_status_not_missing_reason": True,
        },
        "scope": {
            "anchor": "corrected_t00_20261010",
            "covariates": "train+validation+test",
            "targets": "exact train IDs only" if labels else "not loaded",
            "model_fit_count": 0,
            "candidate_experiments": 0,
        },
        "inventory": [
            inventory_by_field[field]
            | {
                "semantic_type_observed": missingness[field]["semantic_type_observed"],
                "known_value_cardinality": missingness[field][
                    "known_value_cardinality"
                ],
                "known_value_numeric_summary": missingness[field][
                    "known_value_numeric_summary"
                ],
                "known_value_top_categories": missingness[field][
                    "known_value_top_categories"
                ],
                "fit_derived": "unknown_without_field_lineage",
                "target_derived": "unknown_without_field_lineage",
                "leakage_risk": (
                    "Check temporal/source provenance before any future use."
                ),
                "potentially_useful": "hypothesis only; not established",
                "requires_enrichment": "unknown until provenance and coverage review",
            }
            for field in fields
        ],
        "target_role_inventory": {
            "scope": "train target source only; validation/test values withheld",
            "fields": [
                {
                    "field": "asking_price_vnd",
                    "field_role": "TARGET_OUTCOME",
                    "train_available_n": len(labels),
                    "validation_status": "WITHHELD_NOT_DECODED",
                    "test_status": "WITHHELD_NOT_DECODED",
                    "feature_input": False,
                    "source_path": getattr(train_labels, "source_path", None),
                    "source_sha256": getattr(train_labels, "source_sha256", None),
                    "ids_sha256": getattr(train_labels, "observation_ids_sha256", None),
                },
                {
                    "field": "log_asking_price_vnd",
                    "field_role": "TRAIN_TARGET_DERIVED_OUTCOME",
                    "train_available_n": len(labels),
                    "validation_status": "NOT_COMPUTED",
                    "test_status": "NOT_COMPUTED",
                    "feature_input": False,
                    "diagnostic_summary_status": "COMPUTED_TRAIN_ONLY",
                    "row_column_materialized": False,
                    "derivation": (
                        "log(asking_price_vnd); no derivation executed in this EDA"
                    ),
                },
                {
                    "field": "price_per_m2_target",
                    "field_role": "TARGET_DERIVED_OUTCOME",
                    "train_available_n": len(labels),
                    "validation_status": "NOT_COMPUTED",
                    "test_status": "NOT_COMPUTED",
                    "feature_input": False,
                    "diagnostic_summary_status": "COMPUTED_TRAIN_ONLY",
                    "row_column_materialized": False,
                    "derivation": "asking_price_vnd / area_m2; not computed",
                },
            ],
        },
        "missingness": missingness,
        "stage_audit": (
            {
                "schema_version": stage_audit.schema_version,
                "stage_coverage": stage_audit.stage_coverage,
                "field_stage_coverage": stage_audit.field_stage_coverage,
                "target_sanitization": stage_audit.target_sanitization,
                "task25_adapter_evidence": stage_audit.task25_adapter_evidence,
            }
            if stage_audit is not None
            else None
        ),
        "co_missing_patterns": _co_missing_patterns(rows, fields),
        "seven_field_audit": seven,
        "categorical_support": categories,
        "feature_gap": gaps,
        "decision_matrix": decisions,
        "preprocessing_backlog": preprocessing,
        "feature_engineering_backlog": feature_backlog,
        "data_fixes_before_modeling": [
            {
                "action": (
                    "Establish per-field source/parser/policy/adapter provenance, "
                    "especially for the seven fields."
                ),
                "status": "required_before_any_recovery_decision",
                "mutation_performed": False,
            },
            {
                "action": (
                    "Adjudicate contradictory/ambiguous source semantics and "
                    "preserve raw evidence."
                ),
                "status": "proposal_only",
                "mutation_performed": False,
            },
        ],
        "top5_next_actions_proposal_only": [
            {
                "rank": 1,
                "action": (
                    "Recover ID-linked parser/policy reasons for upstream nulls "
                    "and adjudicate the seven field semantics using existing joins."
                ),
                "evidence": (
                    "Cohort joins already cover 100%; corrected-to-TASK25 loss is "
                    "evidenced, while upstream null reasons and the floor policy "
                    "ledger remain unresolved."
                    if stage_audit is not None
                    else "Per-observation parser/policy lineage is unresolved."
                ),
                "blocked_by": (
                    "Per-observation parser/policy decision trace and semantic review; "
                    "no new cohort join is needed."
                ),
                "execution_status": "proposal_only_not_run",
            },
            {
                "rank": 2,
                "action": (
                    "Review semantic adjudication and source rules for the seven "
                    "currently-unknown fields."
                ),
                "evidence": (
                    "Pinned stage contract shows upstream values for several fields "
                    "and constant UNKNOWN at TASK25 input."
                ),
                "blocked_by": (
                    "Row-linked source claims, parser status and policy decision trace."
                ),
                "execution_status": "proposal_only_not_run",
            },
            {
                "rank": 3,
                "action": (
                    "Resolve high-support missingness and categorical normalization "
                    "questions with source owners."
                ),
                "evidence": (
                    "Full partition, city, district, project and cluster "
                    "support tables."
                ),
                "blocked_by": "Semantic review; no target-based category encoding.",
                "execution_status": "proposal_only_not_run",
            },
            {
                "rank": 4,
                "action": (
                    "Define source/semantic quality adjudication rules for suspicious "
                    "structural or price records."
                ),
                "evidence": (
                    "Train-only target and structural quality tables are in the "
                    "companion report."
                ),
                "blocked_by": (
                    "Original source evidence and domain signoff; model residuals "
                    "are excluded."
                ),
                "execution_status": "proposal_only_not_run",
            },
            {
                "rank": 5,
                "action": (
                    "After user review, preregister one preprocessing or feature "
                    "experiment at a time."
                ),
                "evidence": (
                    "Ranked backlogs and decision matrix identify unresolved questions."
                ),
                "blocked_by": (
                    "User approval of the next phase and exact protocol/guardrails."
                ),
                "execution_status": "proposal_only_not_run",
            },
        ],
        "questions_without_sufficient_evidence": [
            "Can source HTML be replayed for the exact anchor cohort? No complete "
            "raw HTML census is pinned.",
            "Why were seven values omitted before the historical TASK25 adapter? "
            "Intent is unknown.",
            "Are known subsets representative beyond observed source/city/project "
            "composition? Descriptive strata cannot establish this.",
            "Which missing reasons can be assigned per observation? Current nulls "
            "do not carry row-level provenance.",
        ],
    }


def write_phase2d_field_artifacts(
    result: dict[str, Any], output_dir: Path
) -> dict[str, str]:
    """Write deterministic JSON tables, returning artifact names and SHA-256s."""
    import hashlib

    output_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "inventory/field_inventory.json": result["inventory"],
        "inventory/target_role_field.json": result["target_role_inventory"],
        "inventory/stage_coverage.json": result["stage_audit"]["stage_coverage"]
        if result.get("stage_audit")
        else {},
        "inventory/field_stage_coverage.json": result["stage_audit"][
            "field_stage_coverage"
        ]
        if result.get("stage_audit")
        else {},
        "missingness/full_missingness.json": result["missingness"],
        "missingness/co_missing_patterns.json": result["co_missing_patterns"],
        "seven_fields/seven_field_audit.json": result["seven_field_audit"],
        "categorical/categorical_support.json": result["categorical_support"],
        "feature_gap/feature_gap.json": result["feature_gap"],
        "decisions/decision_matrix.json": result["decision_matrix"],
        "decisions/preprocessing_backlog.json": result["preprocessing_backlog"],
        "decisions/feature_engineering_backlog.json": result[
            "feature_engineering_backlog"
        ],
        "decisions/data_fixes.json": result["data_fixes_before_modeling"],
        "decisions/open_questions.json": result[
            "questions_without_sufficient_evidence"
        ],
        "decisions/top5_next_actions.json": result["top5_next_actions_proposal_only"],
    }
    hashes = {}
    for relative_path, payload in mapping.items():
        path = output_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = (
            json.dumps(
                payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
            )
            + "\n"
        )
        path.write_text(serialized, encoding="utf-8", newline="\n")
        hashes[relative_path] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": "phase2d-field-artifacts.v1",
        "scope": result["scope"],
        "artifacts": {
            path: {"sha256": value} for path, value in sorted(hashes.items())
        },
        "model_fit_count": 0,
        "candidate_experiments": 0,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_text = (
        json.dumps(
            manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    )
    manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")
    hashes["manifest.json"] = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    return hashes
