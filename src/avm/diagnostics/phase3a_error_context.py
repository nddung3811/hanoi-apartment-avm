"""Train-only OOF residual contexts kept separate from the frozen A/B analysis."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from avm.diagnostics.phase3a_furniture_analysis import (
    _metrics,
    _positive_finite,
    _quantile,
    validate_paired_oof,
)

SUPPORT_BINS = (0, 2, 5)
MISSING_MARKERS = {"", "UNKNOWN", "NA", "N/A", "NONE"}
MISSING_CONTEXT_FIELDS = (
    "city",
    "district",
    "project_id",
    "area_m2",
    "bedrooms",
    "fallback_level",
    "reference_ppsqm",
    "support_cluster_count",
    "project_cluster_count_log1p",
)


def _missing(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and value.strip().upper() in MISSING_MARKERS
    )


def _support_bin(value: int | None, *, prefix: str) -> str:
    if value is None:
        return f"{prefix}_missing"
    if value < 0:
        raise ValueError(f"{prefix}_negative")
    if value == 0:
        return f"{prefix}_0"
    if value <= SUPPORT_BINS[1]:
        return f"{prefix}_1-2"
    if value <= SUPPORT_BINS[2]:
        return f"{prefix}_3-5"
    return f"{prefix}_6+"


def _project_outer_fit_status(row: dict[str, Any]) -> str:
    raw = row.get("project_cluster_count_log1p")
    if raw is None:
        return "outer_fit_support_unavailable"
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError("project_cluster_count_log1p_invalid")
    count = int(round(math.expm1(value)))
    if count < 0:
        raise ValueError("project_outer_fit_support_negative")
    if _missing(row.get("project_id")):
        return "project_id_missing"
    if count > 0:
        return "project_present_in_outer_fit"
    return "zero_outer_fit_project_support"


def _fold_category_counts(
    fold_records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    output: dict[str, dict[str, int]] = {}
    for record in fold_records:
        fold = str(record.get("fold"))
        if fold in output:
            raise ValueError(f"duplicate_fold_audit:{fold}")
        raw_counts = record.get("furniture_fit_counts")
        if not isinstance(raw_counts, dict):
            raw_counts = record.get("candidate_fit_furniture_counts")
        if not isinstance(raw_counts, dict):
            raise ValueError(f"fold_fit_category_counts_missing:{fold}")
        counts = {str(key): int(value) for key, value in raw_counts.items()}
        if any(value < 0 for value in counts.values()):
            raise ValueError(f"negative_fold_fit_category_count:{fold}")
        output[fold] = counts
    if set(output) != {"0", "1", "2", "3", "4"}:
        raise ValueError("expected_exact_five_fold_audits")
    return output


def _group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("empty_error_context_group")
    control = _metrics(rows, "control_prediction_vnd")
    candidate = _metrics(rows, "candidate_prediction_vnd")
    control_abs = sum(
        abs(float(row["control_prediction_vnd"]) - float(row["target_vnd"]))
        for row in rows
    )
    candidate_abs = sum(
        abs(float(row["candidate_prediction_vnd"]) - float(row["target_vnd"]))
        for row in rows
    )
    control_ape_mass = sum(
        abs(float(row["control_prediction_vnd"]) - float(row["target_vnd"]))
        / float(row["target_vnd"])
        for row in rows
    )
    candidate_ape_mass = sum(
        abs(float(row["candidate_prediction_vnd"]) - float(row["target_vnd"]))
        / float(row["target_vnd"])
        for row in rows
    )
    clusters = {str(row["property_cluster_id"]) for row in rows}
    return {
        "n_observations": len(rows),
        "n_property_clusters": len(clusters),
        "small_support_descriptive": len(clusters) < 30,
        "control_mape_percent": 100.0 * float(control["mape_fraction"]),
        "candidate_mape_percent": 100.0 * float(candidate["mape_fraction"]),
        "delta_mape_percentage_points": 100.0
        * (float(candidate["mape_fraction"]) - float(control["mape_fraction"])),
        "control_mdape_percent": 100.0 * float(control["mdape_fraction"]),
        "candidate_mdape_percent": 100.0 * float(candidate["mdape_fraction"]),
        "control_p95_ape_percent": 100.0 * float(control["p95_ape_fraction"]),
        "candidate_p95_ape_percent": 100.0 * float(candidate["p95_ape_fraction"]),
        "control_signed_bias_percent": float(control["signed_percentage_bias"]),
        "candidate_signed_bias_percent": float(
            candidate["signed_percentage_bias"]
        ),
        "control_absolute_error_sum_vnd": control_abs,
        "candidate_absolute_error_sum_vnd": candidate_abs,
        "control_ape_mass": control_ape_mass,
        "candidate_ape_mass": candidate_ape_mass,
    }


def _summarize_groupings(
    rows: list[dict[str, Any]],
    grouping: dict[str, dict[str, str]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for dimension, row_labels in grouping.items():
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            label = row_labels[str(row["observation_id"])]
            groups[label].append(row)
        output[dimension] = {
            label: _group_summary(group_rows)
            for label, group_rows in sorted(groups.items())
        }
    return output


def analyze_train_oof_error_context(
    control: Iterable[dict[str, Any]],
    candidate: Iterable[dict[str, Any]],
    fold_records: Iterable[dict[str, Any]],
    *,
    expected_observations: int = 4072,
) -> dict[str, Any]:
    """Describe paired residuals by geography, fold-safe support and missingness."""
    rows = validate_paired_oof(
        control, candidate, expected_observations=expected_observations
    )
    category_counts = _fold_category_counts(fold_records)
    if set({str(row["fold"]) for row in rows}) != set(category_counts):
        raise ValueError("fold_audit_oof_fold_coverage_mismatch")

    grouping: dict[str, dict[str, str]] = {
        "city": {},
        "district": {},
        "project_id": {},
        "project_outer_fit_status": {},
        "project_support_from_outer_fit": {},
        "reference_selected_cell_support": {},
        "allowed_donor_pool_support": {},
        "furniture_seen_in_outer_fit": {},
    }
    missingness: dict[str, dict[str, str]] = {
        field: {} for field in MISSING_CONTEXT_FIELDS
    }
    for row in rows:
        observation_id = str(row["observation_id"])
        grouping["city"][observation_id] = (
            "MISSING" if _missing(row.get("city")) else str(row["city"])
        )
        grouping["district"][observation_id] = (
            "MISSING" if _missing(row.get("district")) else str(row["district"])
        )
        grouping["project_id"][observation_id] = (
            "MISSING" if _missing(row.get("project_id")) else str(row["project_id"])
        )
        grouping["project_outer_fit_status"][observation_id] = (
            _project_outer_fit_status(row)
        )
        raw_project_support = row.get("project_cluster_count_log1p")
        project_support = (
            None
            if raw_project_support is None
            else int(round(math.expm1(float(raw_project_support))))
        )
        grouping["project_support_from_outer_fit"][observation_id] = _support_bin(
            project_support, prefix="project_fit_clusters"
        )
        raw_ref_support = row.get("support_cluster_count")
        ref_support = None if raw_ref_support is None else int(raw_ref_support)
        grouping["reference_selected_cell_support"][observation_id] = _support_bin(
            ref_support, prefix="selected_reference_cell_clusters"
        )
        donor_count = row.get("allowed_donor_cluster_count")
        grouping["allowed_donor_pool_support"][observation_id] = _support_bin(
            None if donor_count is None else int(donor_count),
            prefix="eligible_donor_pool_clusters",
        )
        fold = str(row["fold"])
        furniture = str(row["listing_furniture"])
        grouping["furniture_seen_in_outer_fit"][observation_id] = (
            "seen" if category_counts[fold].get(furniture, 0) > 0 else "unseen"
        )
        for field in MISSING_CONTEXT_FIELDS:
            missingness[field][observation_id] = (
                "missing" if _missing(row.get(field)) else "present"
            )

    all_groupings = {
        **grouping,
        **{f"missingness:{key}": value for key, value in missingness.items()},
    }
    grouped = _summarize_groupings(rows, all_groupings)
    ape_by_arm: dict[str, list[float]] = {"control": [], "candidate": []}
    for row in rows:
        target = _positive_finite(row, "target_vnd")
        for arm, prediction_key in (
            ("control", "control_prediction_vnd"),
            ("candidate", "candidate_prediction_vnd"),
        ):
            prediction = _positive_finite(row, prediction_key)
            ape_by_arm[arm].append(abs(prediction - target) / target)
    tail_quantiles = {
        arm: {
            f"p{int(q * 100):02d}_ape_percent": 100.0 * _quantile(values, q)
            for q in (0.50, 0.90, 0.95, 0.99)
        }
        for arm, values in ape_by_arm.items()
    }
    candidate_p95 = _quantile(ape_by_arm["candidate"], 0.95)
    tail_rows = [
        row
        for row in rows
        if abs(float(row["candidate_prediction_vnd"]) - float(row["target_vnd"]))
        / float(row["target_vnd"])
        >= candidate_p95
    ]
    return {
        "schema_version": "avm.phase3a-train-oof-error-context.v1",
        "scope": (
            "paired train-only fixed five-fold Group-OOF; 4,072 rows; "
            "no val/test targets"
        ),
        "grouping_definitions": {
            "project_outer_fit_status": (
                "uses the frozen query-side T00 project_cluster_count_log1p; "
                "positive means outer-fit project support, zero means no support "
                "for a present project_id; missing project_id is separate"
            ),
            "reference_selected_cell_support": (
                "selected-cell reference support_cluster_count; not project support"
            ),
            "allowed_donor_pool_support": (
                "eligible donor-pool cluster count; not selected-cell support"
            ),
            "furniture_seen_in_outer_fit": (
                "candidate category membership in that row's outer-fold fit "
                "category counts"
            ),
            "support_bands": "0, 1-2, 3-5, 6+; descriptive bands only",
        },
        "error_group_summaries": grouped,
        "tail_summary": {
            "ape_quantiles_percent": tail_quantiles,
            "candidate_p95_ape_threshold_fraction": candidate_p95,
            "candidate_rows_at_or_above_p95_threshold": len(tail_rows),
            "candidate_tail_property_clusters": len(
                {str(row["property_cluster_id"]) for row in tail_rows}
            ),
            "interpretation": "descriptive error tail; no data-quality or causal claim",
        },
        "error_source_limit": (
            "Residual associations do not identify source, parser, unit-quality, "
            "or listing-truth errors."
        ),
        "significance_or_promotion_claim": "not made",
    }
