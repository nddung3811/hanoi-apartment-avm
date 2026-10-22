"""Feature-agnostic residual and outer-fit context for paired train OOF rows."""

from __future__ import annotations

import math
from typing import Any

from avm.diagnostics.phase3a_error_context import (
    MISSING_CONTEXT_FIELDS,
    _missing,
    _project_outer_fit_status,
    _summarize_groupings,
    _support_bin,
)
from avm.diagnostics.phase3a_furniture_analysis import _positive_finite, _quantile
from avm.diagnostics.phase3a_single_feature_analysis import (
    validate_single_feature_oof,
)


def analyze_train_oof_feature_context(
    control: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    feature_key: str,
    allowed_categories: set[str],
    category_fit_counts_by_fold: dict[str, dict[str, int]],
    expected_observations: int = 4072,
) -> dict[str, Any]:
    """Describe residuals by the selected field, geography, support and missingness."""
    rows = validate_single_feature_oof(
        control,
        candidate,
        feature_key=feature_key,
        allowed_categories=allowed_categories,
        expected_observations=expected_observations,
    )
    fit_counts = {
        str(fold): values
        for fold, values in category_fit_counts_by_fold.items()
    }
    if set(fit_counts) != {str(row["fold"]) for row in rows}:
        raise ValueError("feature_context_fit_count_fold_scope_mismatch")

    groups: dict[str, dict[str, str]] = {
        "city": {},
        "district": {},
        "project_id": {},
        "project_outer_fit_status": {},
        "project_support_from_outer_fit": {},
        "reference_selected_cell_support": {},
        "allowed_donor_pool_support": {},
        f"{feature_key}_seen_in_outer_fit": {},
    }
    missingness = {field: {} for field in MISSING_CONTEXT_FIELDS}
    residual_deltas: list[float] = []
    improved = worsened = tied = 0
    for row in rows:
        observation_id = str(row["observation_id"])
        groups["city"][observation_id] = (
            "MISSING" if _missing(row.get("city")) else str(row["city"])
        )
        groups["district"][observation_id] = (
            "MISSING" if _missing(row.get("district")) else str(row["district"])
        )
        groups["project_id"][observation_id] = (
            "MISSING" if _missing(row.get("project_id")) else str(row["project_id"])
        )
        groups["project_outer_fit_status"][observation_id] = (
            _project_outer_fit_status(row)
        )
        raw_project_support = row.get("project_cluster_count_log1p")
        project_support = (
            None
            if raw_project_support is None
            else int(round(math.expm1(float(raw_project_support))))
        )
        groups["project_support_from_outer_fit"][observation_id] = _support_bin(
            project_support, prefix="project_fit_clusters"
        )
        reference_support = row.get("support_cluster_count")
        groups["reference_selected_cell_support"][observation_id] = _support_bin(
            None if reference_support is None else int(reference_support),
            prefix="selected_reference_cell_clusters",
        )
        donor_count = row.get("allowed_donor_cluster_count")
        groups["allowed_donor_pool_support"][observation_id] = _support_bin(
            None if donor_count is None else int(donor_count),
            prefix="eligible_donor_pool_clusters",
        )
        fold, value = str(row["fold"]), str(row["feature_value"])
        groups[f"{feature_key}_seen_in_outer_fit"][observation_id] = (
            "seen" if fit_counts[fold].get(value, 0) > 0 else "unseen"
        )
        for field in MISSING_CONTEXT_FIELDS:
            missingness[field][observation_id] = (
                "missing" if _missing(row.get(field)) else "present"
            )
        target = _positive_finite(row, "target_vnd")
        control_ape = abs(float(row["control_prediction_vnd"]) - target) / target
        candidate_ape = abs(float(row["candidate_prediction_vnd"]) - target) / target
        delta = candidate_ape - control_ape
        residual_deltas.append(delta)
        if delta < -1e-12:
            improved += 1
        elif delta > 1e-12:
            worsened += 1
        else:
            tied += 1

    all_groups = {
        **groups,
        **{f"missingness:{name}": value for name, value in missingness.items()},
    }
    grouped = _summarize_groupings(rows, all_groups)
    candidate_apes = [
        abs(float(row["candidate_prediction_vnd"]) - float(row["target_vnd"]))
        / float(row["target_vnd"])
        for row in rows
    ]
    candidate_p95 = _quantile(candidate_apes, 0.95)
    tail_rows = [ape for ape in candidate_apes if ape >= candidate_p95]
    return {
        "schema_version": "avm.phase3a-train-oof-feature-context.v1",
        "scope": "paired corrected-T00 train-only five-fold Group-OOF",
        "feature_key": feature_key,
        "allowed_categories": sorted(allowed_categories),
        "n_observations": len(rows),
        "n_property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "grouping_definitions": {
            "project_outer_fit_status": (
                "frozen T00 project_cluster_count_log1p; distinct from "
                "reference support"
            ),
            "reference_selected_cell_support": "selected-cell support cluster count",
            "allowed_donor_pool_support": "eligible donor-pool cluster count",
            "feature_seen_in_outer_fit": (
                "category count in the same row's outer training fold"
            ),
            "support_bands": "0, 1-2, 3-5, 6+; descriptive only",
        },
        "error_group_summaries": grouped,
        "paired_residual_delta": {
            "definition": "candidate APE minus control APE; lower is better",
            "improved_rows": improved,
            "worsened_rows": worsened,
            "tied_rows": tied,
            "ape_delta_quantiles": {
                f"q{int(q * 100):02d}": _quantile(residual_deltas, q)
                for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
            },
        },
        "candidate_tail": {
            "p95_ape_threshold_fraction": candidate_p95,
            "rows_at_or_above_threshold": len(tail_rows),
            "property_clusters": len(
                {
                    str(row["property_cluster_id"])
                    for row, ape in zip(rows, candidate_apes, strict=True)
                    if ape >= candidate_p95
                }
            ),
        },
        "interpretation_limit": (
            "Residual associations are descriptive and do not establish source "
            "or semantic errors."
        ),
    }
