"""Generic paired analysis for one categorical recovery against frozen T00."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from avm.diagnostics.phase3a_furniture_analysis import _metrics, _paired_bootstrap

PAIR_FIELDS = (
    "property_cluster_id",
    "fold",
    "target_vnd",
    "city",
    "district",
    "project_id",
    "area_m2",
    "reference_ppsqm",
    "allowed_donor_cluster_count",
    "reference_donor_cluster_ids_sha256",
)


def _index(rows: list[dict[str, Any]], arm: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        observation_id = str(row.get("observation_id") or "").strip()
        if not observation_id or observation_id in indexed:
            raise ValueError(f"{arm}_observation_id_missing_or_duplicate")
        indexed[observation_id] = row
    return indexed


def validate_single_feature_oof(
    control: Iterable[dict[str, Any]],
    candidate: Iterable[dict[str, Any]],
    *,
    feature_key: str,
    allowed_categories: set[str],
    expected_observations: int = 4072,
) -> list[dict[str, Any]]:
    """Pair exact fixed OOF scopes; reject any change outside one feature/prediction."""
    control_rows = list(control)
    candidate_rows = list(candidate)
    if (
        len(control_rows) != expected_observations
        or len(candidate_rows) != expected_observations
    ):
        raise ValueError("single_feature_oof_count_mismatch")
    base, trial = _index(control_rows, "control"), _index(candidate_rows, "candidate")
    if base.keys() != trial.keys():
        raise ValueError("single_feature_oof_id_set_mismatch")

    paired: list[dict[str, Any]] = []
    cluster_folds: dict[str, set[str]] = defaultdict(set)
    for observation_id in sorted(base):
        left, right = base[observation_id], trial[observation_id]
        for key in PAIR_FIELDS:
            if key not in left or key not in right:
                raise ValueError(f"single_feature_scope_field_missing:{key}")
            if left[key] != right[key]:
                raise ValueError(f"single_feature_pair_mismatch:{key}:{observation_id}")
        for arm, row in (("control", left), ("candidate", right)):
            if row.get("query_cluster_excluded") is not True:
                raise ValueError(f"{arm}_query_cluster_exclusion_unproven")
            if int(row.get("donor_overlap_count", -1)) != 0:
                raise ValueError(f"{arm}_reference_donor_overlap")
        support_left = left.get(
            "support_cluster_count", left.get("reference_support_cluster_count")
        )
        support_right = right.get(
            "support_cluster_count", right.get("reference_support_cluster_count")
        )
        if support_left is None or support_left != support_right:
            raise ValueError("single_feature_reference_support_mismatch")
        if feature_key not in right:
            raise ValueError(f"candidate_feature_field_missing:{feature_key}")
        value = right[feature_key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"candidate_feature_value_invalid:{feature_key}")
        label = value.strip()
        if label.upper() == "UNKNOWN":
            label = "UNKNOWN"
        elif label not in allowed_categories:
            raise ValueError(f"unadjudicated_single_feature_category:{label}")
        cluster = str(left["property_cluster_id"])
        cluster_folds[cluster].add(str(left["fold"]))
        paired.append(
            {
                **left,
                "control_prediction_vnd": float(left["prediction_vnd"]),
                "candidate_prediction_vnd": float(right["prediction_vnd"]),
                "feature_value": label,
            }
        )
    if any(len(folds) != 1 for folds in cluster_folds.values()):
        raise ValueError("property_cluster_spans_oof_folds")
    if len({str(row["fold"]) for row in paired}) != 5:
        raise ValueError("single_feature_expected_five_folds")
    return paired


def _group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    control = _metrics(rows, "control_prediction_vnd")
    candidate = _metrics(rows, "candidate_prediction_vnd")
    return {
        "n_observations": len(rows),
        "n_property_clusters": len({str(row["property_cluster_id"]) for row in rows}),
        "control": control,
        "candidate": candidate,
        "delta_candidate_minus_control": {
            key: float(candidate[key]) - float(control[key])
            for key in control
            if key not in {"n_observations", "n_property_clusters"}
        },
    }


def analyze_single_feature_oof(
    control: Iterable[dict[str, Any]],
    candidate: Iterable[dict[str, Any]],
    *,
    feature_key: str,
    allowed_categories: set[str],
    category_fit_counts_by_fold: dict[str, dict[str, int]],
    complexity_evidence: dict[str, Any],
    expected_observations: int = 4072,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact paired point metrics, folds, groups and cluster-bootstrap CIs."""
    rows = validate_single_feature_oof(
        control,
        candidate,
        feature_key=feature_key,
        allowed_categories=allowed_categories,
        expected_observations=expected_observations,
    )
    fold_keys = {str(row["fold"]) for row in rows}
    counts_by_fold = {
        str(key): value for key, value in category_fit_counts_by_fold.items()
    }
    if set(counts_by_fold) != fold_keys:
        raise ValueError("category_fit_counts_fold_scope_mismatch")
    if any(
        not isinstance(counts, dict)
        or any(int(value) < 0 for value in counts.values())
        for counts in counts_by_fold.values()
    ):
        raise ValueError("category_fit_counts_invalid")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    observed_rows: list[dict[str, Any]] = []
    seen_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    folds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = str(row["feature_value"])
        groups[value].append(row)
        if value != "UNKNOWN":
            observed_rows.append(row)
        fold = str(row["fold"])
        status = (
            "seen_in_outer_fit"
            if counts_by_fold[fold].get(value, 0) > 0
            else "unseen_in_outer_fit"
        )
        seen_groups[status].append(row)
        folds[fold].append(row)

    overall = _group_metrics(rows)
    by_fold = {
        fold: _group_metrics(fold_rows)
        for fold, fold_rows in sorted(folds.items())
    }
    mape_deltas = [
        value["delta_candidate_minus_control"]["mape_fraction"]
        for value in by_fold.values()
    ]
    values_with_unknown = {"UNKNOWN", *allowed_categories}
    unobserved_allowed = sorted(values_with_unknown - set(groups))
    category_groups = {
        key: _group_metrics(value) for key, value in sorted(groups.items())
    }
    category_groups["observed"] = _group_metrics(observed_rows)
    return {
        "schema_version": "avm.phase3a-single-feature-paired-oof.v1",
        "scope": (
            "corrected T00 fixed five-fold Group-OOF; train-only; "
            "no val/test targets"
        ),
        "feature_key": feature_key,
        "allowed_categories": sorted(allowed_categories),
        "n_observations": len(rows),
        "n_property_clusters": overall["n_property_clusters"],
        "overall": overall,
        "paired_cluster_bootstrap": _paired_bootstrap(
            rows, n_resamples=n_resamples, seed=seed
        ),
        "folds": by_fold,
        "fold_mape_direction": {
            "better": sum(value < 0 for value in mape_deltas),
            "worse": sum(value > 0 for value in mape_deltas),
            "tied": sum(value == 0 for value in mape_deltas),
            "interpretation": (
                "descriptive only; fixed folds are not independent experiments"
            ),
        },
        "category_groups": category_groups,
        "outer_fit_seen_groups": {
            key: _group_metrics(value) for key, value in sorted(seen_groups.items())
        },
        "categories_absent_from_oof": unobserved_allowed,
        "complexity_evidence": complexity_evidence,
        "causal_or_promotion_claim": "not made",
    }
