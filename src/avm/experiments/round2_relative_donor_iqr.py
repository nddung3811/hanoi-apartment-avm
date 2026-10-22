"""Nested, cluster-safe construction for the R2 relative donor-IQR feature."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from avm.diagnostics.phase2_reference import _donor_buckets, _selected_donors
from avm.diagnostics.phase2d_data import TARGET_FIELD_ALIASES
from avm.modeling.features.contracts import (
    FeatureContract,
    MatrixBundle,
    build_historical_matrix,
)
from avm.modeling.historical_t00 import build_fit_matrix, historical_matrix_hash
from avm.modeling.reference_features import ReferenceIndex
from avm.modeling.splits import require_group_isolation

FEATURE_NAME = "relative_donor_iqr"


@dataclass(frozen=True)
class RelativeIQRScope:
    fit_bundle: MatrixBundle
    query_bundle: MatrixBundle
    fit_rows: tuple[dict[str, Any], ...]
    query_rows: tuple[dict[str, Any], ...]
    contract: FeatureContract
    audit: dict[str, Any]


def _ids_sha256(values: set[str] | list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, values))).encode()).hexdigest()


def _targetless(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for key in TARGET_FIELD_ALIASES:
        result.pop(key, None)
    return result


def _donor_summary(
    query: dict[str, Any],
    reference: dict[str, Any],
    buckets: dict[str, dict[Any, list[dict[str, Any]]]],
) -> dict[str, Any]:
    if any(key in query for key in TARGET_FIELD_ALIASES):
        raise ValueError("relative_iqr_query_target_key_present")
    level = reference.get("fallback_level")
    if not isinstance(level, str) or not level:
        raise ValueError("relative_iqr_reference_fallback_missing")
    donors = _selected_donors(query, reference, buckets)
    expected_support = int(reference["support_cluster_count"])
    if not donors or len(donors) != expected_support:
        raise ValueError("relative_iqr_selected_donor_count_mismatch")

    query_cluster = str(query["property_cluster_id"])
    donor_clusters = {str(row["property_cluster_id"]) for row in donors}
    if query_cluster in donor_clusters:
        raise ValueError("relative_iqr_query_cluster_in_donor_pool")

    prices: list[float] = []
    donor_observations: list[str] = []
    for donor in donors:
        if "asking_price_vnd" not in donor:
            raise ValueError("relative_iqr_donor_target_missing")
        price = float(donor["asking_price_vnd"])
        area = float(donor["area_m2"])
        if (
            not math.isfinite(price)
            or price <= 0
            or not math.isfinite(area)
            or area <= 0
        ):
            raise ValueError("relative_iqr_invalid_donor_price_or_area")
        prices.append(price / area)
        donor_observations.append(str(donor["observation_id"]))

    values = np.asarray(prices, dtype=np.float64)
    median = float(np.median(values))
    quantiles = np.quantile(values, [0.25, 0.75], method="linear")
    q25, q75 = float(quantiles[0]), float(quantiles[1])
    if not all(math.isfinite(value) for value in (median, q25, q75)) or median <= 0:
        raise ValueError("relative_iqr_invalid_donor_quantile_or_median")
    if not math.isclose(
        median,
        float(reference["reference_ppsqm"]),
        rel_tol=1e-12,
        abs_tol=1e-8,
    ):
        raise ValueError("relative_iqr_donor_median_reference_mismatch")

    return {
        "relative_donor_iqr": (q75 - q25) / median,
        "iqr_donor_count": len(donors),
        "iqr_donor_observation_ids_sha256": _ids_sha256(donor_observations),
        "iqr_donor_cluster_ids_sha256": _ids_sha256(donor_clusters),
        "iqr_selected_fallback_level": level,
        "iqr_q25_ppsqm": q25,
        "iqr_q75_ppsqm": q75,
        "iqr_median_ppsqm": median,
        "iqr_reference_ppsqm": float(reference["reference_ppsqm"]),
        "iqr_reference_support_cluster_count": expected_support,
        "iqr_query_cluster_excluded": True,
        "iqr_donor_overlap_count": 0,
    }


def _candidate_contract(base: FeatureContract) -> FeatureContract:
    if FEATURE_NAME in base.logical_order:
        raise ValueError("relative_iqr_feature_already_in_base_contract")
    numeric = (*base.numeric_columns, FEATURE_NAME)
    logical = (*numeric, "district_missing", *base.categorical_columns)
    if len(logical) != len(base.logical_order) + 1:
        raise AssertionError("relative_iqr_candidate_width_invalid")
    return FeatureContract(
        feature_set=base.feature_set,
        logical_order=logical,
        numeric_columns=numeric,
        categorical_columns=base.categorical_columns,
        encoded_width=None,
    )


def _append_feature_column(
    base_bundle: MatrixBundle,
    feature_by_id: dict[str, dict[str, Any]],
    contract: FeatureContract,
) -> MatrixBundle:
    n_numeric = len(contract.numeric_columns) - 1
    values = np.asarray(
        [
            float(feature_by_id[str(reference["observation_id"])][FEATURE_NAME])
            for reference in base_bundle.references
        ],
        dtype=object,
    ).reshape(-1, 1)
    matrix = np.concatenate(
        [base_bundle.matrix[:, :n_numeric], values, base_bundle.matrix[:, n_numeric:]],
        axis=1,
    )
    if matrix.shape[1] != len(contract.logical_order):
        raise AssertionError("relative_iqr_raw_matrix_width_mismatch")
    audit = dict(base_bundle.consumption_audit)
    audit["raw_feature_count"] = len(contract.logical_order)
    audit["added_feature"] = FEATURE_NAME
    return MatrixBundle(
        matrix=matrix,
        references=base_bundle.references,
        logical_columns=contract.logical_order,
        consumption_audit=audit,
    )


def build_relative_iqr_scope(
    fit_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    base_contract: FeatureContract,
) -> RelativeIQRScope:
    """Build fit/query raw matrices with exactly one nested donor-IQR feature.

    Fit-row features use the same five-fold, seed-42 property-cluster OOF
    assignment as ``build_fit_matrix``. Query features use donors from the
    outer fit rows only. Query records are copied without target fields before
    any reference transform.
    """
    if not fit_rows or not query_rows:
        raise ValueError("relative_iqr_empty_fit_or_query_scope")
    fit_ids = [str(row.get("observation_id")) for row in fit_rows]
    query_ids = [str(row.get("observation_id")) for row in query_rows]
    if (
        len(set(fit_ids)) != len(fit_ids)
        or len(set(query_ids)) != len(query_ids)
        or set(fit_ids) & set(query_ids)
    ):
        raise ValueError("relative_iqr_duplicate_or_overlapping_observation_ids")
    isolation = require_group_isolation(fit_rows, query_rows)
    if not isolation["passed"]:
        raise ValueError("relative_iqr_outer_cluster_overlap")
    if any("asking_price_vnd" not in row for row in fit_rows):
        raise ValueError("relative_iqr_fit_labels_missing")
    if any(any(key in row for key in TARGET_FIELD_ALIASES) for row in query_rows):
        raise ValueError("relative_iqr_query_target_must_be_removed")

    candidate_contract = _candidate_contract(base_contract)
    base_fit = build_fit_matrix(fit_rows, base_contract)
    fit_refs = {
        str(reference["observation_id"]): reference for reference in base_fit.references
    }
    if set(fit_refs) != {str(row["observation_id"]) for row in fit_rows}:
        raise ValueError("relative_iqr_inner_reference_id_mismatch")

    inner_rows_by_fold: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in fit_rows:
        reference = fit_refs[str(row["observation_id"])]
        inner_rows_by_fold[int(reference["oof_fold"])].append(row)
    if set(inner_rows_by_fold) != {0, 1, 2, 3, 4}:
        raise ValueError("relative_iqr_expected_five_inner_folds")

    fit_feature_by_id: dict[str, dict[str, Any]] = {}
    inner_audit: list[dict[str, Any]] = []
    for inner_fold, held_rows in sorted(inner_rows_by_fold.items()):
        held_ids = {str(row["observation_id"]) for row in held_rows}
        pool_rows = [
            row for row in fit_rows if str(row["observation_id"]) not in held_ids
        ]
        held_clusters = {str(row["property_cluster_id"]) for row in held_rows}
        pool_clusters = {str(row["property_cluster_id"]) for row in pool_rows}
        if held_clusters & pool_clusters:
            raise ValueError("relative_iqr_inner_group_leakage")
        reference_index = ReferenceIndex(pool_rows, smoothing_strength=0.0)
        buckets = _donor_buckets(pool_rows)
        targetless_held = [_targetless(row) for row in held_rows]
        references = reference_index.transform(targetless_held)
        reference_by_id = {str(row["observation_id"]): row for row in references}
        for row in held_rows:
            observation_id = str(row["observation_id"])
            reference = reference_by_id[observation_id]
            expected = fit_refs[observation_id]
            for field in ("fallback_level", "support_cluster_count", "reference_ppsqm"):
                left, right = reference.get(field), expected.get(field)
                if field == "reference_ppsqm":
                    if (
                        left is None
                        or right is None
                        or not math.isclose(
                            float(left), float(right), rel_tol=1e-12, abs_tol=1e-8
                        )
                    ):
                        raise ValueError("relative_iqr_inner_reference_parity_failed")
                elif left != right:
                    raise ValueError("relative_iqr_inner_reference_parity_failed")
            summary = _donor_summary(_targetless(row), reference, buckets)
            fit_feature_by_id[observation_id] = summary
        inner_audit.append(
            {
                "inner_fold": inner_fold,
                "fit_row_count": len(pool_rows),
                "query_row_count": len(held_rows),
                "fit_cluster_count": len(pool_clusters),
                "query_cluster_count": len(held_clusters),
                "fit_observation_ids_sha256": _ids_sha256(
                    [str(row["observation_id"]) for row in pool_rows]
                ),
                "query_observation_ids_sha256": _ids_sha256(held_ids),
                "fit_cluster_ids_sha256": _ids_sha256(pool_clusters),
                "query_cluster_ids_sha256": _ids_sha256(held_clusters),
                "fit_query_cluster_overlap_count": 0,
                "reference_donor_pool_cluster_ids_sha256": _ids_sha256(
                    reference_index.cluster_ids
                ),
                "reference_donor_pool_cluster_count": len(reference_index.cluster_ids),
            }
        )
    if set(fit_feature_by_id) != set(fit_refs):
        raise ValueError("relative_iqr_fit_feature_coverage_mismatch")

    query_targetless = [_targetless(row) for row in query_rows]
    outer_reference = ReferenceIndex(fit_rows, smoothing_strength=0.0)
    query_refs = outer_reference.transform(query_targetless)
    query_ref_by_id = {str(row["observation_id"]): row for row in query_refs}
    outer_buckets = _donor_buckets(fit_rows)
    query_feature_by_id: dict[str, dict[str, Any]] = {}
    for row in query_targetless:
        observation_id = str(row["observation_id"])
        reference = query_ref_by_id[observation_id]
        summary = _donor_summary(row, reference, outer_buckets)
        query_feature_by_id[observation_id] = summary
    if set(query_feature_by_id) != {str(row["observation_id"]) for row in query_rows}:
        raise ValueError("relative_iqr_query_feature_coverage_mismatch")

    fit_enriched = []
    for row in fit_rows:
        enriched = dict(row)
        enriched.update(fit_feature_by_id[str(row["observation_id"])])
        fit_enriched.append(enriched)
    query_enriched = []
    for row in query_targetless:
        enriched = dict(row)
        enriched.update(query_feature_by_id[str(row["observation_id"])])
        query_enriched.append(enriched)

    fit_bundle = _append_feature_column(base_fit, fit_feature_by_id, candidate_contract)
    query_base = build_historical_matrix(
        query_targetless,
        query_refs,
        fit_rows=fit_rows,
        contract=base_contract,
    )
    query_bundle = _append_feature_column(
        query_base, query_feature_by_id, candidate_contract
    )
    feature_index = len(base_contract.numeric_columns)
    fit_projection = np.concatenate(
        [
            fit_bundle.matrix[:, :feature_index],
            fit_bundle.matrix[:, feature_index + 1 :],
        ],
        axis=1,
    )
    query_projection = np.concatenate(
        [
            query_bundle.matrix[:, :feature_index],
            query_bundle.matrix[:, feature_index + 1 :],
        ],
        axis=1,
    )
    if historical_matrix_hash(fit_projection) != historical_matrix_hash(
        base_fit.matrix
    ):
        raise ValueError("relative_iqr_fit_base_projection_changed")
    if historical_matrix_hash(query_projection) != historical_matrix_hash(
        query_base.matrix
    ):
        raise ValueError("relative_iqr_query_base_projection_changed")
    all_features = [
        float(row[FEATURE_NAME]) for row in (*fit_enriched, *query_enriched)
    ]
    if not all(math.isfinite(value) and value >= 0 for value in all_features):
        raise ValueError("relative_iqr_candidate_feature_nonfinite_or_negative")
    return RelativeIQRScope(
        fit_bundle=fit_bundle,
        query_bundle=query_bundle,
        fit_rows=tuple(fit_enriched),
        query_rows=tuple(query_enriched),
        contract=candidate_contract,
        audit={
            "schema_version": "avm.r2-relative-donor-iqr-scope.v1",
            "feature_name": FEATURE_NAME,
            "base_logical_width": len(base_contract.logical_order),
            "candidate_logical_width": len(candidate_contract.logical_order),
            "inner_fold_count": len(inner_audit),
            "inner_folds": inner_audit,
            "fit_observation_count": len(fit_rows),
            "query_observation_count": len(query_rows),
            "fit_feature_count": len(fit_feature_by_id),
            "query_feature_count": len(query_feature_by_id),
            "outer_fit_query_cluster_overlap_count": 0,
            "all_inner_query_clusters_excluded": True,
            "all_outer_query_clusters_excluded": True,
            "quantile_method": "numpy.quantile(method='linear')",
            "fit_non_iqr_raw_projection_sha256": historical_matrix_hash(fit_projection),
            "query_non_iqr_raw_projection_sha256": historical_matrix_hash(
                query_projection
            ),
        },
    )
