"""TASK14: compare the pinned ALL and fixed SUPPORTED market scopes.

The ALL predictions are reused from the pinned 06c run.  This module only fits
the single pooled SUPPORTED branch and keeps its reference pools inside each
outer fit partition.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from avm.modeling import reference_features, snapshot_features_v3, snapshot_protocol_v3


TASK_ID = "14_market_scope_comparison"
F2_FEATURE_SET = "F2-GEO-location-poi"
SUPPORTED_CITIES = (
    "Binh Duong",
    "Da Nang",
    "Hai Phong",
    "Hanoi",
    "Ho Chi Minh City",
    "Hung Yen",
    "Khanh Hoa",
    "Quang Ninh",
)
REFERENCE_OOF_FOLDS = 5
REFERENCE_SEED = 42
REFERENCE_SMOOTHING_STRENGTH = 0.0
MODEL_CONFIG = {
    "n_estimators": 500,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 10,
    "reg_lambda": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
}
MODEL_SEED = 42
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _target(rows: list[dict[str, Any]]) -> np.ndarray:
    values = np.asarray([_finite(row.get("asking_price_vnd")) for row in rows], dtype=object)
    if any(value is None for value in values):
        raise ValueError("Target prices must be finite and present for this partition")
    result = values.astype(float)
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("Target prices must be positive and finite")
    return result


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probability: float) -> float:
    if len(values) == 0:
        raise ValueError("Cannot calculate a quantile for an empty sample")
    order = np.argsort(values, kind="mergesort")
    ordered_values = values[order]
    ordered_weights = weights[order]
    cumulative = np.cumsum(ordered_weights)
    cutoff = probability * cumulative[-1]
    index = min(int(np.searchsorted(cumulative, cutoff, side="left")), len(values) - 1)
    return float(ordered_values[index])


def metric_dict(
    rows: list[dict[str, Any]],
    predictions: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    truth = _target(rows)
    estimated = np.asarray(predictions, dtype=float)
    if len(truth) != len(estimated) or not np.isfinite(estimated).all():
        raise ValueError("Metrics require aligned finite predictions")
    if not len(truth):
        raise ValueError("Metrics require at least one row")
    row_weighted = weights is None
    sample_weights = (
        np.full(len(truth), 1.0 / len(truth), dtype=float)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    if (
        len(sample_weights) != len(truth)
        or not np.isfinite(sample_weights).all()
        or (sample_weights < 0).any()
        or float(sample_weights.sum()) <= 0
    ):
        raise ValueError("Metric weights must be finite, non-negative, and aligned")
    sample_weights = sample_weights / sample_weights.sum()
    absolute_error = np.abs(estimated - truth)
    ape_pct = absolute_error / truth * 100.0
    weighted_truth_mean = float(np.sum(sample_weights * truth))
    total = float(np.sum(sample_weights * (truth - weighted_truth_mean) ** 2))
    return {
        "N": int(len(truth)),
        "MAPE_pct": float(np.sum(sample_weights * ape_pct)),
        "MdAPE_pct": float(np.median(ape_pct))
        if row_weighted
        else _weighted_quantile(ape_pct, sample_weights, 0.5),
        "MAE_vnd": float(np.sum(sample_weights * absolute_error)),
        "MdAE_vnd": float(np.median(absolute_error))
        if row_weighted
        else _weighted_quantile(absolute_error, sample_weights, 0.5),
        "R2": float(1.0 - np.sum(sample_weights * (estimated - truth) ** 2) / total)
        if len(truth) >= 2 and total > 0
        else None,
        "p90_APE_pct": float(np.quantile(ape_pct, 0.90))
        if row_weighted
        else _weighted_quantile(ape_pct, sample_weights, 0.90),
        "p95_APE_pct": float(np.quantile(ape_pct, 0.95))
        if row_weighted
        else _weighted_quantile(ape_pct, sample_weights, 0.95),
        "p99_APE_pct": float(np.quantile(ape_pct, 0.99))
        if row_weighted
        else _weighted_quantile(ape_pct, sample_weights, 0.99),
        "max_APE_pct": float(np.max(ape_pct)),
        "within_10_pct": float(np.sum(sample_weights * (ape_pct <= 10.0)) * 100.0),
        "within_20_pct": float(np.sum(sample_weights * (ape_pct <= 20.0)) * 100.0),
        "within_30_pct": float(np.sum(sample_weights * (ape_pct <= 30.0)) * 100.0),
    }


def equal_cluster_weights(rows: list[dict[str, Any]]) -> np.ndarray:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        cluster = str(row.get("property_cluster_id") or "")
        if not cluster:
            raise ValueError("Every metric row needs a property_cluster_id")
        counts[cluster] += 1
    return np.asarray(
        [1.0 / counts[str(row["property_cluster_id"])] for row in rows], dtype=float
    )


def city_macro_mape(rows: list[dict[str, Any]], predictions: np.ndarray) -> float:
    by_city: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_city[str(row.get("city") or "UNKNOWN")].append(index)
    if set(by_city) != set(SUPPORTED_CITIES):
        raise ValueError("Macrocity MAPE requires the same eight supported cities")
    city_values = []
    for city in SUPPORTED_CITIES:
        indices = by_city[city]
        city_values.append(metric_dict([rows[i] for i in indices], predictions[indices])["MAPE_pct"])
    return float(np.mean(city_values))


def paired_cluster_bootstrap(
    rows: list[dict[str, Any]],
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    *,
    seed: int = BOOTSTRAP_SEED,
    n_bootstrap: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    if len(rows) != len(predictions_a) or len(rows) != len(predictions_b):
        raise ValueError("Paired bootstrap requires aligned rows and predictions")
    groups: dict[str, list[int]] = defaultdict(list)
    city_groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        cluster = str(row["property_cluster_id"])
        city = str(row.get("city") or "UNKNOWN")
        groups[cluster].append(index)
        city_groups[city][cluster].append(index)
    cluster_keys = sorted(groups)
    if not cluster_keys:
        raise ValueError("Paired bootstrap requires at least one cluster")
    expected_cities = set(SUPPORTED_CITIES)
    if set(city_groups) != expected_cities:
        raise ValueError("Macrocity bootstrap requires the same eight supported cities")

    rng = np.random.default_rng(seed)
    row_delta_mape: list[float] = []
    row_delta_mae: list[float] = []
    row_delta_p95: list[float] = []
    cluster_delta_mape: list[float] = []
    macro_delta_mape: list[float] = []
    for _ in range(n_bootstrap):
        sampled_clusters = rng.choice(cluster_keys, size=len(cluster_keys), replace=True)
        indices = [idx for cluster in sampled_clusters for idx in groups[str(cluster)]]
        sampled_rows = [rows[idx] for idx in indices]
        a = np.asarray(predictions_a[indices], dtype=float)
        b = np.asarray(predictions_b[indices], dtype=float)
        row_a = metric_dict(sampled_rows, a)
        row_b = metric_dict(sampled_rows, b)
        row_delta_mape.append(row_b["MAPE_pct"] - row_a["MAPE_pct"])
        row_delta_mae.append(row_b["MAE_vnd"] - row_a["MAE_vnd"])
        row_delta_p95.append(row_b["p95_APE_pct"] - row_a["p95_APE_pct"])
        cluster_weights = np.asarray(
            [1.0 / len(groups[str(cluster)]) for cluster in sampled_clusters for _ in groups[str(cluster)]],
            dtype=float,
        )
        c_a = metric_dict(sampled_rows, a, weights=cluster_weights)
        c_b = metric_dict(sampled_rows, b, weights=cluster_weights)
        cluster_delta_mape.append(c_b["MAPE_pct"] - c_a["MAPE_pct"])

        city_deltas = []
        for city in SUPPORTED_CITIES:
            city_map = city_groups[city]
            keys = sorted(city_map)
            sampled_city_clusters = rng.choice(keys, size=len(keys), replace=True)
            city_indices = [idx for cluster in sampled_city_clusters for idx in city_map[str(cluster)]]
            city_rows = [rows[idx] for idx in city_indices]
            city_a = metric_dict(city_rows, predictions_a[city_indices])["MAPE_pct"]
            city_b = metric_dict(city_rows, predictions_b[city_indices])["MAPE_pct"]
            city_deltas.append(city_b - city_a)
        macro_delta_mape.append(float(np.mean(city_deltas)))

    point_a = metric_dict(rows, predictions_a)
    point_b = metric_dict(rows, predictions_b)
    cluster_a = metric_dict(rows, predictions_a, weights=equal_cluster_weights(rows))
    cluster_b = metric_dict(rows, predictions_b, weights=equal_cluster_weights(rows))

    def interval(values: list[float]) -> list[float]:
        return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]

    def state(bounds: list[float]) -> str:
        return "inconclusive_ci_contains_zero" if bounds[0] <= 0 <= bounds[1] else "ci_excludes_zero"

    macro_point = city_macro_mape(rows, predictions_b) - city_macro_mape(rows, predictions_a)
    row_ci = interval(row_delta_mape)
    cluster_ci = interval(cluster_delta_mape)
    macro_ci = interval(macro_delta_mape)
    return {
        "N": len(rows),
        "clusters": len(cluster_keys),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "pairing": "same property_cluster resamples for A_ALL and B_SUPPORTED",
        "delta_definition": "B_SUPPORTED minus A_ALL; negative favors B_SUPPORTED",
        "row_weighted": {
            "observed_delta": {
                "MAPE_pct": point_b["MAPE_pct"] - point_a["MAPE_pct"],
                "MAE_vnd": point_b["MAE_vnd"] - point_a["MAE_vnd"],
                "p95_APE_pct": point_b["p95_APE_pct"] - point_a["p95_APE_pct"],
            },
            "delta_ci_95": {
                "MAPE_pct": row_ci,
                "MAE_vnd": interval(row_delta_mae),
                "p95_APE_pct": interval(row_delta_p95),
            },
            "ci_status": state(row_ci),
        },
        "equal_cluster_weighted": {
            "observed_delta": {
                "MAPE_pct": cluster_b["MAPE_pct"] - cluster_a["MAPE_pct"],
                "MAE_vnd": cluster_b["MAE_vnd"] - cluster_a["MAE_vnd"],
            },
            "delta_ci_95": {"MAPE_pct": cluster_ci},
            "ci_status": state(cluster_ci),
        },
        "macro_8_city_equal_weight": {
            "city_weights_fixed": {city: 1.0 / len(SUPPORTED_CITIES) for city in SUPPORTED_CITIES},
            "observed_delta_MAPE_pct": macro_point,
            "delta_ci_95_MAPE_pct": macro_ci,
            "ci_status": state(macro_ci),
            "resampling": "paired property clusters within each city; average eight city MAPEs with fixed equal city weights",
        },
    }


def _query_reference_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    projected = []
    for row in rows:
        copy = dict(row)
        copy.pop("asking_price_vnd", None)
        projected.append(copy)
    return snapshot_features_v3.reference_rows_for_model(projected)


def _without_targets(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: value for key, value in row.items() if key != "asking_price_vnd"}
        for row in rows
    ]


def safe_reference_features(
    reference_pool: list[dict[str, Any]], query_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Transform queries from fit-pool references, excluding cluster and listing."""
    if not query_rows:
        return [], {"query_rows": 0, "query_cluster_overlap_count": 0, "same_listing_exclusion_rows": 0}
    reference_records = snapshot_features_v3.reference_rows_for_model(reference_pool)
    query_records = _query_reference_rows(query_rows)
    base_index = reference_features.ReferenceIndex(
        reference_records, smoothing_strength=REFERENCE_SMOOTHING_STRENGTH
    )
    cluster_listing_map: dict[str, set[str]] = defaultdict(set)
    for comparable in base_index.comparables:
        if comparable.source_listing_id:
            cluster_listing_map[comparable.source_listing_id].add(comparable.property_cluster_id)

    output_by_id: dict[str, dict[str, Any]] = {}
    exclusion_rows = 0
    conflict_queries = 0
    query_cluster_overlap = 0
    cluster_exclusion_queries = 0
    post_exclusion_cluster_overlap = 0
    post_exclusion_listing_overlap = 0
    filtered_indexes: dict[str, Any] = {}
    for original, query in zip(query_rows, query_records, strict=True):
        observation_id = str(query["observation_id"])
        cluster_id = str(query["property_cluster_id"])
        listing_id = str(query.get("source_listing_id") or "")
        query_cluster_overlap += int(cluster_id in base_index.cluster_ids)
        conflicting_listing = bool(
            listing_id
            and any(
                other_cluster != cluster_id
                for other_cluster in cluster_listing_map.get(listing_id, set())
            )
        )
        if conflicting_listing:
            conflict_queries += 1
            filtered_index = filtered_indexes.get(listing_id)
            if filtered_index is None:
                filtered = [
                    item
                    for item in reference_records
                    if str(item.get("source_listing_id") or "") != listing_id
                ]
                filtered_index = reference_features.ReferenceIndex(
                    filtered, smoothing_strength=REFERENCE_SMOOTHING_STRENGTH
                )
                filtered_indexes[listing_id] = filtered_index
                exclusion_rows += sum(
                    str(item.get("source_listing_id") or "") == listing_id
                    for item in reference_records
                )
            if any(item.source_listing_id == listing_id for item in filtered_index.comparables):
                raise AssertionError("Same-listing revision remained in B reference pool")
            used_index = filtered_index
            result = filtered_index.transform([query])[0]
        else:
            used_index = base_index
            result = base_index.transform([query])[0]
        if cluster_id in used_index.cluster_ids:
            cluster_exclusion_queries += 1
            used_index._indexes_without(cluster_id)
        remaining_comparables = [
            item
            for item in used_index.comparables
            if item.property_cluster_id != cluster_id
            and (not listing_id or item.source_listing_id != listing_id)
        ]
        post_exclusion_cluster_overlap += sum(
            item.property_cluster_id == cluster_id for item in remaining_comparables
        )
        post_exclusion_listing_overlap += sum(
            bool(listing_id) and item.source_listing_id == listing_id
            for item in remaining_comparables
        )
        if result.get("property_cluster_id") != cluster_id:
            raise AssertionError("Reference output query cluster changed")
        output_by_id[observation_id] = result
    if len(output_by_id) != len(query_rows):
        raise ValueError("Reference query IDs must be unique")
    ordered = [output_by_id[str(row["observation_id"])] for row in query_rows]
    return ordered, {
        "query_rows": len(query_rows),
        "query_cluster_overlap_before_transform": query_cluster_overlap,
        "cluster_exclusion_queries_applied": cluster_exclusion_queries,
        "post_exclusion_cluster_overlap_count": post_exclusion_cluster_overlap,
        "post_exclusion_same_listing_overlap_count": post_exclusion_listing_overlap,
        "same_listing_conflict_queries": conflict_queries,
        "same_listing_reference_rows_excluded": exclusion_rows,
        "reference_unique_clusters_before_query_exclusion": len(base_index.cluster_ids),
        "query_targets_in_reference_inputs": False,
        "smoothing_strength": REFERENCE_SMOOTHING_STRENGTH,
    }


def inner_oof_reference_features(
    fit_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    clusters = {str(row.get("property_cluster_id") or "") for row in fit_rows}
    if "" in clusters:
        raise ValueError("Every inner OOF row needs a property_cluster_id")
    if len(clusters) < 2:
        raise ValueError("At least two property clusters are required for reference OOF")
    if len({str(row["observation_id"]) for row in fit_rows}) != len(fit_rows):
        raise ValueError("Inner OOF observation IDs must be unique")
    fold_by_cluster = reference_features._fold_by_cluster(
        clusters, n_splits=REFERENCE_OOF_FOLDS, seed=REFERENCE_SEED
    )
    all_output: list[dict[str, Any]] = []
    fold_audits = []
    for fold in sorted(set(fold_by_cluster.values())):
        held_clusters = {
            cluster for cluster, fold_id in fold_by_cluster.items() if fold_id == fold
        }
        held_rows = [
            row for row in fit_rows if str(row["property_cluster_id"]) in held_clusters
        ]
        reference_rows = [
            row for row in fit_rows if str(row["property_cluster_id"]) not in held_clusters
        ]
        refs, audit = safe_reference_features(reference_rows, held_rows)
        if audit["query_cluster_overlap_before_transform"] != 0:
            raise AssertionError("Inner OOF reference pool contains a held-out query cluster")
        for reference in refs:
            reference.update(
                {
                    "oof_fold": fold,
                    "oof_reference_cluster_count": audit[
                        "reference_unique_clusters_before_query_exclusion"
                    ],
                    "oof_heldout_cluster_count": len(held_clusters),
                    "oof_cluster_overlap_count": 0,
                }
            )
        all_output.extend(refs)
        fold_audits.append(
            {
                "fold": fold,
                "heldout_clusters": len(held_clusters),
                "reference_clusters": len(reference_rows),
                **audit,
            }
        )
    all_output.sort(key=lambda item: item["observation_id"])
    if len(all_output) != len(fit_rows):
        raise AssertionError("Inner OOF references do not cover fit rows exactly once")
    return all_output, {
        "declared_folds": REFERENCE_OOF_FOLDS,
        "effective_folds": len(fold_audits),
        "seed": REFERENCE_SEED,
        "assignment": "deterministic sha256(seed:property_cluster_id), balanced modulo min(5, unique clusters)",
        "folds": fold_audits,
        "heldout_cluster_overlap_count": 0,
        "query_targets_in_reference_inputs": False,
    }


def _replace_reference_columns(
    matrix: np.ndarray,
    rows: list[dict[str, Any]],
    refs: list[dict[str, Any]],
) -> np.ndarray:
    numeric_columns, categorical_columns = snapshot_features_v3._feature_columns(F2_FEATURE_SET)
    numeric_index = {name: index for index, name in enumerate(numeric_columns)}
    categorical_index = {
        name: len(numeric_columns) + 1 + index
        for index, name in enumerate(categorical_columns)
    }
    output = np.asarray(matrix, dtype=object).copy()
    for row_index, (row, ref) in enumerate(zip(rows, refs, strict=True)):
        ppsqm = _finite(ref.get("reference_ppsqm"))
        support = int(ref.get("support_cluster_count") or 0)
        baseline = _finite(ref.get("baseline_total_price_vnd"))
        output[row_index, numeric_index["reference_ppsqm_log"]] = (
            math.log(ppsqm) if ppsqm is not None and ppsqm > 0 else math.nan
        )
        output[row_index, numeric_index["reference_support_clusters_log1p"]] = math.log1p(support)
        output[row_index, numeric_index["area_times_reference_price_log"]] = (
            math.log(baseline) if baseline is not None and baseline > 0 else math.nan
        )
        output[row_index, categorical_index["reference_fallback_level"]] = (
            ref.get("fallback_level") or "UNKNOWN"
        )
    return output


def fit_supported_model(
    fit_rows: list[dict[str, Any]],
) -> tuple[Any, dict[str, Any]]:
    if not fit_rows:
        raise ValueError("SUPPORTED fit pool must not be empty")
    state = snapshot_features_v3.SnapshotFeatureStateV3.fit(
        fit_rows,
        F2_FEATURE_SET,
        smoothing_strength=REFERENCE_SMOOTHING_STRENGTH,
        seed=MODEL_SEED,
    )
    train_refs, reference_audit = inner_oof_reference_features(fit_rows)
    train_feature_rows = _without_targets(fit_rows)
    # The shared transformer is used for its unchanged F2 field mapping; the
    # reference columns are replaced below with true inner-OOF, listing-safe
    # references generated from fit_rows only.
    train_matrix = state.matrix(fit_rows, training_features=True)
    train_matrix = _replace_reference_columns(train_matrix, train_feature_rows, train_refs)
    target = _target(fit_rows)
    pipeline = snapshot_protocol_v3._pipeline_v3(
        "lightgbm_log",
        MODEL_CONFIG,
        seed=MODEL_SEED,
        feature_set=F2_FEATURE_SET,
    )
    pipeline.fit(train_matrix, np.log(target))
    return {
        "state": state,
        "pipeline": pipeline,
        "fit_rows": fit_rows,
        "train_reference_audit": reference_audit,
        "train_reference_features": train_refs,
    }, {
        "fit_rows": len(fit_rows),
        "fit_clusters": len({str(row["property_cluster_id"]) for row in fit_rows}),
        "feature_set": F2_FEATURE_SET,
        "reference_smoothing_strength": REFERENCE_SMOOTHING_STRENGTH,
        "inner_reference_policy": reference_audit,
    }


def predict_supported_model(
    model: dict[str, Any], query_rows: list[dict[str, Any]]
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    refs, audit = safe_reference_features(model["fit_rows"], query_rows)
    query_feature_rows = _without_targets(query_rows)
    matrix = model["state"].matrix(query_feature_rows, training_features=False)
    matrix = _replace_reference_columns(matrix, query_feature_rows, refs)
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.exp(model["pipeline"].predict(matrix))
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("SUPPORTED predictions must be positive and finite")
    return predictions, refs, audit
