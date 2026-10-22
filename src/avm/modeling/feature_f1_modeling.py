"""Validation-only F1 model selection and F2 reference baseline evaluation."""

from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling.feature_f1_adapter import (
    F1A_FIELDS,
    add_fit_scoped_project_support,
    canonical_sha256,
)
from avm.modeling.reference_features import (
    SMOOTHING_GRID,
    ReferenceIndex,
    build_oof_features,
    oof_fold_audit,
)
from avm.modeling.snapshot_ab import MODEL_REGISTRY

MISSING_CATEGORY = "__MISSING__"
F1_MODELS = ("ridge", "hist_boost")


def _partition_rows(
    rows: list[dict[str, Any]], cohort: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, list[str]]]]:
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        observation_id = row.get("observation_id")
        if not isinstance(observation_id, str) or observation_id in by_id:
            raise ValueError("Adapted observation IDs must be unique strings")
        by_id[observation_id] = row
    b_ids: dict[str, list[str]] = {}
    a_ids: dict[str, list[str]] = {}
    all_b: set[str] = set()
    for part in ("train", "validation", "test"):
        block = cohort.get("partitions", {}).get(part)
        if not isinstance(block, dict):
            raise ValueError(f"Cohort partition is missing: {part}")
        part_b = block.get("b_ids")
        part_a = block.get("a_ids")
        if not isinstance(part_b, list) or not isinstance(part_a, list):
            raise ValueError(f"Cohort IDs are missing: {part}")
        if not set(part_a).issubset(part_b) or all_b.intersection(part_b):
            raise ValueError(f"Invalid partition membership: {part}")
        all_b.update(part_b)
        b_ids[part] = list(part_b)
        a_ids[part] = list(part_a)
        for row_id in part_b:
            if row_id not in by_id or by_id[row_id].get("partition") != part:
                raise ValueError(f"Adapted partition assignment mismatch: {row_id}")
    if set(by_id) != all_b:
        raise ValueError("Adapted IDs do not exactly match cohort B")
    return by_id, {
        part: {"a_ids": a_ids[part], "b_ids": b_ids[part]}
        for part in ("train", "validation", "test")
    }


def _branch_rows(
    by_id: dict[str, dict[str, Any]],
    partition_ids: dict[str, dict[str, list[str]]],
    partition: str,
    variant: str,
) -> list[dict[str, Any]]:
    key = "a_ids" if variant == "A" else "b_ids"
    return [by_id[row_id] for row_id in partition_ids[partition][key]]


def _category_value(value: Any) -> str:
    if value is None:
        return MISSING_CATEGORY
    if isinstance(value, list):
        if not all(isinstance(part, str) for part in value):
            raise ValueError("F1 list feature has non-string items")
        return "|".join(sorted(value)) if value else MISSING_CATEGORY
    return str(value)


def _feature_layout(feature_set: str) -> tuple[list[str], bool]:
    if feature_set == "F1a":
        return [*F1A_FIELDS], False
    if feature_set == "F1b":
        return [*F1A_FIELDS, "project_id", "project_building_tower_key"], True
    raise ValueError(f"Unknown F1 feature set: {feature_set}")


def _matrix(rows: list[dict[str, Any]], feature_set: str) -> np.ndarray:
    categorical_fields, has_support = _feature_layout(feature_set)
    matrix: list[list[Any]] = []
    for row in rows:
        area = row.get("area_m2")
        if (
            isinstance(area, bool)
            or not isinstance(area, int | float)
            or not math.isfinite(float(area))
            or float(area) <= 0
        ):
            raise ValueError("Core area_m2 must be finite and positive")
        district = row.get("district")
        city = row.get("city")
        if not isinstance(city, str) or not city.strip():
            raise ValueError("Core city must be present")
        values = row.get("f1_values", {})
        numeric: list[Any] = [
            math.log(float(area)),
            np.nan if row.get("bedrooms") is None else float(row["bedrooms"]),
            np.nan if row.get("bathrooms") is None else float(row["bathrooms"]),
        ]
        district_present = isinstance(district, str) and bool(district.strip())
        categories = [
            str(city).strip(),
            str(district).strip() if district_present else MISSING_CATEGORY,
        ]
        categories.extend(
            _category_value(values.get(name)) for name in categorical_fields
        )
        if has_support:
            support = values.get("train_project_cluster_support_log1p")
            if support is not None and (
                isinstance(support, bool)
                or not isinstance(support, int | float)
                or not math.isfinite(float(support))
                or float(support) < 0
            ):
                raise ValueError(
                    "Fit-scoped project support must be finite and non-negative"
                )
            numeric.append(np.nan if support is None else float(support))
        matrix.append(
            [*numeric[:3], 0.0 if district_present else 1.0, *categories, *numeric[3:]]
        )
    return np.asarray(matrix, dtype=object)


def _category_schema(
    train_a: list[dict[str, Any]], train_b: list[dict[str, Any]], feature_set: str
) -> list[list[str]]:
    categorical_fields, _has_support = _feature_layout(feature_set)
    rows = [*train_a, *train_b]
    category_count = 2 + len(categorical_fields)
    categories: list[set[str]] = [set() for _ in range(category_count)]
    for row in rows:
        district = row.get("district")
        city = row.get("city")
        if not isinstance(city, str) or not city.strip():
            raise ValueError("Core city must be present in training")
        categories[0].add(str(city).strip())
        categories[1].add(
            str(district).strip()
            if isinstance(district, str) and district.strip()
            else MISSING_CATEGORY
        )
        for index, field in enumerate(categorical_fields, start=2):
            categories[index].add(_category_value(row.get("f1_values", {}).get(field)))
    return [sorted(values | {MISSING_CATEGORY}) for values in categories]


def _build_pipeline(
    family: str,
    config: dict[str, Any],
    *,
    seed: int,
    category_schema: list[list[str]],
    feature_set: str,
) -> Pipeline:
    _categorical_fields, has_support = _feature_layout(feature_set)
    numeric_indices = [0, 1, 2]
    if has_support:
        numeric_indices.append(4 + 2 + len(_categorical_fields))
    categorical_start = 4
    categorical_end = categorical_start + 2 + len(_categorical_fields)
    categorical_indices = list(range(categorical_start, categorical_end))
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_indices),
            ("numeric_missing", MissingIndicator(features="all"), numeric_indices),
            ("district_missing", "passthrough", [3]),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    categories=category_schema,
                    sparse_output=False,
                ),
                categorical_indices,
            ),
        ],
        sparse_threshold=0,
    )
    if family == "ridge":
        estimator = Ridge(alpha=float(config["alpha"]))
    elif family == "hist_boost":
        estimator = HistGradientBoostingRegressor(
            max_iter=int(config["max_iter"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]),
            min_samples_leaf=int(config["min_samples_leaf"]),
            l2_regularization=float(config["l2_regularization"]),
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported F1 model family: {family}")
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def _target(rows: list[dict[str, Any]]) -> np.ndarray:
    targets = np.asarray([row.get("asking_price_vnd") for row in rows], dtype=float)
    if not len(targets) or not np.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError("Training/validation target must be finite and positive")
    return targets


def _metric(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    if len(rows) != len(predictions):
        raise ValueError("Prediction and metric row lengths differ")
    if not rows:
        return {"n": 0, "mae_vnd": None, "mdae_vnd": None, "mdape_pct": None}
    truth = np.asarray([float(row["asking_price_vnd"]) for row in rows])
    estimates = np.maximum(np.asarray(predictions, dtype=float), 1.0)
    errors = np.abs(estimates - truth)
    return {
        "n": len(rows),
        "mae_vnd": float(np.mean(errors)),
        "mdae_vnd": float(np.median(errors)),
        "mdape_pct": float(np.median(errors / truth) * 100),
    }


def _fit_predict(
    family: str,
    config: dict[str, Any],
    train: list[dict[str, Any]],
    query: list[dict[str, Any]],
    *,
    category_schema: list[list[str]],
    feature_set: str,
    seed: int,
) -> np.ndarray:
    model = _build_pipeline(
        family,
        config,
        seed=seed,
        category_schema=category_schema,
        feature_set=feature_set,
    )
    model.fit(_matrix(train, feature_set), np.log(_target(train)))
    prediction = np.exp(np.clip(model.predict(_matrix(query, feature_set)), -700, 700))
    return np.maximum(prediction, 1.0)


def _reference_row(row: dict[str, Any], *, include_target: bool) -> dict[str, Any]:
    # The reference transform receives only required columns; query targets are
    # deliberately omitted and attached after the prediction is returned.
    fields = (
        "observation_id",
        "property_cluster_id",
        "source_listing_id",
        "city",
        "district",
        "area_m2",
        "area_basis",
    )
    result = {field: row.get(field) for field in fields}
    result["project_id"] = row.get("f1_values", {}).get("project_id")
    if include_target:
        result["asking_price_vnd"] = row.get("asking_price_vnd")
    return result


def _reference_metrics(
    rows: list[dict[str, Any]], features: list[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {item["observation_id"]: item for item in features}
    scored_rows = []
    estimates = []
    missing = 0
    fallbacks: Counter[str] = Counter()
    supports = []
    for row in rows:
        feature = by_id[row["observation_id"]]
        fallbacks[feature.get("fallback_level") or "missing"] += 1
        if feature.get("reference_missing"):
            missing += 1
            continue
        scored_rows.append(row)
        estimates.append(float(feature["baseline_total_price_vnd"]))
        supports.append(int(feature["support_cluster_count"]))
    return {
        **_metric(scored_rows, np.asarray(estimates, dtype=float)),
        "reference_missing_rows": missing,
        "reference_coverage": (len(rows) - missing) / len(rows) if rows else None,
        "fallback_counts": dict(sorted(fallbacks.items())),
        "support_cluster_count": {
            "min": min(supports) if supports else None,
            "median": float(np.median(supports)) if supports else None,
            "max": max(supports) if supports else None,
        },
    }


def select_f2_baseline(
    by_id: dict[str, dict[str, Any]],
    partition_ids: dict[str, dict[str, list[str]]],
    *,
    cohort_sha256: str,
) -> dict[str, Any]:
    train_a = _branch_rows(by_id, partition_ids, "train", "A")
    train_b = _branch_rows(by_id, partition_ids, "train", "B")
    valid_a = _branch_rows(by_id, partition_ids, "validation", "A")
    valid_b = _branch_rows(by_id, partition_ids, "validation", "B")
    common_ids = [row["observation_id"] for row in valid_a]
    common_set = set(common_ids)
    valid_b_common = [row for row in valid_b if row["observation_id"] in common_set]
    if {row["observation_id"] for row in valid_b_common} != common_set:
        raise ValueError("A validation IDs are not a subset of B validation")
    candidates = []
    for strength in SMOOTHING_GRID:
        a_features = ReferenceIndex(
            [_reference_row(row, include_target=True) for row in train_a],
            smoothing_strength=float(strength),
        ).transform([_reference_row(row, include_target=False) for row in valid_a])
        b_features = ReferenceIndex(
            [_reference_row(row, include_target=True) for row in train_b],
            smoothing_strength=float(strength),
        ).transform(
            [_reference_row(row, include_target=False) for row in valid_b_common]
        )
        a_score = _reference_metrics(valid_a, a_features)
        b_score = _reference_metrics(valid_b_common, b_features)
        mean = None
        if a_score["mae_vnd"] is not None and b_score["mae_vnd"] is not None:
            mean = (a_score["mae_vnd"] + b_score["mae_vnd"]) / 2
        candidates.append(
            {
                "smoothing_strength": float(strength),
                "common_validation_a": a_score,
                "common_validation_b": b_score,
                "mean_common_validation_mae_vnd": mean,
            }
        )
    selectable = [
        item
        for item in candidates
        if item["mean_common_validation_mae_vnd"] is not None
    ]
    selected = (
        min(
            selectable,
            key=lambda item: (
                item["mean_common_validation_mae_vnd"],
                item["smoothing_strength"],
            ),
        )
        if selectable
        else None
    )
    if selected is None:
        raise ValueError("F2 has no scoreable common validation rows")
    strength = selected["smoothing_strength"]
    index_a = ReferenceIndex(
        [_reference_row(row, include_target=True) for row in train_a],
        smoothing_strength=strength,
    )
    index_b = ReferenceIndex(
        [_reference_row(row, include_target=True) for row in train_b],
        smoothing_strength=strength,
    )
    a_common = index_a.transform(
        [_reference_row(row, include_target=False) for row in valid_a]
    )
    b_common = index_b.transform(
        [_reference_row(row, include_target=False) for row in valid_b_common]
    )
    b_full = index_b.transform(
        [_reference_row(row, include_target=False) for row in valid_b]
    )
    return {
        "selection_source": "mean A/B MAE on common validation IDs only",
        "selected_smoothing_strength": strength,
        "candidate_grid": candidates,
        "selected_common_validation": {
            "A": _reference_metrics(valid_a, a_common),
            "B": _reference_metrics(valid_b_common, b_common),
        },
        "selected_full_validation_b": _reference_metrics(valid_b, b_full),
        "validation_ids": {
            "common_count": len(common_ids),
            "common_ids_sha256": canonical_sha256(common_ids),
            "b_full_count": len(valid_b),
            "b_full_ids_sha256": canonical_sha256(
                [row["observation_id"] for row in valid_b]
            ),
        },
        "reference_project_id_source": (
            "F1 verified explicit project href + project record only"
        ),
        "reference_scope": "A train for A; B train for B",
        "cohort_sha256": cohort_sha256,
    }


def _support_scopes(
    by_id: dict[str, dict[str, Any]],
    partition_ids: dict[str, dict[str, list[str]]],
    *,
    cohort_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    scopes = {}
    fit_scopes = {}
    for variant in ("A", "B"):
        train = _branch_rows(by_id, partition_ids, "train", variant)
        valid = _branch_rows(by_id, partition_ids, "validation", variant)
        train_decorated, train_scope = add_fit_scoped_project_support(
            train,
            train,
            fit_scope=f"{variant}_train_only",
            cohort_sha256=cohort_sha256,
        )
        valid_decorated, validation_scope = add_fit_scoped_project_support(
            train,
            valid,
            fit_scope=f"{variant}_train_for_validation",
            cohort_sha256=cohort_sha256,
        )
        fit_rows = [*train, *valid]
        refit_decorated, refit_scope = add_fit_scoped_project_support(
            fit_rows,
            fit_rows,
            fit_scope=f"{variant}_train_plus_validation_refit",
            cohort_sha256=cohort_sha256,
        )
        scopes[variant] = {
            "train_only_fit": train_scope,
            "validation_queries_use_train_only": validation_scope,
            "refit_train_plus_validation": refit_scope,
            "train_rows_with_verified_project": sum(
                row["f1_values"].get("project_id") is not None for row in train
            ),
            "train_project_cluster_support_log1p_unique_values": {
                "project_count": train_scope["verified_projects_in_fit"],
                "project_counts_sha256": train_scope[
                    "fit_project_cluster_counts_sha256"
                ],
            },
        }
        fit_scopes[f"{variant}_train_only"] = _support_feature_scope(
            train_decorated, train_scope, query_scope="train"
        )
        fit_scopes[f"{variant}_validation_from_train"] = _support_feature_scope(
            valid_decorated, validation_scope, query_scope="validation"
        )
        fit_scopes[f"{variant}_refit_train_plus_validation"] = _support_feature_scope(
            refit_decorated, refit_scope, query_scope="train_plus_validation"
        )
    summary = {
        "policy": (
            "unique property_cluster_id counts, recalculated separately for A and B"
        ),
        "refit_scope": "train plus validation",
        "model_refit_performed": False,
        "scopes": scopes,
    }
    return summary, {
        "schema_version": "avm-fit-scoped-project-support-v1",
        "feature": "train_project_cluster_support_log1p",
        "feature_semantics": (
            "log1p unique property_cluster_id count by F1-verified project_id"
        ),
        "fit_scopes": fit_scopes,
        "test_rows_included": False,
    }


def _support_feature_scope(
    rows: list[dict[str, Any]], fit_summary: dict[str, Any], *, query_scope: str
) -> dict[str, Any]:
    features = []
    by_city: dict[str, Counter[str]] = {}
    for row in rows:
        provenance = row["f1_provenance"]["train_project_cluster_support_log1p"]
        city = str(row.get("city") or "__MISSING_CITY__")
        counts = by_city.setdefault(city, Counter())
        counts["rows"] += 1
        counts["support_present"] += (
            row["f1_values"]["train_project_cluster_support_log1p"] is not None
        )
        counts["verified_project"] += row["f1_values"].get("project_id") is not None
        features.append(
            {
                "observation_id": row["observation_id"],
                "partition": row["partition"],
                "city": row.get("city"),
                "property_cluster_id": row["property_cluster_id"],
                "verified_project_id": row["f1_values"].get("project_id"),
                "value": row["f1_values"]["train_project_cluster_support_log1p"],
                "source": provenance["source"],
                "confidence": provenance["confidence"],
                "resolution_status": provenance["resolution_status"],
                "evidence": provenance["evidence"],
            }
        )
    return {
        "query_scope": query_scope,
        "fit_summary": fit_summary,
        "rows": len(features),
        "coverage_by_city": {
            city: dict(counts) for city, counts in sorted(by_city.items())
        },
        "features": features,
    }


def _reference_oof_audit(
    by_id: dict[str, dict[str, Any]],
    partition_ids: dict[str, dict[str, list[str]]],
    *,
    seed: int,
    smoothing_strength: float,
    cohort_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    output = {}
    feature_views = {}
    for variant in ("A", "B"):
        train = _branch_rows(by_id, partition_ids, "train", variant)
        validation = _branch_rows(by_id, partition_ids, "validation", variant)
        reference_rows = [_reference_row(row, include_target=True) for row in train]
        audit = oof_fold_audit(reference_rows, seed=seed)
        oof = build_oof_features(
            reference_rows,
            seed=seed,
            smoothing_strength=smoothing_strength,
        )
        if len(oof) != len(train):
            raise ValueError(f"Reference OOF cardinality mismatch for {variant}")
        if any(row.get("oof_cluster_overlap_count") != 0 for row in oof):
            raise ValueError(f"Reference OOF cluster overlap for {variant}")
        if any(row.get("cluster_overlap_count") != 0 for row in audit):
            raise ValueError(f"Reference OOF fold audit overlap for {variant}")
        train_by_id = {row["observation_id"]: row for row in train}
        audit_by_fold = {item["fold"]: item for item in audit}
        oof_records = []
        for feature in oof:
            source_row = train_by_id[feature["observation_id"]]
            fold_info = audit_by_fold[feature["oof_fold"]]
            oof_records.append(
                _decorate_reference_feature(
                    feature,
                    source_row,
                    cohort_sha256=cohort_sha256,
                    fit_scope=f"{variant}_train_oof_fold_{feature['oof_fold']}",
                    smoothing_strength=smoothing_strength,
                    fit_cluster_ids_sha256=fold_info["reference_cluster_ids_sha256"],
                    oof_fold_info=fold_info,
                )
            )
        validation_reference = ReferenceIndex(
            reference_rows, smoothing_strength=smoothing_strength
        ).transform([_reference_row(row, include_target=False) for row in validation])
        validation_by_id = {row["observation_id"]: row for row in validation}
        validation_records = [
            _decorate_reference_feature(
                feature,
                validation_by_id[feature["observation_id"]],
                cohort_sha256=cohort_sha256,
                fit_scope=f"{variant}_train_for_validation",
                smoothing_strength=smoothing_strength,
                fit_cluster_ids_sha256=_cluster_set_sha256(
                    {row["property_cluster_id"] for row in train}
                ),
            )
            for feature in validation_reference
        ]
        refit_rows = [*train, *validation]
        refit_reference_rows = [
            _reference_row(row, include_target=True) for row in refit_rows
        ]
        refit_audit = oof_fold_audit(refit_reference_rows, seed=seed)
        refit_oof = build_oof_features(
            refit_reference_rows,
            seed=seed,
            smoothing_strength=smoothing_strength,
        )
        if len(refit_oof) != len(refit_rows) or any(
            item.get("cluster_overlap_count") != 0 for item in refit_audit
        ):
            raise ValueError(f"Refit reference OOF audit failed for {variant}")
        refit_by_id = {row["observation_id"]: row for row in refit_rows}
        refit_audit_by_fold = {item["fold"]: item for item in refit_audit}
        refit_records = [
            _decorate_reference_feature(
                feature,
                refit_by_id[feature["observation_id"]],
                cohort_sha256=cohort_sha256,
                fit_scope=(
                    f"{variant}_train_plus_validation_refit_oof_"
                    f"fold_{feature['oof_fold']}"
                ),
                smoothing_strength=smoothing_strength,
                fit_cluster_ids_sha256=refit_audit_by_fold[feature["oof_fold"]][
                    "reference_cluster_ids_sha256"
                ],
                oof_fold_info=refit_audit_by_fold[feature["oof_fold"]],
            )
            for feature in refit_oof
        ]
        output[variant] = {
            "rows": len(oof),
            "folds": audit,
            "cluster_overlap_count": 0,
            "oof_observation_ids_sha256": canonical_sha256(
                [row["observation_id"] for row in oof]
            ),
            "query_target_used": False,
            "verified_project_ids_only": True,
            "refit_train_plus_validation_oof_rows": len(refit_oof),
            "refit_train_plus_validation_oof_folds": refit_audit,
        }
        feature_views[variant] = {
            "train_oof_features": oof_records,
            "validation_train_reference_features": validation_records,
            "refit_train_plus_validation_oof_features": refit_records,
        }
    return output, {
        "schema_version": "avm-f2-reference-features-v1",
        "selected_smoothing_strength": smoothing_strength,
        "project_id_source": "F1 verified project IDs only",
        "features": feature_views,
        "test_rows_included": False,
    }


def _cluster_set_sha256(cluster_ids: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(cluster_ids)).encode("utf-8")).hexdigest()


def _decorate_reference_feature(
    feature: dict[str, Any],
    source_row: dict[str, Any],
    *,
    cohort_sha256: str,
    fit_scope: str,
    smoothing_strength: float,
    fit_cluster_ids_sha256: str,
    oof_fold_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = copy.deepcopy(feature)
    level = result.get("fallback_level")
    confidence = {
        "project": "high",
        "city_district": "high",
        "city": "medium",
        "global": "low",
    }.get(level, "none")
    evidence = {
        "cohort_sha256": cohort_sha256,
        "fit_scope": fit_scope,
        "fit_cluster_ids_sha256": fit_cluster_ids_sha256,
        "fallback_level": level,
        "support_cluster_count": result.get("support_cluster_count"),
        "smoothing_strength": smoothing_strength,
        "source_project_evidence_id": (
            source_row.get("f1_provenance", {})
            .get("project_id", {})
            .get("evidence", {})
            .get("evidence_id")
            if source_row.get("f1_values", {}).get("project_id") is not None
            else None
        ),
    }
    if oof_fold_info is not None:
        evidence.update(
            {
                "oof_fold": oof_fold_info["fold"],
                "heldout_cluster_ids_sha256": oof_fold_info[
                    "heldout_cluster_ids_sha256"
                ],
                "reference_cluster_ids_sha256": oof_fold_info[
                    "reference_cluster_ids_sha256"
                ],
                "cluster_overlap_count": oof_fold_info["cluster_overlap_count"],
            }
        )
    evidence["evidence_id"] = canonical_sha256(evidence)
    result["source"] = (
        "train_partition_cluster_oof_reference_hierarchy"
        if oof_fold_info is not None
        else "train_partition_reference_hierarchy"
    )
    result["confidence"] = confidence
    result["resolution_status"] = (
        f"reference_found_{level}" if level is not None else "reference_missing"
    )
    result["provenance"] = evidence
    return result


def select_f1_models(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    *,
    cohort_sha256: str,
    input_hashes: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Select Ridge/HGB configs on common validation only; never reads test targets."""
    by_id, partition_ids = _partition_rows(rows, cohort)
    seed = cohort.get("seed")
    if not isinstance(seed, int):
        raise ValueError("Cohort seed must be an integer")
    common_validation_ids = partition_ids["validation"]["a_ids"]
    common_set = set(common_validation_ids)
    valid_b = _branch_rows(by_id, partition_ids, "validation", "B")
    valid_b_common = [row for row in valid_b if row["observation_id"] in common_set]
    if {row["observation_id"] for row in valid_b_common} != common_set:
        raise ValueError("A validation IDs are not a subset of B")

    support_summary, support_features = _support_scopes(
        by_id, partition_ids, cohort_sha256=cohort_sha256
    )
    support_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for variant in ("A", "B"):
        train = _branch_rows(by_id, partition_ids, "train", variant)
        valid = _branch_rows(by_id, partition_ids, "validation", variant)
        train_values, _ = add_fit_scoped_project_support(
            train, train, fit_scope=f"{variant}_train_only", cohort_sha256=cohort_sha256
        )
        valid_values, _ = add_fit_scoped_project_support(
            train,
            valid,
            fit_scope=f"{variant}_train_for_validation",
            cohort_sha256=cohort_sha256,
        )
        support_rows[variant] = {"train": train_values, "validation": valid_values}
    train_rows_a = support_rows["A"]["train"]
    train_rows_b = support_rows["B"]["train"]
    selected_models = {}
    candidate_report = {}
    for feature_set in ("F1a", "F1b"):
        categories = _category_schema(train_rows_a, train_rows_b, feature_set)
        families = {}
        for family in F1_MODELS:
            candidates = MODEL_REGISTRY[family]
            candidate_results = []
            for order, config in enumerate(candidates):
                branch_scores = {}
                for variant, train in (("A", train_rows_a), ("B", train_rows_b)):
                    validation_rows = support_rows[variant]["validation"]
                    query_by_id = {
                        row["observation_id"]: row for row in validation_rows
                    }
                    query = [query_by_id[row_id] for row_id in common_validation_ids]
                    prediction = _fit_predict(
                        family,
                        dict(config),
                        train,
                        query,
                        category_schema=categories,
                        feature_set=feature_set,
                        seed=seed,
                    )
                    metric_rows = [by_id[row_id] for row_id in common_validation_ids]
                    branch_scores[variant] = _metric(metric_rows, prediction)
                mean_mae = (
                    branch_scores["A"]["mae_vnd"] + branch_scores["B"]["mae_vnd"]
                ) / 2
                candidate_results.append(
                    {
                        "registry_order": order,
                        "config": copy.deepcopy(config),
                        "common_validation_a": branch_scores["A"],
                        "common_validation_b": branch_scores["B"],
                        "mean_common_validation_mae_vnd": mean_mae,
                    }
                )
            winner = min(
                candidate_results,
                key=lambda item: (
                    item["mean_common_validation_mae_vnd"],
                    item["registry_order"],
                ),
            )
            families[family] = {
                "selected_config": winner["config"],
                "selected_registry_order": winner["registry_order"],
                "selected_common_validation_a": winner["common_validation_a"],
                "selected_common_validation_b": winner["common_validation_b"],
                "selected_mean_common_validation_mae_vnd": winner[
                    "mean_common_validation_mae_vnd"
                ],
                "candidates": candidate_results,
            }
            candidate_report[f"{feature_set}/{family}"] = candidate_results
        selected_models[feature_set] = families

    # Full B validation is reported after the common-validation choice. It is
    # never part of the selection score.
    selected_b_full_validation = {}
    for feature_set, families in selected_models.items():
        categories = _category_schema(train_rows_a, train_rows_b, feature_set)
        valid_b_decorated = support_rows["B"]["validation"]
        for family, winner in families.items():
            prediction = _fit_predict(
                family,
                winner["selected_config"],
                train_rows_b,
                valid_b_decorated,
                category_schema=categories,
                feature_set=feature_set,
                seed=seed,
            )
            selected_b_full_validation[f"{feature_set}/{family}"] = _metric(
                valid_b, prediction
            )

    f2 = select_f2_baseline(by_id, partition_ids, cohort_sha256=cohort_sha256)
    oof, f2_features = _reference_oof_audit(
        by_id,
        partition_ids,
        seed=seed,
        smoothing_strength=f2["selected_smoothing_strength"],
        cohort_sha256=cohort_sha256,
    )
    selection_lock = {
        "schema_version": "avm-feature-f1-validation-selection-v1",
        "input_hashes": input_hashes,
        "cohort_sha256": cohort_sha256,
        "selection_rule": (
            "per feature set and model family, minimize mean A/B MAE on "
            "common validation IDs; ties by registry order"
        ),
        "feature_sets": ["F1a", "F1b"],
        "model_families": list(F1_MODELS),
        "registry": {family: list(MODEL_REGISTRY[family]) for family in F1_MODELS},
        "common_validation_ids": common_validation_ids,
        "common_validation_ids_sha256": canonical_sha256(common_validation_ids),
        "models": selected_models,
        "test_evaluated": False,
    }
    report = {
        "schema_version": "avm-feature-f1-validation-report-v1",
        "selection_lock_sha256": canonical_sha256(selection_lock),
        "common_validation_count": len(common_validation_ids),
        "validation_b_full_count": len(valid_b),
        "validation_b_full_ids_sha256": canonical_sha256(
            [row["observation_id"] for row in valid_b]
        ),
        "selected_b_full_validation": selected_b_full_validation,
        "candidate_scores": candidate_report,
        "f2_baseline": f2,
        "reference_oof_audit": oof,
        "project_support": support_summary,
        "test_evaluated": False,
        "training_scope": (
            "validation selection fits train partition only; refit support "
            "scope prepared from train plus validation"
        ),
    }
    return (
        selection_lock,
        report,
        {
            "project_support": support_features,
            "f2_reference_features": f2_features,
        },
    )
