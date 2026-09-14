"""Comparable project/spatial feature ablations on the frozen v0.1 split."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from avm.modeling.baselines import (
    ModelRow,
    district_median_unit_prices,
    evaluate_predictions,
    global_median_unit_price,
    predict_district_median,
    split_rows,
)


@dataclass(frozen=True, slots=True)
class FeatureRow(ModelRow):
    """Canonical v0.3 row with optional project, spatial, and detail features."""

    project_canonical: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    distance_to_hanoi_center_km: float | None = None
    floor_number: int | None = None
    floor_band: str = "UNKNOWN"
    tower_canonical_candidate: str | None = None
    legal_status: str = "UNKNOWN"
    furniture: str = "UNKNOWN"
    condition: str = "UNKNOWN"
    door_direction: str = "UNKNOWN"
    balcony_direction: str = "UNKNOWN"
    view_category: str = "UNKNOWN"
    corner_unit: bool | None = None
    multiple_exposure: bool | None = None
    feature_ambiguous_flags: tuple[str, ...] = ()


def load_feature_rows(path: Path | str) -> tuple[FeatureRow, ...]:
    """Load v0.3 model fields without reading raw payloads."""

    with duckdb.connect() as connection:
        rows = connection.execute(
            """
            SELECT source_listing_id, district, area_m2, bedrooms, bathrooms,
                   asking_price_vnd, quality_flags, project_canonical,
                   latitude, longitude, distance_to_hanoi_center_km,
                   floor_number, floor_band, tower_canonical_candidate,
                   legal_status, furniture, condition, door_direction,
                   balcony_direction, view_category, corner_unit,
                   multiple_exposure, feature_ambiguous_flags
            FROM read_parquet(?)
            WHERE asking_price_vnd IS NOT NULL
              AND area_m2 IS NOT NULL
              AND bedrooms IS NOT NULL
              AND bathrooms IS NOT NULL
              AND district IS NOT NULL
            ORDER BY source_listing_id
            """,
            [str(path)],
        ).fetchall()
    return tuple(
        FeatureRow(
            source_listing_id=str(row[0]),
            district=str(row[1]),
            area_m2=float(row[2]),
            bedrooms=int(row[3]),
            bathrooms=int(row[4]),
            asking_price_vnd=int(row[5]),
            quality_flags=_json_tuple(row[6]),
            project_canonical=str(row[7]) if row[7] is not None else None,
            latitude=float(row[8]) if row[8] is not None else None,
            longitude=float(row[9]) if row[9] is not None else None,
            distance_to_hanoi_center_km=(
                float(row[10]) if row[10] is not None else None
            ),
            floor_number=int(row[11]) if row[11] is not None else None,
            floor_band=str(row[12]) if row[12] is not None else "UNKNOWN",
            tower_canonical_candidate=(str(row[13]) if row[13] is not None else None),
            legal_status=str(row[14]) if row[14] is not None else "UNKNOWN",
            furniture=str(row[15]) if row[15] is not None else "UNKNOWN",
            condition=str(row[16]) if row[16] is not None else "UNKNOWN",
            door_direction=str(row[17]) if row[17] is not None else "UNKNOWN",
            balcony_direction=str(row[18]) if row[18] is not None else "UNKNOWN",
            view_category=str(row[19]) if row[19] is not None else "UNKNOWN",
            corner_unit=bool(row[20]) if row[20] is not None else None,
            multiple_exposure=bool(row[21]) if row[21] is not None else None,
            feature_ambiguous_flags=_json_tuple(row[22]),
        )
        for row in rows
    )


def write_split_artifact(
    rows: tuple[ModelRow, ...], path: Path, *, seed: int = 42, test_size: float = 0.2
) -> dict[str, Any]:
    """Persist the exact source IDs used for the v0.1 diagnostic split."""

    train, test = split_rows(rows, seed=seed, test_size=test_size)
    artifact = {
        "version": "mvp-split-v0.1",
        "seed": seed,
        "test_size": test_size,
        "strategy": "deterministic district-stratified holdout",
        "train_ids": [row.source_listing_id for row in train],
        "test_ids": [row.source_listing_id for row in test],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    return artifact


def load_split_artifact(
    rows: tuple[ModelRow, ...], path: Path | str
) -> tuple[tuple[ModelRow, ...], tuple[ModelRow, ...]]:
    """Reuse a persisted split and reject missing/duplicate IDs."""

    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    by_id = {row.source_listing_id: row for row in rows}
    train_ids = artifact["train_ids"]
    test_ids = artifact["test_ids"]
    if set(train_ids) & set(test_ids):
        raise ValueError("split artifact has IDs in both train and test")
    if set(train_ids) | set(test_ids) != set(by_id):
        raise ValueError("split artifact IDs do not match canonical dataset")
    return (
        tuple(by_id[listing_id] for listing_id in train_ids),
        tuple(by_id[listing_id] for listing_id in test_ids),
    )


def run_feature_ablation(
    rows: tuple[FeatureRow, ...],
    *,
    train_ids: list[str],
    test_ids: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Run B1, A4, and detail-feature variants gated by replay coverage."""

    by_id = {row.source_listing_id: row for row in rows}
    train = tuple(by_id[listing_id] for listing_id in train_ids)
    test = tuple(by_id[listing_id] for listing_id in test_ids)
    global_median = global_median_unit_price(train)
    district_medians = district_median_unit_prices(train)
    b1_predictions = predict_district_median(
        test, district_medians=district_medians, global_median=global_median
    )
    predictions: dict[str, list[float]] = {
        "B1_district_median_unit_price": b1_predictions
    }
    feature_sets: dict[str, tuple[bool, bool, tuple[str, ...]]] = {
        "A1_core_boosting": (False, False, ()),
        "A2_core_project_boosting": (True, False, ()),
        "A3_core_spatial_boosting": (False, True, ()),
        "A4_core_project_spatial_boosting": (True, True, ()),
    }
    detail_gate = _detail_group_gate(rows)
    detail_names = {
        "floor": "A5_a4_plus_floor",
        "legal": "A6_a4_plus_legal",
        "furniture_condition": "A7_a4_plus_furniture_condition",
        "direction_view_corner": "A8_a4_plus_direction_view_corner",
        "tower": "A9_a4_plus_tower",
    }
    for group in detail_gate["included_groups"]:
        feature_sets[detail_names[group]] = (True, True, (group,))
    if detail_gate["included_groups"]:
        feature_sets["A10_a4_plus_selected_detail"] = (
            True,
            True,
            tuple(detail_gate["included_groups"]),
        )
    for name, (use_project, use_spatial, detail_groups) in feature_sets.items():
        predictions[name] = _fit_boosting(
            train,
            test,
            use_project=use_project,
            use_spatial=use_spatial,
            detail_groups=detail_groups,
            seed=seed,
        )
    metrics = {
        name: evaluate_predictions(test, values) for name, values in predictions.items()
    }
    best = min(metrics, key=lambda name: metrics[name]["mae_vnd"])
    enriched_names = tuple(feature_sets)
    best_enriched = min(enriched_names, key=lambda name: metrics[name]["mae_vnd"])
    detail_model_names = tuple(
        name
        for name in feature_sets
        if name.startswith(("A5_", "A6_", "A7_", "A8_", "A9_", "A10_"))
    )
    best_detail = (
        min(detail_model_names, key=lambda name: metrics[name]["mae_vnd"])
        if detail_model_names
        else "A4_core_project_spatial_boosting"
    )
    support = _project_support(train, test)
    support["test_metrics_by_support"] = _project_support_metrics(
        train, test, predictions[best_enriched]
    )
    return {
        "seed": seed,
        "train_size": len(train),
        "test_size": len(test),
        "train_ids": list(train_ids),
        "test_ids": list(test_ids),
        "models": {
            name: {
                **values,
                "features": _features_for(name),
                "coverage": _coverage_for(name, rows),
                "delta_mae_vs_b1_vnd": values["mae_vnd"]
                - metrics["B1_district_median_unit_price"]["mae_vnd"],
                "delta_mae_vs_b1_rate": (
                    values["mae_vnd"]
                    / metrics["B1_district_median_unit_price"]["mae_vnd"]
                    - 1
                ),
            }
            for name, values in metrics.items()
        },
        "best_model": best,
        "best_enriched_model": best_enriched,
        "best_detail_model": best_detail,
        "detail_group_gate": detail_gate,
        "project_support_analysis": support,
        "error_comparison": _error_comparison(
            test,
            b1_predictions,
            predictions[best_detail],
        ),
        "interpretation": {
            "target": (
                "Hanoi apartment total asking price, not transaction price or "
                "fair market value"
            ),
            "project_mapping_uses_target": False,
            "spatial_features_use_external_api": False,
            "missing_project": "explicit UNKNOWN category",
            "missing_spatial": (
                "median-imputed within the spatial model pipeline; no district centroid"
            ),
        },
    }


def _fit_boosting(
    train: tuple[FeatureRow, ...],
    test: tuple[FeatureRow, ...],
    *,
    use_project: bool,
    use_spatial: bool,
    detail_groups: tuple[str, ...] = (),
    seed: int,
) -> list[float]:
    try:
        import numpy as np
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
    except ImportError as error:  # pragma: no cover
        raise RuntimeError(
            "Ablation requires the optional dependency: pip install -e '.[dev,ml]'"
        ) from error

    columns = ["area_m2", "bedrooms", "bathrooms", "district"]
    if use_project:
        columns.append("project_canonical")
    if use_spatial:
        columns.extend(("latitude", "longitude", "distance_to_hanoi_center_km"))
    columns.extend(_detail_columns(detail_groups))
    categorical_names = {
        "district",
        "project_canonical",
        "floor_band",
        "legal_status",
        "furniture",
        "condition",
        "door_direction",
        "balcony_direction",
        "view_category",
        "tower_canonical_candidate",
        "corner_unit",
        "multiple_exposure",
    }
    numeric = [
        index for index, name in enumerate(columns) if name not in categorical_names
    ]
    categorical = [
        index for index, name in enumerate(columns) if name in categorical_names
    ]
    encoder_kwargs = {"handle_unknown": "ignore"}
    try:
        encoder = OneHotEncoder(sparse_output=False, **encoder_kwargs)
    except TypeError:  # pragma: no cover
        encoder = OneHotEncoder(sparse=False, **encoder_kwargs)
    transformers: list[tuple[str, Any, list[int]]] = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "fill",
                            SimpleImputer(strategy="constant", fill_value="UNKNOWN"),
                        ),
                        ("onehot", encoder),
                    ]
                ),
                categorical,
            )
        )
    preprocess = ColumnTransformer(transformers, sparse_threshold=0)
    model = Pipeline(
        [
            ("preprocess", preprocess),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=100,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )
    x_train = _feature_matrix(
        train,
        use_project=use_project,
        use_spatial=use_spatial,
        detail_groups=detail_groups,
    )
    x_test = _feature_matrix(
        test,
        use_project=use_project,
        use_spatial=use_spatial,
        detail_groups=detail_groups,
    )
    y_train = np.log([row.asking_price_vnd for row in train])
    model.fit(x_train, y_train)
    return [float(np.exp(value)) for value in model.predict(x_test)]


def _feature_matrix(
    rows: tuple[FeatureRow, ...],
    *,
    use_project: bool,
    use_spatial: bool,
    detail_groups: tuple[str, ...] = (),
) -> list[list[Any]]:
    matrix = []
    for row in rows:
        values: list[Any] = [row.area_m2, row.bedrooms, row.bathrooms, row.district]
        if use_project:
            values.append(row.project_canonical or "UNKNOWN")
        if use_spatial:
            values.extend(
                [row.latitude, row.longitude, row.distance_to_hanoi_center_km]
            )
        for column in _detail_columns(detail_groups):
            values.append(_detail_value(row, column))
        matrix.append(values)
    return matrix


def _detail_columns(groups: tuple[str, ...]) -> list[str]:
    mapping = {
        "floor": ["floor_number", "floor_band", "floor_missing"],
        "legal": ["legal_status"],
        "furniture_condition": ["furniture", "condition"],
        "direction_view_corner": [
            "door_direction",
            "balcony_direction",
            "view_category",
            "corner_unit",
            "multiple_exposure",
        ],
        "tower": ["tower_canonical_candidate"],
    }
    columns: list[str] = []
    for group in groups:
        columns.extend(mapping[group])
    return columns


def _detail_value(row: FeatureRow, column: str) -> Any:
    if column == "floor_missing":
        return int(row.floor_number is None and row.floor_band == "UNKNOWN")
    if column in {"corner_unit", "multiple_exposure"}:
        value = getattr(row, column)
        return "TRUE" if value is True else "UNKNOWN"
    value = getattr(row, column)
    return value if value not in (None, "") else "UNKNOWN"


def _detail_group_gate(rows: tuple[FeatureRow, ...]) -> dict[str, Any]:
    """Gate detail groups using coverage and ambiguity from the audit replay."""

    specs = {
        "floor": (
            lambda row: row.floor_number is not None or row.floor_band != "UNKNOWN",
            {"floor"},
        ),
        "legal": (lambda row: row.legal_status != "UNKNOWN", {"legal"}),
        "furniture_condition": (
            lambda row: row.furniture != "UNKNOWN" or row.condition != "UNKNOWN",
            {"furniture", "condition"},
        ),
        "direction_view_corner": (
            lambda row: (
                row.door_direction != "UNKNOWN"
                or row.balcony_direction != "UNKNOWN"
                or row.view_category != "UNKNOWN"
                or row.corner_unit is True
                or row.multiple_exposure is True
            ),
            {
                "door_direction",
                "balcony_direction",
                "view",
                "corner_unit",
                "multiple_exposure",
            },
        ),
        "tower": (
            lambda row: row.tower_canonical_candidate is not None,
            {"tower"},
        ),
    }
    total = len(rows)
    metrics: dict[str, Any] = {}
    included: list[str] = []
    skipped: list[str] = []
    for group, (present, ambiguity_names) in specs.items():
        count = sum(present(row) for row in rows)
        ambiguous = sum(
            bool(set(row.feature_ambiguous_flags) & ambiguity_names) for row in rows
        )
        coverage = count / total if total else 0.0
        conflict_rate = ambiguous / total if total else 0.0
        eligible = coverage >= 0.20 and conflict_rate <= 0.20
        if eligible:
            included.append(group)
        else:
            skipped.append(group)
        metrics[group] = {
            "detail_rows": total,
            "extracted_rows": count,
            "coverage_rate": coverage,
            "ambiguous_or_conflict_rows": ambiguous,
            "conflict_rate": conflict_rate,
            "eligible_for_ablation": eligible,
            "reason": (
                "coverage/conflict evidence supports a bounded experiment"
                if eligible
                else "coverage too low or ambiguity too high; excluded from model group"
            ),
        }
    return {
        "group_metrics": metrics,
        "included_groups": included,
        "skipped_groups": skipped,
        "gate_policy": (
            "Include groups with at least 20% observed coverage and at most 20% "
            "ambiguous/conflict rows; thresholds are an audit gate, not a claim "
            "of predictive sufficiency."
        ),
    }


def _project_support(
    train: tuple[FeatureRow, ...], test: tuple[FeatureRow, ...]
) -> dict[str, Any]:
    counts = Counter(
        row.project_canonical for row in train if row.project_canonical is not None
    )
    groups: dict[str, list[FeatureRow]] = defaultdict(list)
    for row in test:
        project = row.project_canonical
        if project is None:
            key = "unknown_project"
        elif counts[project] == 0:
            key = "unseen_project"
        else:
            key = "seen_project"
        groups[key].append(row)
    result: dict[str, Any] = {
        "train_project_counts": dict(sorted(counts.items())),
        "test_rows_by_support": {},
    }
    for key, values in sorted(groups.items()):
        result["test_rows_by_support"][key] = {
            "count": len(values),
            "project_train_support": {
                row.source_listing_id: counts.get(row.project_canonical, 0)
                for row in values
            },
        }
    return result


def _project_support_metrics(
    train: tuple[FeatureRow, ...],
    test: tuple[FeatureRow, ...],
    predictions: list[float],
) -> dict[str, Any]:
    """Evaluate the selected enriched model by train project support."""

    train_counts = Counter(
        row.project_canonical for row in train if row.project_canonical is not None
    )
    groups: dict[str, list[tuple[FeatureRow, float]]] = defaultdict(list)
    for row, prediction in zip(test, predictions, strict=True):
        if row.project_canonical is None:
            key = "unknown_project"
        elif train_counts[row.project_canonical] == 0:
            key = "unseen_project"
        else:
            key = "seen_project"
        groups[key].append((row, prediction))
    return {
        key: {
            "count": len(values),
            **evaluate_predictions(
                tuple(row for row, _ in values),
                [prediction for _, prediction in values],
            ),
        }
        for key, values in sorted(groups.items())
    }


def _error_comparison(
    rows: tuple[FeatureRow, ...],
    baseline: list[float],
    enriched: list[float],
) -> dict[str, Any]:
    comparisons = []
    for row, base, new in zip(rows, baseline, enriched, strict=True):
        comparisons.append(
            {
                "source_listing_id": row.source_listing_id,
                "district": row.district,
                "actual_asking_price_vnd": row.asking_price_vnd,
                "b1_absolute_error_vnd": abs(base - row.asking_price_vnd),
                "enriched_absolute_error_vnd": abs(new - row.asking_price_vnd),
                "improvement_vnd": abs(base - row.asking_price_vnd)
                - abs(new - row.asking_price_vnd),
            }
        )
    selected = [
        item
        for item in comparisons
        if item["source_listing_id"]
        in {"22723381", "22723474", "22747280", "22735204", "22734546"}
    ]
    return {
        "top_b1_errors": sorted(
            comparisons, key=lambda item: item["b1_absolute_error_vnd"], reverse=True
        )[:10],
        "top_enriched_errors": sorted(
            comparisons,
            key=lambda item: item["enriched_absolute_error_vnd"],
            reverse=True,
        )[:10],
        "known_previous_error_cases": selected,
    }


def _coverage_for(name: str, rows: tuple[FeatureRow, ...]) -> dict[str, float]:
    total = len(rows)
    project = sum(row.project_canonical is not None for row in rows)
    spatial = sum(
        row.latitude is not None and row.longitude is not None for row in rows
    )
    detail_groups = {
        "A5_": ("floor",),
        "A6_": ("legal",),
        "A7_": ("furniture_condition",),
        "A8_": ("direction_view_corner",),
        "A9_": ("tower",),
        "A10_": (
            "floor",
            "legal",
            "furniture_condition",
            "direction_view_corner",
            "tower",
        ),
    }
    coverage = {
        "core": 1.0,
        "project": project / total if total else 0.0 if "project" in name else 1.0,
        "spatial": spatial / total if total else 0.0 if "spatial" in name else 1.0,
    }
    for prefix, groups in detail_groups.items():
        if name.startswith(prefix):
            gate = _detail_group_gate(rows)["group_metrics"]
            coverage["detail"] = sum(
                gate[group]["coverage_rate"] for group in groups
            ) / len(groups)
            break
    return coverage


def _features_for(name: str) -> list[str]:
    features = ["area_m2", "bedrooms", "bathrooms", "district"]
    if "project" in name:
        features.append("project_canonical")
    if "spatial" in name:
        features.extend(("latitude", "longitude", "distance_to_hanoi_center_km"))
    detail_names = {
        "A5_": ["floor_number", "floor_band", "floor_missing"],
        "A6_": ["legal_status"],
        "A7_": ["furniture", "condition"],
        "A8_": [
            "door_direction",
            "balcony_direction",
            "view_category",
            "corner_unit",
            "multiple_exposure",
        ],
        "A9_": ["tower_canonical_candidate"],
        "A10_": ["selected_detail_groups"],
    }
    for prefix, values in detail_names.items():
        if name.startswith(prefix):
            features.extend(values)
            break
    return features


def _json_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    try:
        values = json.loads(str(value))
    except (TypeError, ValueError):
        return ("quality_flag_parse_error",)
    return tuple(str(item) for item in values) if isinstance(values, list) else ()
