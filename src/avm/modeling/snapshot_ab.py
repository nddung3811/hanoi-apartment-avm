"""Leakage-aware selection and evaluation for a fixed snapshot A/B cohort."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling import snapshot_cohort as snapshot_cohort_module
from avm.modeling.snapshot_cohort import (
    PARTS,
    complete_features,
    missing_optional_number,
)

LOCK_SCHEMA = "avm-snapshot-ab-model-lock-v2"
REPORT_SCHEMA = "avm-snapshot-ab-evaluation-v2"
EXECUTION_FINGERPRINT_SCOPE = (
    "src/avm/modeling/snapshot_ab.py",
    "src/avm/modeling/snapshot_cohort.py",
    "scripts/run_avm_snapshot_ab.py",
)
FEATURE_ALLOWLIST = ("area_m2", "bedrooms", "bathrooms", "district", "city")
FEATURE_TRANSFORMS = {
    "area_m2": "natural_log",
    "district": "one_hot_train_vocabulary",
    "city": "one_hot_train_vocabulary",
}
CATEGORICAL_ENCODING_RULE = (
    "Use one-hot categories observed in the union of A/B rows in the current fit "
    "partition; fit each branch's imputer and scaler on that branch only."
)
MODEL_TARGET_TRANSFORMS = {
    "district_bedroom_median": "direct asking_price_vnd median; prediction in VND",
    "ridge": "fit natural_log asking_price_vnd; inverse exp to VND",
    "elastic_net": "fit natural_log asking_price_vnd; inverse exp to VND",
    "hist_boost": "fit natural_log asking_price_vnd; inverse exp to VND",
}
MISSING_INDICATORS = (
    "area_m2_missing",
    "bedrooms_missing",
    "bathrooms_missing",
    "district_missing",
)
SELECTION_RULE = (
    "Within each model family, choose the registry configuration minimizing "
    "the arithmetic mean of A and B MAE on the common validation IDs; ties "
    "use registry order."
)
MODEL_REGISTRY: dict[str, tuple[dict[str, Any], ...]] = {
    "district_bedroom_median": (
        {
            "fallback_order": [
                "city_district_bedroom",
                "city_district",
                "city",
                "global",
            ]
        },
    ),
    "ridge": ({"alpha": 1.0}, {"alpha": 10.0}),
    "elastic_net": (
        {"alpha": 0.01, "l1_ratio": 0.5},
        {"alpha": 0.1, "l1_ratio": 0.5},
    ),
    "hist_boost": (
        {
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
        },
        {
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 10,
            "l2_regularization": 1.0,
        },
    ),
}
MODEL_NAMES = tuple(MODEL_REGISTRY)
VARIANTS = {"A_complete": "a_ids", "B_missing_allowed": "b_ids"}


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def execution_code_fingerprint() -> dict[str, Any]:
    """Hash raw bytes of the model, cohort/split, and snapshot CLI source files."""

    module_path = Path(__file__).resolve()
    repo_root = module_path.parents[3]
    source_paths = {
        EXECUTION_FINGERPRINT_SCOPE[0]: module_path,
        EXECUTION_FINGERPRINT_SCOPE[1]: Path(snapshot_cohort_module.__file__).resolve(),
        EXECUTION_FINGERPRINT_SCOPE[2]: (repo_root / EXECUTION_FINGERPRINT_SCOPE[2]),
    }
    file_hashes = {
        relative_path: hashlib.sha256(
            source_paths[relative_path].read_bytes()
        ).hexdigest()
        for relative_path in EXECUTION_FINGERPRINT_SCOPE
    }
    payload = {
        "algorithm": "sha256",
        "byte_scope": "raw source file bytes",
        "files": file_hashes,
        "scope": list(EXECUTION_FINGERPRINT_SCOPE),
    }
    return {**payload, "aggregate_sha256": canonical_sha256(payload)}


def _is_present_text(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value.strip().casefold() != "unknown"
    )


def _registry_payload() -> dict[str, Any]:
    return {
        "feature_allowlist": list(FEATURE_ALLOWLIST),
        "feature_transforms": FEATURE_TRANSFORMS,
        "categorical_encoding_rule": CATEGORICAL_ENCODING_RULE,
        "model_target_transforms": MODEL_TARGET_TRANSFORMS,
        "missing_indicators": list(MISSING_INDICATORS),
        "models": {name: list(configs) for name, configs in MODEL_REGISTRY.items()},
        "selection_rule": SELECTION_RULE,
    }


def registry_sha256() -> str:
    return canonical_sha256(_registry_payload())


def software_versions() -> dict[str, str | None]:
    def package_version(package: str) -> str | None:
        try:
            return version(package)
        except PackageNotFoundError:
            return None

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": package_version("scikit-learn"),
    }


def _ids_sha256(ids: list[str]) -> str:
    return canonical_sha256(ids)


def metrics(rows: list[dict[str, Any]], predictions: np.ndarray) -> dict[str, Any]:
    if len(rows) != len(predictions):
        raise ValueError("Metric rows and predictions must have equal lengths")
    if not rows:
        return {
            "n": 0,
            "sample_size_status": "descriptive_only",
            "mae_vnd": None,
            "mdae_vnd": None,
            "mdape_pct": None,
            "mdape_unit": "percent",
            "r2": None,
        }
    truth = np.asarray([float(row["asking_price_vnd"]) for row in rows])
    estimated = np.maximum(np.asarray(predictions, dtype=float), 1.0)
    error = np.abs(estimated - truth)
    total = float(np.sum((truth - np.mean(truth)) ** 2))
    r2 = None
    if len(rows) >= 2 and total > 0:
        residual = float(np.sum((estimated - truth) ** 2))
        r2 = 1 - residual / total
    return {
        "n": len(rows),
        "sample_size_status": "descriptive_only" if len(rows) < 30 else "reportable",
        "mae_vnd": float(np.mean(error)),
        "mdae_vnd": float(np.median(error)),
        "mdape_pct": float(np.median(error / truth) * 100),
        "mdape_unit": "percent",
        "r2": r2,
    }


def _matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    """Build only core_v1 features plus stable missingness indicators."""

    matrix = []
    for row in rows:
        area = float(row["area_m2"])
        if not math.isfinite(area) or area <= 0:
            raise ValueError("Core feature area_m2 must be finite and positive")
        district = row.get("district")
        district_present = _is_present_text(district)
        city = row.get("city")
        if not _is_present_text(city):
            raise ValueError("Core feature city must be present")
        bedrooms = row.get("bedrooms")
        bathrooms = row.get("bathrooms")
        matrix.append(
            [
                math.log(area),
                np.nan if missing_optional_number(bedrooms) else float(bedrooms),
                np.nan if missing_optional_number(bathrooms) else float(bathrooms),
                0.0 if district_present else 1.0,
                str(district).strip() if district_present else "UNKNOWN",
                str(city).strip(),
            ]
        )
    return np.asarray(matrix, dtype=object)


def _training_categories(train: list[dict[str, Any]]) -> list[list[str]]:
    cities = {str(row["city"]).strip() for row in train}
    districts = {
        str(row["district"]).strip()
        for row in train
        if _is_present_text(row.get("district"))
    }
    # Reserve missing district in both branches. Callers may provide the union
    # of A/B categories from this split's training rows for a shared schema.
    return [sorted(districts | {"UNKNOWN"}), sorted(cities)]


def _pipeline(
    name: str,
    *,
    seed: int,
    config: dict[str, Any],
    train: list[dict[str, Any]],
    category_schema: list[list[str]] | None = None,
) -> Pipeline:
    numeric = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, [0, 1, 2]),
            ("numeric_missing", MissingIndicator(features="all"), [0, 1, 2]),
            ("district_missing", "passthrough", [3]),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    categories=category_schema or _training_categories(train),
                    sparse_output=False,
                ),
                [4, 5],
            ),
        ],
        sparse_threshold=0,
    )
    if name == "ridge":
        estimator = Ridge(alpha=float(config["alpha"]))
    elif name == "elastic_net":
        estimator = ElasticNet(
            alpha=float(config["alpha"]),
            l1_ratio=float(config["l1_ratio"]),
            max_iter=3000,
            random_state=seed,
        )
    elif name == "hist_boost":
        estimator = HistGradientBoostingRegressor(
            max_iter=int(config["max_iter"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]),
            min_samples_leaf=int(config["min_samples_leaf"]),
            l2_regularization=float(config["l2_regularization"]),
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown learned model: {name}")
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


@dataclass
class MedianAskingPrice:
    global_price: float
    by_city: dict[str, float]
    by_city_district: dict[tuple[str, str], float]
    by_city_district_bedroom: dict[tuple[str, str, int], float]

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        predictions = []
        for row in rows:
            city = str(row["city"]).strip()
            district_value = row.get("district")
            district = (
                str(district_value).strip()
                if _is_present_text(district_value)
                else None
            )
            bedroom_value = row.get("bedrooms")
            bedroom = (
                None
                if missing_optional_number(bedroom_value)
                else int(float(bedroom_value))
            )
            bedroom_key = (
                (city, district, bedroom)
                if district is not None and bedroom is not None
                else None
            )
            district_key = (city, district) if district is not None else None
            estimate = (
                self.by_city_district_bedroom.get(bedroom_key)
                if bedroom_key is not None
                else None
            )
            if estimate is None and district_key is not None:
                estimate = self.by_city_district.get(district_key)
            if estimate is None:
                estimate = self.by_city.get(city)
            if estimate is None:
                estimate = self.global_price
            predictions.append(float(estimate))
        return np.asarray(predictions, dtype=float)


@dataclass
class FittedSnapshotModel:
    name: str
    config: dict[str, Any]
    estimator: Any

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        if self.name == "district_bedroom_median":
            return self.estimator.predict(rows)
        log_prediction = self.estimator.predict(_matrix(rows))
        return np.maximum(np.exp(np.clip(log_prediction, -700, 700)), 1.0)


def _target(rows: list[dict[str, Any]]) -> np.ndarray:
    prices = np.asarray([float(row["asking_price_vnd"]) for row in rows])
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Target asking_price_vnd must be finite and positive")
    return prices


def _fit_median(train: list[dict[str, Any]]) -> MedianAskingPrice:
    prices = _target(train)
    by_district_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_bedroom_values: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row, price in zip(train, prices, strict=True):
        city = str(row["city"]).strip()
        district_value = row.get("district")
        if not _is_present_text(district_value):
            continue
        district = str(district_value).strip()
        by_district_values[(city, district)].append(float(price))
        bedroom_value = row.get("bedrooms")
        if not missing_optional_number(bedroom_value):
            bedroom = int(float(bedroom_value))
            by_bedroom_values[(city, district, bedroom)].append(float(price))
    # City and global fallback statistics use every training row, including
    # rows whose district is missing in branch B.
    all_city_values: dict[str, list[float]] = defaultdict(list)
    for row, price in zip(train, prices, strict=True):
        all_city_values[str(row["city"]).strip()].append(float(price))
    return MedianAskingPrice(
        global_price=float(median(prices.tolist())),
        by_city={key: float(median(values)) for key, values in all_city_values.items()},
        by_city_district={
            key: float(median(values)) for key, values in by_district_values.items()
        },
        by_city_district_bedroom={
            key: float(median(values)) for key, values in by_bedroom_values.items()
        },
    )


def fit_snapshot_model(
    name: str,
    train: list[dict[str, Any]],
    *,
    seed: int,
    config: dict[str, Any],
    category_schema: list[list[str]] | None = None,
) -> FittedSnapshotModel:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}")
    if not train:
        raise ValueError("Train must be nonempty")
    if name == "district_bedroom_median":
        return FittedSnapshotModel(name, dict(config), _fit_median(train))
    pipeline = _pipeline(
        name,
        seed=seed,
        config=config,
        train=train,
        category_schema=category_schema,
    )
    pipeline.fit(_matrix(train), np.log(_target(train)))
    return FittedSnapshotModel(name, dict(config), pipeline)


def _partition_data(
    rows: list[dict[str, Any]], cohort: dict[str, Any], input_sha256: str
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, list[str]]]]:
    if cohort.get("schema_version") != "avm-snapshot-cohort-v1":
        raise ValueError("Unsupported cohort manifest")
    if cohort.get("input_sha256") != input_sha256:
        raise ValueError("Cohort input SHA-256 does not match dataset")
    raw_ids = [row.get("observation_id") for row in rows]
    if any(not _is_present_text(value) for value in raw_ids):
        raise ValueError("Input observation IDs must be present and nonempty")
    ids = [str(value) for value in raw_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate observation IDs in input")
    by_id = {str(row["observation_id"]): row for row in rows}
    if cohort.get("total_rows") != len(rows):
        raise ValueError("Cohort total_rows does not match input dataset")
    excluded = cohort.get("excluded")
    if not isinstance(excluded, dict):
        raise ValueError("Cohort excluded IDs must be an object")
    unknown_excluded = set(excluded) - set(by_id)
    if unknown_excluded:
        raise ValueError("Cohort contains unknown excluded observation IDs")
    parts = cohort.get("partitions")
    if not isinstance(parts, dict) or set(parts) != set(PARTS):
        raise ValueError(
            "Cohort partitions do not match required train/validation/test"
        )
    ids_by_part: dict[str, dict[str, list[str]]] = {}
    seen_b: set[str] = set()
    for part in PARTS:
        payload = parts[part]
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid cohort partition: {part}")
        b_ids = payload.get("b_ids")
        a_ids = payload.get("a_ids")
        if not isinstance(b_ids, list) or not isinstance(a_ids, list):
            raise ValueError(f"Cohort partition IDs must be lists: {part}")
        if any(not _is_present_text(value) for value in (*b_ids, *a_ids)):
            raise ValueError(f"Cohort partition contains empty IDs: {part}")
        b_ids = [str(value) for value in b_ids]
        a_ids = [str(value) for value in a_ids]
        if len(b_ids) != len(set(b_ids)) or len(a_ids) != len(set(a_ids)):
            raise ValueError(f"Duplicate IDs inside cohort partition: {part}")
        if not set(b_ids) <= set(by_id) or not set(a_ids) <= set(by_id):
            raise ValueError(f"Cohort contains unknown partition IDs: {part}")
        if not set(a_ids) <= set(b_ids):
            raise ValueError("A IDs must be a subset of B IDs")
        if seen_b & set(b_ids):
            raise ValueError("Observation IDs overlap across partitions")
        seen_b.update(b_ids)
        ids_by_part[part] = {"a_ids": a_ids, "b_ids": b_ids}
    if seen_b & set(excluded):
        raise ValueError("Excluded observation appears in modeling partitions")
    if seen_b | set(excluded) != set(by_id):
        raise ValueError("Cohort IDs do not exactly cover input rows")
    if cohort.get("eligible_rows") != len(seen_b):
        raise ValueError("Cohort eligible_rows does not match partition IDs")
    decision_merge = cohort.get("decision_merge")
    if decision_merge is not None:
        if not isinstance(decision_merge, dict):
            raise ValueError("Cohort decision_merge must be an object")
        merged_holds = decision_merge.get("merged_hold_reasons_by_id")
        if merged_holds is not None:
            if not isinstance(merged_holds, dict):
                raise ValueError("Cohort merged hold IDs must be an object")
            hold_ids = set(merged_holds)
            if not hold_ids <= set(by_id):
                raise ValueError("Cohort contains unknown merged hold IDs")
            if hold_ids & seen_b:
                raise ValueError("Merged source review hold appears in partitions")
            if not hold_ids <= set(excluded):
                raise ValueError("Merged source review hold is missing from exclusions")
            merged_count = decision_merge.get("merged_hold_count")
            if merged_count is not None and merged_count != len(hold_ids):
                raise ValueError("Cohort merged hold count does not match hold IDs")
        pending_ids = decision_merge.get("source_decision_pending_ids", [])
        if not isinstance(pending_ids, list):
            raise ValueError("Cohort pending decision IDs must be a list")
        if not set(pending_ids) <= set(by_id):
            raise ValueError("Cohort contains unknown pending decision IDs")
        if set(pending_ids) & seen_b:
            raise ValueError("Proposed source decision appears in modeling partitions")
        if merged_holds is not None and not set(pending_ids) <= set(merged_holds):
            raise ValueError("Pending source decisions must remain merged holds")

    cluster_parts: dict[str, set[str]] = defaultdict(set)
    cluster_cities: dict[str, set[str]] = defaultdict(set)
    listing_parts: dict[tuple[str, str], set[str]] = defaultdict(set)
    for part in PARTS:
        for observation_id in ids_by_part[part]["b_ids"]:
            row = by_id[observation_id]
            cluster = row.get("property_cluster_id")
            source = row.get("source")
            listing_id = row.get("source_listing_id")
            city = row.get("city")
            if not _is_present_text(cluster):
                raise ValueError("Partition row is missing property_cluster_id")
            if not _is_present_text(source) or not _is_present_text(listing_id):
                raise ValueError("Partition row is missing source listing identity")
            if not _is_present_text(city):
                raise ValueError("Partition row is missing city")
            cluster_key = str(cluster).strip()
            cluster_parts[cluster_key].add(part)
            cluster_cities[cluster_key].add(str(city).strip())
            listing_parts[(str(source).strip(), str(listing_id).strip())].add(part)
            if observation_id in ids_by_part[part]["a_ids"] and not complete_features(
                row
            ):
                raise ValueError("A contains missing core features")
    if any(len(owners) > 1 for owners in cluster_parts.values()):
        raise ValueError("Property cluster overlaps across partitions")
    if any(len(cities) > 1 for cities in cluster_cities.values()):
        raise ValueError("Property cluster spans multiple cities")
    if any(len(owners) > 1 for owners in listing_parts.values()):
        raise ValueError("Source listing identity overlaps across partitions")

    validation_ids = ids_by_part["validation"]["a_ids"]
    test_a_ids = ids_by_part["test"]["a_ids"]
    common_test_ids = cohort.get("common_test_ids")
    if common_test_ids != test_a_ids:
        raise ValueError("Common test IDs must equal complete-feature test IDs")
    missing_test_ids = cohort.get("b_missing_feature_test_ids")
    expected_missing = sorted(set(ids_by_part["test"]["b_ids"]) - set(test_a_ids))
    if missing_test_ids != expected_missing:
        raise ValueError("Missing-feature test IDs do not match B minus A")
    if not validation_ids or not test_a_ids:
        raise ValueError("Common validation and test must be nonempty")
    return by_id, ids_by_part


def _variant_rows(
    by_id: dict[str, dict[str, Any]],
    ids_by_part: dict[str, dict[str, list[str]]],
    variant: str,
    partition: str,
) -> list[dict[str, Any]]:
    return [by_id[row_id] for row_id in ids_by_part[partition][VARIANTS[variant]]]


def _slice_metrics(
    rows: list[dict[str, Any]], predictions: np.ndarray
) -> dict[str, Any]:
    result: dict[str, Any] = {"overall": metrics(rows, predictions)}
    city_values = sorted({str(row["city"]).strip() for row in rows})
    result["by_city"] = {}
    for city in city_values:
        indices = [
            index for index, row in enumerate(rows) if str(row["city"]).strip() == city
        ]
        result["by_city"][city] = metrics(
            [rows[index] for index in indices], predictions[indices]
        )
    return result


def _segment_metrics(
    train_a: list[dict[str, Any]],
    test: list[dict[str, Any]],
    predictions: np.ndarray,
) -> dict[str, Any]:
    if not train_a:
        raise ValueError("Train A is required to define test segments")
    price_p90 = float(np.quantile([row["asking_price_vnd"] for row in train_a], 0.9))
    area_p90 = float(np.quantile([row["area_m2"] for row in train_a], 0.9))
    project_counts = Counter(
        (str(row["city"]).strip(), str(row["project_id"]).strip())
        for row in train_a
        if _is_present_text(row.get("project_id"))
    )

    def is_project_missing(row: dict[str, Any]) -> bool:
        return not _is_present_text(row.get("project_id"))

    def is_low_support(row: dict[str, Any]) -> bool:
        project_id = row.get("project_id")
        if not _is_present_text(project_id):
            return False
        return project_counts[(str(row["city"]).strip(), str(project_id).strip())] < 5

    masks = {
        "high_price_train_a_p90": lambda row: (
            float(row["asking_price_vnd"]) >= price_p90
        ),
        "large_area_train_a_p90": lambda row: float(row["area_m2"]) >= area_p90,
        "project_support_lt_5_train_a": is_low_support,
        "project_id_missing": is_project_missing,
    }
    segments = {}
    for name, predicate in masks.items():
        indices = [index for index, row in enumerate(test) if predicate(row)]
        segments[name] = metrics(
            [test[index] for index in indices], predictions[indices]
        )
    low_support_projects_in_test = {
        (str(row["city"]).strip(), str(row["project_id"]).strip())
        for row in test
        if is_low_support(row)
    }
    return {
        "thresholds_from_train_a": {
            "high_price_vnd_p90": price_p90,
            "large_area_m2_p90": area_p90,
            "project_support_lt_observations": 5,
            "project_support_reference_rows": len(train_a),
            "low_support_projects_represented_in_test": len(
                low_support_projects_in_test
            ),
        },
        "segments": segments,
    }


def _paired_comparison(
    test: list[dict[str, Any]],
    a_predictions: np.ndarray,
    b_predictions: np.ndarray,
    *,
    seed: int,
) -> dict[str, Any]:
    if not (len(test) == len(a_predictions) == len(b_predictions)):
        raise ValueError("Paired comparison requires the same common test IDs")
    truth = np.asarray([float(row["asking_price_vnd"]) for row in test])
    difference = np.abs(np.asarray(b_predictions) - truth) - np.abs(
        np.asarray(a_predictions) - truth
    )
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(test):
        by_cluster[str(row["property_cluster_id"])].append(index)
    clusters = sorted(by_cluster)
    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(1000):
        sample = rng.choice(clusters, size=len(clusters), replace=True)
        indices = [index for cluster in sample for index in by_cluster[cluster]]
        bootstrap.append(float(np.mean(difference[indices])))
    return {
        "comparison": "B minus A; same family and configuration; negative favors B",
        "metric": "MAE difference in VND",
        "n": len(test),
        "sample_size_status": "descriptive_only" if len(test) < 30 else "reportable",
        "clusters": len(clusters),
        "difference_vnd": float(np.mean(difference)),
        "cluster_bootstrap_95pct_vnd": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
    }


def select_snapshot_models(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    *,
    input_sha256: str,
    cohort_sha256: str,
) -> dict[str, Any]:
    """Fit registry candidates on train only and select configs on common validation."""

    by_id, ids_by_part = _partition_data(rows, cohort, input_sha256)
    seed = cohort.get("seed")
    if not isinstance(seed, int):
        raise ValueError("Cohort seed must be an integer")
    validation_ids = ids_by_part["validation"]["a_ids"]
    validation = [by_id[row_id] for row_id in validation_ids]
    if not ids_by_part["train"]["a_ids"]:
        raise ValueError("A training partition must be nonempty")
    if not ids_by_part["train"]["b_ids"]:
        raise ValueError("B training partition must be nonempty")

    models = {}
    for family, candidates in MODEL_REGISTRY.items():
        train_by_variant = {
            variant: _variant_rows(by_id, ids_by_part, variant, "train")
            for variant in VARIANTS
        }
        category_schema = _training_categories(
            train_by_variant["A_complete"] + train_by_variant["B_missing_allowed"]
        )
        candidate_results = []
        for index, config in enumerate(candidates):
            variant_mae = {}
            for variant in VARIANTS:
                fitted = fit_snapshot_model(
                    family,
                    train_by_variant[variant],
                    seed=seed,
                    config=dict(config),
                    category_schema=category_schema,
                )
                validation_scores = metrics(validation, fitted.predict(validation))
                variant_mae[variant] = validation_scores["mae_vnd"]
            mean_mae = float(
                (variant_mae["A_complete"] + variant_mae["B_missing_allowed"]) / 2
            )
            candidate_results.append(
                {
                    "registry_order": index,
                    "config": dict(config),
                    "validation_mae_a_vnd": variant_mae["A_complete"],
                    "validation_mae_b_vnd": variant_mae["B_missing_allowed"],
                    "mean_validation_mae_vnd": mean_mae,
                }
            )
        winner = min(
            candidate_results,
            key=lambda item: (item["mean_validation_mae_vnd"], item["registry_order"]),
        )
        models[family] = {
            "selected_config": dict(winner["config"]),
            "selected_registry_order": winner["registry_order"],
            "selected_validation_mae_a_vnd": winner["validation_mae_a_vnd"],
            "selected_validation_mae_b_vnd": winner["validation_mae_b_vnd"],
            "selected_mean_validation_mae_vnd": winner["mean_validation_mae_vnd"],
            "candidate_results": candidate_results,
        }
    return {
        "schema_version": LOCK_SCHEMA,
        "input_sha256": input_sha256,
        "cohort_sha256": cohort_sha256,
        "execution_code_fingerprint": execution_code_fingerprint(),
        "seed": seed,
        "feature_allowlist": list(FEATURE_ALLOWLIST),
        "feature_transforms": FEATURE_TRANSFORMS,
        "categorical_encoding_rule": CATEGORICAL_ENCODING_RULE,
        "model_target_transforms": MODEL_TARGET_TRANSFORMS,
        "missing_indicators": list(MISSING_INDICATORS),
        "registry_sha256": registry_sha256(),
        "registry": {name: list(configs) for name, configs in MODEL_REGISTRY.items()},
        "selection_rule": SELECTION_RULE,
        "validation_ids": validation_ids,
        "validation_ids_sha256": _ids_sha256(validation_ids),
        "quality_review_status": cohort.get("quality_review_status", "unknown"),
        "decision_merge_summary": {
            key: (cohort.get("decision_merge") or {}).get(key)
            for key in (
                "decisions_received",
                "proposed_pending_count",
                "approved_count",
                "audit_hold_count",
                "merged_hold_count",
                "approval_status_counts",
                "label_counts",
            )
            if key in (cohort.get("decision_merge") or {})
        },
        "test_scope": "diagnostic_previously_viewed_during_development",
        "software_versions": software_versions(),
        "models": models,
    }


def validate_model_lock(
    lock: dict[str, Any],
    *,
    expected_lock_sha256: str,
    input_sha256: str,
    cohort_sha256: str,
    cohort: dict[str, Any],
) -> None:
    if canonical_sha256(lock) != expected_lock_sha256:
        raise ValueError("Model lock SHA-256 mismatch")
    if lock.get("schema_version") != LOCK_SCHEMA:
        raise ValueError("Unsupported model lock schema")
    if lock.get("execution_code_fingerprint") != execution_code_fingerprint():
        raise ValueError("Model lock execution code fingerprint mismatch")
    for key, expected in (
        ("input_sha256", input_sha256),
        ("cohort_sha256", cohort_sha256),
        ("registry_sha256", registry_sha256()),
    ):
        if lock.get(key) != expected:
            raise ValueError(f"Model lock {key} mismatch")
    if lock.get("seed") != cohort.get("seed"):
        raise ValueError("Model lock seed does not match cohort")
    if lock.get("feature_allowlist") != list(FEATURE_ALLOWLIST):
        raise ValueError("Model lock feature allowlist mismatch")
    if lock.get("feature_transforms") != FEATURE_TRANSFORMS:
        raise ValueError("Model lock feature transforms mismatch")
    if lock.get("categorical_encoding_rule") != CATEGORICAL_ENCODING_RULE:
        raise ValueError("Model lock categorical encoding rule mismatch")
    if lock.get("model_target_transforms") != MODEL_TARGET_TRANSFORMS:
        raise ValueError("Model lock target transform mismatch")
    if lock.get("missing_indicators") != list(MISSING_INDICATORS):
        raise ValueError("Model lock missingness schema mismatch")
    if lock.get("selection_rule") != SELECTION_RULE:
        raise ValueError("Model lock selection rule mismatch")
    if lock.get("registry") != {
        name: list(configs) for name, configs in MODEL_REGISTRY.items()
    }:
        raise ValueError("Model lock configuration registry mismatch")
    if lock.get("software_versions") != software_versions():
        raise ValueError("Model lock software versions mismatch")
    expected_validation_ids = cohort["partitions"]["validation"]["a_ids"]
    if lock.get("validation_ids") != expected_validation_ids:
        raise ValueError("Model lock validation IDs mismatch")
    if lock.get("validation_ids_sha256") != _ids_sha256(expected_validation_ids):
        raise ValueError("Model lock validation ID hash mismatch")
    models = lock.get("models")
    if not isinstance(models, dict) or set(models) != set(MODEL_REGISTRY):
        raise ValueError("Model lock model families mismatch")
    for family, config_list in MODEL_REGISTRY.items():
        selection = models[family]
        config = (
            selection.get("selected_config") if isinstance(selection, dict) else None
        )
        if config not in config_list:
            raise ValueError(f"Model lock selected configuration is invalid: {family}")
        registry_order = selection.get("selected_registry_order")
        if (
            not isinstance(registry_order, int)
            or registry_order < 0
            or registry_order >= len(config_list)
        ):
            raise ValueError(f"Model lock registry order is invalid: {family}")
        if config_list[registry_order] != config:
            raise ValueError(f"Model lock configuration order mismatch: {family}")


def evaluate_snapshot_models(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    lock: dict[str, Any],
    *,
    expected_lock_sha256: str,
    input_sha256: str,
    cohort_sha256: str,
    return_artifacts: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate locked configurations; never search or select on test."""

    by_id, ids_by_part = _partition_data(rows, cohort, input_sha256)
    validate_model_lock(
        lock,
        expected_lock_sha256=expected_lock_sha256,
        input_sha256=input_sha256,
        cohort_sha256=cohort_sha256,
        cohort=cohort,
    )
    seed = lock["seed"]
    common_test = [by_id[row_id] for row_id in cohort["common_test_ids"]]
    missing_test = [by_id[row_id] for row_id in cohort["b_missing_feature_test_ids"]]
    train_a = _variant_rows(by_id, ids_by_part, "A_complete", "train")
    fitted_models: dict[str, dict[str, FittedSnapshotModel]] = {}
    predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    results = {}
    for family in MODEL_NAMES:
        config = dict(lock["models"][family]["selected_config"])
        variant_result = {}
        fitted_models[family] = {}
        predictions[family] = {}
        common_predictions = {}
        fit_rows_by_variant = {
            variant: _variant_rows(by_id, ids_by_part, variant, "train")
            + _variant_rows(by_id, ids_by_part, variant, "validation")
            for variant in VARIANTS
        }
        category_schema = _training_categories(
            fit_rows_by_variant["A_complete"] + fit_rows_by_variant["B_missing_allowed"]
        )
        for variant in VARIANTS:
            fit_rows = fit_rows_by_variant[variant]
            fitted = fit_snapshot_model(
                family,
                fit_rows,
                seed=seed,
                config=config,
                category_schema=category_schema,
            )
            common_pred = fitted.predict(common_test)
            variant_metrics: dict[str, Any] = {
                "fit_rows_train_plus_validation": len(fit_rows),
                "common_test": _slice_metrics(common_test, common_pred),
                "common_test_segments": _segment_metrics(
                    train_a, common_test, common_pred
                ),
            }
            prediction_slices = {"common_test": common_pred}
            common_predictions[variant] = common_pred
            if variant == "B_missing_allowed":
                missing_pred = fitted.predict(missing_test)
                variant_metrics["missing_feature_test"] = _slice_metrics(
                    missing_test, missing_pred
                )
                variant_metrics["missing_feature_test_segments"] = _segment_metrics(
                    train_a, missing_test, missing_pred
                )
                prediction_slices["missing_feature_test"] = missing_pred
            variant_result[variant] = variant_metrics
            fitted_models[family][variant] = fitted
            predictions[family][variant] = prediction_slices
        results[family] = {
            "config": config,
            **variant_result,
            "paired_comparison": _paired_comparison(
                common_test,
                common_predictions["A_complete"],
                common_predictions["B_missing_allowed"],
                seed=seed,
            ),
        }
    report = {
        "schema_version": REPORT_SCHEMA,
        "input_sha256": input_sha256,
        "cohort_sha256": cohort_sha256,
        "model_lock_sha256": expected_lock_sha256,
        "model_lock_sha256_kind": "canonical_json",
        "seed": seed,
        "target": {
            "field": "asking_price_vnd",
            "unit": "VND",
            "meaning": "total asking price",
        },
        "feature_allowlist": list(FEATURE_ALLOWLIST),
        "feature_transforms": FEATURE_TRANSFORMS,
        "categorical_encoding_rule": CATEGORICAL_ENCODING_RULE,
        "model_target_transforms": MODEL_TARGET_TRANSFORMS,
        "missing_indicators": list(MISSING_INDICATORS),
        "quality_review_status": cohort.get("quality_review_status", "unknown"),
        "decision_merge_summary": lock.get("decision_merge_summary", {}),
        "evaluation_scope": "diagnostic_previously_viewed_during_development",
        "training_population_comparison": (
            "A uses complete-feature training rows; B adds eligible rows with "
            "missing district/bedrooms/bathrooms and fits its own preprocessing. "
            "A/B test comparison uses identical complete-feature IDs."
        ),
        "common_test_rows": len(common_test),
        "common_test_ids_sha256": _ids_sha256(cohort["common_test_ids"]),
        "missing_feature_test_rows": len(missing_test),
        "models": results,
        "software_versions": software_versions(),
    }
    if return_artifacts:
        return report, {
            "models": fitted_models,
            "predictions": predictions,
        }
    return report
