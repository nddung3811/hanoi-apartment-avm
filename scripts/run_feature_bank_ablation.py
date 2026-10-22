# ruff: noqa: E501

"""Run the isolated TASK_06 feature-bank ablation on core B.

The driver is deliberately diagnostic.  It consumes the pinned candidate/core
and individual overlays, never writes to the official model pipeline, and
never reads target values from the test partition.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_feature_bank import (  # noqa: E402
    ADMIN_CANDIDATE,
    CONTEXT_FEATURES,
    GEO_ADDITIONAL_19,
    REFERENCE_FEATURES,
    TRANSFORM_FEATURES,
    attach_coverage,
    build_feature_catalog,
    build_static_overlay,
    materialize_bundle_row,
)

RUN_ID = "run_20261008T200000Z"
EXPECTED = {
    "candidate_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "snapshot_cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "modeling_view": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
    "adapted_modeling_view": "0431d40b65aa10f646a5ecfe6804a9299ee2e856090e6b3468d5cf430d732976",
    "research_notes": "ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19",
}
DEFAULTS = {
    "candidate_dataset": Path(
        "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
    ),
    "candidate_manifest": Path(
        "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json"
    ),
    "core_view": Path(
        "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/modeling_view.json"
    ),
    "cohort": Path(
        "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
    ),
    "adapted_view": Path(
        "reports/avm/coordination_v115/feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json"
    ),
    "geo_overlay": Path(
        "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z/geo34_feature_overlay.json"
    ),
    "geo_manifest": Path(
        "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z/manifest.json"
    ),
    "admin_overlay": Path(
        "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/administrative_feature_overlay.json"
    ),
    "admin_manifest": Path(
        "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/manifest.json"
    ),
    "handoff": Path(
        "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_handoff/handoff.json"
    ),
    "research_notes": Path(
        "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json"
    ),
    "input_export_map": Path(
        "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json"
    ),
    "baseline_overlay": Path(
        "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/geo_overlay.json"
    ),
    "baseline_manifest": Path(
        "reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/final_run_manifest.json"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_inputs(paths: dict[str, Path]) -> tuple[dict[str, str], list[str]]:
    actual: dict[str, str] = {}
    checks: list[str] = []
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(path)
        actual[name] = sha256(path)
    for name, expected in EXPECTED.items():
        path_key = {
            "candidate_dataset": "candidate_dataset",
            "candidate_manifest": "candidate_manifest",
            "snapshot_cohort": "cohort",
            "modeling_view": "core_view",
            "adapted_modeling_view": "adapted_view",
            "research_notes": "research_notes",
        }[name]
        status = "PASS" if actual[path_key] == expected else "FAIL"
        checks.append(f"{status} hash {name}: {actual[path_key]}")
        if status == "FAIL":
            raise ValueError(
                f"pinned hash mismatch: {name} expected={expected} actual={actual[path_key]}"
            )

    export_map = read_json(paths["input_export_map"])
    export_checks = []
    for source, item in export_map.get("exports", {}).items():
        export_path = Path(item["export_path"])
        if not export_path.exists():
            raise FileNotFoundError(
                f"pinned export missing for {source}: {export_path}"
            )
        actual_hash = sha256(export_path)
        ok = actual_hash == item["sha256"]
        export_checks.append(
            {
                "source": source,
                "export_path": str(export_path),
                "expected": item["sha256"],
                "actual": actual_hash,
                "status": "PASS" if ok else "FAIL",
            }
        )
        if not ok:
            raise ValueError(f"pinned export hash mismatch: {export_path}")
    checks.append(f"PASS pinned input exports: {len(export_checks)} hashes")
    actual["pinned_export_checks_sha256"] = canonical_sha(export_checks)
    actual["pinned_export_checks"] = export_checks  # type: ignore[assignment]
    return actual, checks


def load_rows(
    paths: dict[str, Path],
) -> tuple[
    list[dict[str, Any]], dict[str, Any], dict[str, str], dict[str, float], list[str]
]:
    candidate = read_json(paths["candidate_dataset"])["records"]
    core = read_json(paths["core_view"])["records"]
    cohort = read_json(paths["cohort"])
    partitions = {
        name: set(value["b_ids"]) for name, value in cohort["partitions"].items()
    }
    partition_by_id = {oid: name for name, ids in partitions.items() for oid in ids}
    if (
        len(partitions["train"]) != 4072
        or len(partitions["validation"]) != 949
        or len(partitions["test"]) != 1242
    ):
        raise ValueError("cohort B partition counts are not 4072/949/1242")
    core_ids = set().union(*partitions.values())
    target_by_id: dict[str, float] = {}
    core_records: list[dict[str, Any]] = []
    for row in core:
        oid = str(row["observation_id"])
        if oid not in core_ids:
            continue
        record = {
            "observation_id": oid,
            "source_listing_id": row.get("source_listing_id"),
            "property_cluster_id": row.get("property_cluster_id"),
            "city": row.get("city"),
            "district": row.get("district"),
            "bedrooms": row.get("bedrooms"),
            "bathrooms": row.get("bathrooms"),
            "area_m2": row.get("area_m2"),
        }
        if partition_by_id[oid] != "test":
            target = row.get("asking_price_vnd")
            if target is None or float(target) <= 0:
                raise ValueError(f"non-positive train/validation target for {oid}")
            target_by_id[oid] = float(target)
        core_records.append(record)
    candidate_records = [
        row for row in candidate if str(row["observation_id"]) in core_ids
    ]
    geo_records = read_json(paths["geo_overlay"])["records"]
    admin_records = read_json(paths["admin_overlay"])["records"]
    overlay = build_static_overlay(
        core_records, candidate_records, geo_records, admin_records, partition_by_id
    )
    if {row["observation_id"] for row in overlay} != core_ids:
        raise ValueError("static overlay IDs do not equal core B IDs")
    return (
        overlay,
        cohort,
        partition_by_id,
        target_by_id,
        [str(row["observation_id"]) for row in core_records],
    )


def build_fold_manifest(
    train_rows: list[dict[str, Any]], seed: int, existing: Path | None = None
) -> tuple[dict[str, Any], str, bool]:
    ids = sorted(row["observation_id"] for row in train_rows)
    row_by_id = {row["observation_id"]: row for row in train_rows}
    if existing and existing.exists():
        manifest = read_json(existing)
        if manifest.get("schema_version") not in {
            "luna-task05-fold-manifest-v1",
            "luna-fold-manifest-v1",
        }:
            raise ValueError("unsupported fold manifest schema")
        supplied_ids = set(sum((f["validation_ids"] for f in manifest["folds"]), []))
        if supplied_ids != set(ids):
            raise ValueError("fold manifest IDs do not match train B")
        return manifest, canonical_sha(manifest), True
    groups = [
        row_by_id[oid].get("property_cluster_id") or f"MISSING::{oid}" for oid in ids
    ]
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for fold, (fit_idx, validation_idx) in enumerate(
        splitter.split(ids, groups=groups)
    ):
        folds.append(
            {
                "fold": fold,
                "fit_ids": [ids[i] for i in fit_idx],
                "validation_ids": [ids[i] for i in validation_idx],
            }
        )
    manifest = {
        "schema_version": "luna-fold-manifest-v1",
        "status": "temporary_parity_pending_agent05",
        "owner": "TASK_06_features",
        "strategy": "GroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "seed": seed,
        "group_key": "property_cluster_id",
        "scope": "train B only; validation/test partitions untouched",
        "train_ids_sha256": canonical_sha(ids),
        "folds": folds,
    }
    return manifest, canonical_sha(manifest), False


def _reference_features(
    fit_rows: list[dict[str, Any]], query_rows: list[dict[str, Any]]
) -> dict[str, dict[str, float | None]]:
    """Build hierarchy reference features from fit rows only."""

    levels = ("project_key_for_reference", "legacy_key_for_reference", "city")
    by_level: dict[str, dict[str, list[tuple[str, float]]]] = {
        level: defaultdict(list) for level in levels
    }
    global_values: list[tuple[str, float]] = []
    for row in fit_rows:
        target = row.get("_target")
        values = row["feature_values"]
        area = values.get("area_m2_log1p")
        cluster = str(row.get("property_cluster_id") or row["observation_id"])
        if target is None or area is None:
            continue
        area_m2 = math.expm1(float(area))
        if area_m2 <= 0:
            continue
        unit = float(target) / area_m2
        if not math.isfinite(unit) or unit <= 0:
            continue
        global_values.append((cluster, unit))
        for level in levels:
            key = values.get(level)
            if key not in (None, ""):
                by_level[level][str(key)].append((cluster, unit))

    output: dict[str, dict[str, float | None]] = {}
    for row in query_rows:
        values = row["feature_values"]
        query_cluster = str(row.get("property_cluster_id") or row["observation_id"])
        selected: list[tuple[str, float]] | None = None
        fallback = 3
        for level_num, level in enumerate(levels):
            key = values.get(level)
            if key in (None, ""):
                continue
            candidates = [
                item
                for item in by_level[level].get(str(key), [])
                if item[0] != query_cluster
            ]
            if len({cluster for cluster, _ in candidates}) >= 3:
                selected = candidates
                fallback = level_num
                break
        if selected is None:
            selected = [item for item in global_values if item[0] != query_cluster]
        if not selected:
            output[row["observation_id"]] = {name: None for name in REFERENCE_FEATURES}
            continue
        units = np.asarray([value for _, value in selected], dtype=float)
        median = float(np.median(units))
        iqr = float(np.percentile(units, 75) - np.percentile(units, 25))
        area_m2 = (
            math.expm1(float(values["area_m2_log1p"]))
            if values.get("area_m2_log1p") is not None
            else None
        )
        output[row["observation_id"]] = {
            "reference_ppsqm_log": math.log(median),
            "reference_support_clusters_log1p": math.log1p(
                len({cluster for cluster, _ in selected})
            ),
            "reference_fallback_level": float(fallback),
            "reference_dispersion_iqr_log": math.log1p(max(iqr, 0.0)),
            "area_times_reference_price_log": math.log(max(area_m2 * median, 1.0))
            if area_m2
            else None,
        }
    return output


def inner_oof_references(
    train_rows: list[dict[str, Any]], seed: int
) -> dict[str, dict[str, float | None]]:
    ids = sorted(row["observation_id"] for row in train_rows)
    by_id = {row["observation_id"]: row for row in train_rows}
    groups = [by_id[oid].get("property_cluster_id") or f"MISSING::{oid}" for oid in ids]
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    output: dict[str, dict[str, float | None]] = {}
    for fit_idx, validation_idx in splitter.split(ids, groups=groups):
        fit_rows = [by_id[ids[i]] for i in fit_idx]
        query_rows = [by_id[ids[i]] for i in validation_idx]
        output.update(_reference_features(fit_rows, query_rows))
    return output


def materialize_experiment_row(
    row: dict[str, Any], experiment: str, refs: dict[str, float | None] | None = None
) -> dict[str, Any]:
    if experiment.startswith("LWB_"):
        values = materialize_bundle_row(
            row, "B6", refs if "references" not in experiment else None
        )
        drop = {
            "LWB_without_admin": ADMIN_CANDIDATE,
            "LWB_without_geo19": GEO_ADDITIONAL_19,
            "LWB_without_transforms": TRANSFORM_FEATURES,
            "LWB_without_context": CONTEXT_FEATURES,
            "LWB_without_references": REFERENCE_FEATURES,
        }[experiment]
        return {key: value for key, value in values.items() if key not in drop}
    return materialize_bundle_row(row, experiment, refs)


def fit_predict(
    x_fit: list[dict[str, Any]],
    y_fit: np.ndarray,
    x_query: list[dict[str, Any]],
    missing_strategy: str,
    seed: int,
) -> np.ndarray:
    train = pd.DataFrame(x_fit)
    query = pd.DataFrame(x_query)
    all_columns = list(train.columns)
    query = query.reindex(columns=all_columns)
    numeric = [column for column in all_columns if is_numeric_dtype(train[column])]
    categorical = [column for column in all_columns if column not in numeric]
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        if missing_strategy == "M0_median_reason_flags":
            num_pipe: Any = SimpleImputer(
                strategy="median", add_indicator=True, keep_empty_features=True
            )
        else:
            num_pipe = "passthrough"
        transformers.append(("numeric", num_pipe, numeric))
    if categorical:
        cat_pipe = Pipeline(
            [
                (
                    "fill",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="UNKNOWN",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "encode",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ),
                ),
            ]
        )
        transformers.append(("categorical", cat_pipe, categorical))
    preprocess = ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=False
    )
    model = Pipeline(
        [
            ("preprocess", preprocess),
            (
                "estimator",
                LGBMRegressor(
                    objective="regression",
                    n_estimators=180,
                    num_leaves=31,
                    learning_rate=0.05,
                    min_child_samples=20,
                    reg_lambda=1.0,
                    subsample=1.0,
                    colsample_bytree=1.0,
                    random_state=seed,
                    n_jobs=1,
                    verbosity=-1,
                ),
            ),
        ]
    )
    model.fit(train, np.log(np.asarray(y_fit, dtype=float)))
    prediction = np.exp(np.clip(model.predict(query), -5.0, 35.0))
    return np.asarray(prediction, dtype=float)


def regression_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - y_true
    ape = np.abs(error) / y_true * 100.0
    ss_res = float(np.sum(error**2))
    centered = y_true - np.mean(y_true)
    ss_tot = float(np.sum(centered**2))
    return {
        "N": float(len(y_true)),
        "MAPE_pct": float(np.mean(ape)),
        "MdAPE_pct": float(np.median(ape)),
        "MAE_VND": float(np.mean(np.abs(error))),
        "MdAE_VND": float(np.median(np.abs(error))),
        "R2": float(1 - ss_res / ss_tot) if ss_tot else float("nan"),
        "p90_APE_pct": float(np.percentile(ape, 90)),
        "p95_APE_pct": float(np.percentile(ape, 95)),
        "within10_pct": float(np.mean(ape <= 10) * 100),
        "within20_pct": float(np.mean(ape <= 20) * 100),
    }


def grouped_mape(
    rows: list[dict[str, Any]], prediction_key: str, group_key: str, min_n: int = 30
) -> float:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_key) or "UNKNOWN")].append(row)
    values = []
    for items in grouped.values():
        if len(items) < min_n:
            continue
        values.append(
            float(
                np.mean(
                    [
                        abs(item[prediction_key] - item["target_vnd"])
                        / item["target_vnd"]
                        * 100
                        for item in items
                    ]
                )
            )
        )
    return float(np.mean(values)) if values else float("nan")


def run_experiment(
    experiment: str,
    missing_strategy: str,
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    fold_manifest: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {row["observation_id"]: row for row in train_rows + validation_rows}
    oof: list[dict[str, Any]] = []
    for fold in fold_manifest["folds"]:
        fit_rows = [by_id[oid] for oid in fold["fit_ids"]]
        query_rows = [by_id[oid] for oid in fold["validation_ids"]]
        refs_fit = (
            inner_oof_references(fit_rows, seed)
            if experiment == "B6" or experiment == "LWB_without_references"
            else {}
        )
        refs_query = (
            _reference_features(fit_rows, query_rows)
            if experiment == "B6" or experiment == "LWB_without_references"
            else {}
        )
        x_fit = [
            materialize_experiment_row(
                row, experiment, refs_fit.get(row["observation_id"])
            )
            for row in fit_rows
        ]
        x_query = [
            materialize_experiment_row(
                row, experiment, refs_query.get(row["observation_id"])
            )
            for row in query_rows
        ]
        y_fit = np.asarray([row["_target"] for row in fit_rows], dtype=float)
        pred = fit_predict(x_fit, y_fit, x_query, missing_strategy, seed)
        for row, prediction in zip(query_rows, pred, strict=True):
            oof.append(
                {
                    "experiment": experiment,
                    "missing_strategy": missing_strategy,
                    "fold": fold["fold"],
                    "observation_id": row["observation_id"],
                    "property_cluster_id": row["property_cluster_id"],
                    "city": row["feature_values"].get("city"),
                    "geo_missing": int(
                        not bool(row["feature_values"].get("accepted_coordinate_flag"))
                    ),
                    "target_vnd": row["_target"],
                    "prediction_vnd": float(prediction),
                }
            )

    refs_train = (
        inner_oof_references(train_rows, seed)
        if experiment == "B6" or experiment == "LWB_without_references"
        else {}
    )
    refs_validation = (
        _reference_features(train_rows, validation_rows)
        if experiment == "B6" or experiment == "LWB_without_references"
        else {}
    )
    x_train = [
        materialize_experiment_row(
            row, experiment, refs_train.get(row["observation_id"])
        )
        for row in train_rows
    ]
    x_validation = [
        materialize_experiment_row(
            row, experiment, refs_validation.get(row["observation_id"])
        )
        for row in validation_rows
    ]
    y_train = np.asarray([row["_target"] for row in train_rows], dtype=float)
    validation_pred = fit_predict(
        x_train, y_train, x_validation, missing_strategy, seed
    )
    validation_predictions: list[dict[str, Any]] = []
    for row, prediction in zip(validation_rows, validation_pred, strict=True):
        validation_predictions.append(
            {
                "experiment": experiment,
                "missing_strategy": missing_strategy,
                "observation_id": row["observation_id"],
                "property_cluster_id": row["property_cluster_id"],
                "city": row["feature_values"].get("city"),
                "geo_missing": int(
                    not bool(row["feature_values"].get("accepted_coordinate_flag"))
                ),
                "target_vnd": row["_target"],
                "prediction_vnd": float(prediction),
                "reference_support_clusters": refs_validation.get(
                    row["observation_id"], {}
                ).get("reference_support_clusters_log1p"),
            }
        )
    y = np.asarray([row["target_vnd"] for row in validation_predictions], dtype=float)
    p = np.asarray(
        [row["prediction_vnd"] for row in validation_predictions], dtype=float
    )
    metrics = regression_metrics(y, p)
    metrics.update(
        {
            "experiment": experiment,
            "missing_strategy": missing_strategy,
            "feature_count": len(x_validation[0]) if x_validation else 0,
            "OOF_train_MAPE_pct": regression_metrics(
                np.asarray([row["target_vnd"] for row in oof]),
                np.asarray([row["prediction_vnd"] for row in oof]),
            )["MAPE_pct"],
            "validation_macro_city_MAPE_pct": grouped_mape(
                validation_predictions, "prediction_vnd", "city"
            ),
            "validation_geo_present_MAPE_pct": _slice_metric(
                validation_predictions, "geo_missing", 0
            ),
            "validation_geo_missing_MAPE_pct": _slice_metric(
                validation_predictions, "geo_missing", 1
            ),
            "status": "diagnostic_candidate_not_model_adoption",
        }
    )
    return metrics, oof, validation_predictions


def _slice_metric(rows: list[dict[str, Any]], key: str, value: Any) -> float:
    selected = [row for row in rows if row.get(key) == value]
    if not selected:
        return float("nan")
    return regression_metrics(
        np.asarray([r["target_vnd"] for r in selected]),
        np.asarray([r["prediction_vnd"] for r in selected]),
    )["MAPE_pct"]


def add_targets(
    overlay: list[dict[str, Any]], target_by_id: dict[str, float]
) -> list[dict[str, Any]]:
    rows = []
    for row in overlay:
        oid = row["observation_id"]
        copy = dict(row)
        if row["partition"] != "test":
            copy["_target"] = target_by_id[oid]
        rows.append(copy)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def output_manifest(
    out_dir: Path,
    paths: list[Path],
    inputs: dict[str, str],
    code_hash: str,
    fold_hash: str,
) -> dict[str, Any]:
    outputs = []
    for path in sorted(paths):
        outputs.append(
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
        )
    return {
        "schema_version": "luna-task06-manifest-v1",
        "task_id": "06_features",
        "run_id": RUN_ID,
        "status": "FEATURE_BANK_ABLATION_DELIVERED_DIAGNOSTIC",
        "target": "asking_price_vnd",
        "target_semantics": "asking price; not transaction price",
        "target_policy": {
            "train_target_used": True,
            "validation_target_used_for_metrics": True,
            "test_target_used": False,
            "target_imputation": False,
        },
        "input_hashes": inputs,
        "code_hashes": {
            "research_feature_bank.py": sha256(SCRIPT_DIR / "research_feature_bank.py"),
            "run_feature_bank_ablation.py": code_hash,
        },
        "fold_manifest_sha256": fold_hash,
        "outputs": outputs,
        "official_model_changed": False,
        "raw_frozen_baseline_immutable": True,
    }


def main() -> int:
    global RUN_ID
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("reports/avm/coordination_v115/luna_delivery/06_features"),
    )
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--fold-manifest", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    RUN_ID = args.run_id
    out_dir = args.output_root / args.run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    paths = {name: path for name, path in DEFAULTS.items()}
    inputs, checks = validate_inputs(paths)
    overlay, cohort, partition_by_id, target_by_id, _ = load_rows(paths)
    train_rows = add_targets(
        [row for row in overlay if row["partition"] == "train"], target_by_id
    )
    validation_rows = add_targets(
        [row for row in overlay if row["partition"] == "validation"], target_by_id
    )
    test_rows = [row for row in overlay if row["partition"] == "test"]
    if len(train_rows) != 4072 or len(validation_rows) != 949 or len(test_rows) != 1242:
        raise ValueError("overlay split counts do not match cohort")

    fold_manifest, fold_hash, supplied = build_fold_manifest(
        train_rows, args.seed, args.fold_manifest
    )
    (out_dir / "fold_manifest.json").write_text(
        json.dumps(fold_manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    catalog = attach_coverage(build_feature_catalog(), overlay)
    catalog["run_id"] = args.run_id
    catalog["input_hashes"] = inputs
    catalog["fold_manifest_sha256"] = fold_hash
    catalog["temporary_fold_manifest"] = not supplied
    (out_dir / "feature_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    overlay_output = {
        "schema_version": "luna-task06-feature-overlay-v1",
        "task_id": "06_features",
        "run_id": args.run_id,
        "join_key": "observation_id",
        "join_cardinality": "one_to_one",
        "target_included": False,
        "status": "diagnostic_candidate_not_model_lock",
        "records": overlay,
        "reference_features": {
            "status": "fit_dependent_inner_oof_only",
            "materialized_in_experiment_outputs": True,
        },
        "input_hashes": inputs,
        "code_hashes": {
            "research_feature_bank.py": sha256(SCRIPT_DIR / "research_feature_bank.py"),
            "run_feature_bank_ablation.py": sha256(
                SCRIPT_DIR / "run_feature_bank_ablation.py"
            ),
        },
    }
    (out_dir / "feature_overlay.json").write_text(
        json.dumps(overlay_output, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    experiments = [
        "B0",
        "B1",
        "B2",
        "B4",
        "B5",
        "B6",
        "LWB_without_admin",
        "LWB_without_geo19",
        "LWB_without_transforms",
        "LWB_without_context",
        "LWB_without_references",
    ]
    configs = [(experiment, "M0_median_reason_flags") for experiment in experiments] + [
        ("B0", "M1_native_nan"),
        ("B2", "M1_native_nan"),
    ]
    leaderboard: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    validation_rows_out: list[dict[str, Any]] = []
    for index, (experiment, missing_strategy) in enumerate(configs, start=1):
        print(f"[{index}/{len(configs)}] {experiment} {missing_strategy}", flush=True)
        metrics, oof, validation_predictions = run_experiment(
            experiment,
            missing_strategy,
            train_rows,
            validation_rows,
            fold_manifest,
            args.seed,
        )
        leaderboard.append(metrics)
        oof_rows.extend(oof)
        validation_rows_out.extend(validation_predictions)

    write_csv(out_dir / "validation_leaderboard.csv", leaderboard)
    write_csv(out_dir / "oof_predictions.csv", oof_rows)
    write_csv(out_dir / "validation_predictions.csv", validation_rows_out)

    registry = {
        "schema_version": "luna-task06-ablation-registry-v1",
        "task_id": "06_features",
        "run_id": args.run_id,
        "estimator": {
            "family": "LightGBM",
            "target_transform": "log(asking_price_vnd)",
            "fixed_config": {
                "n_estimators": 180,
                "num_leaves": 31,
                "learning_rate": 0.05,
                "min_child_samples": 20,
                "reg_lambda": 1.0,
                "random_state": args.seed,
            },
        },
        "missing_strategies": {
            "M0_median_reason_flags": "numeric median + fold-fitted missing indicators; categorical UNKNOWN/ordinal",
            "M1_native_nan": "numeric NaN passed to LightGBM; categorical UNKNOWN/ordinal",
        },
        "outer_oof": "5 group folds by property_cluster_id; all preprocessing fit in outer fit rows",
        "reference_protocol": "project -> legacy district -> city -> global; unique clusters support >=3; query cluster excluded; inner OOF for training rows; validation uses train only",
        "add_one_block": ["B0", "B1", "B2", "B4", "B5", "B6"],
        "leave_one_block": [
            "LWB_without_admin",
            "LWB_without_geo19",
            "LWB_without_transforms",
            "LWB_without_context",
            "LWB_without_references",
        ],
        "configs_run": [
            {
                "experiment": experiment,
                "missing_strategy": strategy,
                "selection_status": "diagnostic_only",
            }
            for experiment, strategy in configs
        ],
        "not_run": [
            {
                "experiment": "B3",
                "reason": "semantics03 scope gate blocks new semantics; wait for 03b field-level audit",
            },
            {
                "experiment": "top2_bundles_x_top2_missing",
                "reason": "agent05 fold manifest not present; no cross-package selection performed",
            },
        ],
        "input_hashes": inputs,
        "fold_manifest_sha256": fold_hash,
        "research_notes_role": "hypothesis source only; no foreign-study effectiveness guarantee",
    }
    (out_dir / "ablation_registry.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    deferred = {
        "schema_version": "luna-task06-rejected-deferred-v1",
        "records": [
            {
                "feature_family": "semantics03 view/corner/parking/renovation/product_type",
                "decision": "DEFERRED_BLOCKED",
                "reason": "Wave2 handoff blocks whole new semantics block until 03b scope/audit; no partial promotion",
                "evidence": "handoff finding SEM_VIEW_SCOPE and candidate adoption decisions",
            },
            {
                "feature_family": "buffers250_500_1000_2000m / annulus density",
                "decision": "DEFERRED_SOURCE_MISSING",
                "reason": "pinned inputs contain aggregated GEO34 fields but no local OSM point layer for recomputation; never derive 500m from 1km count",
                "evidence": "geo34_feature_overlay and handoff multiscale note",
            },
            {
                "feature_family": "road-network context / embedding",
                "decision": "DEFERRED_SOURCE_MISSING",
                "reason": "no accepted road-network layer and no spatial stress protocol in this task",
                "evidence": "research_notes R3; local input inventory",
            },
            {
                "feature_family": "similarity comparable reference by product/distance",
                "decision": "DEFERRED_SCOPE",
                "reason": "approved product semantics and distance similarity quality are not frozen; hierarchy reference is the bounded candidate",
                "evidence": "task contract and semantics gate",
            },
            {
                "feature_family": "project scale/year/floors",
                "decision": "DEFERRED_CONTRACT_HOLD",
                "reason": "explicit hold in model feature contract",
                "evidence": "docs/architecture/model_feature_contract.md",
            },
            {
                "feature_family": "price/price_m2/rent/yield/loan/URL-price/contact/IDs",
                "decision": "REJECT_FORBIDDEN_X",
                "reason": "target leakage or forbidden feature family",
                "evidence": "task contract",
            },
        ],
    }
    (out_dir / "rejected_deferred_features.json").write_text(
        json.dumps(deferred, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    adoption = {
        "schema_version": "luna-task06-candidate-adoption-decisions-v1",
        "task_id": "06_features",
        "run_id": args.run_id,
        "status": "diagnostic_only_no_model_adoption",
        "research_notes_role": "hypothesis source only; no foreign-study effectiveness guarantee",
        "input_hashes": inputs,
        "decisions": [
            {
                "bundle": "B0",
                "decision": "RESEARCH_BASELINE",
                "status": "candidate_diagnostic",
                "evidence": "feature_catalog.json; validation_leaderboard.csv",
                "reason": "structural + pinned GEO baseline15; no official model change",
            },
            {
                "bundle": "B1",
                "decision": "DO_NOT_ADOPT",
                "status": "admin_candidate_only_proposed",
                "evidence": "admin overlay/manifest; adoption_status proposed; validation_leaderboard.csv",
                "reason": "approval remains proposed and unresolved split/conflict stays missing",
            },
            {
                "bundle": "B2",
                "decision": "DO_NOT_ADOPT",
                "status": "GEO34_research_only",
                "evidence": "geo34 overlay/manifest; strict listing_valid gate; validation_leaderboard.csv",
                "reason": "candidate study only; 829 core rows remain non-strict GEO and no model selection lock",
            },
            {
                "bundle": "B3",
                "decision": "REJECT_FOR_NOW",
                "status": "semantics_scope_blocked",
                "evidence": "wave2_handoff.json finding SEM_VIEW_SCOPE",
                "reason": "03b field-level audit required before partial enablement",
            },
            {
                "bundle": "B4",
                "decision": "RESEARCH_ONLY",
                "status": "diagnostic_candidate",
                "evidence": "feature_catalog.json; validation_leaderboard.csv",
                "reason": "guarded transforms/interactions need independent stress/support review",
            },
            {
                "bundle": "B5",
                "decision": "RESEARCH_ONLY",
                "status": "coarse_context_only",
                "evidence": "feature_catalog.json; rejected_deferred_features.json",
                "reason": "requested OSM multiscale buffers and network context were deferred for missing pinned source layers",
            },
            {
                "bundle": "B6",
                "decision": "RESEARCH_ONLY",
                "status": "inner_oof_reference_candidate",
                "evidence": "ablation_registry.json; oof_predictions.csv; validation_leaderboard.csv",
                "reason": "asking-price reference is target-derived and diagnostic; no transaction-price or historical-availability claim",
            },
        ],
    }
    (out_dir / "candidate_adoption_decisions.json").write_text(
        json.dumps(adoption, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    best = min(leaderboard, key=lambda row: row["MAPE_pct"])
    summary = {
        "schema_version": "luna-task06-summary-v1",
        "task_id": "06_features",
        "run_id": args.run_id,
        "status": "diagnostic_candidate_delivered_no_model_adoption",
        "counts": {
            "candidate_observations": 11495,
            "candidate_listings": 11228,
            "core_B": 6263,
            "train": 4072,
            "validation": 949,
            "test_excluded": 1242,
            "overlay_rows": len(overlay),
            "strict_geo_core": sum(
                bool(row["feature_values"].get("accepted_coordinate_flag"))
                for row in overlay
            ),
        },
        "best_validation_row_provisional": best,
        "missing_comparison": [
            row for row in leaderboard if row["experiment"] in {"B0", "B2"}
        ],
        "adoption_decision": "No feature/model adoption. Leaderboard is research evidence; coverage or hash pass is not predictive gain approval.",
        "fold_manifest": {
            "sha256": fold_hash,
            "supplied_by_agent05": supplied,
            "parity_status": "exact rule generated locally; agent05 shared hash unavailable"
            if not supplied
            else "supplied_and_validated",
        },
        "research_notes_role": "hypothesis source only; results are not guaranteed to transfer to Vietnam",
        "test_policy": "test target values were not accessed; test rows were used only for target-free overlay/count validation",
        "input_hashes": inputs,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    changes = [
        "Added scripts/research_feature_bank.py and scripts/run_feature_bank_ablation.py.",
        "Built a target-free 1:1 observation overlay from original core/candidate plus pinned GEO34/admin overlays.",
        "Ran bounded add-one-block and leave-one-block ablations with fixed LightGBM configuration.",
        "B3 semantics and unsupported multiscale/similarity branches remain deferred; official model files were not changed.",
    ]
    (out_dir / "changes.txt").write_text("\n".join(changes) + "\n", encoding="utf-8")
    checks.extend(
        [
            f"PASS split counts train/validation/test={len(train_rows)}/{len(validation_rows)}/{len(test_rows)}",
            f"PASS feature overlay one-to-one rows={len(overlay)} ids={len({row['observation_id'] for row in overlay})}",
            f"PASS target policy test target not accessed; target rows={len(target_by_id)} train+validation only",
            f"PASS fold manifest hash={fold_hash} supplied_by_agent05={supplied}",
            "PASS no official model/snapshot/locked baseline file written",
        ]
    )
    (out_dir / "checks.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
    limitations = [
        "Agent05 shared fold_manifest.json was absent; this run used the exact declared GroupKFold(5, seed42) rule with a temporary manifest and must be parity-checked before cross-agent comparison.",
        "B3 semantics is blocked by the Wave2 scope gate; no semantics result is silently treated as approved.",
        "The requested OSM 250/500/1000/2000m buffers, annulus density and road-network context were not recomputed because the pinned local point/network layers were not available; no smaller radius was inferred from existing counts.",
        "Validation metrics use validation targets for evaluation only; test target values were not accessed. Existing test results were previously exposed and are not refreshed here.",
        "The hierarchy reference is a bounded candidate: it uses asking-price-per-m² from fit rows, excludes query clusters, and is not a claim of transaction price or historical availability.",
        "Foreign papers and official library documentation supplied hypotheses and implementation constraints only; no Vietnam effectiveness guarantee is made.",
    ]
    (out_dir / "limitations.txt").write_text(
        "\n".join(limitations) + "\n", encoding="utf-8"
    )

    output_files = [
        p for p in out_dir.iterdir() if p.is_file() and p.name != "manifest.json"
    ]
    manifest = output_manifest(
        out_dir,
        output_files,
        inputs,
        sha256(SCRIPT_DIR / "run_feature_bank_ablation.py"),
        fold_hash,
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"output={out_dir}")
    print(f"manifest_sha256={sha256(out_dir / 'manifest.json')}")
    print(
        f"best_provisional={best['experiment']} {best['missing_strategy']} MAPE={best['MAPE_pct']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
