"""Build technical closeout artifacts for the frozen Data Cleaning V2 AVM run.

This utility only reads frozen V1/V2 model artifacts and writes standalone
tables/figures under the V2 run's closeout_v2 directory. Its SHAP phase
reconstructs frozen fold models and requires prediction parity before it writes
explanations. It never edits report sources or starts a new search/model round.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "reports/avm/data_v2/run_20261013/final_4model_round_attempt_001"
V2 = ROOT / "reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001"
OUT = V2 / "closeout_v2"
FAMILIES = ("LightGBM", "XGBoost", "CatBoost", "ExtraTreesRegressor")
METRICS = (
    "mape_fraction", "mdape_fraction", "mae_vnd", "rmse_vnd", "p90_ape_fraction",
    "p95_ape_fraction", "signed_percentage_bias", "within_20_fraction", "r2",
)
FAMILY_BY_FILE = {
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "extratreesregressor": "ExtraTreesRegressor",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected_json_object:{path}")
    return value


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def jsonl_read(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_csv(path: Path, rows: list[Mapping[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value
                for key, value in row.items()
            })


def read_runner():
    sys.path.insert(0, str(ROOT))
    import scripts.run_final_4model_round as runner

    return runner


def metric_dict(runner, records: list[Mapping[str, Any]], prediction_key: str = "prediction_vnd") -> dict[str, Any]:
    return runner._metrics(
        np.asarray([float(row["target_vnd"]) for row in records], dtype=float),
        np.asarray([float(row[prediction_key]) for row in records], dtype=float),
    )


def distribution(values: Iterable[Any]) -> dict[str, Any]:
    numeric = np.asarray([float(value) for value in values if value is not None and math.isfinite(float(value))], dtype=float)
    if numeric.size == 0:
        return {"n": 0}
    return {
        "n": int(numeric.size),
        "mean": float(np.mean(numeric)),
        "std": float(np.std(numeric, ddof=0)),
        "min": float(np.min(numeric)),
        "p01": float(np.quantile(numeric, 0.01)),
        "p05": float(np.quantile(numeric, 0.05)),
        "p25": float(np.quantile(numeric, 0.25)),
        "median": float(np.median(numeric)),
        "p75": float(np.quantile(numeric, 0.75)),
        "p95": float(np.quantile(numeric, 0.95)),
        "p99": float(np.quantile(numeric, 0.99)),
        "max": float(np.max(numeric)),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _rows_for_scope(run: Path, scope: str) -> list[dict[str, Any]]:
    return jsonl_read(run / scope / "development_rows.jsonl")


def _fold_cache_dir(run: Path, scope: str) -> Path:
    if scope == "DEV_A":
        return run / "fold_feature_cache_attempt_004/DEV_A"
    if scope == "DEV_B":
        return run / "fold_feature_cache_devb_shared_v1/DEV_B"
    raise ValueError(f"unsupported_development_scope:{scope}")


def query_feature_map(run: Path, scope: str, width: int, feature_names: list[str]) -> dict[str, dict[str, Any]]:
    cache = _fold_cache_dir(run, scope)
    result: dict[str, dict[str, Any]] = {}
    for fold_id in range(5):
        path = cache / f"fold_{fold_id}/fold_feature_matrices.npz"
        with np.load(path, allow_pickle=True) as data:
            ids = [str(value) for value in data["query_observation_ids"].tolist()]
            # Fold caches keep logical categorical fields as text; preserve their
            # scalar values here instead of coercing the full logical matrix to float.
            matrix = np.asarray(data[f"query_{width}"], dtype=object)
        if matrix.shape != (len(ids), len(feature_names)):
            raise ValueError(f"feature_cache_shape_mismatch:{run.name}:{scope}:{fold_id}:{width}")
        for index, oid in enumerate(ids):
            if oid in result:
                raise ValueError(f"duplicate_query_id_across_folds:{oid}")
            result[oid] = {name: _jsonable(matrix[index, column]) for column, name in enumerate(feature_names)}
    return result


def _load_model_result(run: Path, version: str, runner) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    result_name = "final_4model_results_v1.json" if version == "V1" else "final_4model_results_v2.json"
    result = json_read(run / result_name)
    selection = json_read(run / "selected_final_configs_frozen_v1.json")
    selected = selection["selected_models"]
    test_predictions = jsonl_read(run / "test_scored_predictions_once_v1.jsonl")
    test_by_family: dict[str, list[dict[str, Any]]] = {}
    for family in FAMILIES:
        records = [row for row in test_predictions if row["model_family"] == family]
        if not records:
            raise ValueError(f"test_predictions_missing_family:{version}:{family}")
        test_by_family[family] = records
    return result, selection, {"selected": selected, "test_by_family": test_by_family}


def _primary_from_selection(selection: Mapping[str, Any], runner) -> dict[str, Any]:
    family_candidates = list(selection["selected_models"].values())
    primary = min(
        family_candidates,
        key=lambda candidate: (
            float(candidate["pooled_oof_metrics"]["mape_fraction"]),
            float(candidate["pooled_oof_metrics"]["p95_ape_fraction"]),
            float(candidate["pooled_oof_metrics"]["mdape_fraction"]),
            abs(float(candidate["pooled_oof_metrics"]["signed_percentage_bias"])),
            -float(candidate["pooled_oof_metrics"]["within_20_fraction"]),
            int(candidate["feature_width"]),
            str(candidate["population"]),
            str(candidate["config_id"]),
        ),
    )
    family = next(name for name, candidate in selection["selected_models"].items() if candidate is primary)
    return {"model_family": family, **primary}


def _selected_oof(run: Path, selection: Mapping[str, Any], family: str) -> list[dict[str, Any]]:
    return jsonl_read(run / selection["selected_models"][family]["oof_predictions_path"])


def _record_map(rows: list[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {str(row["observation_id"]): dict(row) for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate_observation_ids_in_prediction_artifact")
    return result


def _compute_metrics_for_version(run: Path, version: str, selection: Mapping[str, Any], model_result: Mapping[str, Any], runner) -> list[dict[str, Any]]:
    result_rows = []
    test_predictions = jsonl_read(run / "test_scored_predictions_once_v1.jsonl")
    for family in FAMILIES:
        candidate = selection["selected_models"][family]
        oof = _selected_oof(run, selection, family)
        test = [row for row in test_predictions if row["model_family"] == family]
        oof_metrics = metric_dict(runner, oof)
        test_metrics = metric_dict(runner, test)
        result_rows.append({
            "version": version,
            "selected_family_winner": family,
            "population": candidate["population"],
            "development_rows": int(candidate.get("population_rows", 7972 if version == "V1" else 7842)),
            "logical_feature_width": int(candidate["feature_width"]),
            "encoded_width_dev_a_fold0": None,
            "config_id": candidate["config_id"],
            "params": candidate["params"],
            **{f"oof_{key}": oof_metrics.get(key) for key in METRICS},
            "oof_rows": len(oof),
            **{f"historical_test_{key}": test_metrics.get(key) for key in METRICS},
            "historical_test_rows": len(test),
            "selection_basis": "OOF MAPE among all frozen candidates",
            "test_used_for_selection": False,
        })
    return result_rows


def _distribution_rows(version: str, population: str, rows: list[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    continuous: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    by_id = {str(row["observation_id"]): row for row in rows}
    derived = []
    for row in rows:
        area = float(row["area_m2"])
        price = float(row.get("asking_price_vnd", row.get("target_vnd")))
        derived.append({"price_vnd": price, "area_m2": area, "price_per_sqm_vnd": price / area if area > 0 else None})
    for field in ("price_vnd", "area_m2", "price_per_sqm_vnd"):
        stats = distribution(record[field] for record in derived)
        continuous.append({"version": version, "population": population, "measure": field, **stats})
    feature_fields = sorted(set().union(*(row.keys() for row in rows)) - {"asking_price_vnd", "observation_id"})
    for field in feature_fields:
        missing = sum(row.get(field) is None or row.get(field) == "" for row in rows)
        missing_rows.append({"version": version, "population": population, "field": field, "n": len(rows), "missing_n": missing, "missing_fraction": missing / len(rows)})
    for field in ("city", "district", "project_id", "origin_group"):
        counts = Counter(str(row.get(field) or "<missing>") for row in rows)
        for category, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            category_rows.append({"version": version, "population": population, "field": field, "category": category, "count": count, "share": count / len(rows)})
    numeric_flags = {}
    for measure, values in (
        ("price_vnd", [item["price_vnd"] for item in derived]),
        ("area_m2", [item["area_m2"] for item in derived]),
        ("price_per_sqm_vnd", [item["price_per_sqm_vnd"] for item in derived]),
    ):
        arr = np.asarray([float(value) for value in values if value is not None], dtype=float)
        q1, q3 = np.quantile(arr, [0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((arr < lower) | (arr > upper)).sum())
        numeric_flags[measure] = {"eda_iqr_lower": float(lower), "eda_iqr_upper": float(upper), "eda_only_flag_n": count, "eda_only_flag_fraction": count / len(arr), "policy_action": False}
    return continuous, category_rows, missing_rows, {"rows": len(by_id), "eda_only_iqr_flags": numeric_flags}


def _write_plots(output: Path, rows_v1: list[Mapping[str, Any]], rows_v2: list[Mapping[str, Any]], metrics_rows: list[Mapping[str, Any]], same_id_rows: list[Mapping[str, Any]], support_rows: list[Mapping[str, Any]], funnel: list[Mapping[str, Any]], error_rows: list[Mapping[str, Any]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    data = {"V1": rows_v1, "V2": rows_v2}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    series = {}
    for version, rows in data.items():
        price = np.asarray([float(row.get("asking_price_vnd", row.get("target_vnd"))) for row in rows])
        area = np.asarray([float(row["area_m2"]) for row in rows])
        ppsqm = price / area
        series[version] = {"price": price, "log_price": np.log(price), "area": area, "ppsqm": ppsqm}
    plot_defs = (("price", "Giá rao (tỷ VND)", 1e9), ("log_price", "Log giá rao", 1.0), ("area", "Diện tích (m²)", 1.0), ("ppsqm", "Giá/m² (triệu VND)", 1e6))
    for ax, (key, label, scale) in zip(axes.flat, plot_defs, strict=True):
        for version, values in series.items():
            ax.hist(values[key] / scale, bins=45, alpha=0.42, density=True, label=version)
        ax.set_title(label)
        ax.set_ylabel("Mật độ")
        ax.legend(frameon=False)
    fig.suptitle("Phân bố development: V1 và V2 (mô tả, khác cohort)")
    path = figure_dir / "v1_v2_development_distributions.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    x = np.asarray([float(row["v1_prediction_vnd"]) for row in same_id_rows]) / 1e9
    y = np.asarray([float(row["v2_prediction_vnd"]) for row in same_id_rows]) / 1e9
    ax.scatter(x, y, s=8, alpha=0.25, color="#087E8B", rasterized=True)
    upper = float(max(np.quantile(x, 0.995), np.quantile(y, 0.995)))
    ax.plot([0, upper], [0, upper], color="#D1495B", linewidth=1.3)
    ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="V1 OOF prediction (tỷ VND)", ylabel="V2 OOF prediction (tỷ VND)", title=f"Same-ID OOF predictions, n={len(x):,}")
    path = figure_dir / "v1_v2_same_id_oof_predictions.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    funnel_counts = [int(row["count"]) for row in funnel]
    funnel_labels = [str(row["stage"]) for row in funnel]
    ax.barh(funnel_labels[::-1], funnel_counts[::-1], color=["#2A9D8F", "#E9C46A", "#E76F51", "#457B9D", "#264653"][:len(funnel_labels)])
    ax.set_xlabel("Số quan sát")
    ax.set_title("Phạm vi làm sạch V2; hard exclusion và quarantine tách riêng")
    for index, value in enumerate(funnel_counts[::-1]):
        ax.text(value, index, f" {value:,}", va="center")
    path = figure_dir / "v2_cleaning_scope_waterfall.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    relevant = [row for row in support_rows if row["measure"] in ("reference_support_clusters_log1p", "effective_selected_donor_n")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, measure in zip(axes, ("reference_support_clusters_log1p", "effective_selected_donor_n"), strict=True):
        values_by_version = []
        labels = []
        for version in ("V1", "V2"):
            values = [float(row["value"]) for row in relevant if row["version"] == version and row["measure"] == measure and row.get("value") is not None]
            values_by_version.append(values)
            labels.append(version)
        ax.boxplot(values_by_version, tick_labels=labels, showfliers=False)
        ax.set_title(measure.replace("_", " "))
        ax.set_ylabel("Fold-local query feature")
    fig.suptitle("Reference/comparable support features across development folds")
    path = figure_dir / "v1_v2_reference_comparable_support.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths.append(str(path.relative_to(output)))

    if error_rows:
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        ape = np.asarray([float(row["ape_fraction"]) * 100 for row in error_rows])
        support = np.asarray([float(row.get("reference_support_clusters_log1p") or 0) for row in error_rows])
        ax.scatter(support, ape, c=np.asarray([float(row["absolute_error_vnd"]) / 1e9 for row in error_rows]), cmap="viridis", s=14, alpha=0.6, rasterized=True)
        ax.set(xlabel="log1p(reference donor-cluster support)", ylabel="Absolute percentage error (%)", title="V2 primary OOF error and reference support (descriptive)")
        fig.colorbar(ax.collections[0], ax=ax, label="Absolute error (billion VND)")
        path = figure_dir / "v2_oof_error_reference_support.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        paths.append(str(path.relative_to(output)))
    return paths


def _snapshot_report_tree() -> dict[str, Any]:
    report_root = ROOT / "report"
    files = {}
    for path in sorted(report_root.rglob("*")):
        if path.is_file():
            files[path.relative_to(ROOT).as_posix()] = sha256(path)
    return {"root": "report", "file_count": len(files), "files_sha256": files}


def analysis_phase() -> dict[str, Any]:
    if (OUT / "technical_analysis_summary.json").is_file():
        raise FileExistsError(f"closeout_analysis_already_complete:{OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    runner = read_runner()
    v2_verify = json_read(V2 / "data_v2_verification.json")
    if v2_verify.get("DATA_V2_VERIFICATION") != "PASS":
        raise ValueError("DATA_V2_VERIFICATION_NOT_PASS")
    preflight = json_read(V2 / "v2_preflight_ready.json")
    feature_contract = json_read(V2 / "feature_contract_verification.json")
    cv = json_read(V2 / "grouped_cv_candidate_summary_v1.json")
    pretest = json_read(V2 / "pretest_v2_manifest.json")
    test_manifest = json_read(V2 / "test_scoring_once_manifest_v1.json")
    if preflight.get("target_derived_cache_reused") is not False or feature_contract.get("status") != "PASS":
        raise ValueError("V2_FEATURE_REBUILD_VERIFICATION_FAILED")
    if cv.get("status") != "GROUPED_CV_COMPLETE_TEST_LABELS_UNOPENED" or len(cv.get("candidates", [])) != 48 or cv.get("total_estimator_fits") != 240:
        raise ValueError("V2_GROUPED_CV_NOT_COMPLETE")
    if pretest.get("test_labels_opened") is not False or pretest.get("HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION") != "YES":
        raise ValueError("V2_PRETEST_FREEZE_MISSING_OR_TEST_OPENED_EARLY")
    if test_manifest.get("status") not in ("HISTORICAL_TEST_SCORED_ONCE", "TEST_SCORING_COMPLETE") and test_manifest.get("test_rows") != 1229:
        if "test_scored_once" not in test_manifest and "scored_rows" not in test_manifest:
            raise ValueError("V2_TEST_SCORING_MANIFEST_UNRECOGNIZED")

    v1_result, v1_selection, v1_misc = _load_model_result(V1, "V1", runner)
    v2_result, v2_selection, v2_misc = _load_model_result(V2, "V2", runner)
    v1_primary = _primary_from_selection(v1_selection, runner)
    v2_primary = _primary_from_selection(v2_selection, runner)
    if v2_primary["model_family"] != pretest["primary_model"]["model_family"] or v2_primary["config_id"] != pretest["primary_model"]["config_id"]:
        raise ValueError("V2_PRIMARY_MODEL_SELECTION_PARITY_FAIL")

    v1_dev_a, v1_dev_b = _rows_for_scope(V1, "DEV_A"), _rows_for_scope(V1, "DEV_B")
    v2_dev_a, v2_dev_b = _rows_for_scope(V2, "DEV_A"), _rows_for_scope(V2, "DEV_B")
    if (len(v1_dev_a), len(v1_dev_b), len(v2_dev_a), len(v2_dev_b)) != (7972, 8974, 7842, 8819):
        raise ValueError("V1_V2_DEVELOPMENT_COHORT_SIZE_MISMATCH")

    model_metrics = _compute_metrics_for_version(V1, "V1", v1_selection, v1_result, runner) + _compute_metrics_for_version(V2, "V2", v2_selection, v2_result, runner)
    write_csv(OUT / "tables/model_metrics_v1_v2.csv", model_metrics)

    all_candidate_rows = []
    contract_rows = []
    for item in cv["candidates"]:
        all_candidate_rows.append({
            "population": item["population"], "logical_feature_width": item["feature_width"],
            "model_family": item["model_family"], "config_id": item["config_id"],
            "params": item["params"], "oof_rows": item["oof_rows"],
            **{key: item["pooled_oof_metrics"].get(key) for key in METRICS},
            "mean_fold_mape_fraction": item["mean_fold_mape_fraction"],
            "std_fold_mape_fraction": item["std_fold_mape_fraction"],
            "prediction_path": item["oof_predictions_path"], "prediction_sha256": item["oof_predictions_sha256"],
        })
    for (population, family, width), group in _group(all_candidate_rows, ("population", "model_family", "logical_feature_width")):
        best = min(group, key=lambda row: (float(row["mape_fraction"]), float(row["p95_ape_fraction"]), float(row["mdape_fraction"]), row["config_id"]))
        contract_rows.append({"population": population, "model_family": family, "logical_feature_width": width, "best_config_by_oof_mape": best["config_id"], "best_oof_mape_fraction": best["mape_fraction"], "best_oof_mdape_fraction": best["mdape_fraction"], "best_oof_mae_vnd": best["mae_vnd"], "best_oof_rmse_vnd": best["rmse_vnd"], "best_oof_p90_ape_fraction": best["p90_ape_fraction"], "best_oof_p95_ape_fraction": best["p95_ape_fraction"], "best_oof_bias": best["signed_percentage_bias"], "best_oof_within20_fraction": best["within_20_fraction"], "candidate_count_in_contract": len(group)})
    write_csv(OUT / "tables/all_48_cv_candidates.csv", all_candidate_rows)
    write_csv(OUT / "tables/best_34_vs_52_by_population_family.csv", contract_rows)

    old_primary_oof = _selected_oof(V1, v1_selection, v1_primary["model_family"])
    new_primary_oof = _selected_oof(V2, v2_selection, v2_primary["model_family"])
    old_oof_map, new_oof_map = _record_map(old_primary_oof), _record_map(new_primary_oof)
    shared_oof_ids = sorted(set(old_oof_map) & set(new_oof_map))
    if not shared_oof_ids:
        raise ValueError("V1_V2_SAME_ID_OOF_INTERSECTION_EMPTY")
    shared_pairs = []
    for oid in shared_oof_ids:
        old, new = old_oof_map[oid], new_oof_map[oid]
        shared_pairs.append({
            "observation_id": oid, "fold_id_v1": old.get("fold_id"), "fold_id_v2": new.get("fold_id"),
            "property_cluster_id_v1": old.get("property_cluster_id"), "property_cluster_id_v2": new.get("property_cluster_id"),
            "target_v1_vnd": old["target_vnd"], "target_v2_vnd": new["target_vnd"],
            "target_delta_v2_minus_v1_vnd": float(new["target_vnd"]) - float(old["target_vnd"]),
            "v1_prediction_vnd": old["prediction_vnd"], "v2_prediction_vnd": new["prediction_vnd"],
            "prediction_delta_v2_minus_v1_vnd": float(new["prediction_vnd"]) - float(old["prediction_vnd"]),
            "v1_ape_on_v1_target": abs(float(old["prediction_vnd"]) - float(old["target_vnd"])) / float(old["target_vnd"]),
            "v2_ape_on_v2_target": abs(float(new["prediction_vnd"]) - float(new["target_vnd"])) / float(new["target_vnd"]),
            "v1_prediction_ape_on_v2_target": abs(float(old["prediction_vnd"]) - float(new["target_vnd"])) / float(new["target_vnd"]),
            "v2_prediction_ape_on_v2_target": abs(float(new["prediction_vnd"]) - float(new["target_vnd"])) / float(new["target_vnd"]),
        })
        if old.get("fold_id") != new.get("fold_id"):
            raise ValueError(f"V1_V2_SHARED_OOF_FOLD_MISMATCH:{oid}")
        if old.get("property_cluster_id") != new.get("property_cluster_id"):
            raise ValueError(f"V1_V2_SHARED_OOF_CLUSTER_MISMATCH:{oid}")
    write_csv(OUT / "tables/same_id_primary_oof_predictions.csv", shared_pairs)
    old_primary_full_metrics = metric_dict(runner, old_primary_oof)
    new_primary_full_metrics = metric_dict(runner, new_primary_oof)
    old_shared_metrics = runner._metrics(
        np.asarray([row["target_v1_vnd"] for row in shared_pairs], dtype=float),
        np.asarray([row["v1_prediction_vnd"] for row in shared_pairs], dtype=float),
    )
    new_shared_metrics = runner._metrics(
        np.asarray([row["target_v2_vnd"] for row in shared_pairs], dtype=float),
        np.asarray([row["v2_prediction_vnd"] for row in shared_pairs], dtype=float),
    )
    common_target_v2_old = runner._metrics(
        np.asarray([row["target_v2_vnd"] for row in shared_pairs], dtype=float),
        np.asarray([row["v1_prediction_vnd"] for row in shared_pairs], dtype=float),
    )
    common_target_v2_new = runner._metrics(
        np.asarray([row["target_v2_vnd"] for row in shared_pairs], dtype=float),
        np.asarray([row["v2_prediction_vnd"] for row in shared_pairs], dtype=float),
    )
    same_id_summary = {
        "primary_family_v1": v1_primary["model_family"], "primary_config_v1": v1_primary["config_id"], "primary_feature_width_v1": v1_primary["feature_width"],
        "primary_family_v2": v2_primary["model_family"], "primary_config_v2": v2_primary["config_id"], "primary_feature_width_v2": v2_primary["feature_width"],
        "v1_full_population_rows": len(old_primary_oof), "v2_full_population_rows": len(new_primary_oof), "same_id_oof_rows": len(shared_pairs),
        "same_id_fold_parity": True,
        "target_changed_same_id_rows": sum(float(row["target_delta_v2_minus_v1_vnd"]) != 0.0 for row in shared_pairs),
        "mean_abs_prediction_delta_vnd": float(np.mean([abs(float(row["prediction_delta_v2_minus_v1_vnd"])) for row in shared_pairs])),
        "median_abs_prediction_delta_vnd": float(np.median([abs(float(row["prediction_delta_v2_minus_v1_vnd"])) for row in shared_pairs])),
        "p95_abs_prediction_delta_vnd": float(np.quantile([abs(float(row["prediction_delta_v2_minus_v1_vnd"])) for row in shared_pairs], 0.95)),
        "full_population_metrics_v1": old_primary_full_metrics, "full_population_metrics_v2": new_primary_full_metrics,
        "same_id_metrics_each_version_target": {"V1": old_shared_metrics, "V2": new_shared_metrics},
        "same_id_common_v2_target_metrics": {"V1_predictions": common_target_v2_old, "V2_predictions": common_target_v2_new},
        "interpretation": "Descriptive decomposition only: full-population metric differences mix cohort composition and target changes; the paired common-target comparison isolates prediction changes on shared IDs. It is not a causal estimate of cleaning impact.",
    }
    json_write(OUT / "same_id_primary_oof_summary.json", same_id_summary)

    v1_test = jsonl_read(V1 / "test_scored_predictions_once_v1.jsonl")
    v2_test = jsonl_read(V2 / "test_scored_predictions_once_v1.jsonl")
    v1_primary_test = _record_map([row for row in v1_test if row["model_family"] == v1_primary["model_family"]])
    v2_primary_test = _record_map([row for row in v2_test if row["model_family"] == v2_primary["model_family"]])
    shared_test_ids = sorted(set(v1_primary_test) & set(v2_primary_test))
    test_pairs = []
    for oid in shared_test_ids:
        old, new = v1_primary_test[oid], v2_primary_test[oid]
        test_pairs.append({
            "observation_id": oid, "target_v1_vnd": old["target_vnd"], "target_v2_vnd": new["target_vnd"],
            "target_delta_v2_minus_v1_vnd": float(new["target_vnd"]) - float(old["target_vnd"]),
            "v1_prediction_vnd": old["prediction_vnd"], "v2_prediction_vnd": new["prediction_vnd"],
            "prediction_delta_v2_minus_v1_vnd": float(new["prediction_vnd"]) - float(old["prediction_vnd"]),
        })
    write_csv(OUT / "tables/same_id_primary_test_predictions.csv", test_pairs)
    same_id_test_metrics = {
        "v1_test_rows": len(v1_primary_test), "v2_test_rows": len(v2_primary_test), "same_id_test_rows": len(test_pairs),
        "v1_full_metrics": metric_dict(runner, list(v1_primary_test.values())),
        "v2_full_metrics": metric_dict(runner, list(v2_primary_test.values())),
        "same_id_common_v2_target_metrics": {
            "V1_predictions": runner._metrics(np.asarray([row["target_v2_vnd"] for row in test_pairs]), np.asarray([row["v1_prediction_vnd"] for row in test_pairs])),
            "V2_predictions": runner._metrics(np.asarray([row["target_v2_vnd"] for row in test_pairs]), np.asarray([row["v2_prediction_vnd"] for row in test_pairs])),
        },
        "test_used_for_selection": False,
        "interpretation": "Descriptive historical exposed test continuity check only; OOF-selected model/configurations remain unchanged.",
    }
    json_write(OUT / "same_id_primary_test_summary.json", same_id_test_metrics)

    continuous_rows, category_rows, missing_rows = [], [], []
    quality_summary = {}
    for version, scope_rows in (("V1", v1_dev_b), ("V2", v2_dev_b)):
        cont, cats, missing, quality = _distribution_rows(version, "DEV_B", scope_rows)
        continuous_rows.extend(cont)
        category_rows.extend(cats)
        missing_rows.extend(missing)
        quality_summary[version] = quality
    write_csv(OUT / "tables/development_numeric_distributions_v1_v2.csv", continuous_rows)
    write_csv(OUT / "tables/development_category_composition_v1_v2.csv", category_rows)
    write_csv(OUT / "tables/development_missingness_v1_v2.csv", missing_rows)
    json_write(OUT / "eda_quality_flags.json", {
        "quality": quality_summary,
        "outlier_policy": "Tukey 1.5*IQR flags are descriptive EDA markers only; they do not reproduce or modify any frozen cleaning action.",
        "cohort_warning": "V1 and V2 development populations differ; these distribution comparisons are descriptive.",
    })

    feature_names = feature_contract["base_logical_feature_names"] + feature_contract["comparable_feature_names"]
    support_rows = []
    support_summary = {}
    for version, run in (("V1", V1), ("V2", V2)):
        features = query_feature_map(run, "DEV_B", 52, feature_names)
        support_summary[version] = {"n": len(features), "feature_cache_sha256": sha256(_fold_cache_dir(run, "DEV_B").parent / "feature_cache_manifest.json")}
        support_fields = (
            "project_cluster_count_log1p", "reference_support_clusters_log1p", "reference_fallback_level",
            "effective_selected_donor_n", "selected_donor_count", "best_selected_donor_similarity",
            "mean_selected_donor_similarity", "selected_parent_fallback_tier",
        )
        for field in support_fields:
            for oid, feature_row in features.items():
                value = feature_row.get(field)
                support_rows.append({"version": version, "observation_id": oid, "measure": field, "value": value})
    write_csv(OUT / "tables/reference_comparable_support_by_row_v1_v2.csv", support_rows)
    support_summary["contract"] = {
        "base_logical_width": feature_contract["base_logical_contract_width"],
        "comparable_logical_width": feature_contract["comparable_feature_width"],
        "extended_logical_width": feature_contract["extended_logical_contract_width"],
        "semantics_unchanged": feature_contract["v6_comparable_semantics"] == "unchanged_from_prior_frozen_round",
        "target_derived_feature_cache_reused": False,
    }
    json_write(OUT / "reference_comparable_diagnostics.json", support_summary)

    # Exact fold-local encoded dimensionality, explicitly distinct from logical contracts.
    encoded_manifest = json_read(V2 / "encoded_cv_cache_v1/encoded_cv_cache_manifest.json")
    encoded_widths = []
    for scope in ("DEV_A", "DEV_B"):
        for fold in encoded_manifest["families"][scope]["folds"]:
            for logical_width, details in fold["features"].items():
                encoded_widths.append({"population": scope, "fold_id": fold["fold_id"], "logical_feature_width": int(logical_width), "encoded_width": details["encoded_width"], "fit_rows": details["fit_rows"], "query_rows": details["query_rows"], "npz_sha256": details["npz_sha256"]})
    write_csv(OUT / "tables/encoded_matrix_widths.csv", encoded_widths)

    # Cleaning action ledger summary and scope funnel.
    with (V2 / "data_v2_excluded_rows.csv").open(encoding="utf-8-sig", newline="") as stream:
        excluded = list(csv.DictReader(stream))
    with (V2 / "data_v2_quarantine_rows.csv").open(encoding="utf-8-sig", newline="") as stream:
        quarantined = list(csv.DictReader(stream))
    action_counts = Counter((row["proposed_action"], row["rule_ids"]) for row in excluded + quarantined)
    action_rows = [{"proposed_action": action, "rule_ids": rules, "count": count} for (action, rules), count in sorted(action_counts.items())]
    write_csv(OUT / "tables/cleaning_actions_by_rule.csv", action_rows)
    counts = v2_verify["counts"]
    funnel = [
        {"stage": "Toàn corpus nguồn", "count": counts["source_population_rows"], "kind": "upstream corpus"},
        {"stage": "Phạm vi model V1 trước V2", "count": counts["previous_model_scope_rows"], "kind": "inherited scope"},
        {"stage": "Hard excluded theo V2", "count": counts["hard_excluded_model_scope"], "kind": "hard exclusion"},
        {"stage": "Quarantine/review theo V2", "count": counts["quarantine_review_model_scope"], "kind": "quarantine/review"},
        {"stage": "Giữ lại: DEV_B + historical test", "count": counts["retained_unique_model_scope"], "kind": "retained"},
        {"stage": "Development DEV_B", "count": counts["DEV_B"], "kind": "retained development"},
        {"stage": "Historical exposed test", "count": counts["HISTORICAL_TEST"], "kind": "retained test"},
    ]
    write_csv(OUT / "tables/v2_cleaning_scope_funnel.csv", funnel)
    json_write(OUT / "data_cleaning_action_summary.json", {
        "policy_hash": v2_verify.get("policy_hash", json_read(V2 / "data_v2_manifest.json").get("policy_hash")),
        "counts": counts, "action_rows": action_rows, "funnel": funnel,
        "eda_flags_are_not_cleaning_actions": True,
    })

    # Post-fit case analysis: OOF is primary; test is a separately labeled descriptive continuity set.
    primary_oof = _selected_oof(V2, v2_selection, v2_primary["model_family"])
    oof_features_34 = query_feature_map(V2, "DEV_A", 34, feature_contract["base_logical_feature_names"])
    oof_features_52 = query_feature_map(V2, "DEV_A", 52, feature_names)
    rows_by_id = {str(row["observation_id"]): row for row in v2_dev_a}
    project_counts = Counter(str(row.get("project_id") or "<missing>") for row in v2_dev_a)
    district_counts = Counter(str(row.get("district") or "<missing>") for row in v2_dev_a)
    oof_errors = _enrich_errors(primary_oof, rows_by_id, oof_features_34, oof_features_52, project_counts, district_counts, "OOF")
    primary_family = v2_primary["model_family"]
    test_primary = [row for row in v2_test if row["model_family"] == primary_family]
    test_queries = {str(row["observation_id"]): row for row in jsonl_read(V2 / "HISTORICAL_TEST/targetfree_query_rows.jsonl")}
    test_profile_audit = {str(row["observation_id"]): row.get("profile_features", {}) for row in jsonl_read(V2 / "full_fit_pretest_v1/test_query_profile_audit_DEV_A_52.jsonl")}
    test_errors = _enrich_test_errors(test_primary, test_queries, test_profile_audit)
    write_csv(OUT / "tables/primary_oof_error_analysis_all.csv", oof_errors)
    write_csv(OUT / "tables/primary_test_error_analysis_all.csv", test_errors)
    selected_case_ids = set()
    for key in ("ape_fraction", "absolute_error_vnd"):
        selected_case_ids.update(row["observation_id"] for row in sorted(oof_errors, key=lambda row: (-float(row[key]), str(row["observation_id"])))[:100])
        selected_case_ids.update(row["observation_id"] for row in sorted(test_errors, key=lambda row: (-float(row[key]), str(row["observation_id"])))[:50])
    oof_cases = [row for row in oof_errors if row["observation_id"] in selected_case_ids]
    test_cases = [row for row in test_errors if row["observation_id"] in selected_case_ids]
    write_csv(OUT / "tables/primary_oof_top_error_cases.csv", oof_cases)
    write_csv(OUT / "tables/primary_test_top_error_cases.csv", test_cases)
    cause_counts = Counter(row["diagnostic_category"] for row in oof_cases + test_cases)
    taxonomy = {
        "source/data issue candidate": cause_counts.get("source/data issue candidate", 0),
        "reference support limitation": cause_counts.get("reference support limitation", 0),
        "comparable mismatch candidate": cause_counts.get("comparable mismatch candidate", 0),
        "sparse/rare market case": cause_counts.get("sparse/rare market case", 0),
        "model/input limitation": cause_counts.get("model/input limitation", 0),
        "unresolved": cause_counts.get("unresolved", 0),
    }
    json_write(OUT / "postfit_error_analysis_summary.json", {
        "primary_model": v2_primary,
        "oof_rows_analyzed": len(oof_errors), "historical_exposed_test_rows_analyzed": len(test_errors),
        "top_case_selection": "top 100 OOF APE plus top 100 OOF absolute error; top 50 historical-test APE plus top 50 absolute error; overlaps retained once per split",
        "diagnostic_category_counts_in_selected_cases": taxonomy,
        "source_evidence": "Materialized final rows contain source IDs and snapshot hashes but no case-specific source excerpts. No raw listing/contact fields were copied into this closeout; source/data labels remain candidates or unresolved pending targeted V3 review.",
        "comparable_context_note": "Primary model uses logical contract 34. Comparable support is supplementary context from fold-local 52-feature matrices/profile audit, not an input used by the selected primary model.",
        "test_policy": "Historical exposed test is descriptive only. No winner/config/cleaning decision was changed after scoring.",
        "limitations": ["Cause labels use observable support and market-density signals; they are triage categories, not causal findings.", "Raw source evidence for each error case was not re-adjudicated in this task; flagged cases are V3 candidates."],
    })

    plot_paths = _write_plots(OUT, v1_dev_b, v2_dev_b, model_metrics, shared_pairs, support_rows, funnel, oof_errors)
    report_snapshot = _snapshot_report_tree()
    json_write(OUT / "report_tree_preservation_baseline.json", report_snapshot)

    current_metrics = {row["selected_family_winner"]: row for row in model_metrics if row["version"] == "V2"}
    summary = {
        "schema_version": "avm.data-cleaning-v2-technical-closeout-analysis.v1",
        "status": "TECHNICAL_ANALYSIS_ARTIFACTS_READY_SHAP_PENDING",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "policy_hash": json_read(V2 / "data_v2_manifest.json").get("policy_hash"),
        "data_v2_verification": v2_verify["DATA_V2_VERIFICATION"],
        "v1_primary_model": v1_primary,
        "v2_primary_model": v2_primary,
        "v2_model_metrics": current_metrics,
        "v1_v2_same_id_oof": same_id_summary,
        "v1_v2_same_id_test": same_id_test_metrics,
        "encoded_matrix_widths_path": "tables/encoded_matrix_widths.csv",
        "candidate_results_path": "tables/all_48_cv_candidates.csv",
        "contract_comparison_path": "tables/best_34_vs_52_by_population_family.csv",
        "reference_comparable_diagnostics_path": "reference_comparable_diagnostics.json",
        "error_analysis_path": "postfit_error_analysis_summary.json",
        "eda_quality_path": "eda_quality_flags.json",
        "standalone_figures": plot_paths,
        "report_tree_file_count_at_snapshot": report_snapshot["file_count"],
    }
    json_write(OUT / "technical_analysis_summary.json", summary)
    return {"status": summary["status"], "output": str(OUT), "candidate_count": len(all_candidate_rows), "same_id_oof_rows": len(shared_pairs), "same_id_test_rows": len(test_pairs), "figure_count": len(plot_paths)}


def _group(rows: list[dict[str, Any]], keys: tuple[str, ...]):
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for key in sorted(groups, key=lambda item: tuple(str(value) for value in item)):
        yield key, groups[key]


def _diagnostic_category(row: Mapping[str, Any], project_counts: Mapping[str, int] | None = None, district_counts: Mapping[str, int] | None = None) -> tuple[str, str]:
    support = row.get("reference_support_clusters_log1p")
    fallback = row.get("reference_fallback_level")
    # The fold-local feature contract stores reference fallback as a categorical
    # label, ordered from most specific to broadest support level.
    fallback_rank = {"project": 0, "city_district": 1, "city": 2}
    fallback_is_broad = fallback_rank.get(str(fallback).strip().lower()) if fallback is not None else None
    effective_n = row.get("effective_selected_donor_n")
    similarity = row.get("best_selected_donor_similarity")
    if support is not None and (float(support) < math.log1p(3) or (fallback_is_broad is not None and fallback_is_broad >= 2)):
        return "reference support limitation", "low reference-cluster support or deeper fallback level"
    if effective_n is not None and (float(effective_n) < 2.5 or (similarity is not None and float(similarity) < 0.5)):
        return "comparable mismatch candidate", "weak effective donor count or low best-donor similarity; supplementary context only"
    project_id = str(row.get("project_id") or "<missing>")
    district = str(row.get("district") or "<missing>")
    if project_counts is not None and district_counts is not None and (project_counts.get(project_id, 0) < 5 or district_counts.get(district, 0) < 20):
        return "sparse/rare market case", "low project or district representation in DEV_A"
    if support is None:
        return "unresolved", "required reference/comparable context unavailable"
    return "model/input limitation", "large error without low-support signal in available fold-local diagnostics"


def _enrich_errors(predictions, rows_by_id, features34, features52, project_counts, district_counts, split):
    result = []
    for pred in predictions:
        oid = str(pred["observation_id"])
        row = rows_by_id.get(oid, {})
        context = {**features34.get(oid, {}), **features52.get(oid, {})}
        target = float(pred["target_vnd"])
        prediction = float(pred["prediction_vnd"])
        merged = {
            "split": split, "observation_id": oid, "source_listing_id": pred.get("source_listing_id", row.get("source_listing_id")),
            "property_cluster_id": pred.get("property_cluster_id", row.get("property_cluster_id")), "fold_id": pred.get("fold_id"),
            "target_vnd": target, "prediction_vnd": prediction, "absolute_error_vnd": abs(prediction - target),
            "ape_fraction": abs(prediction - target) / target,
            "signed_percentage_error": (prediction - target) / target,
            "area_m2": row.get("area_m2"), "price_per_sqm_vnd": target / float(row["area_m2"]) if row.get("area_m2") else None,
            "city": row.get("city"), "district": row.get("district"), "project_id": row.get("project_id"),
            **context,
        }
        category, rationale = _diagnostic_category(merged, project_counts, district_counts)
        merged["diagnostic_category"] = category
        merged["diagnostic_rationale"] = rationale
        merged["source_evidence_reviewed_for_case"] = False
        merged["source_data_issue_candidate"] = "not confirmed from available row artifacts"
        result.append(merged)
    return result


def _enrich_test_errors(predictions, query_by_id, profile_by_id):
    result = []
    for pred in predictions:
        oid = str(pred["observation_id"])
        query = query_by_id[oid]
        profile = profile_by_id.get(oid, {})
        geo = query.get("_geo_values", {})
        target, prediction = float(pred["target_vnd"]), float(pred["prediction_vnd"])
        merged = {
            "split": "HISTORICAL_EXPOSED_TEST", "observation_id": oid,
            "source_listing_id": query.get("source_listing_id"), "property_cluster_id": query.get("property_cluster_id"),
            "target_vnd": target, "prediction_vnd": prediction,
            "absolute_error_vnd": abs(prediction - target), "ape_fraction": abs(prediction - target) / target,
            "signed_percentage_error": (prediction - target) / target,
            "area_m2": query.get("area_m2"), "price_per_sqm_vnd": target / float(query["area_m2"]) if query.get("area_m2") else None,
            "city": query.get("city"), "district": query.get("district"), "project_id": query.get("project_id"),
            **geo, **profile,
        }
        category, rationale = _diagnostic_category(merged)
        merged["diagnostic_category"] = category
        merged["diagnostic_rationale"] = rationale
        merged["source_evidence_reviewed_for_case"] = False
        merged["source_data_issue_candidate"] = "not confirmed from available row artifacts"
        result.append(merged)
    return result


def _compute_oof_shap() -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    runner = read_runner()
    selection = json_read(V2 / "selected_final_configs_frozen_v1.json")
    pretest = json_read(V2 / "pretest_v2_manifest.json")
    primary = pretest["primary_model"]
    family = primary["model_family"]
    if family != "ExtraTreesRegressor" or primary["feature_width"] != 34:
        raise ValueError("SHAP_RECONSTRUCTION_EXPECTED_FROZEN_PRIMARY_MODEL")
    candidate = selection["selected_models"][family]
    spec = next(item for item in json_read(V2 / "search_config_manifest_v1.json")["search_grid"][family] if item["config_id"] == candidate["config_id"])
    contract = json_read(V2 / "feature_contract_verification.json")
    logical_names = contract["base_logical_feature_names"]
    oof_path = V2 / candidate["oof_predictions_path"]
    saved_oof = _record_map(jsonl_read(oof_path))
    rows = {str(row["observation_id"]): row for row in jsonl_read(V2 / "DEV_A/development_rows.jsonl")}
    encoded_root = V2 / "encoded_cv_cache_v1/DEV_A"
    logical_values: dict[str, np.ndarray] = {}
    expected_values: dict[str, float] = {}
    fold_by_id: dict[str, int] = {}
    max_prediction_abs_delta = 0.0
    max_additivity_abs_error = 0.0
    model_seeds = []
    shap_sample_rows_per_fold = 200
    prediction_parity_rows = 0
    for fold_id in range(5):
        fold_dir = encoded_root / f"fold_{fold_id}"
        names = json_read(fold_dir / "encoded_34_feature_names.json")["feature_names"]
        groups = []
        for name in names:
            # Encoded names include both ``numeric__xN`` and the imputer's
            # ``numeric_missing__missingindicator_xN`` convention.
            match = re.search(r"(?:__x|_x)(\d+)(?:_|$)", name)
            if not match:
                raise ValueError(f"SHAP_ENCODED_TO_LOGICAL_MAPPING_FAILED:{name}")
            index = int(match.group(1))
            if index >= len(logical_names):
                raise ValueError(f"SHAP_LOGICAL_FEATURE_INDEX_OUT_OF_RANGE:{name}")
            groups.append(index)
        with np.load(fold_dir / "encoded_34.npz", allow_pickle=False) as data:
            fit_ids = [str(value) for value in data["fit_observation_ids"].tolist()]
            query_ids = [str(value) for value in data["query_observation_ids"].tolist()]
            x_fit = np.asarray(data["fit_encoded"], dtype=float)
            x_query = np.asarray(data["query_encoded"], dtype=float)
        fold_map = {str(item["observation_id"]): int(item["fold_id"]) for item in jsonl_read(V2 / "DEV_A/fold_assignments.jsonl")}
        if any(fold_map[oid] == fold_id for oid in fit_ids) or any(fold_map[oid] != fold_id for oid in query_ids):
            raise ValueError(f"SHAP_FOLD_MATRIX_ASSIGNMENT_MISMATCH:{fold_id}")
        y_fit = np.log(runner.positive_target([rows[oid] for oid in fit_ids]))
        estimator = runner._build_estimator(family, spec, seed=42 + fold_id)
        model_seeds.append(42 + fold_id)
        estimator.fit(x_fit, y_fit)
        pred_log = np.asarray(estimator.predict(x_query), dtype=float)
        pred_vnd = np.exp(pred_log)
        for oid, prediction in zip(query_ids, pred_vnd, strict=True):
            if oid not in saved_oof:
                raise ValueError(f"SHAP_OOF_SAVED_PREDICTION_MISSING:{oid}")
            delta = abs(float(saved_oof[oid]["prediction_vnd"]) - float(prediction))
            max_prediction_abs_delta = max(max_prediction_abs_delta, delta)
            if not math.isclose(float(saved_oof[oid]["prediction_vnd"]), float(prediction), rel_tol=1e-12, abs_tol=1e-7):
                raise ValueError(f"SHAP_OOF_PREDICTION_PARITY_FAIL:{oid}:{delta}")
            prediction_parity_rows += 1
        if len(query_ids) > shap_sample_rows_per_fold:
            sample_positions = np.sort(np.random.default_rng(20261014 + fold_id).choice(len(query_ids), size=shap_sample_rows_per_fold, replace=False))
        else:
            sample_positions = np.arange(len(query_ids))
        shap_query_ids = [query_ids[int(index)] for index in sample_positions]
        x_shap_query = x_query[sample_positions]
        explainer = shap.TreeExplainer(estimator)
        raw_shap = explainer.shap_values(x_shap_query, check_additivity=False)
        encoded_shap = np.asarray(raw_shap, dtype=float)
        if encoded_shap.ndim == 3 and encoded_shap.shape[-1] == 1:
            encoded_shap = encoded_shap[:, :, 0]
        if encoded_shap.shape != (len(shap_query_ids), len(names)):
            raise ValueError(f"SHAP_MATRIX_SHAPE_MISMATCH:{fold_id}:{encoded_shap.shape}")
        base = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        base_value = float(base[0] if base.size else 0.0)
        reconstructed = base_value + encoded_shap.sum(axis=1)
        add_error = np.abs(reconstructed - pred_log[sample_positions])
        max_additivity_abs_error = max(max_additivity_abs_error, float(np.max(add_error)))
        if float(np.max(add_error)) > 1e-4:
            raise ValueError(f"SHAP_ADDITIVITY_PARITY_FAIL:{fold_id}:{float(np.max(add_error))}")
        grouped = np.zeros((len(shap_query_ids), len(logical_names)), dtype=float)
        for encoded_index, logical_index in enumerate(groups):
            grouped[:, logical_index] += encoded_shap[:, encoded_index]
        if not np.allclose(base_value + grouped.sum(axis=1), pred_log[sample_positions], rtol=0, atol=1e-4):
            raise ValueError(f"SHAP_LOGICAL_GROUP_ADDITIVITY_PARITY_FAIL:{fold_id}")
        for row_index, oid in enumerate(shap_query_ids):
            logical_values[oid] = grouped[row_index]
            expected_values[oid] = base_value
            fold_by_id[oid] = fold_id

    expected_sample_rows = sum(min(shap_sample_rows_per_fold, sum(1 for row in saved_oof.values() if int(row["fold_id"]) == fold_id)) for fold_id in range(5))
    if len(logical_values) != expected_sample_rows or not set(logical_values).issubset(saved_oof):
        raise ValueError("SHAP_OOF_SAMPLE_ID_COVERAGE_MISMATCH")
    ids = sorted(logical_values)
    matrix = np.vstack([logical_values[oid] for oid in ids])
    abs_importance = np.mean(np.abs(matrix), axis=0)
    feature_rows = [{"logical_feature": name, "mean_abs_grouped_shap_log_price": float(abs_importance[index]), "mean_signed_shap_log_price": float(np.mean(matrix[:, index]))} for index, name in enumerate(logical_names)]
    feature_rows.sort(key=lambda row: (-row["mean_abs_grouped_shap_log_price"], row["logical_feature"]))
    write_csv(OUT / "tables/shap_oof_logical_importance.csv", feature_rows)
    structural_names = {"area_log", "bedrooms", "bathrooms", "listing_floor", "area_basis", "listing_building_tower"}
    geo_names = {"parks_1km", "schools_1km", "hospitals_2km", "malls_3km", "urban_rail_stations_2km", "cultural_pois_3km", "city", "district", "district_missing", "project_id"}
    def feature_family(name: str) -> str:
        if name.startswith("reference_") or name.startswith("project_cluster_count"):
            return "reference"
        if name in structural_names:
            return "structural/unit"
        if name.startswith("distance_") or name.startswith("poi_") or name.startswith("road_") or name in geo_names:
            return "GEO/location"
        if name.startswith("listing_"):
            return "categorical/control"
        return "other logical features"
    family_order = ("reference", "structural/unit", "GEO/location", "categorical/control", "other logical features")
    family_rows = []
    for family_name in family_order:
        selected = [index for index, name in enumerate(logical_names) if feature_family(name) == family_name]
        value = float(abs_importance[selected].sum()) if selected else 0.0
        family_rows.append({"feature_family": family_name, "mean_abs_grouped_shap_sum": value, "share": None, "feature_count": len(selected)})
    total = sum(float(row["mean_abs_grouped_shap_sum"]) for row in family_rows)
    for row in family_rows:
        row["share"] = float(row["mean_abs_grouped_shap_sum"]) / total if total else None
    write_csv(OUT / "tables/shap_oof_feature_family_shares.csv", family_rows)
    ref_idx = [index for index, name in enumerate(logical_names) if name.startswith("reference_") or name.startswith("project_cluster_count")]
    ref_rows = [{"logical_feature": logical_names[index], "mean_abs_grouped_shap_log_price": float(abs_importance[index]), "share_of_total": float(abs_importance[index] / total)} for index in ref_idx]
    write_csv(OUT / "tables/shap_oof_reference_block.csv", ref_rows)

    oof_by_id = saved_oof
    error_records = []
    for oid in ids:
        prediction = float(oof_by_id[oid]["prediction_vnd"])
        target = float(oof_by_id[oid]["target_vnd"])
        error_records.append({"observation_id": oid, "ape": abs(prediction - target) / target, "ae": abs(prediction - target)})
    median_ape = float(np.median([row["ape"] for row in error_records]))
    candidates = []
    for label, chosen in (
        ("largest_ape", max(error_records, key=lambda row: (row["ape"], row["observation_id"]))),
        ("largest_absolute_error", max(error_records, key=lambda row: (row["ae"], row["observation_id"]))),
        ("typical_error", min(error_records, key=lambda row: (abs(row["ape"] - median_ape), row["observation_id"]))),
        ("accurate_case", min(error_records, key=lambda row: (row["ape"], row["observation_id"]))),
    ):
        if chosen["observation_id"] not in {item["observation_id"] for item in candidates}:
            candidates.append({"example_type": label, **chosen})
    local_examples = []
    for item in candidates:
        oid = item["observation_id"]
        record = oof_by_id[oid]
        values = matrix[ids.index(oid)]
        top = sorted(range(len(logical_names)), key=lambda index: (-abs(float(values[index])), logical_names[index]))[:6]
        local_examples.append({
            "example_type": item["example_type"], "observation_id": oid, "fold_id": fold_by_id[oid],
            "target_vnd": float(record["target_vnd"]), "prediction_vnd": float(record["prediction_vnd"]),
            "ape_fraction": item["ape"], "absolute_error_vnd": item["ae"], "base_value_log_price": expected_values[oid],
            "top_local_grouped_shap": [{"logical_feature": logical_names[index], "shap_log_price": float(values[index])} for index in top],
            "interpretation_limit": "Local additive attribution in model log-price output; non-causal and not exponentiated feature-by-feature.",
        })
    json_write(OUT / "shap_oof_local_examples.json", {"scope": "DEV_A grouped OOF", "examples": local_examples})
    np.savez_compressed(
        OUT / "shap_oof_logical_values.npz",
        observation_ids=np.asarray(ids, dtype=str),
        fold_ids=np.asarray([fold_by_id[oid] for oid in ids], dtype=np.int8),
        logical_feature_names=np.asarray(logical_names, dtype=str),
        shap_values_log_price=matrix.astype(np.float32),
        expected_values_log_price=np.asarray([expected_values[oid] for oid in ids], dtype=np.float32),
    )

    import matplotlib.pyplot as plt
    top_features = feature_rows[:18][::-1]
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    ax.barh([row["logical_feature"] for row in top_features], [row["mean_abs_grouped_shap_log_price"] for row in top_features], color="#287271")
    ax.set_xlabel("Mean absolute grouped SHAP (log-price output)")
    ax.set_title("Frozen V2 primary model: grouped OOF logical-feature importance")
    path = OUT / "figures/v2_oof_shap_logical_importance.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)

    family_plot = family_rows
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar([row["feature_family"] for row in family_plot], [row["share"] for row in family_plot], color="#457B9D")
    ax.set_ylabel("Share of summed mean absolute logical SHAP")
    ax.set_ylim(0, max(float(row["share"]) for row in family_plot) * 1.2)
    ax.tick_params(axis="x", rotation=18)
    ax.set_title("Feature-family contribution shares (descriptive)")
    path_family = OUT / "figures/v2_oof_shap_family_shares.png"
    fig.savefig(path_family, dpi=180)
    plt.close(fig)

    result = {
        "status": "OOF_SHAP_PARITY_PASS",
        "model_family": family, "config_id": candidate["config_id"], "logical_feature_width": 34,
        "rows": len(ids), "oof_rows_total": len(saved_oof), "prediction_parity_rows": prediction_parity_rows,
        "shap_rows": len(ids), "shap_coverage_fraction": len(ids) / len(saved_oof),
        "shap_sample_rows_per_fold": shap_sample_rows_per_fold,
        "shap_sampling_rule": "Deterministic random sample without replacement within each OOF fold; seed=20261014+fold_id; at most 200 rows per fold.",
        "fold_count": 5, "fit_seeds": model_seeds,
        "saved_oof_prediction_sha256": sha256(oof_path),
        "max_prediction_abs_delta_vnd": max_prediction_abs_delta,
        "max_additivity_abs_error_log_price": max_additivity_abs_error,
        "prediction_parity": prediction_parity_rows == len(saved_oof), "shap_additivity_parity": True,
        "logical_feature_grouping": "Encoded one-hot SHAP values are summed with sign within their frozen logical input feature, preserving additivity before global absolute attribution is computed.",
        "comparable_block_applicable_to_primary": False,
        "xgboost_comparable_shap": "not run: all four V2 family winners use the 34-feature base contract; 52-feature/comparable candidates are fully covered by grouped CV comparison.",
        "test_shap_created": False,
        "interpretation_limit": "OOF attributions describe model behavior on a deterministic 200-row-per-fold sample; correlated features share attribution and SHAP is not causal. Additivity was verified on sampled rows; saved prediction parity was checked across all OOF rows.",
        "artifacts": [
            "tables/shap_oof_logical_importance.csv", "tables/shap_oof_feature_family_shares.csv",
            "tables/shap_oof_reference_block.csv", "shap_oof_local_examples.json",
            "shap_oof_logical_values.npz", "figures/v2_oof_shap_logical_importance.png",
            "figures/v2_oof_shap_family_shares.png",
        ],
    }
    json_write(OUT / "shap_oof_parity_verification.json", result)
    return result


def _verify_artifacts() -> dict[str, Any]:
    runner = read_runner()
    report_baseline = json_read(OUT / "report_tree_preservation_baseline.json")
    current_report = _snapshot_report_tree()
    report_unchanged = report_baseline["files_sha256"] == current_report["files_sha256"]
    data_v2 = json_read(V2 / "data_v2_verification.json")
    cv = json_read(V2 / "grouped_cv_candidate_summary_v1.json")
    pretest = json_read(V2 / "pretest_v2_manifest.json")
    scoring = json_read(V2 / "test_scoring_once_manifest_v1.json")
    shap_result = json_read(OUT / "shap_oof_parity_verification.json")
    v2_result = json_read(V2 / "final_4model_results_v2.json")
    selected = json_read(V2 / "selected_final_configs_frozen_v1.json")
    candidate_checks = []
    for candidate in cv["candidates"]:
        path = V2 / candidate["oof_predictions_path"]
        actual_sha = sha256(path)
        records = jsonl_read(path)
        expected = {str(row["observation_id"]) for row in _rows_for_scope(V2, candidate["population"])}
        observed = [str(row["observation_id"]) for row in records]
        ok = actual_sha == candidate["oof_predictions_sha256"] and len(observed) == len(expected) and set(observed) == expected
        candidate_checks.append({"path": candidate["oof_predictions_path"], "sha256_match": actual_sha == candidate["oof_predictions_sha256"], "coverage_match": len(observed) == len(expected) and set(observed) == expected, "pass": ok})
    pretest_checks = []
    for relative, expected_sha in pretest["artifacts"].items():
        path = V2 / relative
        pretest_checks.append({"path": relative, "expected_sha256": expected_sha, "observed_sha256": sha256(path), "pass": path.is_file() and sha256(path) == expected_sha})
    test_predictions = jsonl_read(V2 / "test_scored_predictions_once_v1.jsonl")
    test_unique = len({(row["observation_id"], row["model_family"]) for row in test_predictions}) == len(test_predictions)
    checks = {
        "DATA_V2_VERIFICATION": data_v2.get("DATA_V2_VERIFICATION") == "PASS",
        "feature_contract_verification": json_read(V2 / "feature_contract_verification.json").get("status") == "PASS",
        "target_derived_cache_rebuilt": json_read(V2 / "feature_contract_verification.json").get("target_derived_cache_reuse") is False,
        "grouped_cv_48_candidates_240_fits": cv.get("status") == "GROUPED_CV_COMPLETE_TEST_LABELS_UNOPENED" and len(cv.get("candidates", [])) == 48 and cv.get("total_estimator_fits") == 240,
        "all_candidate_prediction_hash_and_coverage": all(row["pass"] for row in candidate_checks),
        "pretest_artifact_hashes": all(row["pass"] for row in pretest_checks),
        "test_scoring_after_pretest": pretest.get("test_labels_opened") is False and pretest["freeze_document_sha256"] == sha256(V2 / "PRETEST_V2_FREEZE.md") and v2_result.get("HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION") == "YES",
        "test_prediction_row_count": len(test_predictions) == 4 * 1229,
        "test_prediction_unique_keys": test_unique,
        "test_scoring_manifest_matches_result": sha256(V2 / "test_scoring_once_manifest_v1.json") == v2_result.get("test_score_manifest_sha256"),
        "OOF_SHAP_prediction_and_additivity_parity": shap_result.get("prediction_parity") is True and shap_result.get("shap_additivity_parity") is True,
        "report_tree_unchanged": report_unchanged,
        "post_test_tuning_false": v2_result.get("post_test_tuning") is False,
        "same_id_oof_folds_verified": json_read(OUT / "same_id_primary_oof_summary.json").get("same_id_fold_parity") is True,
        "same_id_overlap_nonempty": json_read(OUT / "same_id_primary_oof_summary.json").get("same_id_oof_rows", 0) > 0,
        "historical_exposed_test_count": v2_result.get("HISTORICAL_TEST_N") == 1229,
    }
    receipt = {
        "schema_version": "avm.data-cleaning-v2-technical-closeout-verification.v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "candidate_file_checks": candidate_checks,
        "pretest_file_checks": pretest_checks,
        "report_file_count_at_baseline": report_baseline["file_count"],
        "report_file_count_at_finalize": current_report["file_count"],
        "report_file_hash_differences": sorted(set(report_baseline["files_sha256"]) ^ set(current_report["files_sha256"])) if not report_unchanged else [],
        "policy_hash": json_read(V2 / "data_v2_manifest.json").get("policy_hash"),
        "test_labels_opened_only_after_pretest_freeze": checks["test_scoring_after_pretest"],
        "test_used_for_model_selection": False,
        "new_modeling_iteration_started": False,
    }
    json_write(OUT / "verification_receipt.json", receipt)
    if receipt["status"] != "PASS":
        raise ValueError(f"V2_CLOSEOUT_VERIFICATION_FAIL:{[key for key,value in checks.items() if not value]}")
    return receipt


def _write_closeout_markdown() -> None:
    v2_result = json_read(V2 / "final_4model_results_v2.json")
    pretest = json_read(V2 / "pretest_v2_manifest.json")
    primary = pretest["primary_model"]
    metrics = primary["pooled_oof_metrics"]
    test_row = next(row for row in v2_result["family_winners"] if row["model_family"] == primary["model_family"])
    test_metrics = {"mape_fraction": test_row["TEST_MAPE"], "mdape_fraction": test_row["TEST_MDAPE"], "mae_vnd": test_row["TEST_MAE"], "rmse_vnd": test_row["TEST_RMSE"], "p90_ape_fraction": test_row["TEST_P90"], "p95_ape_fraction": test_row["TEST_P95"], "signed_percentage_bias": test_row["TEST_BIAS"], "within_20_fraction": test_row["TEST_WITHIN20"]}
    same = json_read(OUT / "same_id_primary_oof_summary.json")
    shap_result = json_read(OUT / "shap_oof_parity_verification.json")
    verification = json_read(OUT / "verification_receipt.json") if (OUT / "verification_receipt.json").is_file() else {"status": "pending"}
    lines = [
        "# V2 technical closeout",
        "",
        "DATA_V2_VERIFICATION = PASS",
        f"DEV_A_N = {v2_result['DEV_A_N']}",
        f"DEV_B_N = {v2_result['DEV_B_N']}",
        f"HISTORICAL_TEST_N = {v2_result['HISTORICAL_TEST_N']}",
        "",
        f"PRIMARY_MODEL = {primary['model_family']}",
        f"PRIMARY_FEATURE_CONTRACT = logical {primary['feature_width']}",
        f"PRIMARY_CONFIG = {primary['config_id']}",
        "",
        f"OOF_MAPE = {metrics['mape_fraction']:.8f}",
        f"OOF_MDAPE = {metrics['mdape_fraction']:.8f}",
        f"OOF_MAE = {metrics['mae_vnd']:.2f}",
        f"OOF_RMSE = {metrics['rmse_vnd']:.2f}",
        f"OOF_P90 = {metrics['p90_ape_fraction']:.8f}",
        f"OOF_P95 = {metrics['p95_ape_fraction']:.8f}",
        f"OOF_BIAS = {metrics['signed_percentage_bias']:.8f}",
        f"OOF_WITHIN20 = {metrics['within_20_fraction']:.8f}",
        "",
        f"HISTORICAL_EXPOSED_TEST_MAPE = {test_metrics['mape_fraction']:.8f}",
        f"HISTORICAL_EXPOSED_TEST_MDAPE = {test_metrics['mdape_fraction']:.8f}",
        f"HISTORICAL_EXPOSED_TEST_MAE = {test_metrics['mae_vnd']:.2f}",
        f"HISTORICAL_EXPOSED_TEST_RMSE = {test_metrics['rmse_vnd']:.2f}",
        f"HISTORICAL_EXPOSED_TEST_P90 = {test_metrics['p90_ape_fraction']:.8f}",
        f"HISTORICAL_EXPOSED_TEST_P95 = {test_metrics['p95_ape_fraction']:.8f}",
        f"HISTORICAL_EXPOSED_TEST_BIAS = {test_metrics['signed_percentage_bias']:.8f}",
        f"HISTORICAL_EXPOSED_TEST_WITHIN20 = {test_metrics['within_20_fraction']:.8f}",
        "",
        "HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION = YES",
        f"SHAP_PARITY = {'PASS' if shap_result['status'] == 'OOF_SHAP_PARITY_PASS' else 'FAIL'}",
        "REPORT_BUILD = NOT RUN BY REQUEST",
        f"FINAL_VERIFICATION = {verification['status']}",
        "",
        "## V1 to V2 same-ID context",
        f"Same-ID primary OOF rows = {same['same_id_oof_rows']}",
        f"V1 full OOF MAPE = {same['full_population_metrics_v1']['mape_fraction']:.8f}",
        f"V2 full OOF MAPE = {same['full_population_metrics_v2']['mape_fraction']:.8f}",
        f"Same-ID common V2-target MAPE, V1 predictions = {same['same_id_common_v2_target_metrics']['V1_predictions']['mape_fraction']:.8f}",
        f"Same-ID common V2-target MAPE, V2 predictions = {same['same_id_common_v2_target_metrics']['V2_predictions']['mape_fraction']:.8f}",
        "Interpret these as descriptive comparisons. V1 and V2 differ in cohort and target corrections; the comparison is not causal.",
        "",
        "## Tuning and policy controls",
        "- 48 candidates / 240 fold fits; all candidates and hashes are in `tables/all_48_cv_candidates.csv` and the run's `grouped_cv_candidate_summary_v1.json`.",
        "- Winner selection used OOF MAPE only. Historical exposed test was replayed after `PRETEST_V2_FREEZE.md`; `post_test_tuning=false`.",
        "- Cleaning policy and model grid were not changed. Target-derived feature caches were rebuilt; logical contracts remain 34 / 52 (18 comparable features).",
        f"- OOF prediction parity passed across {shap_result['prediction_parity_rows']} rows; exact TreeSHAP and additivity parity passed on {shap_result['shap_rows']} deterministic OOF sample rows ({shap_result['shap_sample_rows_per_fold']} max per fold). SHAP is descriptive, not causal.",
        "- Case-level raw source evidence was not re-adjudicated; error categories are triage signals for V3, not proven causes.",
        "- No report source, existing report figure, bibliography, or final report PDF was edited or built.",
        "",
        "See `OUTPUT_INVENTORY.md`, `artifact_hash_manifest.json`, and `verification_receipt.json` for the full technical handoff.",
    ]
    (OUT / "V2_CLOSEOUT.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_inventory() -> None:
    entries = [
        ("Frozen data", "../DATA_CLEANING_V2_MATERIALIZED_FREEZE.md, data_v2_manifest.json, data_v2_final_ids.csv, data_v2_excluded_rows.csv, data_v2_quarantine_rows.csv, data_v2_fold_integrity.csv, data_v2_verification.json"),
        ("Fold and feature artifacts", "DEV_A/, DEV_B/, fold_feature_cache_attempt_004/, fold_feature_cache_devb_shared_v1/, encoded_cv_cache_v1/, feature_contract_verification.json, devb_fold_extension_manifest_v1.json"),
        ("CV and tuning", "grouped_cv_candidate_summary_v1.json, cv_progress_v1.json, cv_predictions_v1/ (48 files), selected_final_configs_frozen_v1.json, PRETEST_V2_FREEZE.md, pretest_v2_manifest.json"),
        ("Final and historical test", "full_fit_pretest_v1/, test_scored_predictions_once_v1.jsonl, test_scoring_once_manifest_v1.json, final_4model_table_v2.csv, final_4model_results_v2.json"),
        ("Closeout metrics and comparisons", "tables/model_metrics_v1_v2.csv, tables/all_48_cv_candidates.csv, tables/best_34_vs_52_by_population_family.csv, tables/same_id_primary_oof_predictions.csv, same_id_primary_oof_summary.json, tables/same_id_primary_test_predictions.csv, same_id_primary_test_summary.json"),
        ("EDA and data cleaning", "tables/development_numeric_distributions_v1_v2.csv, tables/development_category_composition_v1_v2.csv, tables/development_missingness_v1_v2.csv, tables/cleaning_actions_by_rule.csv, tables/v2_cleaning_scope_funnel.csv, eda_quality_flags.json, figures/v1_v2_development_distributions.png, figures/v2_cleaning_scope_waterfall.png"),
        ("Reference/comparable diagnostics", "tables/reference_comparable_support_by_row_v1_v2.csv, reference_comparable_diagnostics.json, tables/encoded_matrix_widths.csv, figures/v1_v2_reference_comparable_support.png"),
        ("Post-fit error analysis", "tables/primary_oof_error_analysis_all.csv, tables/primary_oof_top_error_cases.csv, tables/primary_test_error_analysis_all.csv, tables/primary_test_top_error_cases.csv, postfit_error_analysis_summary.json"),
        ("OOF SHAP", "tables/shap_oof_logical_importance.csv, tables/shap_oof_feature_family_shares.csv, tables/shap_oof_reference_block.csv, shap_oof_local_examples.json, shap_oof_logical_values.npz, shap_oof_parity_verification.json, figures/v2_oof_shap_logical_importance.png, figures/v2_oof_shap_family_shares.png"),
        ("Integrity", "report_tree_preservation_baseline.json, artifact_hash_manifest.json, verification_receipt.json"),
        ("Operator entry points", "V2_CLOSEOUT.md, OUTPUT_INVENTORY.md, scripts/closeout_data_cleaning_v2.py"),
    ]
    lines = ["# Output inventory for Sol", "", "Standalone technical artifacts only. Report source and existing report figures are unchanged; no final PDF was built.", ""]
    lines.extend(f"- **{name}:** {paths}" for name, paths in entries)
    lines.append("")
    lines.append("Main run root: `reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001/`.")
    lines.append("Closeout root: `reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001/closeout_v2/`.")
    (OUT / "OUTPUT_INVENTORY.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def finalize_phase() -> dict[str, Any]:
    shap_result = json_read(OUT / "shap_oof_parity_verification.json")
    if shap_result.get("status") != "OOF_SHAP_PARITY_PASS":
        raise ValueError("OOF_SHAP_PARITY_NOT_PASS")
    analysis_summary_path = OUT / "technical_analysis_summary.json"
    analysis_summary = json_read(analysis_summary_path)
    analysis_summary["status"] = "TECHNICAL_ANALYSIS_AND_SHAP_COMPLETE"
    analysis_summary["oof_shap"] = {
        "status": shap_result["status"],
        "rows": shap_result["shap_rows"],
        "oof_rows_total": shap_result["oof_rows_total"],
        "prediction_parity_rows": shap_result["prediction_parity_rows"],
        "shap_coverage_fraction": shap_result["shap_coverage_fraction"],
        "shap_sample_rows_per_fold": shap_result["shap_sample_rows_per_fold"],
        "max_additivity_abs_error_log_price": shap_result["max_additivity_abs_error_log_price"],
    }
    json_write(analysis_summary_path, analysis_summary)
    _write_closeout_markdown()
    _write_inventory()
    excluded = {"artifact_hash_manifest.json", "verification_receipt.json"}
    artifacts = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in excluded:
            artifacts[path.relative_to(OUT).as_posix()] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    manifest = {
        "schema_version": "avm.data-cleaning-v2-closeout-artifact-manifest.v1",
        "status": "CLOSEOUT_ARTIFACTS_HASHED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "policy_hash": json_read(V2 / "data_v2_manifest.json").get("policy_hash"),
        "v2_run_root": str(V2.relative_to(ROOT)).replace("\\", "/"),
        "closeout_root": str(OUT.relative_to(ROOT)).replace("\\", "/"),
        "artifact_count_excluding_manifest_and_receipt": len(artifacts),
        "artifacts": artifacts,
        "script_sha256": sha256(ROOT / "scripts/closeout_data_cleaning_v2.py"),
        "source_artifacts": {
            "data_v2_manifest_sha256": sha256(V2 / "data_v2_manifest.json"),
            "data_v2_verification_sha256": sha256(V2 / "data_v2_verification.json"),
            "grouped_cv_summary_sha256": sha256(V2 / "grouped_cv_candidate_summary_v1.json"),
            "pretest_manifest_sha256": sha256(V2 / "pretest_v2_manifest.json"),
            "test_score_manifest_sha256": sha256(V2 / "test_scoring_once_manifest_v1.json"),
            "final_results_sha256": sha256(V2 / "final_4model_results_v2.json"),
        },
    }
    json_write(OUT / "artifact_hash_manifest.json", manifest)
    receipt = _verify_artifacts()
    # The first verification receipt is now available to render the final status
    # into the handoff document. Refresh its manifest entry after that write.
    _write_closeout_markdown()
    closeout_doc = OUT / "V2_CLOSEOUT.md"
    manifest["artifacts"]["V2_CLOSEOUT.md"] = {"bytes": closeout_doc.stat().st_size, "sha256": sha256(closeout_doc)}
    json_write(OUT / "artifact_hash_manifest.json", manifest)
    return {"status": receipt["status"], "artifact_count": manifest["artifact_count_excluding_manifest_and_receipt"], "manifest_sha256": sha256(OUT / "artifact_hash_manifest.json"), "verification_receipt_sha256": sha256(OUT / "verification_receipt.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("analysis", "shap", "finalize"))
    args = parser.parse_args()
    if args.phase == "analysis":
        result = analysis_phase()
    elif args.phase == "shap":
        if not OUT.is_dir():
            raise FileNotFoundError("closeout_analysis_phase_must_precede_shap")
        result = _compute_oof_shap()
    else:
        result = finalize_phase()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
