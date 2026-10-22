"""Validation-scoped SHAP reports for the frozen snapshot protocol v3."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from avm.modeling import reference_features
from avm.modeling.snapshot_features_v3 import (
    _feature_columns,
    reference_rows_for_model,
)


def _ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _row_rank(seed: int, salt: str, observation_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}:{salt}:{observation_id}".encode()).hexdigest()
    return digest, observation_id


def _fixed_ids(
    rows: list[dict[str, Any]], *, size: int, seed: int, salt: str
) -> list[str]:
    return [
        observation_id
        for _digest, observation_id in sorted(
            _row_rank(seed, salt, str(row["observation_id"])) for row in rows
        )[:size]
    ]


def _local_ids_from_train_quantiles(
    rows: list[dict[str, Any]], *, seed: int, size: int = 3
) -> tuple[list[str], list[dict[str, Any]]]:
    if size < 3 or len(rows) < size:
        raise ValueError("SHAP local selection needs at least three train rows")
    targets = np.asarray([float(row["asking_price_vnd"]) for row in rows])
    if not np.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError("SHAP train target values must be positive and finite")
    quantiles = [0.10, 0.50, 0.90]
    choices: list[tuple[float, tuple[str, str], dict[str, Any], float]] = []
    used: set[str] = set()
    for quantile in quantiles:
        threshold = float(np.quantile(targets, quantile))
        available = [row for row in rows if str(row["observation_id"]) not in used]
        selected = min(
            available,
            key=lambda row: (
                abs(float(row["asking_price_vnd"]) - threshold),
                _row_rank(seed, f"local-q{quantile:.2f}", str(row["observation_id"])),
            ),
        )
        used.add(str(selected["observation_id"]))
        choices.append(
            (
                quantile,
                _row_rank(seed, "local", str(selected["observation_id"])),
                selected,
                threshold,
            )
        )
    ids = [str(item[2]["observation_id"]) for item in choices]
    selection = [
        {
            "observation_id": str(row["observation_id"]),
            "training_target_quantile": quantile,
            "train_quantile_target_vnd": threshold,
            "selection_rule": (
                "nearest train target quantile; observation_id hash breaks ties"
            ),
        }
        for quantile, _rank, row, threshold in choices
    ]
    return ids, selection


def _output_array(values: Any, *, rows: int, columns: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[:, :, 0]
    if array.shape != (rows, columns):
        raise ValueError(f"Unexpected SHAP matrix shape: {array.shape}")
    return array


def _feature_metadata(feature_set: str) -> tuple[list[str], list[str]]:
    numeric, categorical = _feature_columns(feature_set)
    names = [*numeric, "district_missing", *categorical]
    kinds = (
        ["numeric"] * len(numeric) + ["numeric"] + ["categorical"] * len(categorical)
    )
    return names, kinds


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return str(value)


def _group_transformed_shap(
    shap_values: np.ndarray,
    fitted: Any,
    raw_feature_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Sum one-hot/numeric-missing TreeSHAP columns to their source feature."""

    preprocess = fitted.pipeline.named_steps["preprocess"]
    names = list(preprocess.get_feature_names_out())
    numeric_columns, categorical_columns = _feature_columns(fitted.feature_set)
    groups: list[str] = []
    groups.extend(numeric_columns)
    groups.extend(numeric_columns)
    groups.append("district_missing")
    category_transformer = preprocess.named_transformers_["categorical"]
    one_hot = category_transformer.named_steps["one_hot"]
    for column, categories in zip(
        categorical_columns, one_hot.categories_, strict=True
    ):
        groups.extend([column] * len(categories))
    if len(groups) != len(names) or shap_values.shape[1] != len(names):
        raise ValueError("Transformed SHAP columns do not align with fitted features")
    ordered_groups = list(dict.fromkeys(raw_feature_names))
    index_by_group = {name: index for index, name in enumerate(ordered_groups)}
    grouped = np.zeros((len(shap_values), len(ordered_groups)), dtype=float)
    for column_index, group in enumerate(groups):
        grouped[:, index_by_group[group]] += shap_values[:, column_index]
    return grouped, ordered_groups


def _permutation_shap_raw_features(
    shap_module: Any,
    fitted: Any,
    background: np.ndarray,
    evaluation: np.ndarray,
    feature_names: list[str],
    preprocess: Any,
    estimator: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Fallback when a library's tree format is unsupported by TreeExplainer."""

    numeric_columns, categorical_columns = _feature_columns(fitted.feature_set)
    category_pipeline = preprocess.named_transformers_["categorical"]
    category_vocabularies = category_pipeline.named_steps["one_hot"].categories_
    vocab_by_feature = {
        name: [str(value) for value in vocabulary]
        for name, vocabulary in zip(
            categorical_columns, category_vocabularies, strict=True
        )
    }
    code_by_feature = {
        name: {value: index for index, value in enumerate(vocabulary)}
        for name, vocabulary in vocab_by_feature.items()
    }

    def encode(matrix: np.ndarray) -> np.ndarray:
        source = np.asarray(matrix, dtype=object)
        encoded = np.empty(source.shape, dtype=float)
        category_offset = len(numeric_columns) + 1
        for row_index in range(source.shape[0]):
            for column_index, feature in enumerate(feature_names):
                value = source[row_index, column_index]
                if column_index < category_offset:
                    try:
                        encoded[row_index, column_index] = float(value)
                    except (TypeError, ValueError):
                        encoded[row_index, column_index] = np.nan
                else:
                    encoded[row_index, column_index] = code_by_feature[feature].get(
                        str(value), -1
                    )
        return encoded

    def decode(matrix: np.ndarray) -> np.ndarray:
        source = np.asarray(matrix, dtype=float)
        decoded = np.empty(source.shape, dtype=object)
        category_offset = len(numeric_columns) + 1
        for row_index in range(source.shape[0]):
            for column_index, feature in enumerate(feature_names):
                value = source[row_index, column_index]
                if column_index < category_offset:
                    decoded[row_index, column_index] = value
                else:
                    vocabulary = vocab_by_feature[feature]
                    code = int(round(value)) if math.isfinite(value) else -1
                    decoded[row_index, column_index] = (
                        vocabulary[code]
                        if 0 <= code < len(vocabulary)
                        else "__SHAP_UNSEEN_CATEGORY__"
                    )
        return decoded

    def predict_raw(matrix: np.ndarray) -> np.ndarray:
        transformed = np.asarray(preprocess.transform(decode(matrix)), dtype=float)
        return np.asarray(estimator.predict(transformed), dtype=float)

    background_encoded = encode(background)
    evaluation_encoded = encode(evaluation)
    masker = shap_module.maskers.Independent(background_encoded)
    explainer = shap_module.PermutationExplainer(
        predict_raw,
        masker,
        feature_names=feature_names,
        seed=42,
    )
    values = []
    base_values = []
    for row in evaluation_encoded:
        invariant_rows = np.asarray(masker.invariants(row), dtype=bool)
        if invariant_rows.ndim == 1:
            invariant_features = invariant_rows
        else:
            invariant_features = np.all(invariant_rows, axis=0)
        active_features = int(np.sum(~invariant_features))
        explanation = explainer(
            row.reshape(1, -1),
            max_evals=max(1, 2 * active_features + 1),
            silent=True,
        )
        values.append(np.asarray(explanation.values[0], dtype=float))
        base_values.append(float(np.asarray(explanation.base_values).reshape(-1)[0]))
    return np.asarray(values, dtype=float), np.asarray(base_values, dtype=float)


def _additivity(
    values: np.ndarray, base_values: np.ndarray, prediction: np.ndarray
) -> dict[str, Any]:
    reconstructed = base_values + np.sum(values, axis=1)
    errors = np.abs(reconstructed - prediction)
    maximum = float(np.max(errors)) if len(errors) else 0.0
    return {
        "rows": len(prediction),
        "max_absolute_error_log_scale": maximum,
        "mean_absolute_error_log_scale": float(np.mean(errors)) if len(errors) else 0.0,
        "tolerance": 1e-4,
        "passed": bool(np.allclose(reconstructed, prediction, rtol=1e-4, atol=1e-4)),
    }


def _native_or_shap_values(
    fitted: Any,
    background: np.ndarray,
    evaluation: np.ndarray,
    raw_feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """Return SHAP values and log-scale baseline, grouping encoded features."""

    import shap

    pipeline = fitted.pipeline
    if fitted.family == "catboost_log":
        from catboost import Pool

        background_pool = Pool(
            background,
            label=np.zeros(len(background), dtype=float),
            cat_features=pipeline.categorical_feature_indices,
        )
        evaluation_pool = Pool(
            evaluation,
            label=np.zeros(len(evaluation), dtype=float),
            cat_features=pipeline.categorical_feature_indices,
        )
        raw = pipeline.model.get_feature_importance(
            evaluation_pool,
            type="ShapValues",
            reference_data=background_pool,
            thread_count=1,
            verbose=False,
        )
        raw = np.asarray(raw, dtype=float)
        values = raw[:, :-1]
        base_values = raw[:, -1]
        return (
            values,
            base_values,
            raw_feature_names,
            "CatBoost TreeSHAP with fixed train background; zero Pool labels are "
            "API placeholders, not model inputs",
        )

    preprocess = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    background_transformed = np.asarray(preprocess.transform(background), dtype=float)
    evaluation_transformed = np.asarray(preprocess.transform(evaluation), dtype=float)
    if fitted.family == "ridge":
        explainer = shap.LinearExplainer(
            estimator,
            shap.maskers.Independent(background_transformed),
        )
        explanation = explainer(evaluation_transformed)
        values = np.asarray(explanation.values, dtype=float)
        base_values = np.asarray(explanation.base_values, dtype=float).reshape(-1)
        grouped, grouped_names = _group_transformed_shap(
            values, fitted, raw_feature_names
        )
        return (
            grouped,
            base_values,
            grouped_names,
            "LinearExplainer; interventional train background",
        )
    if fitted.family == "xgboost_log":
        values, base_values = _permutation_shap_raw_features(
            shap,
            fitted,
            background,
            evaluation,
            raw_feature_names,
            preprocess,
            estimator,
        )
        return (
            values,
            base_values,
            raw_feature_names,
            "Permutation SHAP fallback; shap 0.52 cannot explain the "
            "XGBoost 3.4.1 serialized tree format with TreeExplainer",
        )
    if fitted.family in {
        "hist_boost_log",
        "hist_boost_inverse_target_weighted",
        "lightgbm_log",
        "xgboost_log",
    }:
        explainer = shap.TreeExplainer(
            estimator,
            data=background_transformed,
            model_output="raw",
            feature_perturbation="interventional",
            feature_names=list(preprocess.get_feature_names_out()),
        )
        explanation = explainer(evaluation_transformed)
        values = _output_array(
            explanation.values,
            rows=len(evaluation),
            columns=background_transformed.shape[1],
        )
        base_values = np.asarray(explanation.base_values, dtype=float).reshape(-1)
        grouped, grouped_names = _group_transformed_shap(
            values, fitted, raw_feature_names
        )
        return (
            grouped,
            base_values,
            grouped_names,
            "TreeSHAP; interventional fixed train background",
        )
    raise ValueError(f"No SHAP explainer registered for {fitted.family}")


def _write_beeswarm(
    output_path: Path,
    values: np.ndarray,
    data: np.ndarray,
    feature_names: list[str],
    feature_kinds: dict[str, str],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    importance = np.mean(np.abs(values), axis=0)
    order = np.argsort(importance)[::-1][: min(20, len(feature_names))]
    rng = np.random.default_rng(42)
    figure_height = max(5.5, 0.34 * len(order) + 1.7)
    figure, axis = plt.subplots(figsize=(10.5, figure_height), constrained_layout=True)
    for rank, feature_index in enumerate(order):
        feature = feature_names[feature_index]
        shap_column = values[:, feature_index]
        y = len(order) - rank - 1 + rng.uniform(-0.23, 0.23, len(shap_column))
        if feature_kinds.get(feature) == "numeric":
            raw = np.asarray(data[:, feature_index], dtype=float)
            finite = np.isfinite(raw)
            if finite.any() and np.ptp(raw[finite]) > 0:
                low, high = np.quantile(raw[finite], [0.05, 0.95])
                scale = np.clip((raw - low) / max(high - low, 1e-12), 0, 1)
                scale[~finite] = 0.5
                axis.scatter(shap_column, y, c=scale, cmap="coolwarm", s=13, alpha=0.75)
            else:
                axis.scatter(shap_column, y, color="#73808c", s=13, alpha=0.75)
        else:
            axis.scatter(shap_column, y, color="#73808c", s=13, alpha=0.7)
    axis.axvline(0, color="#38434f", linewidth=0.8)
    axis.set_yticks(range(len(order)))
    axis.set_yticklabels([feature_names[index] for index in order[::-1]])
    axis.set_xlabel("SHAP value (log total asking price)")
    axis.set_title("Validation winner: global SHAP distribution")
    axis.grid(axis="x", alpha=0.2)
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def build_shap_report_v3(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    lock: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Explain the validation-selected winner without accessing test targets."""

    from avm.modeling.snapshot_protocol_v3 import fit_snapshot_model_v3

    output_dir.mkdir(parents=True, exist_ok=True)
    by_id = {str(row["observation_id"]): row for row in rows}
    parts = cohort["partitions"]
    train_ids = list(parts["train"]["b_ids"])
    validation_ids = list(parts["validation"]["a_ids"])
    train_rows = [by_id[item] for item in train_ids]
    validation_rows = [by_id[item] for item in validation_ids]
    winner = lock["overall_winner"]
    background_ids = _fixed_ids(train_rows, size=100, seed=42, salt="shap-background")
    global_ids = _fixed_ids(
        validation_rows, size=256, seed=42, salt="shap-global-validation"
    )
    local_ids, local_selection = _local_ids_from_train_quantiles(
        train_rows, seed=42, size=3
    )
    background_rows = [by_id[item] for item in background_ids]
    global_rows = [by_id[item] for item in global_ids]
    local_rows = [by_id[item] for item in local_ids]

    if winner["feature_set"] == "F2-reference-only":
        strength = float(winner["selected_config"]["smoothing_strength"])
        reference_pool = reference_rows_for_model(train_rows)
        index = reference_features.ReferenceIndex(
            reference_pool, smoothing_strength=strength
        )
        all_rows = [*background_rows, *global_rows, *local_rows]
        reference_features_by_id = {
            item["observation_id"]: item
            for item in index.transform(reference_rows_for_model(all_rows))
        }

        def components(
            source_rows: list[dict[str, Any]],
        ) -> tuple[np.ndarray, list[dict[str, Any]]]:
            matrix = []
            included = []
            for row in source_rows:
                ref = reference_features_by_id[str(row["observation_id"])]
                if ref["reference_ppsqm"] is None or ref["reference_ppsqm"] <= 0:
                    continue
                matrix.append(
                    [
                        math.log(float(row["area_m2"])),
                        math.log(float(ref["reference_ppsqm"])),
                    ]
                )
                included.append(row)
            return np.asarray(matrix, dtype=float), included

        background, background_rows_kept = components(background_rows)
        global_data, global_rows_kept = components(global_rows)
        local_data, local_rows_kept = components(local_rows)
        background_mean = np.mean(background, axis=0)
        global_values = global_data - background_mean
        local_values = local_data - background_mean
        global_base = np.full(len(global_data), float(np.sum(background_mean)))
        local_base = np.full(len(local_data), float(np.sum(background_mean)))
        global_prediction = np.sum(global_data, axis=1)
        local_prediction = np.sum(local_data, axis=1)
        feature_names = ["area_log", "reference_ppsqm_log"]
        feature_kinds = {"area_log": "numeric", "reference_ppsqm_log": "numeric"}
        method = "Exact additive SHAP for log(area) + log(reference price per m2)"
        global_audit = _additivity(global_values, global_base, global_prediction)
        local_audit = _additivity(local_values, local_base, local_prediction)
        global_ids_used = [str(row["observation_id"]) for row in global_rows_kept]
        local_ids_used = [str(row["observation_id"]) for row in local_rows_kept]
        global_source_data = global_data
        local_source_data = local_data
    else:
        feature_set = str(winner["feature_set"])
        family = str(winner["model_family"])
        strength = (
            float(lock["f2_reference_baseline"]["selected_smoothing_strength"])
            if feature_set == "F2-ML"
            else 0.0
        )
        fitted = fit_snapshot_model_v3(
            family,
            feature_set,
            train_rows,
            seed=int(lock["seed"]),
            config=dict(winner["selected_config"]),
            reference_smoothing_strength=strength,
        )
        feature_names, raw_kinds = _feature_metadata(feature_set)
        feature_kinds = dict(zip(feature_names, raw_kinds, strict=True))
        background_matrix = fitted.feature_state.matrix(background_rows)
        global_matrix = fitted.feature_state.matrix(global_rows)
        local_matrix = fitted.feature_state.matrix(local_rows)
        global_values, global_base, shap_names, method = _native_or_shap_values(
            fitted, background_matrix, global_matrix, feature_names
        )
        local_values, local_base, local_shap_names, local_method = (
            _native_or_shap_values(
                fitted, background_matrix, local_matrix, feature_names
            )
        )
        if shap_names != feature_names or local_shap_names != feature_names:
            raise ValueError("SHAP feature names differ between global and local runs")
        estimator = fitted.pipeline
        if fitted.family == "catboost_log":
            global_prediction = np.asarray(
                estimator.predict(global_matrix), dtype=float
            )
            local_prediction = np.asarray(estimator.predict(local_matrix), dtype=float)
        else:
            preprocess = estimator.named_steps["preprocess"]
            model = estimator.named_steps["model"]
            global_prediction = np.asarray(
                model.predict(preprocess.transform(global_matrix)), dtype=float
            )
            local_prediction = np.asarray(
                model.predict(preprocess.transform(local_matrix)), dtype=float
            )
        global_audit = _additivity(global_values, global_base, global_prediction)
        local_audit = _additivity(local_values, local_base, local_prediction)
        global_ids_used = global_ids
        local_ids_used = local_ids
        global_source_data = global_matrix
        local_source_data = local_matrix
        if local_method != method:
            method = f"{method}; local={local_method}"

    if not global_audit["passed"] or not local_audit["passed"]:
        raise ValueError("SHAP additivity check failed on log-price output")

    importance_rows = []
    for index, feature in enumerate(feature_names):
        column = global_values[:, index]
        importance_rows.append(
            {
                "feature": feature,
                "feature_kind": feature_kinds[feature],
                "mean_abs_shap_log": float(np.mean(np.abs(column))),
                "mean_shap_log": float(np.mean(column)),
                "p05_shap_log": float(np.quantile(column, 0.05)),
                "p95_shap_log": float(np.quantile(column, 0.95)),
            }
        )
    importance_rows.sort(key=lambda item: (-item["mean_abs_shap_log"], item["feature"]))
    with (output_dir / "shap_global.csv").open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(importance_rows[0]))
        writer.writeheader()
        writer.writerows(importance_rows)
    _write_beeswarm(
        output_dir / "shap_beeswarm.png",
        global_values,
        global_source_data,
        feature_names,
        feature_kinds,
    )
    local_examples = []
    local_rules_by_id = {item["observation_id"]: item for item in local_selection}
    for row_index, observation_id in enumerate(local_ids_used):
        contributions = [
            {
                "feature": feature_names[column_index],
                "feature_value": _json_value(
                    local_source_data[row_index, column_index]
                ),
                "shap_log": float(local_values[row_index, column_index]),
            }
            for column_index in range(len(feature_names))
        ]
        contributions.sort(key=lambda item: (-abs(item["shap_log"]), item["feature"]))
        local_examples.append(
            {
                **local_rules_by_id[observation_id],
                "base_value_log": float(local_base[row_index]),
                "prediction_log_total_asking_price": float(local_prediction[row_index]),
                "additivity_absolute_error_log": float(
                    abs(
                        local_base[row_index]
                        + np.sum(local_values[row_index])
                        - local_prediction[row_index]
                    )
                ),
                "top_attributions": contributions[:10],
            }
        )
    local_payload = {
        "schema_version": "avm-snapshot-protocol-v3-shap-local",
        "output_scale": "natural_log_total_asking_price_vnd",
        "examples": local_examples,
    }
    (output_dir / "shap_local.json").write_text(
        json.dumps(local_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = {
        "schema_version": "avm-snapshot-protocol-v3-shap-report",
        "status": "passed",
        "winner": winner,
        "explanation_method": method,
        "output_scale": "natural_log_total_asking_price_vnd",
        "global_scope": "deterministic common-validation sample; no test rows",
        "global_rows": len(global_ids_used),
        "global_ids_sha256": _ids_sha256(global_ids_used),
        "global_ids": global_ids_used,
        "background_scope": "deterministic B training sample only",
        "background_rows": len(background_ids),
        "background_ids_sha256": _ids_sha256(background_ids),
        "background_ids": background_ids,
        "local_scope": "three train rows nearest q10/q50/q90 of B-train target",
        "local_ids_sha256": _ids_sha256(local_ids_used),
        "local_ids": local_ids_used,
        "local_selection": local_selection,
        "test_rows_used": 0,
        "additivity_global": global_audit,
        "additivity_local": local_audit,
        "correlation_caveat": (
            "Attributions describe this fitted model and background distribution, "
            "not causal effects. Area, reference price per m2, support, and area-times-"
            "reference features are correlated; one-hot project categories are grouped "
            "back to their source field after attribution."
        ),
        "artifacts": {
            "global_importance": "shap_global.csv",
            "beeswarm": "shap_beeswarm.png",
            "local_examples": "shap_local.json",
        },
    }
    (output_dir / "shap_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
