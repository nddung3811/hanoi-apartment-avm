"""Preregister, select, and evaluate the isolated snapshot protocol v3."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from avm.modeling import feature_f1_adapter, geo_features_v3, reference_features
from avm.modeling import snapshot_features_v3 as snapshot_features_v3_module
from avm.modeling.snapshot_features_v3 import (
    f2_reference_predictions,
    validate_and_join_feature_overlay,
)
from avm.modeling.snapshot_protocol_v3 import (
    canonical_sha256,
    evaluate_snapshot_protocol_v3,
    metrics_v3,
    protocol_manifest_v3,
    select_snapshot_protocol_v3,
)
from avm.modeling.snapshot_shap_v3 import build_shap_report_v3


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path, *, field: str) -> tuple[Any, bytes]:
    try:
        raw = path.read_bytes()
        return json.loads(raw), raw
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {field}: {exc}") from exc


def _dataset_rows(payload: Any) -> list[dict[str, Any]]:
    rows = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Input JSON must contain a records list of objects")
    return rows


def _file_sha(path: Path) -> str:
    return _sha256(path.read_bytes())


def _require_hash(path: Path, expected: str, label: str) -> str:
    actual = _file_sha(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {actual}")
    return actual


def _load_accepted_adapter(
    args,
    input_raw: bytes,
    overlay_raw: bytes,
    overlay_manifest_raw: bytes,
    cohort_raw: bytes,
):
    """Reuse and revalidate the previously accepted F1 adapter artifact."""

    required = (
        args.adapted_modeling_view,
        args.adapter_contract,
        args.adapter_coverage,
        args.input_acceptance,
        args.integration_run_manifest,
    )
    if any(path is None for path in required):
        raise ValueError(
            "Adapted selection needs adapted view, adapter contract, coverage, "
            "input acceptance, and integration run manifest"
        )
    root = Path.cwd().resolve()
    pinned = feature_f1_adapter.validate_pinned_inputs(root)
    passed_hashes = {
        "modeling_view": _sha256(input_raw),
        "snapshot_cohort": _sha256(cohort_raw),
        "feature_view": _sha256(overlay_raw),
        "f1_manifest": _sha256(overlay_manifest_raw),
    }
    expected_passed = {
        "modeling_view": feature_f1_adapter.EXPECTED_SHA256["modeling_view"],
        "snapshot_cohort": feature_f1_adapter.EXPECTED_SHA256["snapshot_cohort"],
        "feature_view": feature_f1_adapter.EXPECTED_SHA256["feature_view"],
        "f1_manifest": pinned["f1_manifest_sha256"],
    }
    if passed_hashes != expected_passed:
        raise ValueError("Selection input paths do not match pinned F1 adapter inputs")

    integration_manifest, _ = _read_json(
        args.integration_run_manifest, field="F1 integration run manifest"
    )
    if not isinstance(integration_manifest, dict):
        raise ValueError("F1 integration run manifest must be an object")
    if integration_manifest.get("run_id") != args.integration_run_manifest.parent.name:
        raise ValueError("F1 integration run manifest ID/path mismatch")
    if integration_manifest.get("schema_version") != (
        "avm-feature-f1-integration-run-v1"
    ):
        raise ValueError("Unsupported F1 integration run manifest")
    if integration_manifest.get("test_evaluated") is not False or (
        integration_manifest.get("model_refit_performed") is not False
    ):
        raise ValueError("Accepted F1 integration artifact includes test evaluation")
    if (
        integration_manifest.get("inputs", {}).get("f1_manifest_sha256")
        != (passed_hashes["f1_manifest"])
    ):
        raise ValueError("F1 integration run uses a different F1 manifest")

    artifact_paths = {
        "adapted_modeling_view.json": args.adapted_modeling_view,
        "adapter_contract.json": args.adapter_contract,
        "coverage_before_after.json": args.adapter_coverage,
        "input_acceptance.json": args.input_acceptance,
    }
    declared_outputs = integration_manifest.get("output_sha256", {})
    output_hashes = {}
    for name, path in artifact_paths.items():
        expected = declared_outputs.get(name)
        if not isinstance(expected, str):
            raise ValueError(f"F1 integration manifest missing output hash: {name}")
        output_hashes[name] = _require_hash(path, expected, name)
    manifest_acceptance_hash = integration_manifest.get("input_acceptance_sha256")
    if output_hashes["input_acceptance.json"] != manifest_acceptance_hash:
        raise ValueError("F1 integration input acceptance hash mismatch")

    adapted_payload, _ = _read_json(
        args.adapted_modeling_view, field="adapted modeling view"
    )
    adapter_contract, _ = _read_json(args.adapter_contract, field="F1 adapter contract")
    coverage, _ = _read_json(args.adapter_coverage, field="F1 adapter coverage")
    acceptance, _ = _read_json(args.input_acceptance, field="F1 input acceptance")
    if adapted_payload.get("schema_version") != "avm-modeling-view-f1-adapted-v1":
        raise ValueError("Unsupported accepted F1 adapted-view schema")
    if adapter_contract.get("schema_version") != "avm-feature-f1-adapter-contract-v1":
        raise ValueError("Unsupported F1 adapter contract")
    if acceptance.get("f1_manifest_sha256") != passed_hashes["f1_manifest"]:
        raise ValueError("F1 input acceptance manifest hash mismatch")
    if acceptance.get("f1_feature_view_sha256") != passed_hashes["feature_view"]:
        raise ValueError("F1 input acceptance feature-view hash mismatch")
    if acceptance.get("schema_version") != "avm-feature-f1-input-acceptance-v1":
        raise ValueError("Unsupported F1 input acceptance schema")
    if (
        acceptance.get("status") != "accepted"
        or acceptance.get("selection_started_after_acceptance") is not True
    ):
        raise ValueError("F1 inputs were not accepted before model selection")
    if acceptance.get("schema_loss_count") != 0:
        raise ValueError("F1 adapter reports schema loss")
    if (
        adapter_contract.get("f1_source_contract_sha256")
        != (feature_f1_adapter.EXPECTED_SHA256["contract"])
    ):
        raise ValueError("F1 adapter contract source hash mismatch")

    recomputed_rows, adapter_audit = feature_f1_adapter.adapt_modeling_view(
        pinned["modeling_view"], pinned["cohort"], pinned["feature_view"]
    )
    artifact_rows = adapted_payload.get("records")
    if not isinstance(artifact_rows, list) or canonical_sha256(
        artifact_rows
    ) != canonical_sha256(recomputed_rows):
        raise ValueError("Accepted adapted rows differ from the pinned F1 adapter")
    if len(recomputed_rows) != 6263 or adapter_audit.get("rows") != len(
        recomputed_rows
    ):
        raise ValueError("Accepted F1 adapter row count mismatch")
    if adapter_audit.get("base_city_district_copied_verbatim") is not True:
        raise ValueError("F1 adapter did not preserve base city/district")
    if adapter_audit.get("base_value_fields_verified") != [
        "area_m2",
        "bedrooms",
        "bathrooms",
        "city",
        "district",
    ]:
        raise ValueError("F1 adapter base-value contract mismatch")
    if not isinstance(coverage, dict):
        raise ValueError("F1 coverage artifact is invalid")
    after = coverage.get("after_adapter", {}).get("overall", {})
    if any(item.get("schema_loss") != 0 for item in after.values()):
        raise ValueError("F1 per-feature adapter coverage reports schema loss")
    if coverage.get("before_adapter") != adapter_audit.get("before_adapter") or (
        coverage.get("after_adapter") != adapter_audit.get("after_adapter")
    ):
        raise ValueError("F1 adapter coverage differs from recomputed coverage")

    adapter_module_path = Path(feature_f1_adapter.__file__).resolve()
    integration_script_path = root / "scripts/run_avm_feature_f1_integration.py"
    current_code_hashes = {
        "src/avm/modeling/feature_f1_adapter.py": _file_sha(adapter_module_path),
        "src/avm/modeling/feature_f1_modeling.py": _file_sha(
            root / "src/avm/modeling/feature_f1_modeling.py"
        ),
        "scripts/run_avm_feature_f1_integration.py": _file_sha(integration_script_path),
    }
    if integration_manifest.get("code_sha256") != current_code_hashes:
        raise ValueError("F1 adapter implementation differs from accepted run")

    input_hashes = {
        **{f"{key}_sha256": value for key, value in passed_hashes.items()},
        **{
            f"{key}_sha256": value
            for key, value in feature_f1_adapter.EXPECTED_SHA256.items()
        },
        "f1_manifest_sha256": pinned["f1_manifest_sha256"],
        "adapted_modeling_view_sha256": output_hashes["adapted_modeling_view.json"],
        "adapter_contract_sha256": output_hashes["adapter_contract.json"],
        "adapter_coverage_sha256": output_hashes["coverage_before_after.json"],
        "input_acceptance_sha256": output_hashes["input_acceptance.json"],
        "integration_run_manifest_sha256": _file_sha(args.integration_run_manifest),
        **current_code_hashes,
    }
    audit = {
        "adapter_schema": acceptance["schema_version"],
        "adapter_join_key": adapter_audit["join_key"],
        "adapter_join_cardinality": adapter_audit["join_cardinality"],
        "adapter_rows": adapter_audit["rows"],
        "adapter_audit": adapter_audit,
        "adapter_artifacts_sha256": output_hashes,
        "adapter_input_acceptance_sha256": output_hashes["input_acceptance.json"],
        "adapter_coverage_schema_loss_count": 0,
        "adapter_coverage_sha256": output_hashes["coverage_before_after.json"],
        "adapter_contract_sha256": output_hashes["adapter_contract.json"],
        "accepted_integration_run_id": integration_manifest["run_id"],
        "adapted_rows_recomputed_and_matched": True,
        "base_city_district_copied_verbatim": True,
    }
    adapted_by_id = {row["observation_id"]: row for row in recomputed_rows}
    merged_rows = []
    for base_row in pinned["modeling_view"]["records"]:
        observation_id = base_row["observation_id"]
        adapted = adapted_by_id.get(observation_id)
        if adapted is None:
            merged = copy.deepcopy(base_row)
            merged["f1_values"] = {}
            merged["f1_provenance"] = {}
            merged["f1_adaptation"] = {}
        else:
            merged = adapted
        merged_rows.append(merged)
    return merged_rows, audit, input_hashes


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load_geo_overlay(
    rows: list[dict[str, Any]],
    *,
    overlay_path: Path | None,
    manifest_path: Path | None,
    modeling_view_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    if overlay_path is None and manifest_path is None:
        return rows, {}, {}
    if overlay_path is None or manifest_path is None:
        raise ValueError(
            "GEO overlay requires --geo-overlay and --geo-overlay-manifest"
        )
    payload, overlay_raw = _read_json(overlay_path, field="GEO overlay")
    manifest, _manifest_raw = _read_json(manifest_path, field="GEO overlay manifest")
    if not isinstance(payload, dict) or not isinstance(manifest, dict):
        raise ValueError("GEO overlay and manifest must be objects")
    overlay_sha256 = _sha256(overlay_raw)
    if manifest.get("schema_version") != "avm-feature-geo-manifest-v1":
        raise ValueError("Unsupported GEO overlay manifest")
    declared = manifest.get("output", {})
    if declared.get("sha256") != overlay_sha256:
        raise ValueError("GEO overlay manifest output hash mismatch")
    if manifest.get("inputs", {}).get("modeling_view_sha256") != modeling_view_sha256:
        raise ValueError("GEO overlay was built from a different modeling view")
    joined, audit = geo_features_v3.join_geo_overlay(
        rows, payload, overlay_sha256=overlay_sha256
    )
    input_hashes = {
        "geo_overlay_sha256": overlay_sha256,
        "geo_overlay_manifest_sha256": _file_sha(manifest_path),
        "geo_dataset_sha256": str(manifest.get("inputs", {}).get("geo_dataset_sha256")),
        "geo_report_sha256": str(manifest.get("inputs", {}).get("geo_report_sha256")),
    }
    audit["manifest_sha256"] = input_hashes["geo_overlay_manifest_sha256"]
    audit["input_hashes"] = input_hashes
    return joined, {"geo_overlay": audit}, input_hashes


def _write_artifacts_v3(
    output_dir: Path,
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    report: dict[str, Any],
    fitted: dict[str, Any],
    *,
    model_lock_sha256: str,
) -> Path:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Artifact directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    by_id = {str(row["observation_id"]): row for row in rows}
    prediction_path = output_dir / "predictions.jsonl"
    model_manifest: dict[str, Any] = {}
    with prediction_path.open("w", encoding="utf-8") as handle:
        for feature_set, families in fitted["models"].items():
            model_manifest[feature_set] = {}
            for family, variants in families.items():
                model_manifest[feature_set][family] = {}
                for variant, model in variants.items():
                    model_path = output_dir / (
                        f"{feature_set}__{family}__{variant}.joblib"
                    )
                    joblib.dump(model, model_path)
                    model_manifest[feature_set][family][variant] = {
                        "config": model.config,
                        "model_file": model_path.name,
                        "model_sha256": _sha256(model_path.read_bytes()),
                    }
                    slices = fitted["predictions"][feature_set][family][variant]
                    for partition, ids_key in (
                        ("common_test", "common_test_ids"),
                        ("missing_feature_test", "b_missing_feature_test_ids"),
                        ("test_B_all_rows", None),
                    ):
                        ids = (
                            cohort[ids_key]
                            if ids_key is not None
                            else cohort["partitions"]["test"]["b_ids"]
                        )
                        predictions = slices.get(partition, ())
                        if variant == "A_complete" and partition != "common_test":
                            ids = []
                        if len(ids) != len(predictions):
                            raise ValueError(
                                "Prediction count mismatch: "
                                f"{feature_set}/{family}/{variant}/{partition}"
                            )
                        for observation_id, prediction in zip(
                            ids, predictions, strict=True
                        ):
                            row = by_id[observation_id]
                            handle.write(
                                json.dumps(
                                    {
                                        "observation_id": observation_id,
                                        "property_cluster_id": row[
                                            "property_cluster_id"
                                        ],
                                        "feature_set": feature_set,
                                        "model_family": family,
                                        "config": model.config,
                                        "variant": variant,
                                        "partition": partition,
                                        "fit_scope": "train_plus_validation",
                                        "actual_price_vnd": row["asking_price_vnd"],
                                        "predicted_price_vnd": float(prediction),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
        for baseline_name, slices in fitted.get(
            "supplementary_predictions", {}
        ).items():
            baseline_partitions = [
                ("common_test", cohort["common_test_ids"]),
            ]
            if baseline_name.endswith("B_reference"):
                baseline_partitions.extend(
                    [
                        (
                            "missing_feature_test",
                            cohort["b_missing_feature_test_ids"],
                        ),
                        (
                            "test_B_all_rows",
                            cohort["partitions"]["test"]["b_ids"],
                        ),
                    ]
                )
            for partition, ids in baseline_partitions:
                values = slices.get(partition, ())
                if len(ids) != len(values):
                    raise ValueError(
                        "Reference prediction count mismatch: "
                        f"{baseline_name}/{partition}"
                    )
                for observation_id, prediction in zip(ids, values, strict=True):
                    row = by_id[observation_id]
                    value = float(prediction)
                    handle.write(
                        json.dumps(
                            {
                                "observation_id": observation_id,
                                "property_cluster_id": row["property_cluster_id"],
                                "feature_set": "F2-reference-only",
                                "model_family": baseline_name,
                                "config": None,
                                "variant": baseline_name.removeprefix(
                                    "F2_reference_area_price_"
                                )
                                + "_reference_fit",
                                "partition": partition,
                                "fit_scope": "train_plus_validation",
                                "actual_price_vnd": row["asking_price_vnd"],
                                "predicted_price_vnd": (
                                    value if math.isfinite(value) else None
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    manifest = {
        "schema_version": "avm-snapshot-protocol-v3-artifacts",
        "protocol_version": 3,
        "input_sha256": report["input_sha256"],
        "base_modeling_view_sha256": report["base_modeling_view_sha256"],
        "feature_overlay_sha256": report["feature_overlay_sha256"],
        "feature_overlay_manifest_sha256": report["feature_overlay_manifest_sha256"],
        "cohort_sha256": report["cohort_sha256"],
        "model_lock_sha256": model_lock_sha256,
        "model_lock_sha256_kind": "canonical_json",
        "execution_code_fingerprint": report.get("execution_code_fingerprint"),
        "selection_rule": report["selection_rule"],
        "feature_sets": report["feature_sets"],
        "metrics_schema": report["metrics_schema"],
        "supplementary_baselines": report["supplementary_baselines"],
        "common_test_ids_sha256": report["common_test_ids_sha256"],
        "models": model_manifest,
        "predictions_file": prediction_path.name,
        "predictions_sha256": _sha256(prediction_path.read_bytes()),
    }
    manifest_path = output_dir / "manifest.json"
    _write_json_new(manifest_path, manifest)
    return manifest_path


def _validation_leaderboard_v3(lock: dict[str, Any], run_id: str) -> dict[str, Any]:
    rows = []
    reference = lock["f2_reference_baseline"]
    pools = reference["reference_pools"]
    rows.append(
        {
            "feature_set": "F2-reference-only",
            "model_family": "area_times_reference_price",
            "selected_config": {
                "smoothing_strength": reference["selected_smoothing_strength"]
            },
            "registry_order": reference["selected_grid_order"],
            "mean_common_validation_mape_pct": reference[
                "selected_mean_validation_mape_pct"
            ],
            "mean_common_validation_mae_vnd": reference[
                "selected_mean_validation_mae_vnd"
            ],
            "common_validation_A": pools["A_reference"]["common_validation"],
            "common_validation_B": pools["B_reference"]["common_validation"],
            "validation_B_all_rows": pools["B_reference"]["validation_B_all_rows"],
            "validation_B_missing": pools["B_reference"]["validation_B_missing"],
            "overall_registry_order": 0,
            "is_overall_winner": lock["overall_winner"]["feature_set"]
            == "F2-reference-only",
        }
    )
    overall_order = 1
    for feature_set in snapshot_features_v3_module.PROTOCOL_FEATURE_SETS:
        for family, selection in lock["models"][feature_set].items():
            rows.append(
                {
                    "feature_set": feature_set,
                    "model_family": family,
                    "selected_config": selection["selected_config"],
                    "registry_order": selection["selected_registry_order"],
                    "mean_common_validation_mape_pct": selection[
                        "selected_mean_validation_mape_pct"
                    ],
                    "mean_common_validation_mae_vnd": selection[
                        "selected_mean_validation_mae_vnd"
                    ],
                    "common_validation_A": selection["selected_validation_A_common"],
                    "common_validation_B": selection["selected_validation_B_common"],
                    "validation_B_all_rows": selection["validation_B_all_rows"],
                    "validation_B_missing": selection["validation_B_missing"],
                    "overall_registry_order": overall_order,
                    "is_overall_winner": (
                        lock["overall_winner"]["feature_set"] == feature_set
                        and lock["overall_winner"]["model_family"] == family
                    ),
                }
            )
            overall_order += 1
    return {
        "schema_version": "avm-snapshot-protocol-v3-validation-leaderboard",
        "run_id": run_id,
        "status": "validation_selection_complete_test_not_evaluated",
        "selection_rule": lock["selection_rule"],
        "overall_selection_rule": lock["overall_selection_rule"],
        "overall_winner": lock["overall_winner"],
        "metrics_schema": lock["metrics_schema"],
        "validation_scope": {
            "common_validation_count": len(lock["validation_ids"]),
            "common_validation_ids_sha256": lock["validation_ids_sha256"],
            "validation_B_all_rows_count": lock["validation_B_all_rows_count"],
            "validation_B_all_rows_ids_sha256": lock[
                "validation_B_all_rows_ids_sha256"
            ],
            "validation_B_missing_count": lock["validation_B_missing_count"],
            "validation_B_missing_ids_sha256": lock["validation_B_missing_ids_sha256"],
        },
        "test_evaluation": {"status": "not_run", "metrics_written": False},
        "leaderboard": rows,
    }


def _present(value: Any) -> bool:
    return value is not None and not (
        isinstance(value, str) and value.strip().casefold() in {"", "unknown"}
    )


def _test_partition_ids(cohort: dict[str, Any]) -> dict[str, list[str]]:
    return {
        "common_test": list(cohort["common_test_ids"]),
        "missing_feature_test": list(cohort["b_missing_feature_test_ids"]),
        "test_B_all_rows": list(cohort["partitions"]["test"]["b_ids"]),
    }


def _fit_rows_for_variant(
    by_id: dict[str, dict[str, Any]], cohort: dict[str, Any], variant: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    subset = "a_ids" if variant == "A_complete" else "b_ids"
    train = [by_id[item] for item in cohort["partitions"]["train"][subset]]
    validation = [by_id[item] for item in cohort["partitions"]["validation"][subset]]
    return train, [*train, *validation]


def _verified_project_support(rows: list[dict[str, Any]]) -> dict[str, int]:
    project_clusters: dict[str, set[str]] = {}
    for row in rows:
        project_id = snapshot_features_v3_module._trusted_project_id(row)
        cluster_id = row.get("property_cluster_id")
        if project_id and _present(cluster_id):
            project_clusters.setdefault(project_id, set()).add(str(cluster_id))
    return {
        project_id: len(clusters) for project_id, clusters in project_clusters.items()
    }


def _rows_metrics_v3(
    rows: list[dict[str, Any]], predictions: np.ndarray
) -> dict[str, Any]:
    predicted = np.asarray(predictions, dtype=float)
    available = np.isfinite(predicted)
    kept_rows = [row for row, keep in zip(rows, available, strict=True) if keep]
    return metrics_v3(kept_rows, predicted[available])


def _slice_test_predictions_v3(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    fitted: dict[str, Any],
) -> dict[str, Any]:
    by_id = {str(row["observation_id"]): row for row in rows}
    partition_ids = _test_partition_ids(cohort)
    test_thresholds: dict[str, dict[str, float]] = {}
    for variant in ("A_complete", "B_missing_allowed"):
        train_rows, _fit_rows = _fit_rows_for_variant(by_id, cohort, variant)
        target = np.asarray([float(row["asking_price_vnd"]) for row in train_rows])
        area = np.asarray([float(row["area_m2"]) for row in train_rows])
        test_thresholds[variant] = {
            "high_price_train_p90_vnd": float(np.quantile(target, 0.90)),
            "large_area_train_p90_m2": float(np.quantile(area, 0.90)),
            "train_rows": len(train_rows),
            "target_source": "fit variant train partition only",
        }

    model_outputs: dict[str, Any] = {}
    model_predictions: dict[str, dict[str, np.ndarray]] = {}
    for feature_set, families in fitted["predictions"].items():
        for family, variants in families.items():
            for variant, partitions in variants.items():
                label = f"{feature_set}/{family}/{variant}"
                model_predictions[label] = partitions
                model_outputs[label] = _slice_one_model_v3(
                    by_id,
                    cohort,
                    fitted,
                    feature_set,
                    family,
                    variant,
                    partitions,
                    partition_ids,
                    test_thresholds[variant],
                )
    for baseline_name, partitions in fitted.get(
        "supplementary_predictions", {}
    ).items():
        variant = (
            "A_complete"
            if baseline_name.endswith("A_reference")
            else "B_missing_allowed"
        )
        label = f"F2-reference-only/{baseline_name}"
        model_predictions[label] = partitions
        model_outputs[label] = _slice_one_model_v3(
            by_id,
            cohort,
            fitted,
            "F2-reference-only",
            baseline_name,
            variant,
            partitions,
            partition_ids,
            test_thresholds[variant],
        )
    return {
        "schema_version": "avm-snapshot-protocol-v3-test-slices",
        "evaluation_scope": "diagnostic_previously_viewed_during_development",
        "metrics_are_unweighted": True,
        "n_under_30": "descriptive_only",
        "thresholds": test_thresholds,
        "models": model_outputs,
        "_prediction_arrays_for_bootstrap": model_predictions,
    }


def _slice_one_model_v3(
    by_id: dict[str, dict[str, Any]],
    cohort: dict[str, Any],
    fitted: dict[str, Any],
    feature_set: str,
    family: str,
    variant: str,
    predictions: dict[str, np.ndarray],
    partition_ids: dict[str, list[str]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    rows = by_id
    train_rows, fit_rows = _fit_rows_for_variant(rows, cohort, variant)
    project_support = _verified_project_support(fit_rows)
    reference_missing_by_id: dict[str, bool] = {}
    if feature_set == "F2-ML":
        model = fitted["models"][feature_set][family][variant]
        reference_rows = reference_features.ReferenceIndex(
            model.feature_state.reference_fit_rows,
            smoothing_strength=model.feature_state.reference_smoothing_strength,
        ).transform(
            snapshot_features_v3_module.reference_rows_for_model(
                [rows[item] for ids in partition_ids.values() for item in ids]
            )
        )
        reference_missing_by_id = {
            item["observation_id"]: bool(item["reference_missing"])
            for item in reference_rows
        }
    elif feature_set == "F2-reference-only":
        strength = float(
            fitted.get("_lock", {})
            .get("f2_reference_baseline", {})
            .get("selected_smoothing_strength", 0.0)
        )
        reference_rows = reference_features.ReferenceIndex(
            snapshot_features_v3_module.reference_rows_for_model(fit_rows),
            smoothing_strength=strength,
        ).transform(
            snapshot_features_v3_module.reference_rows_for_model(
                [rows[item] for ids in partition_ids.values() for item in ids]
            )
        )
        reference_missing_by_id = {
            item["observation_id"]: bool(item["reference_missing"])
            for item in reference_rows
        }

    feature_to_model = {
        "listing_floor": "listing_floor",
        "listing_furnishing": "listing_furniture",
        "listing_legal_claim": "listing_legal_status_claim",
        "listing_entrance_orientation": "listing_house_orientation",
        "listing_balcony_orientation": "listing_balcony_orientation",
        "area_basis": "area_basis",
        "project_building_tower": "listing_building_tower",
    }
    results: dict[str, Any] = {
        "feature_set": feature_set,
        "model_family": family,
        "variant": variant,
        "thresholds_from_train": thresholds,
        "partitions": {},
    }
    for partition, ids in partition_ids.items():
        if partition not in predictions:
            continue
        partition_rows = [rows[item] for item in ids]
        prediction = np.asarray(predictions[partition], dtype=float)
        if len(partition_rows) != len(prediction):
            raise ValueError(f"Slice row/prediction count mismatch: {partition}")
        slices: list[tuple[str, list[int]]] = [("all", list(range(len(ids))))]
        cities = sorted({str(row.get("city") or "UNKNOWN") for row in partition_rows})
        for city in cities:
            slices.append(
                (
                    f"city/{city}",
                    [
                        i
                        for i, row in enumerate(partition_rows)
                        if str(row.get("city") or "UNKNOWN") == city
                    ],
                )
            )
        base_missing = {
            "district": lambda row: not _present(row.get("district")),
            "bedrooms": lambda row: not _present(row.get("bedrooms")),
            "bathrooms": lambda row: not _present(row.get("bathrooms")),
            "verified_project_id": lambda row: (
                not bool(snapshot_features_v3_module._trusted_project_id(row))
            ),
        }
        for feature, missing_check in base_missing.items():
            for status, missing in (("missing", True), ("present", False)):
                slices.append(
                    (
                        f"missingness/{feature}/{status}",
                        [
                            i
                            for i, row in enumerate(partition_rows)
                            if bool(missing_check(row)) is missing
                        ],
                    )
                )
        for name, model_feature in feature_to_model.items():
            for status, missing in (("missing", True), ("present", False)):
                slices.append(
                    (
                        f"missingness/{name}/{status}",
                        [
                            i
                            for i, row in enumerate(partition_rows)
                            if bool(
                                snapshot_features_v3_module._trusted_value(
                                    row, model_feature
                                )
                                is None
                            )
                            is missing
                        ],
                    )
                )
        if reference_missing_by_id:
            for status, missing in (("missing", True), ("present", False)):
                slices.append(
                    (
                        f"missingness/reference_features/{status}",
                        [
                            i
                            for i, row in enumerate(partition_rows)
                            if reference_missing_by_id.get(
                                str(row["observation_id"]), True
                            )
                            is missing
                        ],
                    )
                )
        project_status = {}
        for row in partition_rows:
            project_id = snapshot_features_v3_module._trusted_project_id(row)
            if not project_id:
                project_status[str(row["observation_id"])] = (
                    "not_verified_or_missing",
                    0,
                    "no_verified_project",
                )
            else:
                support = project_support.get(project_id, 0)
                project_status[str(row["observation_id"])] = (
                    "seen_in_fit" if support else "unseen_in_fit",
                    support,
                    "1_to_4" if 1 <= support < 5 else "5_plus" if support >= 5 else "0",
                )
        for seen_status in ("seen_in_fit", "unseen_in_fit", "not_verified_or_missing"):
            slices.append(
                (
                    f"project_seen/{seen_status}",
                    [
                        i
                        for i, row in enumerate(partition_rows)
                        if project_status[str(row["observation_id"])][0] == seen_status
                    ],
                )
            )
        for support_group in ("0", "1_to_4", "5_plus"):
            slices.append(
                (
                    f"project_fit_cluster_support/{support_group}",
                    [
                        i
                        for i, row in enumerate(partition_rows)
                        if project_status[str(row["observation_id"])][2]
                        == support_group
                    ],
                )
            )
        slices.extend(
            [
                (
                    "high_price/train_p90_plus",
                    [
                        i
                        for i, row in enumerate(partition_rows)
                        if float(row["asking_price_vnd"])
                        >= thresholds["high_price_train_p90_vnd"]
                    ],
                ),
                (
                    "large_area/train_p90_plus",
                    [
                        i
                        for i, row in enumerate(partition_rows)
                        if float(row["area_m2"])
                        >= thresholds["large_area_train_p90_m2"]
                    ],
                ),
            ]
        )
        partition_results = {}
        for name, positions in slices:
            chosen_rows = [partition_rows[index] for index in positions]
            chosen_predictions = prediction[positions]
            partition_results[name] = {
                "metrics": _rows_metrics_v3(chosen_rows, chosen_predictions),
                "ids_sha256": _sha256(
                    json.dumps(
                        [row["observation_id"] for row in chosen_rows],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ),
            }
        results["partitions"][partition] = {
            "rows": len(partition_rows),
            "ids_sha256": _sha256(
                json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode(
                    "utf-8"
                )
            ),
            "slices": partition_results,
        }
    return results


def _candidate_prediction(
    candidate: dict[str, Any],
    fitted: dict[str, Any],
    partition: str,
) -> np.ndarray:
    if candidate["feature_set"] == "F2-reference-only":
        baseline_name = "F2_reference_area_price_B_missing_allowed"
        return np.asarray(
            fitted["supplementary_predictions"][baseline_name][partition], dtype=float
        )
    return np.asarray(
        fitted["predictions"][candidate["feature_set"]][candidate["model_family"]][
            "B_missing_allowed"
        ][partition],
        dtype=float,
    )


def _paired_cluster_bootstrap_v3(
    rows: list[dict[str, Any]],
    winner_predictions: np.ndarray,
    comparator_predictions: np.ndarray,
    *,
    comparison_id: str,
    partition: str,
    replicates: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    if len(rows) != len(winner_predictions) or len(rows) != len(comparator_predictions):
        raise ValueError("Paired bootstrap row/prediction count mismatch")
    keep = np.isfinite(winner_predictions) & np.isfinite(comparator_predictions)
    paired_rows = [row for row, valid in zip(rows, keep, strict=True) if valid]
    winner = winner_predictions[keep]
    comparator = comparator_predictions[keep]
    if not paired_rows:
        return {
            "comparison_id": comparison_id,
            "partition": partition,
            "observations": 0,
            "status": "no_paired_predictions",
        }
    target = np.asarray([float(row["asking_price_vnd"]) for row in paired_rows])
    cluster_positions: dict[str, list[int]] = {}
    for index, row in enumerate(paired_rows):
        cluster_positions.setdefault(str(row["property_cluster_id"]), []).append(index)
    clusters = sorted(cluster_positions)
    winner_ape = np.abs(winner - target) / target * 100.0
    comparator_ape = np.abs(comparator - target) / target * 100.0
    winner_ae = np.abs(winner - target)
    comparator_ae = np.abs(comparator - target)
    delta_mape = float(np.mean(comparator_ape - winner_ape))
    delta_mae = float(np.mean(comparator_ae - winner_ae))
    rng = np.random.default_rng(seed)
    bootstrap_mape = np.empty(replicates, dtype=float)
    bootstrap_mae = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        positions = [
            position
            for cluster_id in sampled
            for position in cluster_positions[str(cluster_id)]
        ]
        bootstrap_mape[replicate] = float(
            np.mean(comparator_ape[positions] - winner_ape[positions])
        )
        bootstrap_mae[replicate] = float(
            np.mean(comparator_ae[positions] - winner_ae[positions])
        )
    quantiles = [0.025, 0.975]
    return {
        "comparison_id": comparison_id,
        "partition": partition,
        "delta_definition": (
            "comparator metric minus winner metric; positive favors winner"
        ),
        "observations": len(paired_rows),
        "clusters": len(clusters),
        "paired_observation_ids_sha256": _sha256(
            json.dumps(
                [row["observation_id"] for row in paired_rows],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ),
        "point_delta_mape_percentage_points": delta_mape,
        "paired_cluster_bootstrap_95pct_percentile_interval_delta_mape": [
            float(value) for value in np.quantile(bootstrap_mape, quantiles)
        ],
        "point_delta_mae_vnd": delta_mae,
        "paired_cluster_bootstrap_95pct_percentile_interval_delta_mae_vnd": [
            float(value) for value in np.quantile(bootstrap_mae, quantiles)
        ],
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
        "unit": (
            "property_cluster_id sampled with replacement; all paired rows in "
            "sampled cluster retained"
        ),
        "interpretation": "descriptive uncertainty interval; not causal evidence",
    }


def _paired_bootstrap_report_v3(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    lock: dict[str, Any],
    fitted: dict[str, Any],
) -> dict[str, Any]:
    ordered = sorted(
        lock["overall_candidates"],
        key=lambda item: (
            item["mean_validation_mape_pct"],
            item["mean_validation_mae_vnd"],
            item["registry_order"],
        ),
    )
    winner = lock["overall_winner"]
    winner_key = (winner["feature_set"], winner["model_family"])
    best_f0 = next(item for item in ordered if item["feature_set"] == "F0")
    reference = next(
        item for item in ordered if item["feature_set"] == "F2-reference-only"
    )
    alternatives = [
        item
        for item in (reference, best_f0, *ordered)
        if (item["feature_set"], item["model_family"]) != winner_key
    ]
    comparators = []
    seen = set()
    for item in alternatives:
        key = (item["feature_set"], item["model_family"])
        if key not in seen:
            comparators.append(item)
            seen.add(key)
        if len(comparators) == 2:
            break
    by_id = {str(row["observation_id"]): row for row in rows}
    partitions = _test_partition_ids(cohort)
    scores = []
    winner_candidate = next(
        item
        for item in ordered
        if (item["feature_set"], item["model_family"]) == winner_key
    )
    for partition in ("common_test", "test_B_all_rows"):
        ids = partitions[partition]
        partition_rows = [by_id[item] for item in ids]
        winner_values = _candidate_prediction(winner_candidate, fitted, partition)
        for index, comparator in enumerate(comparators):
            comparator_values = _candidate_prediction(comparator, fitted, partition)
            scores.append(
                _paired_cluster_bootstrap_v3(
                    partition_rows,
                    winner_values,
                    comparator_values,
                    comparison_id=(
                        f"winner_vs_{comparator['feature_set']}__"
                        f"{comparator['model_family']}"
                    ),
                    partition=partition,
                    seed=42 + index,
                )
            )
    return {
        "schema_version": "avm-snapshot-protocol-v3-paired-cluster-bootstrap",
        "winner": winner,
        "confidence_level": 0.95,
        "comparisons": scores,
        "causal_claim": False,
    }


def _jsonl_by_validation_id(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("partition") != "validation":
                continue
            observation_id = row.get("observation_id")
            if not isinstance(observation_id, str) or observation_id in result:
                raise ValueError("Legacy F2 validation IDs are missing or duplicated")
            result[observation_id] = row
    return result


def _legacy_candidate_project_ids(
    candidate_dataset: Path,
    candidate_manifest: Path,
    cohort: dict[str, Any],
) -> tuple[dict[str, str | None], str]:
    if (
        _file_sha(candidate_manifest)
        != feature_f1_adapter.EXPECTED_SHA256["candidate_manifest"]
    ):
        raise ValueError("Legacy candidate manifest does not match the accepted input")
    if (
        _file_sha(candidate_dataset)
        != feature_f1_adapter.EXPECTED_SHA256["candidate_dataset"]
    ):
        raise ValueError("Legacy candidate dataset does not match the accepted input")
    builder_path = (
        Path("reports/avm/coordination_v115/feature_f2/20261006T100428Z")
        / "build_artifact.py"
    )
    spec = importlib.util.spec_from_file_location(
        "legacy_f2_artifact_builder", builder_path
    )
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load the pinned legacy F2 record selector")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parts = cohort["partitions"]
    ids = [*parts["train"]["b_ids"], *parts["validation"]["b_ids"]]
    selected = set(ids)
    partition_by_id = {
        observation_id: partition
        for partition in ("train", "validation")
        for observation_id in parts[partition]["b_ids"]
    }
    records, counters = module.selected_records(
        candidate_dataset,
        selected_ids=selected,
        allowed_fields={"project_id"},
        target_field="asking_price_vnd",
        decode_target_ids=set(),
        partition_by_id=partition_by_id,
    )
    if counters["target_values_decoded_by_partition"]:
        raise ValueError("Legacy project-key read decoded candidate target values")
    by_id = {row["observation_id"]: row for row in records}
    if set(by_id) != selected:
        raise ValueError("Legacy candidate project keys do not cover train+validation")
    return {
        observation_id: (
            str(row["project_id"]) if row.get("project_id") is not None else None
        )
        for observation_id, row in by_id.items()
    }, _file_sha(builder_path)


def _reconcile_legacy_f2_v3(
    rows: list[dict[str, Any]],
    cohort: dict[str, Any],
    lock: dict[str, Any],
    *,
    legacy_features: Path,
    legacy_report_path: Path,
    legacy_manifest_path: Path,
    candidate_dataset: Path,
    candidate_manifest: Path,
    detail_output: Path,
) -> dict[str, Any]:
    legacy_report, _ = _read_json(legacy_report_path, field="legacy F2 report")
    legacy_manifest, _ = _read_json(legacy_manifest_path, field="legacy F2 manifest")
    if legacy_report.get("cohort", {}).get("validation_rows") != 949:
        raise ValueError("Legacy F2 report is not the 949-row validation baseline")
    if (
        legacy_report.get("target_access_audit", {}).get(
            "modeling_view_test_target_values_decoded"
        )
        != 0
    ):
        raise ValueError("Legacy F2 artifact decoded test targets")
    output_desc = legacy_manifest.get("outputs", {}).get(
        "train_validation_features", {}
    )
    if _file_sha(legacy_features) != output_desc.get("sha256"):
        raise ValueError("Legacy F2 train/validation feature hash mismatch")
    if _file_sha(legacy_report_path) != legacy_manifest.get("outputs", {}).get(
        "report", {}
    ).get("sha256"):
        raise ValueError("Legacy F2 report hash mismatch")
    old_inputs = legacy_manifest.get("inputs", {})
    expected_inputs = {
        "candidate_dataset": feature_f1_adapter.EXPECTED_SHA256["candidate_dataset"],
        "modeling_view": feature_f1_adapter.EXPECTED_SHA256["modeling_view"],
        "snapshot_cohort": feature_f1_adapter.EXPECTED_SHA256["snapshot_cohort"],
    }
    if any(old_inputs.get(key) != value for key, value in expected_inputs.items()):
        raise ValueError("Legacy F2 baseline inputs differ from correction cohort")

    legacy_by_id = _jsonl_by_validation_id(legacy_features)
    validation_ids = cohort["partitions"]["validation"]["b_ids"]
    if set(legacy_by_id) != set(validation_ids) or len(legacy_by_id) != 949:
        raise ValueError("Legacy F2 predictions do not equal validation B IDs")
    old_project_ids, builder_sha = _legacy_candidate_project_ids(
        candidate_dataset, candidate_manifest, cohort
    )
    by_id = {row["observation_id"]: row for row in rows}
    validation_rows = [by_id[observation_id] for observation_id in validation_ids]
    train_rows = [
        by_id[observation_id]
        for observation_id in cohort["partitions"]["train"]["b_ids"]
    ]
    strength = lock["f2_reference_baseline"]["selected_smoothing_strength"]
    new_predictions, new_fallbacks = f2_reference_predictions(
        train_rows, validation_rows, smoothing_strength=strength
    )
    old_predictions = np.asarray(
        [
            legacy_by_id[observation_id]["baseline_total_price_vnd"]
            for observation_id in validation_ids
        ],
        dtype=float,
    )
    if not np.isfinite(old_predictions).all() or not np.isfinite(new_predictions).all():
        raise ValueError("F2 reconciliation must score all 949 validation B rows")
    targets = np.asarray(
        [float(row["asking_price_vnd"]) for row in validation_rows], dtype=float
    )
    old_metrics = metrics_v3(validation_rows, old_predictions)
    new_metrics = metrics_v3(validation_rows, new_predictions)
    prediction_delta = new_predictions - old_predictions
    old_absolute_error = np.abs(old_predictions - targets)
    new_absolute_error = np.abs(new_predictions - targets)
    absolute_error_delta = new_absolute_error - old_absolute_error
    old_ape = old_absolute_error / targets * 100.0
    new_ape = new_absolute_error / targets * 100.0
    ape_delta = new_ape - old_ape

    key_change_counts = {
        "unchanged": 0,
        "changed": 0,
        "newly_verified": 0,
        "no_longer_verified": 0,
    }
    fallback_transitions: dict[str, int] = {}
    details = []
    for index, observation_id in enumerate(validation_ids):
        row = by_id[observation_id]
        old_key = old_project_ids.get(observation_id)
        new_key = row.get("f1_values", {}).get("project_id")
        new_key = str(new_key) if new_key is not None else None
        if old_key == new_key:
            key_change_counts["unchanged"] += 1
        elif old_key is None and new_key is not None:
            key_change_counts["newly_verified"] += 1
        elif old_key is not None and new_key is None:
            key_change_counts["no_longer_verified"] += 1
        else:
            key_change_counts["changed"] += 1
        old_fallback = str(
            legacy_by_id[observation_id].get("fallback_level") or "missing"
        )
        new_fallback = new_fallbacks[index]
        transition = f"{old_fallback}->{new_fallback}"
        fallback_transitions[transition] = fallback_transitions.get(transition, 0) + 1
        details.append(
            {
                "observation_id": observation_id,
                "legacy_project_key": old_key,
                "verified_project_key": new_key,
                "legacy_fallback_level": old_fallback,
                "integrated_fallback_level": new_fallback,
                "legacy_prediction_vnd": float(old_predictions[index]),
                "integrated_prediction_vnd": float(new_predictions[index]),
                "prediction_delta_vnd": float(prediction_delta[index]),
                "absolute_error_delta_vnd": float(absolute_error_delta[index]),
                "legacy_ape_pct": float(old_ape[index]),
                "integrated_ape_pct": float(new_ape[index]),
                "ape_delta_pct_points": float(ape_delta[index]),
            }
        )
    with detail_output.open("x", encoding="utf-8", newline="\n") as handle:
        for detail in details:
            handle.write(json.dumps(detail, ensure_ascii=False, sort_keys=True) + "\n")

    return {
        "schema_version": "avm-snapshot-protocol-v3-f2-baseline-reconciliation",
        "status": "reconciled_on_same_validation_B_ids",
        "legacy_run_id": legacy_report.get("run_id"),
        "validation_B_count": len(validation_ids),
        "validation_B_ids_sha256": canonical_sha256(validation_ids),
        "legacy_smoothing_strength": 0.0,
        "integrated_smoothing_strength": strength,
        "legacy_metrics": old_metrics,
        "integrated_metrics": new_metrics,
        "metric_delta_integrated_minus_legacy": {
            "mape_pct_points": new_metrics["mape_pct"] - old_metrics["mape_pct"],
            "mae_vnd": new_metrics["mae_vnd"] - old_metrics["mae_vnd"],
            "within_10_percentage_points": new_metrics["within_10_percent"]
            - old_metrics["within_10_percent"],
            "within_20_percentage_points": new_metrics["within_20_percent"]
            - old_metrics["within_20_percent"],
        },
        "project_key_changes": key_change_counts,
        "fallback_transitions": dict(sorted(fallback_transitions.items())),
        "prediction_delta_vnd": {
            "mean": float(np.mean(prediction_delta)),
            "median": float(np.median(prediction_delta)),
            "mean_absolute": float(np.mean(np.abs(prediction_delta))),
            "p90_absolute": float(np.quantile(np.abs(prediction_delta), 0.90)),
            "p95_absolute": float(np.quantile(np.abs(prediction_delta), 0.95)),
        },
        "absolute_error_delta_vnd": {
            "mean": float(np.mean(absolute_error_delta)),
            "median": float(np.median(absolute_error_delta)),
            "p90": float(np.quantile(absolute_error_delta, 0.90)),
            "p95": float(np.quantile(absolute_error_delta, 0.95)),
        },
        "ape_delta_percentage_points": {
            "mean": float(np.mean(ape_delta)),
            "median": float(np.median(ape_delta)),
            "p90": float(np.quantile(ape_delta, 0.90)),
            "p95": float(np.quantile(ape_delta, 0.95)),
        },
        "row_deltas_path": str(detail_output),
        "row_deltas_sha256": _file_sha(detail_output),
        "row_deltas_count": len(details),
        "legacy_artifacts_sha256": {
            "features": _file_sha(legacy_features),
            "report": _file_sha(legacy_report_path),
            "manifest": _file_sha(legacy_manifest_path),
            "legacy_builder_code": builder_sha,
        },
        "candidate_key_read": {
            "candidate_dataset_sha256": _file_sha(candidate_dataset),
            "candidate_target_values_decoded": 0,
        },
        "test_target_values_used": 0,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preregister = commands.add_parser(
        "registry", help="Write the fixed grid and protocol fingerprints only."
    )
    preregister.add_argument("--output", required=True, type=Path)
    select = commands.add_parser(
        "select", help="Select on common validation IDs and write a v3 lock."
    )
    select.add_argument("--modeling-view", required=True, type=Path)
    select.add_argument("--feature-overlay", required=True, type=Path)
    select.add_argument("--feature-overlay-manifest", required=True, type=Path)
    select.add_argument("--cohort", required=True, type=Path)
    select.add_argument("--output", required=True, type=Path)
    select.add_argument("--adapted-modeling-view", type=Path)
    select.add_argument("--adapter-contract", type=Path)
    select.add_argument("--adapter-coverage", type=Path)
    select.add_argument("--input-acceptance", type=Path)
    select.add_argument("--integration-run-manifest", type=Path)
    select.add_argument("--geo-overlay", type=Path)
    select.add_argument("--geo-overlay-manifest", type=Path)
    select.add_argument("--leaderboard", type=Path)
    select.add_argument("--coverage-copy", type=Path)
    select.add_argument("--reconciliation", type=Path)
    select.add_argument("--reconciliation-details", type=Path)
    select.add_argument("--legacy-f2-features", type=Path)
    select.add_argument("--legacy-f2-report", type=Path)
    select.add_argument("--legacy-f2-manifest", type=Path)
    select.add_argument("--candidate-dataset", type=Path)
    select.add_argument("--candidate-manifest", type=Path)
    select.add_argument("--run-manifest", type=Path)
    select.add_argument("--run-id")
    evaluate = commands.add_parser(
        "evaluate", help="Verify a v3 lock, refit, and evaluate the test once."
    )
    evaluate.add_argument("--modeling-view", required=True, type=Path)
    evaluate.add_argument("--feature-overlay", required=True, type=Path)
    evaluate.add_argument("--feature-overlay-manifest", required=True, type=Path)
    evaluate.add_argument("--cohort", required=True, type=Path)
    evaluate.add_argument("--model-lock", required=True, type=Path)
    evaluate.add_argument("--model-lock-sha256", required=True)
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--artifacts-dir", required=True, type=Path)
    evaluate.add_argument("--evaluation-manifest", type=Path)
    evaluate.add_argument("--adapted-modeling-view", type=Path)
    evaluate.add_argument("--adapter-contract", type=Path)
    evaluate.add_argument("--adapter-coverage", type=Path)
    evaluate.add_argument("--input-acceptance", type=Path)
    evaluate.add_argument("--integration-run-manifest", type=Path)
    evaluate.add_argument("--geo-overlay", type=Path)
    evaluate.add_argument("--geo-overlay-manifest", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "registry":
            _write_json_new(args.output, protocol_manifest_v3())
            print(args.output)
            return 0
        payload, input_raw = _read_json(args.modeling_view, field="modeling view")
        overlay_payload, overlay_raw = _read_json(
            args.feature_overlay, field="feature overlay"
        )
        overlay_manifest, overlay_manifest_raw = _read_json(
            args.feature_overlay_manifest, field="feature overlay manifest"
        )
        cohort, cohort_raw = _read_json(args.cohort, field="cohort manifest")
        if not isinstance(cohort, dict):
            raise ValueError("Cohort manifest must be a JSON object")
        if not isinstance(overlay_payload, dict) or not isinstance(
            overlay_manifest, dict
        ):
            raise ValueError("Feature overlay and manifest must be JSON objects")
        base_rows = _dataset_rows(payload)
        input_sha256 = _sha256(input_raw)
        feature_overlay_sha256 = _sha256(overlay_raw)
        feature_overlay_manifest_sha256 = _sha256(overlay_manifest_raw)
        cohort_sha256 = _sha256(cohort_raw)
        if cohort.get("input_sha256") != input_sha256:
            raise ValueError("Cohort input SHA-256 does not match modeling view")
        adapter_input_hashes = {}
        if args.adapted_modeling_view is not None:
            rows, feature_overlay_audit, adapter_input_hashes = _load_accepted_adapter(
                args,
                input_raw,
                overlay_raw,
                overlay_manifest_raw,
                cohort_raw,
            )
        else:
            rows, feature_overlay_audit = validate_and_join_feature_overlay(
                base_rows,
                overlay_payload,
                overlay_manifest,
                cohort,
                base_view_sha256=input_sha256,
                feature_overlay_sha256=feature_overlay_sha256,
                overlay_manifest_sha256=feature_overlay_manifest_sha256,
                cohort_sha256=cohort_sha256,
            )
        rows, geo_audit, geo_input_hashes = _load_geo_overlay(
            rows,
            overlay_path=args.geo_overlay,
            manifest_path=args.geo_overlay_manifest,
            modeling_view_sha256=input_sha256,
        )
        if geo_audit:
            feature_overlay_audit = {**feature_overlay_audit, **geo_audit}
            adapter_input_hashes = {**adapter_input_hashes, **geo_input_hashes}
        if args.command == "select":
            lock = select_snapshot_protocol_v3(
                rows,
                cohort,
                input_sha256=input_sha256,
                cohort_sha256=cohort_sha256,
                feature_overlay_sha256=feature_overlay_sha256,
                feature_overlay_manifest_sha256=feature_overlay_manifest_sha256,
                feature_overlay_audit=feature_overlay_audit,
                adapter_input_hashes=adapter_input_hashes,
            )
            _write_json_new(args.output, lock)
            print(args.output)
            print(f"model_lock_sha256={canonical_sha256(lock)}")
            print("model_lock_sha256_kind=canonical_json")
            if args.leaderboard is not None:
                if not args.run_id:
                    raise ValueError("--leaderboard needs --run-id")
                leaderboard = _validation_leaderboard_v3(lock, args.run_id)
                _write_json_new(args.leaderboard, leaderboard)
            if args.coverage_copy is not None:
                if args.adapter_coverage is None:
                    raise ValueError("--coverage-copy requires accepted adapter inputs")
                if args.coverage_copy.exists():
                    raise ValueError(f"Output already exists: {args.coverage_copy}")
                args.coverage_copy.parent.mkdir(parents=True, exist_ok=True)
                args.coverage_copy.write_bytes(args.adapter_coverage.read_bytes())
            reconciliation = None
            if args.reconciliation is not None:
                required_legacy = (
                    args.reconciliation_details,
                    args.legacy_f2_features,
                    args.legacy_f2_report,
                    args.legacy_f2_manifest,
                    args.candidate_dataset,
                    args.candidate_manifest,
                )
                if any(path is None for path in required_legacy):
                    raise ValueError(
                        "F2 reconciliation needs legacy features/report/manifest, "
                        "candidate inputs, and reconciliation detail output"
                    )
                reconciliation = _reconcile_legacy_f2_v3(
                    rows,
                    cohort,
                    lock,
                    legacy_features=args.legacy_f2_features,
                    legacy_report_path=args.legacy_f2_report,
                    legacy_manifest_path=args.legacy_f2_manifest,
                    candidate_dataset=args.candidate_dataset,
                    candidate_manifest=args.candidate_manifest,
                    detail_output=args.reconciliation_details,
                )
                _write_json_new(args.reconciliation, reconciliation)
            if args.run_manifest is not None:
                if not args.run_id or args.leaderboard is None:
                    raise ValueError("--run-manifest needs --run-id and --leaderboard")
                outputs = {
                    "model_lock": {
                        "path": str(args.output),
                        "sha256": _file_sha(args.output),
                        "canonical_sha256": canonical_sha256(lock),
                    },
                    "validation_leaderboard": {
                        "path": str(args.leaderboard),
                        "sha256": _file_sha(args.leaderboard),
                    },
                }
                if reconciliation is not None:
                    outputs["f2_reconciliation"] = {
                        "path": str(args.reconciliation),
                        "sha256": _file_sha(args.reconciliation),
                    }
                    outputs["f2_reconciliation_details"] = {
                        "path": str(args.reconciliation_details),
                        "sha256": _file_sha(args.reconciliation_details),
                        "rows": reconciliation["row_deltas_count"],
                    }
                if args.coverage_copy is not None:
                    outputs["adapter_coverage_before_after"] = {
                        "path": str(args.coverage_copy),
                        "sha256": _file_sha(args.coverage_copy),
                    }
                run_manifest = {
                    "schema_version": "avm-snapshot-protocol-v3-correction-run",
                    "run_id": args.run_id,
                    "status": "validation_selection_complete_test_not_evaluated",
                    "protocol_version": 3,
                    "inputs_sha256": {
                        "modeling_view": input_sha256,
                        "snapshot_cohort": cohort_sha256,
                        "feature_view": feature_overlay_sha256,
                        "feature_manifest": feature_overlay_manifest_sha256,
                        **adapter_input_hashes,
                    },
                    "execution_code_fingerprint": lock["execution_code_fingerprint"],
                    "registry_sha256": lock["registry_sha256"],
                    "selection_rule": lock["selection_rule"],
                    "f2_smoothing_selection_rule": lock["f2_reference_baseline"][
                        "selection_rule"
                    ],
                    "validation_scope": {
                        "common_validation_count": len(lock["validation_ids"]),
                        "validation_B_all_rows_count": lock[
                            "validation_B_all_rows_count"
                        ],
                        "validation_B_missing_count": lock[
                            "validation_B_missing_count"
                        ],
                    },
                    "test_evaluation": {
                        "status": "not_run",
                        "target_values_used": 0,
                        "metrics_written": False,
                    },
                    "outputs": outputs,
                }
                _write_json_new(args.run_manifest, run_manifest)
                print(f"run_manifest={args.run_manifest}")
            return 0
        lock, _lock_raw = _read_json(args.model_lock, field="model lock")
        if not isinstance(lock, dict):
            raise ValueError("Model lock must be a JSON object")
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        if args.artifacts_dir.exists() and any(args.artifacts_dir.iterdir()):
            raise ValueError(f"Artifact directory is not empty: {args.artifacts_dir}")
        evaluated = evaluate_snapshot_protocol_v3(
            rows,
            cohort,
            lock,
            expected_lock_sha256=args.model_lock_sha256,
            input_sha256=input_sha256,
            cohort_sha256=cohort_sha256,
            feature_overlay_sha256=feature_overlay_sha256,
            feature_overlay_manifest_sha256=feature_overlay_manifest_sha256,
            feature_overlay_audit=feature_overlay_audit,
            adapter_input_hashes=adapter_input_hashes,
            return_artifacts=True,
        )
        report, fitted = evaluated
        manifest_path = _write_artifacts_v3(
            args.artifacts_dir,
            rows,
            cohort,
            report,
            fitted,
            model_lock_sha256=args.model_lock_sha256,
        )
        slice_report = _slice_test_predictions_v3(rows, cohort, fitted)
        slice_report.pop("_prediction_arrays_for_bootstrap")
        bootstrap_report = _paired_bootstrap_report_v3(rows, cohort, lock, fitted)
        slice_path = args.artifacts_dir / "test_slices.json"
        bootstrap_path = args.artifacts_dir / "paired_cluster_bootstrap.json"
        _write_json_new(slice_path, slice_report)
        _write_json_new(bootstrap_path, bootstrap_report)
        shap_report = build_shap_report_v3(
            rows, cohort, lock, args.artifacts_dir / "shap"
        )
        artifact_manifest, _manifest_raw = _read_json(
            manifest_path, field="evaluation artifact manifest"
        )
        additional_artifacts = {
            "test_slices.json": _file_sha(slice_path),
            "paired_cluster_bootstrap.json": _file_sha(bootstrap_path),
        }
        for path in sorted((args.artifacts_dir / "shap").rglob("*")):
            if path.is_file():
                additional_artifacts[
                    path.relative_to(args.artifacts_dir).as_posix()
                ] = _file_sha(path)
        artifact_manifest["overall_winner"] = lock["overall_winner"]
        artifact_manifest["additional_artifacts_sha256"] = additional_artifacts
        manifest_path.write_text(
            json.dumps(artifact_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report["artifact_manifest"] = str(manifest_path)
        report["artifact_manifest_sha256"] = _sha256(manifest_path.read_bytes())
        report["test_slices"] = {
            "path": str(slice_path),
            "sha256": _file_sha(slice_path),
            "model_count": len(slice_report["models"]),
        }
        report["paired_cluster_bootstrap"] = {
            "path": str(bootstrap_path),
            "sha256": _file_sha(bootstrap_path),
            "comparison_count": len(bootstrap_report["comparisons"]),
        }
        report["shap_report"] = {
            "path": str(args.artifacts_dir / "shap" / "shap_report.json"),
            "sha256": _file_sha(args.artifacts_dir / "shap" / "shap_report.json"),
            "status": shap_report["status"],
            "additivity_global": shap_report["additivity_global"],
            "additivity_local": shap_report["additivity_local"],
        }
        _write_json_new(args.output, report)
        if args.evaluation_manifest is not None:
            evaluation_manifest = {
                "schema_version": "avm-snapshot-protocol-v3-evaluation-run",
                "status": "completed_diagnostic_test_evaluation",
                "test_partition_previously_viewed": True,
                "winner": lock["overall_winner"],
                "selection_test_target_values_used": 0,
                "evaluation_target_values_used_for_metrics": len(
                    cohort["partitions"]["test"]["b_ids"]
                ),
                "input_sha256": {
                    "modeling_view": input_sha256,
                    "snapshot_cohort": cohort_sha256,
                    "feature_view": feature_overlay_sha256,
                    "feature_manifest": feature_overlay_manifest_sha256,
                    **adapter_input_hashes,
                },
                "model_lock_sha256_canonical": args.model_lock_sha256,
                "execution_code_fingerprint": lock["execution_code_fingerprint"],
                "registry_sha256": lock["registry_sha256"],
                "evaluation_report": {
                    "path": str(args.output),
                    "sha256": _file_sha(args.output),
                },
                "artifact_manifest": {
                    "path": str(manifest_path),
                    "sha256": _file_sha(manifest_path),
                },
                "test_predictions": {
                    "path": str(args.artifacts_dir / "predictions.jsonl"),
                    "sha256": _file_sha(args.artifacts_dir / "predictions.jsonl"),
                },
                "test_slices": {
                    "path": str(slice_path),
                    "sha256": _file_sha(slice_path),
                },
                "paired_cluster_bootstrap": {
                    "path": str(bootstrap_path),
                    "sha256": _file_sha(bootstrap_path),
                },
                "shap_report": report["shap_report"],
                "selection_rule": lock["overall_selection_rule"],
            }
            _write_json_new(args.evaluation_manifest, evaluation_manifest)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
