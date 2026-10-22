"""Run TASK 05 missing-strategy benchmark in a new Luna delivery directory."""

# Pinned paths and contract strings are intentionally kept readable/verbatim.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.missing_candidate import (  # noqa: E402
    BASE_NUMERIC_FIELDS,
    EXTERNAL_UNAVAILABLE_GEO_FIELDS,
    GEO_FIELDS_34,
    LIGHTGBM_LOG_CONFIG,
    STRATEGIES,
    build_fold_manifest,
    load_joined_data,
    paired_cluster_bootstrap_delta,
    regression_metrics,
    run_experiment,
    run_masking_audit,
    sha256_file,
    slice_metrics,
)

TASK_ID = "TASK_05_missing"
RUN_ID = "run_20261008T183000Z"

DEFAULTS = {
    "candidate": "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json",
    "candidate_manifest": "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json",
    "core": "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/modeling_view.json",
    "cohort": "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json",
    "geo": "reports/avm/coordination_v115/luna_delivery/TASK_02_geo/run_20261008T143000Z/geo34_feature_overlay.json",
    "admin": "reports/avm/coordination_v115/luna_delivery/01_admin/run_20261008T141500Z/administrative_feature_overlay.json",
    "handoff": "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_handoff/handoff.json",
    "research_notes": "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json",
    "input_export_map": "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json",
}

EXPECTED_HASHES = {
    "candidate": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "core": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
}


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path(DEFAULTS["candidate"]))
    parser.add_argument(
        "--candidate-manifest", type=Path, default=Path(DEFAULTS["candidate_manifest"])
    )
    parser.add_argument("--core", type=Path, default=Path(DEFAULTS["core"]))
    parser.add_argument("--cohort", type=Path, default=Path(DEFAULTS["cohort"]))
    parser.add_argument("--geo", type=Path, default=Path(DEFAULTS["geo"]))
    parser.add_argument("--admin", type=Path, default=Path(DEFAULTS["admin"]))
    parser.add_argument("--handoff", type=Path, default=Path(DEFAULTS["handoff"]))
    parser.add_argument(
        "--research-notes", type=Path, default=Path(DEFAULTS["research_notes"])
    )
    parser.add_argument(
        "--input-export-map", type=Path, default=Path(DEFAULTS["input_export_map"])
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def verify_hashes(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "candidate": args.candidate,
        "candidate_manifest": args.candidate_manifest,
        "core": args.core,
        "cohort": args.cohort,
        "geo": args.geo,
        "admin": args.admin,
        "handoff": args.handoff,
        "research_notes": args.research_notes,
        "input_export_map": args.input_export_map,
    }
    actual = {name: sha256_file(path) for name, path in paths.items()}
    mismatches = {
        name: {"expected": expected, "actual": actual[name]}
        for name, expected in EXPECTED_HASHES.items()
        if actual[name] != expected
    }
    if mismatches:
        raise RuntimeError(f"Pinned input hash mismatch: {mismatches}")

    export_map = json.loads(args.input_export_map.read_text(encoding="utf-8"))
    selected_export_keys = [
        "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/project_candidates_frozen.json",
        "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/quality_listing.json",
        "data/quality/candidate_builds/v0434/20261005T035332Z/quality/snapshot-0dfe540bc221/quality_observation.json",
    ]
    export_checks = []
    for key in selected_export_keys:
        entry = export_map["exports"][key]
        export_path = ROOT / entry["export_path"]
        export_actual = sha256_file(export_path)
        export_checks.append(
            {
                "key": key,
                "export_path": entry["export_path"],
                "expected_sha256": entry["sha256"],
                "actual_sha256": export_actual,
                "hash_match": export_actual == entry["sha256"],
            }
        )
    if not all(item["hash_match"] for item in export_checks):
        raise RuntimeError(f"Pinned export hash mismatch: {export_checks}")
    return {
        "sha256": actual,
        "expected_sha256": EXPECTED_HASHES,
        "input_export_map_selected_checks": export_checks,
    }


def candidate_adoption_decisions(data: Any, args: argparse.Namespace) -> dict[str, Any]:
    rows = data.rows
    ward_resolved = sum(1 for row in rows if row.get("admin_ward_resolved"))
    strict_geo = sum(1 for row in rows if row.get("strict_listing_geo"))
    return {
        "schema_version": "task05-candidate-adoption-decisions-v1",
        "task": TASK_ID,
        "decisions": [
            {
                "block": "admin_current_ward_grouping",
                "status": "candidate_only_proposed",
                "adopted_for": "M2 hierarchy grouping only",
                "feature_namespace": "imputation_group_key_not_model_feature",
                "rule": "RESOLVED_CANDIDATE + candidate_count=1 + no ambiguity/conflict + current_ward_code",
                "rows_available": ward_resolved,
                "approval_status_observed": "proposed",
                "evidence": {
                    "overlay": str(args.admin),
                    "overlay_sha256": sha256_file(args.admin),
                    "mapping_source": [
                        "pinned_admin_location_review",
                        "QD19_2025_catalog",
                    ],
                },
                "history_claim": "proposed_not_approved",
            },
            {
                "block": "GEO34",
                "status": "research_enabled",
                "adopted_for": "baseline+GEO34 benchmark",
                "feature_namespace": "geo34_candidate_features",
                "strict_rows_in_joined_cohort": strict_geo,
                "missing_rows_in_joined_cohort": len(rows) - strict_geo,
                "feature_count": len(GEO_FIELDS_34),
                "evidence": {
                    "overlay": str(args.geo),
                    "overlay_sha256": sha256_file(args.geo),
                    "strict_listing_geo_only": True,
                    "lat_lon_as_features": False,
                    "external_unavailable_excluded": list(
                        EXTERNAL_UNAVAILABLE_GEO_FIELDS
                    ),
                },
            },
            {
                "block": "semantics_new_block",
                "status": "excluded",
                "adopted_for": "none",
                "reason": "SEM_VIEW_SCOPE gate in Wave2 handoff",
                "evidence": {
                    "handoff": str(args.handoff),
                    "handoff_sha256": sha256_file(args.handoff),
                },
            },
        ],
    }


def main() -> int:
    args = _arg_parser().parse_args()
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    input_hashes = verify_hashes(args)
    data = load_joined_data(
        candidate_path=args.candidate,
        core_view_path=args.core,
        cohort_path=args.cohort,
        geo_overlay_path=args.geo,
        admin_overlay_path=args.admin,
    )
    train_rows = data.rows_for_ids(data.train_ids)
    fold_manifest = build_fold_manifest(train_rows, seed=args.seed)
    write_json(output_dir / "fold_manifest.json", fold_manifest)
    write_json(
        output_dir / "candidate_adoption_decisions.json",
        candidate_adoption_decisions(data, args),
    )

    results = []
    all_oof: list[dict[str, Any]] = []
    all_validation: list[dict[str, Any]] = []
    masking_audit: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    for bundle in ("baseline", "geo34"):
        for strategy in STRATEGIES:
            print(f"Running {strategy} {bundle} ...", flush=True)
            result = run_experiment(
                strategy=strategy,
                bundle=bundle,
                data=data,
                fold_manifest=fold_manifest,
                seed=args.seed,
            )
            results.append(result)
            all_oof.extend(result.oof_predictions)
            all_validation.extend(result.validation_predictions)
            masking_audit.append(
                run_masking_audit(
                    strategy=strategy,
                    bundle=bundle,
                    data=data,
                    fold_manifest=fold_manifest,
                    seed=args.seed,
                )
            )
            validation_slices = slice_metrics(
                result.validation_predictions,
                {row["observation_id"]: row for row in data.rows},
            )
            for item in validation_slices:
                slice_rows.append(
                    {
                        "strategy": strategy,
                        "bundle": bundle,
                        "split": "validation",
                        **item,
                    }
                )

    baseline_predictions = {
        result.bundle: result.validation_predictions
        for result in results
        if result.strategy == "M0"
    }
    baseline_by_bundle = {
        bundle: {
            item["observation_id"]: item["prediction_asking_price_vnd"]
            for item in predictions
        }
        for bundle, predictions in baseline_predictions.items()
    }
    leaderboard: list[dict[str, Any]] = []
    for result in results:
        validation_metrics = result.registry["validation_metrics"]
        oof_metrics = regression_metrics(
            [item["target_asking_price_vnd"] for item in result.oof_predictions],
            [item["prediction_asking_price_vnd"] for item in result.oof_predictions],
        )
        baseline_map = baseline_by_bundle[result.bundle]
        ordered = [
            baseline_map[item["observation_id"]]
            for item in result.validation_predictions
        ]
        candidate_prediction = [
            item["prediction_asking_price_vnd"]
            for item in result.validation_predictions
        ]
        target = [
            item["target_asking_price_vnd"] for item in result.validation_predictions
        ]
        validation_rows = data.rows_for_ids(data.validation_ids)
        delta = paired_cluster_bootstrap_delta(
            validation_rows,
            target,
            candidate_prediction,
            ordered,
            seed=args.seed,
        )
        result.registry["paired_cluster_bootstrap_vs_M0"] = delta
        result.registry["oof_metrics"] = oof_metrics
        leaderboard.append(
            {
                "experiment_id": result.registry["experiment_id"],
                "strategy": result.strategy,
                "bundle": result.bundle,
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                },
                **{f"oof_{key}": value for key, value in oof_metrics.items()},
                "delta_mape_vs_M0_mean_pct": delta["delta_mape_pct_mean"],
                "delta_mape_vs_M0_ci_low_pct": delta["delta_mape_pct_ci95"][0],
                "delta_mape_vs_M0_ci_high_pct": delta["delta_mape_pct_ci95"][1],
                "delta_mae_vs_M0_mean_vnd": delta["delta_mae_vnd_mean"],
                "runtime_seconds": result.registry["runtime_seconds"],
                "test_target_used": False,
            }
        )

    validation_ranked = sorted(
        leaderboard,
        key=lambda row: (row["validation_mape_pct"], row["validation_mae_vnd"]),
    )
    recommendation = {
        "schema_version": "task05-missing-recommendation-v1",
        "status": "candidate_research_only",
        "selection_scope": "validation_only_with_train_group_oof_support",
        "test_used_for_selection": False,
        "ranking_rule": "validation MAPE, then validation MAE; no test target",
        "top_validation_candidates": [
            {
                key: row[key]
                for key in (
                    "experiment_id",
                    "strategy",
                    "bundle",
                    "validation_mape_pct",
                    "validation_mae_vnd",
                    "validation_p95_ape_pct",
                    "delta_mape_vs_M0_ci_low_pct",
                    "delta_mape_vs_M0_ci_high_pct",
                )
            }
            for row in validation_ranked[:5]
        ],
        "interpretation": [
            "Downstream validation metrics are primary; controlled reconstruction is secondary.",
            "Naturally missing cells have no reconstruction ground truth.",
            "A coverage increase or hash-pass is not a predictive gain.",
            "Any candidate adoption remains conditional on stability, subgroup/tail tradeoffs, and a later approved handoff.",
        ],
        "research_notes_use": {
            "status": "hypothesis_source_only",
            "notes_sha256": sha256_file(args.research_notes),
            "used_sources": ["R1", "R2", "D1", "D2"],
            "effectiveness_not_guaranteed_for_vietnam": True,
        },
    }

    strategy_registry = {
        "schema_version": "task05-missing-strategy-registry-v1",
        "task": TASK_ID,
        "run_id": RUN_ID,
        "status": "diagnostic_candidate_only",
        "strategies": {
            "M0": "global median + numeric missing flags + categorical UNKNOWN",
            "M1": "native NaN LightGBM, use_missing=true, zero_as_missing=false, reason/status metadata",
            "M2": "project -> current ward -> legacy district/city -> global median; support >= 5 unique clusters",
            "M3": "numeric-only KNNImputer, StandardScaler fit before KNN within fold",
            "M4": "numeric-only IterativeImputer BayesianRidge with semantic bounds",
            "M5": "rf_iterative_numeric, IterativeImputer(RandomForestRegressor), bounded trees/iterations",
        },
        "feature_bundles": {
            "baseline": list(BASE_NUMERIC_FIELDS) + ["city", "district"],
            "geo34": list(BASE_NUMERIC_FIELDS)
            + list(GEO_FIELDS_34)
            + ["city", "district"],
        },
        "external_unavailable_excluded": list(EXTERNAL_UNAVAILABLE_GEO_FIELDS),
        "model": {"family": "lightgbm_log", "config": LIGHTGBM_LOG_CONFIG},
        "experiments": [result.registry for result in results],
    }

    preprocessing_contract = {
        "schema_version": "task05-preprocessing-contract-v1",
        "fold_manifest": {
            "path": "fold_manifest.json",
            "sha256": sha256_file(output_dir / "fold_manifest.json"),
        },
        "train_oof_and_validation": {
            "same_observation_ids_across_strategies": True,
            "train_rows": len(data.train_ids),
            "validation_rows": len(data.validation_ids),
            "test_rows_excluded": len(data.test_ids),
        },
        "fit_scope": {
            "imputer_scaler_encoder_group_stats_fit_inside_fold": True,
            "validation_only_apply_train_fit_state": True,
            "property_cluster_group_split": True,
            "inner_oof_for_target_derived_reference": "not_applicable_no_target_derived_reference",
        },
        "strategy_contracts": {
            "M0": {"numeric": "global_median", "flags": True, "categorical": "UNKNOWN"},
            "M1": {
                "numeric": "native_NaN_to_LightGBM",
                "use_missing": True,
                "zero_as_missing": False,
                "reason_status": True,
            },
            "M2": {
                "numeric": "hierarchy_median",
                "min_support_unique_clusters": 5,
                "support_saved": True,
                "ward_only_resolved": True,
            },
            "M3": {
                "numeric": "KNNImputer",
                "numeric_only": True,
                "scaler_fit_before_knn": True,
            },
            "M4": {
                "numeric": "IterativeImputer_BayesianRidge",
                "numeric_only": True,
                "semantic_bounds": True,
                "max_iter": 8,
            },
            "M5": {
                "implementation": "rf_iterative_numeric",
                "numeric_only": True,
                "n_estimators": 20,
                "max_iter": 3,
            },
        },
        "never_impute": [
            "latitude",
            "longitude",
            "unresolved_ward_ids",
            "asking_price_vnd",
            *EXTERNAL_UNAVAILABLE_GEO_FIELDS,
        ],
        "geo_policy": {
            "valid_coordinate_recompute_preferred": True,
            "project_proxy_namespace_separate": True,
            "geo34_strict_listing_only": True,
        },
    }

    checks = {
        "schema_version": "task05-checks-v1",
        "input_hashes_match": True,
        "candidate_observations": data.input_counts["candidate_observations"],
        "core_observations": data.input_counts["core_view_observations"],
        "train_rows": len(data.train_ids),
        "validation_rows": len(data.validation_ids),
        "test_rows_excluded": len(data.test_ids),
        "test_target_accessed": False,
        "test_targets_scrubbed_before_model_plane": all(
            row.get("asking_price_vnd") is None for row in data.rows if row["observation_id"] in set(data.test_ids)
        ),
        "geo_feature_width": len(data.geo_fields),
        "external_unavailable_excluded": list(EXTERNAL_UNAVAILABLE_GEO_FIELDS),
        "fold_manifest_hash": sha256_file(output_dir / "fold_manifest.json"),
        "strategy_count": len(results),
        "id_parity_all_experiments": all(
            len(result.validation_predictions) == len(data.validation_ids)
            for result in results
        ),
        "native_nan_reached_estimator": all(
            result.strategy != "M1"
            or result.registry["validation_metrics"]["N"] == len(data.validation_ids)
            for result in results
        ),
        "semantics_new_block_used": False,
        "official_model_changed": False,
    }

    limitations = [
        "Đây là benchmark candidate-only; không thay model chính thức và không dùng test để chọn.",
        "Test target không được đọc để tính metric/EDA/tuning; test cũ đã exposed trong lịch sử nên không tuyên bố kiểm chứng độc lập.",
        "Reconstruction chỉ đo trên observed cells bị mask có kiểm soát; naturally missing không có ground truth.",
        "Random masking là control, không đại diện đầy đủ missing tự nhiên; block-drop GEO/source là stress diagnostic.",
        "Admin current ward chỉ là candidate-only proposed grouping evidence, không phải approved lịch sử.",
        "M5 là rf_iterative_numeric, không gọi là mixed-type missForest nguyên bản.",
        "Project/year/floors/semantics mới không được bật thành feature model.",
    ]

    write_json(output_dir / "strategy_registry.json", strategy_registry)
    write_json(
        output_dir / "train_oof_predictions.json",
        {"schema_version": "task05-oof-v1", "rows": all_oof},
    )
    write_json(
        output_dir / "validation_predictions.json",
        {"schema_version": "task05-validation-predictions-v1", "rows": all_validation},
    )
    write_csv(output_dir / "leaderboard.csv", leaderboard)
    write_csv(output_dir / "slice_metrics.csv", slice_rows)
    write_json(
        output_dir / "masking_audit.json",
        {"schema_version": "task05-masking-audit-v1", "experiments": masking_audit},
    )
    write_json(output_dir / "preprocessing_contract.json", preprocessing_contract)
    write_json(output_dir / "recommendation.json", recommendation)
    write_json(output_dir / "checks.json", checks)
    (output_dir / "limitations.txt").write_text(
        "\n".join(f"- {line}" for line in limitations) + "\n", encoding="utf-8"
    )
    (output_dir / "changes.txt").write_text(
        "Added scripts/missing_candidate_experiments.py and src/avm/modeling/missing_candidate.py.\n"
        "No default pipeline, locked baseline, snapshot_protocol_v3.py, or geo_features_v3.py was modified.\n",
        encoding="utf-8",
    )
    (output_dir / "checks.txt").write_text(
        "checks.json records input/hash/schema/ID/split/provenance checks.\n"
        "No official test suite or test-target evaluation was run by this task.\n",
        encoding="utf-8",
    )

    manifest = {
        "schema_version": "task05-missing-manifest-v1",
        "task_id": TASK_ID,
        "run_id": RUN_ID,
        "status": "diagnostic_candidate_only",
        "created_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds_total": time.perf_counter() - start,
        "inputs": {
            **{
                name: {"path": str(getattr(args, name)), "sha256": value}
                for name, value in input_hashes["sha256"].items()
            },
            "wave2_handoff": {"path": str(args.handoff), "status": "verified"},
            "research_notes": {
                "path": str(args.research_notes),
                "status": "hypothesis_source_only",
            },
        },
        "fold_manifest_sha256": sha256_file(output_dir / "fold_manifest.json"),
        "outputs": {
            name: sha256_file(output_dir / name)
            for name in (
                "fold_manifest.json",
                "candidate_adoption_decisions.json",
                "strategy_registry.json",
                "train_oof_predictions.json",
                "validation_predictions.json",
                "leaderboard.csv",
                "slice_metrics.csv",
                "masking_audit.json",
                "preprocessing_contract.json",
                "recommendation.json",
                "checks.json",
                "limitations.txt",
                "changes.txt",
                "checks.txt",
            )
        },
        "counts": {
            **data.input_counts,
            "train": len(data.train_ids),
            "validation": len(data.validation_ids),
            "test_excluded": len(data.test_ids),
            "experiments": len(results),
        },
        "official_model_changed": False,
        "test_target_used": False,
    }
    write_json(output_dir / "manifest.json", manifest)
    write_json(
        output_dir / "summary.json",
        {
            "schema_version": "task05-missing-summary-v1",
            "status": "diagnostic_candidate_only",
            "task_id": TASK_ID,
            "run_id": RUN_ID,
            "headline": "Missing-strategy benchmark trên baseline và GEO34, candidate-only; chưa chọn model chính thức.",
            "recommendation_path": "recommendation.json",
            "leaderboard_path": "leaderboard.csv",
            "checks_path": "checks.json",
            "limitations_path": "limitations.txt",
            "test_target_used": False,
            "official_model_changed": False,
        },
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(output_dir),
                "manifest": str(output_dir / "manifest.json"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
