"""Select a bounded ExtraTrees/U1 configuration using a frozen validation split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.run_apartment_pipeline_update import contract, sha, write
from scripts.run_final_4model_round import (
    _assert_no_identity_overlap,
    _build_outer_query_matrices,
    _build_training_matrices,
)
from scripts.run_ppsqm_feature_models import dual_metrics, fit_predictor, inputs
from scripts.run_u1_frozen_split import (
    ARM,
    FAMILY,
    freeze_manifest,
    load_historical_cohort,
)


def candidate_configs():
    return [
        {
            "id": f"extra_320_leaf{leaf}_features{feature_fraction}",
            "params": {
                "n_estimators": 320,
                "min_samples_leaf": leaf,
                "max_features": feature_fraction,
            },
        }
        for leaf in (1, 2, 3, 5)
        for feature_fraction in (0.8, 1.0)
    ]


def validate_manifest(rows, manifest, source_hashes):
    expected = freeze_manifest(rows, mode="grouped", seed=42)
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Frozen split differs from the deterministic cohort partition")
    if manifest.get("source_sha256") != source_hashes:
        raise ValueError("Historical source hashes differ from the frozen manifest")
    by_id = {str(row["observation_id"]): row for row in rows}
    partitions = {
        name: [by_id[oid] for oid in ids]
        for name, ids in manifest["partitions"].items()
    }
    for first, second in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        _assert_no_identity_overlap(
            partitions[first], partitions[second], f"{first}_{second}"
        )
    return partitions


def select_candidate(scores):
    if not scores or any(not np.isfinite(row["metrics"]["MAE_VND"]) for row in scores):
        raise ValueError("All candidate validation MAEs must be finite")
    return min(scores, key=lambda row: (row["metrics"]["MAE_VND"], row["config"]["id"]))


def prepare_matrices(fit_rows, query_rows, feature_contract, covariates):
    fit_rows = sorted(fit_rows, key=lambda row: str(row["observation_id"]))
    fit_matrix, _, fit_audit = _build_training_matrices(
        fit_rows, feature_contract, include_profile=False, audit_path=None
    )
    query_matrix, _, query_audit = _build_outer_query_matrices(
        fit_rows,
        query_rows,
        feature_contract,
        include_profile=False,
        outer_fold=-1,
        audit_path=None,
    )
    fit_ids = [row["observation_id"] for row in fit_rows]
    query_ids = [row["observation_id"] for row in query_rows]
    return (
        fit_rows,
        inputs(fit_matrix, fit_ids, feature_contract, ARM, covariates),
        inputs(query_matrix, query_ids, feature_contract, ARM, covariates),
        {"fit": fit_audit, "query": query_audit},
    )


def score_predictions(rows, predictions, output):
    truth = np.array([row["asking_price_vnd"] for row in rows])
    area = np.array([row["area_m2"] for row in rows])
    pd.DataFrame(
        {
            "observation_id": [row["observation_id"] for row in rows],
            "prediction_ppsqm_vnd": predictions,
            "prediction_total_vnd": predictions * area,
            "target_total_vnd": truth,
        }
    ).to_csv(output, index=False)
    return dual_metrics(truth, area, predictions)


def run(data_root: Path, manifest_path: Path, output: Path):
    if output.exists():
        raise FileExistsError("Use a fresh tuning output directory")
    rows, covariates, _, source_hashes = load_historical_cohort(data_root)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    partitions = validate_manifest(rows, manifest, source_hashes)
    candidates = candidate_configs()
    feature_contract = contract()
    protocol = {
        "model_family": FAMILY,
        "arm": ARM,
        "target": "ln(VND/m2)",
        "seed": 42,
        "selection_metric": "validation MAE_VND",
        "manifest_sha256": manifest_hash,
        "source_sha256": source_hashes,
        "runner_sha256": sha(Path(__file__)),
        "candidates": candidates,
        "feature_contract_sha256": sha(
            Path(__file__).resolve().parents[1]
            / "configs/anchors/corrected_t00_20261010.toml"
        ),
    }
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    output.mkdir(parents=True)
    (output / "split_manifest.json").write_bytes(manifest_bytes)
    write(output / "protocol.json", protocol)

    fit_rows, fit_x, validation_x, validation_audit = prepare_matrices(
        partitions["train"], partitions["validation"], feature_contract, covariates
    )
    scores = []
    for config in candidates:
        model = fit_predictor(
            FAMILY, config, feature_contract, ARM, 42, fit_x, fit_rows
        )
        predictions = model.predict(validation_x)
        metrics = score_predictions(
            partitions["validation"],
            predictions,
            output / f"validation_{config['id']}.csv",
        )
        scores.append({"config": config, "metrics": metrics})
        write(output / "validation_scores.json", scores)
        print(f"Validated {config['id']} MAE={metrics['MAE_VND']:.6f}", flush=True)

    selected = select_candidate(scores)
    selection = {
        "protocol_sha256": protocol_hash,
        "manifest_sha256": manifest_hash,
        "selected_config": selected["config"],
        "validation_scores": scores,
        "selection_metric": "validation MAE_VND",
        "test_evaluations_before_selection": 0,
    }
    write(output / "selection.json", selection)
    selection_hash = sha(output / "selection.json")
    if sha(manifest_path) != manifest_hash:
        raise ValueError("Source split manifest changed during validation")

    fit_rows, fit_x, test_x, test_audit = prepare_matrices(
        partitions["train"] + partitions["validation"],
        partitions["test"],
        feature_contract,
        covariates,
    )
    model = fit_predictor(
        FAMILY, selected["config"], feature_contract, ARM, 42, fit_x, fit_rows
    )
    joblib.dump(model, output / "selected_model.joblib", compress=3)
    predictions = model.predict(test_x)
    test_metrics = score_predictions(
        partitions["test"], predictions, output / "test_predictions.csv"
    )
    if sha(output / "selection.json") != selection_hash:
        raise ValueError("Selection artifact changed during test evaluation")
    if sha(manifest_path) != manifest_hash:
        raise ValueError("Source split manifest changed during test evaluation")
    result = {
        "selected_config": selected["config"],
        "test": test_metrics,
        "selected_validation": selected["metrics"],
        "test_evaluations": 1,
        "manifest_sha256": manifest_hash,
        "selection_sha256": selection_hash,
        "model_sha256": sha(output / "selected_model.joblib"),
        "split_sizes": {name: len(values) for name, values in partitions.items()},
        "audits": {"validation": validation_audit, "test": test_audit},
    }
    write(output / "result.json", result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "audits"}, indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.data_root, args.split_manifest, args.output)


if __name__ == "__main__":
    main()
