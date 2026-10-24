"""Freeze structural alternatives, inspect validation segments and evaluate once."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from avm.modeling.structural_u1 import CANDIDATES, fit_structural
from scripts.run_apartment_pipeline_update import contract, sha, write
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.run_u1_learning_review import choose
from scripts.tune_u1_validation import (
    prepare_matrices,
    score_predictions,
    validate_manifest,
)

PRICE_BINS = (0, 2e9, 5e9, 10e9, 20e9, float("inf"))


def segment_metrics(rows, unit_prediction):
    price = np.asarray([row["asking_price_vnd"] for row in rows], dtype=float)
    area = np.asarray([row["area_m2"] for row in rows], dtype=float)
    prediction = np.asarray(unit_prediction) * area
    result = []
    for lower, upper in zip(PRICE_BINS[:-1], PRICE_BINS[1:], strict=True):
        selected = (price >= lower) & (price < upper)
        count = int(selected.sum())
        errors = abs(price[selected] - prediction[selected])
        result.append(
            {
                "lower_vnd": lower,
                "upper_vnd": upper if np.isfinite(upper) else None,
                "n": count,
                "mae_vnd": float(errors.mean()) if count else None,
                "mape_percent": float((errors / price[selected]).mean() * 100)
                if count
                else None,
                "absolute_error_sum": float(errors.sum()),
            }
        )
    return result


def run(stage, data_root, manifest_path, output):
    rows, covariates, _, source_hashes = load_historical_cohort(data_root)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    partitions = validate_manifest(rows, json.loads(manifest_bytes), source_hashes)
    feature_contract = contract()
    feature_code = (
        Path(__file__).resolve().parents[1] / "src/avm/modeling/structural_u1.py"
    )
    checksums = {
        "manifest": manifest_hash,
        "runner": sha(Path(__file__)),
        "feature_code": sha(feature_code),
        "source": source_hashes,
    }
    if stage == "validate":
        output.mkdir(parents=True, exist_ok=False)
        (output / "split_manifest.json").write_bytes(manifest_bytes)
        write(
            output / "protocol.json",
            {
                "checksums": checksums,
                "candidates": list(CANDIDATES),
                "selection_metric": "validation MAE_VND",
                "price_bins_vnd": [
                    value if np.isfinite(value) else None for value in PRICE_BINS
                ],
                "native_feature_engineering": [
                    "city_district",
                    "room_missing_count",
                    "project_reference_available",
                    "log1p distances",
                ],
                "seed": 42,
                "test_accessed": False,
            },
        )
        fit_rows, fit_x, val_x, audit = prepare_matrices(
            partitions["train"], partitions["validation"], feature_contract, covariates
        )
        # Only this current split's train-only matrices are cached in this run.
        joblib.dump(
            {
                "fit_rows": fit_rows,
                "fit_x": fit_x,
                "validation_x": val_x,
                "checksums": checksums,
            },
            output / "validation_matrices.joblib",
            compress=3,
        )
        eda = {
            "train": {
                "n": len(fit_rows),
                "price_quantiles": np.quantile(
                    [r["asking_price_vnd"] for r in fit_rows],
                    [0, 0.25, 0.5, 0.75, 0.95, 0.99, 1],
                ).tolist(),
                "missing_feature_fraction": fit_x.isna().mean().to_dict(),
            },
            "validation": {
                "n": len(val_x),
                "reference_support_counts": val_x.reference_fallback_level.value_counts().to_dict(),
            },
        }
        write(output / "eda_train_validation.json", eda)
        scores = []
        for candidate in CANDIDATES:
            model = fit_structural(candidate, feature_contract, fit_x, fit_rows)
            prediction = model.predict(val_x)
            metrics = score_predictions(
                partitions["validation"],
                prediction,
                output / f"validation_{candidate}.csv",
            )
            scores.append(
                {
                    "candidate": candidate,
                    "metrics": metrics,
                    "segments": segment_metrics(partitions["validation"], prediction),
                }
            )
            write(output / "validation_scores.json", scores)
            print(candidate, metrics, flush=True)
        write(
            output / "selection.json",
            {
                "selected": choose(scores),
                "validation_scores": scores,
                "checksums": checksums,
                "protocol_sha256": sha(output / "protocol.json"),
                "test_evaluations_before_selection": 0,
                "validation_audit": audit,
            },
        )
        return
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if (
        selection["checksums"] != checksums
        or selection["protocol_sha256"] != sha(output / "protocol.json")
        or sha(output / "split_manifest.json") != manifest_hash
        or selection["selected"] != choose(selection["validation_scores"])
    ):
        raise ValueError("Frozen structural selection or source changed")
    selection_hash = sha(output / "selection.json")
    with (output / "evaluation_started.json").open("x", encoding="utf-8") as handle:
        json.dump({"selection_sha256": selection_hash}, handle)
    fit_rows, fit_x, test_x, audit = prepare_matrices(
        partitions["train"] + partitions["validation"],
        partitions["test"],
        feature_contract,
        covariates,
    )
    model = fit_structural(
        selection["selected"]["candidate"], feature_contract, fit_x, fit_rows
    )
    joblib.dump(model, output / "selected_model.joblib", compress=3)
    prediction = model.predict(test_x)
    metrics = score_predictions(
        partitions["test"], prediction, output / "test_predictions.csv"
    )
    if (
        sha(manifest_path) != manifest_hash
        or sha(output / "selection.json") != selection_hash
    ):
        raise ValueError("Manifest or selection changed during test")
    write(
        output / "result.json",
        {
            "selected": selection["selected"],
            "test": metrics,
            "test_segments": segment_metrics(partitions["test"], prediction),
            "manifest_sha256": manifest_hash,
            "selection_sha256": selection_hash,
            "test_evaluations": 1,
            "test_audit": audit,
        },
    )
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "evaluate"))
    for option in ("data-root", "split-manifest", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    run(args.stage, args.data_root, args.split_manifest, args.output)


if __name__ == "__main__":
    main()
