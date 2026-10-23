"""Validate alternative U1 objectives, then explicitly evaluate the locked winner."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from avm.modeling.alternative_u1 import CANDIDATES, fit_alternative
from scripts.run_apartment_pipeline_update import contract, sha, write
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.tune_u1_validation import (
    prepare_matrices,
    score_predictions,
    validate_manifest,
)


def choose(scores):
    if not scores or any(not np.isfinite(row["metrics"]["MAE_VND"]) for row in scores):
        raise ValueError("Finite validation scores are required")
    return min(scores, key=lambda row: (row["metrics"]["MAE_VND"], row["candidate"]))


def run(stage, data_root, manifest_path, output):
    rows, covariates, _, source_hashes = load_historical_cohort(data_root)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    partitions = validate_manifest(rows, manifest, source_hashes)
    feature_contract = contract()
    if stage == "validate":
        output.mkdir(parents=True, exist_ok=False)
        (output / "split_manifest.json").write_bytes(manifest_bytes)
        write(
            output / "protocol.json",
            {
                "candidates": list(CANDIDATES),
                "seed": 42,
                "selection_metric": "validation MAE_VND",
                "manifest_sha256": manifest_hash,
                "source_sha256": source_hashes,
                "runner_sha256": sha(Path(__file__)),
                "learning_code_sha256": sha(
                    Path(__file__).resolve().parents[1]
                    / "src/avm/modeling/alternative_u1.py"
                ),
            },
        )
        fit_rows, fit_x, validation_x, audit = prepare_matrices(
            partitions["train"], partitions["validation"], feature_contract, covariates
        )
        scores = []
        for name in CANDIDATES:
            model = fit_alternative(name, feature_contract, fit_x, fit_rows)
            metrics = score_predictions(
                partitions["validation"],
                model.predict(validation_x),
                output / f"validation_{name}.csv",
            )
            scores.append({"candidate": name, "metrics": metrics})
            write(output / "validation_scores.json", scores)
            print(name, metrics, flush=True)
        write(
            output / "selection.json",
            {
                "selected": choose(scores),
                "validation_scores": scores,
                "manifest_sha256": manifest_hash,
                "protocol_sha256": sha(output / "protocol.json"),
                "validation_audit": audit,
                "test_evaluations_before_selection": 0,
            },
        )
        return
    if (output / "result.json").exists():
        raise FileExistsError("This selection has already been evaluated")
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    learning_path = (
        Path(__file__).resolve().parents[1] / "src/avm/modeling/alternative_u1.py"
    )
    if (
        selection["manifest_sha256"] != manifest_hash
        or sha(output / "split_manifest.json") != manifest_hash
        or selection["protocol_sha256"] != sha(output / "protocol.json")
        or protocol["source_sha256"] != source_hashes
        or protocol["learning_code_sha256"] != sha(learning_path)
        or protocol["runner_sha256"] != sha(Path(__file__))
        or selection["selected"] != choose(selection["validation_scores"])
    ):
        raise ValueError("Frozen protocol, selection or manifest changed")
    selection_hash = sha(output / "selection.json")
    # Claim this evaluation before any fitting, so a failed run cannot silently retry test.
    with (output / "evaluation_started.json").open("x", encoding="utf-8") as handle:
        json.dump({"selection_sha256": selection_hash}, handle)
    fit_rows, fit_x, test_x, audit = prepare_matrices(
        partitions["train"] + partitions["validation"],
        partitions["test"],
        feature_contract,
        covariates,
    )
    model = fit_alternative(
        selection["selected"]["candidate"], feature_contract, fit_x, fit_rows
    )
    joblib.dump(model, output / "selected_model.joblib", compress=3)
    metrics = score_predictions(
        partitions["test"], model.predict(test_x), output / "test_predictions.csv"
    )
    if (
        sha(manifest_path) != manifest_hash
        or sha(output / "selection.json") != selection_hash
    ):
        raise ValueError("Manifest or selection changed during evaluation")
    write(
        output / "result.json",
        {
            "selected": selection["selected"],
            "test": metrics,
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
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.stage, args.data_root, args.split_manifest, args.output)


if __name__ == "__main__":
    main()
