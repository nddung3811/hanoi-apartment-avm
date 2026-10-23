"""Select an output multiplier on validation, then evaluate once separately."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from avm.modeling.alternative_u1 import (
    ScaledU1Predictor,
    fit_alternative,
    mae_multiplier,
)
from scripts.run_apartment_pipeline_update import contract, sha, write
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.tune_u1_validation import (
    prepare_matrices,
    score_predictions,
    validate_manifest,
)


def run(stage, data_root, manifest_path, original_run, output):
    rows, covariates, _, sources = load_historical_cohort(data_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    partitions = validate_manifest(rows, manifest, sources)
    original_selection = json.loads(
        (original_run / "selection.json").read_text(encoding="utf-8")
    )
    if original_selection["selected"]["candidate"] != "log_ppsqm":
        raise ValueError(
            "This refinement requires the selected log-unit-price baseline"
        )
    if original_selection["manifest_sha256"] != sha(manifest_path):
        raise ValueError("Original run uses a different manifest")
    prediction_path = original_run / "validation_log_ppsqm.csv"
    code_path = (
        Path(__file__).resolve().parents[1] / "src/avm/modeling/alternative_u1.py"
    )
    checksums = {
        "manifest": sha(manifest_path),
        "validation_predictions": sha(prediction_path),
        "original_selection": sha(original_run / "selection.json"),
        "runner": sha(Path(__file__)),
        "learning_code": sha(code_path),
    }
    if stage == "validate":
        output.mkdir(parents=True, exist_ok=False)
        prediction = pd.read_csv(prediction_path)
        if (
            prediction.observation_id.astype(str).tolist()
            != manifest["partitions"]["validation"]
        ):
            raise ValueError("Validation predictions differ from the frozen IDs")
        truth_by_id = {
            str(row["observation_id"]): row["asking_price_vnd"]
            for row in partitions["validation"]
        }
        truth = prediction.observation_id.astype(str).map(truth_by_id).to_numpy()
        if not (truth == prediction.target_total_vnd.to_numpy()).all():
            raise ValueError("Validation labels differ from the source cohort")
        multiplier = mae_multiplier(truth, prediction.prediction_total_vnd.to_numpy())
        metrics = score_predictions(
            partitions["validation"],
            prediction.prediction_ppsqm_vnd.to_numpy() * multiplier,
            output / "validation_predictions.csv",
        )
        write(
            output / "selection.json",
            {
                "candidate": "log_ppsqm",
                "multiplier": multiplier,
                "selection_metric": "validation MAE_VND",
                "checksums": checksums,
                "source_sha256": sources,
                "validation": metrics,
                "test_evaluations_before_selection": 0,
            },
        )
        print(multiplier, metrics, flush=True)
        return
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if selection["checksums"] != checksums or selection["source_sha256"] != sources:
        raise ValueError("Source, code or frozen selection inputs changed")
    selection_hash = sha(output / "selection.json")
    with (output / "evaluation_started.json").open("x", encoding="utf-8") as handle:
        json.dump({"selection_sha256": selection_hash}, handle)
    fit_rows, fit_x, test_x, audit = prepare_matrices(
        partitions["train"] + partitions["validation"],
        partitions["test"],
        contract(),
        covariates,
    )
    model = ScaledU1Predictor(
        fit_alternative("log_ppsqm", contract(), fit_x, fit_rows),
        selection["multiplier"],
    )
    joblib.dump(model, output / "selected_model.joblib", compress=3)
    metrics = score_predictions(
        partitions["test"], model.predict(test_x), output / "test_predictions.csv"
    )
    if (
        sha(output / "selection.json") != selection_hash
        or sha(manifest_path) != checksums["manifest"]
    ):
        raise ValueError("Selection or manifest changed during evaluation")
    write(
        output / "result.json",
        {
            "test": metrics,
            "multiplier": selection["multiplier"],
            "selection_sha256": selection_hash,
            "manifest_sha256": checksums["manifest"],
            "test_evaluations": 1,
            "audit": audit,
        },
    )
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "evaluate"))
    for name in ("data-root", "split-manifest", "original-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.stage, args.data_root, args.split_manifest, args.original_run, args.output)


if __name__ == "__main__":
    main()
