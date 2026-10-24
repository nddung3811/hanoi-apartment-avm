"""Select a small, fixed U1 blend grid on existing validation predictions."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from avm.modeling.blended_u1 import BlendedU1Predictor
from avm.modeling.comparable_u1 import fit_comparable
from avm.modeling.structural_u1 import fit_structural
from scripts.run_apartment_pipeline_update import contract, sha, write
from scripts.run_u1_comparable_review import CANDIDATES as PROFILE_CANDIDATES, matrices
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.run_u1_learning_review import choose
from scripts.run_u1_structural_review import segment_metrics
from scripts.tune_u1_validation import (
    prepare_matrices,
    score_predictions,
    validate_manifest,
)

WEIGHTS = (0.25, 0.5, 0.75)


def run(stage, data_root, manifest_path, structural_run, profile_run, output):
    rows, covariates, _, sources = load_historical_cohort(data_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    partitions = validate_manifest(rows, manifest, sources)
    previous = json.loads((profile_run / "selection.json").read_text(encoding="utf-8"))
    if previous["checksums"]["manifest"] != sha(manifest_path):
        raise ValueError("Previous split differs")
    candidates = [row["candidate"] for row in previous["validation_scores"]]
    files = {
        name: (profile_run if name in PROFILE_CANDIDATES else structural_run)
        / f"validation_{name}.csv"
        for name in candidates
    }
    root = Path(__file__).resolve().parents[1]
    code_files = [
        Path(__file__),
        root / "src/avm/modeling/structural_u1.py",
        root / "src/avm/modeling/comparable_u1.py",
        root / "src/avm/modeling/blended_u1.py",
    ]
    checksums = {
        "manifest": sha(manifest_path),
        "sources": sources,
        "previous_selection": sha(profile_run / "selection.json"),
        "predictions": {name: sha(path) for name, path in files.items()},
        "code": {str(path.relative_to(root)): sha(path) for path in code_files},
    }
    if stage == "validate":
        output.mkdir(parents=True, exist_ok=False)
        write(
            output / "protocol.json",
            {
                "checksums": checksums,
                "base": "u1_baseline",
                "partners": [n for n in candidates if n != "u1_baseline"],
                "partner_weights": list(WEIGHTS),
                "selection_metric": "validation MAE_VND",
                "test_accessed": False,
            },
        )
        predictions = {}
        expected_ids = manifest["partitions"]["validation"]
        true_by_id = {
            str(r["observation_id"]): r["asking_price_vnd"]
            for r in partitions["validation"]
        }
        for name, path in files.items():
            frame = pd.read_csv(path)
            if frame.observation_id.astype(str).tolist() != expected_ids:
                raise ValueError("Validation prediction IDs differ")
            truth = frame.observation_id.astype(str).map(true_by_id).to_numpy()
            if not np.array_equal(truth, frame.target_total_vnd.to_numpy()):
                raise ValueError("Validation labels differ")
            predictions[name] = frame.prediction_ppsqm_vnd.to_numpy()
        scores = []
        definitions = [(name, [name], [1.0]) for name in candidates]
        definitions.extend(
            (
                f"baseline_plus_{name}_{weight}",
                ["u1_baseline", name],
                [1 - weight, weight],
            )
            for name in candidates
            if name != "u1_baseline"
            for weight in WEIGHTS
        )
        for name, members, weights in definitions:
            prediction = sum(
                weight * predictions[member]
                for weight, member in zip(weights, members, strict=True)
            )
            metrics = score_predictions(
                partitions["validation"], prediction, output / f"validation_{name}.csv"
            )
            scores.append(
                {
                    "candidate": name,
                    "members": members,
                    "weights": weights,
                    "metrics": metrics,
                    "segments": segment_metrics(partitions["validation"], prediction),
                }
            )
        write(
            output / "selection.json",
            {
                "selected": choose(scores),
                "validation_scores": scores,
                "checksums": checksums,
                "protocol_sha256": sha(output / "protocol.json"),
                "test_evaluations_before_selection": 0,
            },
        )
        print(choose(scores), flush=True)
        return
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if (
        selection["checksums"] != checksums
        or selection["protocol_sha256"] != sha(output / "protocol.json")
        or selection["selected"] != choose(selection["validation_scores"])
    ):
        raise ValueError("Frozen blend selection or sources changed")
    selection_hash = sha(output / "selection.json")
    with (output / "evaluation_started.json").open("x", encoding="utf-8") as handle:
        json.dump({"selection_sha256": selection_hash}, handle)
    selected = selection["selected"]
    feature_contract = contract()
    builder = (
        matrices
        if any(n in PROFILE_CANDIDATES for n in selected["members"])
        else prepare_matrices
    )
    fit_rows, fit_x, query_x, audit = builder(
        partitions["train"] + partitions["validation"],
        partitions["test"],
        feature_contract,
        covariates,
    )
    models, columns = [], []
    for member in selected["members"]:
        names = (
            list(fit_x.columns)
            if member in PROFILE_CANDIDATES
            else list(feature_contract.logical_order)
        )
        fitter = fit_comparable if member in PROFILE_CANDIDATES else fit_structural
        models.append(fitter(member, feature_contract, fit_x.loc[:, names], fit_rows))
        columns.append(names)
    model = BlendedU1Predictor(models, selected["weights"], columns)
    joblib.dump(model, output / "selected_model.joblib", compress=3)
    prediction = model.predict(query_x)
    metrics = score_predictions(
        partitions["test"], prediction, output / "test_predictions.csv"
    )
    if (
        sha(manifest_path) != checksums["manifest"]
        or sha(output / "selection.json") != selection_hash
    ):
        raise ValueError("Manifest or selection changed during test")
    write(
        output / "result.json",
        {
            "selected": selected,
            "test": metrics,
            "test_segments": segment_metrics(partitions["test"], prediction),
            "manifest_sha256": checksums["manifest"],
            "selection_sha256": selection_hash,
            "test_evaluations": 1,
            "audit": audit,
        },
    )
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "evaluate"))
    for name in (
        "data-root",
        "split-manifest",
        "structural-run",
        "profile-run",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(
        args.stage,
        args.data_root,
        args.split_manifest,
        args.structural_run,
        args.profile_run,
        args.output,
    )


if __name__ == "__main__":
    main()
