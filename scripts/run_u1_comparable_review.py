"""Compare donor-profile features on validation before one locked test run."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from avm.modeling.comparable_u1 import fit_comparable
from avm.modeling.structural_u1 import fit_structural
from scripts.run_apartment_pipeline_update import contract, sha, write
from scripts.run_data_v2_donor_profile_block_7023_v2 import PROFILE_NAMES
from scripts.run_final_4model_round import (
    _build_outer_query_matrices,
    _build_training_matrices,
)
from scripts.run_ppsqm_feature_models import inputs
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.run_u1_learning_review import choose
from scripts.run_u1_structural_review import segment_metrics
from scripts.tune_u1_validation import score_predictions, validate_manifest

CANDIDATES = ("profile_log_unit", "profile_reference_residual")


def matrices(fit_rows, query_rows, feature_contract, covariates):
    fit_rows = sorted(fit_rows, key=lambda row: str(row["observation_id"]))
    base, full, fit_audit = _build_training_matrices(
        fit_rows, feature_contract, include_profile=True, audit_path=None
    )
    query, query_full, query_audit = _build_outer_query_matrices(
        fit_rows,
        query_rows,
        feature_contract,
        include_profile=True,
        outer_fold=-1,
        audit_path=None,
    )
    fit_x = inputs(
        base,
        [row["observation_id"] for row in fit_rows],
        feature_contract,
        "U1_rooms_attributes",
        covariates,
    )
    query_x = inputs(
        query,
        [row["observation_id"] for row in query_rows],
        feature_contract,
        "U1_rooms_attributes",
        covariates,
    )
    for index, name in enumerate(PROFILE_NAMES):
        fit_x[name] = full[:, 34 + index]
        query_x[name] = query_full[:, 34 + index]
        if name != "selected_parent_fallback_tier":
            fit_x[name] = pd.to_numeric(fit_x[name], errors="raise")
            query_x[name] = pd.to_numeric(query_x[name], errors="raise")
        else:
            fit_x[name] = fit_x[name].fillna("UNKNOWN").astype(str)
            query_x[name] = query_x[name].fillna("UNKNOWN").astype(str)
    return fit_rows, fit_x, query_x, {"fit": fit_audit, "query": query_audit}


def run(stage, data_root, manifest_path, structural_run, output):
    rows, covariates, _, sources = load_historical_cohort(data_root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    partitions = validate_manifest(rows, manifest, sources)
    previous = json.loads(
        (structural_run / "selection.json").read_text(encoding="utf-8")
    )
    if previous["checksums"]["manifest"] != sha(manifest_path):
        raise ValueError("Previous validation used another split")
    feature_contract = contract()
    source_root = Path(__file__).resolve().parents[1]
    checksums = {
        "manifest": sha(manifest_path),
        "sources": sources,
        "previous_selection": sha(structural_run / "selection.json"),
        "runner": sha(Path(__file__)),
        "feature_code": sha(source_root / "src/avm/modeling/comparable_u1.py"),
        "structural_code": sha(source_root / "src/avm/modeling/structural_u1.py"),
    }
    if stage == "validate":
        output.mkdir(parents=True, exist_ok=False)
        write(
            output / "protocol.json",
            {
                "checksums": checksums,
                "candidates": list(CANDIDATES),
                "previous_candidates": previous["validation_scores"],
                "selection_metric": "validation MAE_VND",
                "seed": 42,
                "profile_fields": list(PROFILE_NAMES),
                "test_accessed": False,
            },
        )
        fit_rows, fit_x, query_x, audit = matrices(
            partitions["train"], partitions["validation"], feature_contract, covariates
        )
        joblib.dump(
            {
                "fit_rows": fit_rows,
                "fit_x": fit_x,
                "validation_x": query_x,
                "checksums": checksums,
            },
            output / "validation_matrices.joblib",
            compress=3,
        )
        scores = list(previous["validation_scores"])
        for candidate in CANDIDATES:
            model = fit_comparable(candidate, feature_contract, fit_x, fit_rows)
            prediction = model.predict(query_x)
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
                "validation_audit": audit,
                "test_evaluations_before_selection": 0,
            },
        )
        return
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if (
        selection["checksums"] != checksums
        or selection["protocol_sha256"] != sha(output / "protocol.json")
        or selection["selected"] != choose(selection["validation_scores"])
    ):
        raise ValueError("Selection or frozen source changed")
    selection_hash = sha(output / "selection.json")
    with (output / "evaluation_started.json").open("x", encoding="utf-8") as handle:
        json.dump({"selection_sha256": selection_hash}, handle)
    candidate = selection["selected"]["candidate"]
    if candidate in CANDIDATES:
        fit_rows, fit_x, query_x, audit = matrices(
            partitions["train"] + partitions["validation"],
            partitions["test"],
            feature_contract,
            covariates,
        )
        model = fit_comparable(candidate, feature_contract, fit_x, fit_rows)
    else:
        from scripts.tune_u1_validation import prepare_matrices

        fit_rows, fit_x, query_x, audit = prepare_matrices(
            partitions["train"] + partitions["validation"],
            partitions["test"],
            feature_contract,
            covariates,
        )
        model = fit_structural(candidate, feature_contract, fit_x, fit_rows)
    joblib.dump(model, output / "selected_model.joblib", compress=3)
    prediction = model.predict(query_x)
    metrics = score_predictions(
        partitions["test"], prediction, output / "test_predictions.csv"
    )
    if (
        sha(manifest_path) != checksums["manifest"]
        or sha(output / "selection.json") != selection_hash
    ):
        raise ValueError("Selection or split changed during test")
    write(
        output / "result.json",
        {
            "selected": selection["selected"],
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
    for name in ("data-root", "split-manifest", "structural-run", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(
        args.stage,
        args.data_root,
        args.split_manifest,
        args.structural_run,
        args.output,
    )


if __name__ == "__main__":
    main()
