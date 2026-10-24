"""Train a bounded ablation excluding only 27 audited, ambiguous train IDs.

Original data and split files remain read-only. Validation selects among original
U1, original fixed blend, and the same two architectures with the train overlay.
Test scores for all four predeclared arms are diagnostic; no test-based selection.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from avm.modeling.blended_u1 import BlendedU1Predictor
from avm.modeling.structural_u1 import fit_structural
from scripts.audit_high_value_sources import CORPUS
from scripts.replay_u1_source_review import checked_predictions
from scripts.run_apartment_pipeline_update import contract, sha, write
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.run_u1_structural_review import segment_metrics
from scripts.tune_u1_validation import (
    prepare_matrices,
    score_predictions,
    validate_manifest,
)

ARMS = ("original_u1", "original_blend", "excluded27_u1", "excluded27_blend")


def same_code(path, expected):
    """Permit Git's LF/CRLF checkout conversion, preserving every other byte."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return expected in {
        hashlib.sha256(value).hexdigest()
        for value in (raw, lf, lf.replace(b"\n", b"\r\n"))
    }


def exclusion_ids(partitions, audit, review):
    """Derive a train-only overlay from frozen source decisions, never residuals."""
    by_id = {
        str(row["observation_id"]): (partition, row)
        for partition, rows in partitions.items()
        for row in rows
    }
    records = {r["observation_id"]: r for r in audit["records"]}
    if len(records) != len(audit["records"]) or review["corrections"]:
        raise ValueError("Audit IDs must be unique and original values unchanged")
    seen, excluded = set(), []
    for decision in review["decisions"]:
        oid = decision["observation_id"]
        if oid in seen or oid not in records or oid not in by_id:
            raise ValueError("Duplicate or unknown review ID")
        seen.add(oid)
        partition, row = by_id[oid]
        record = records[oid]
        if (
            decision["partition"] != partition
            or record["partition"] != partition
            or decision["snapshot_sha256"] != record["snapshot_sha256"]
            or row["asking_price_vnd"] != record["price_vnd"]
            or row["area_m2"] != record["area_m2"]
            or row["asking_price_vnd"] < 20e9
            or not decision.get("reason")
            or decision["decision"]
            not in {"retain_unresolved", "retain_supported_pair"}
        ):
            raise ValueError("Review evidence or partition differs from frozen cohort")
        if decision["decision"] == "retain_unresolved" and partition == "train":
            excluded.append(oid)
    if seen != {oid for oid, row in records.items() if row["flags"]}:
        raise ValueError("Review must cover exactly the flagged observations")
    if len(excluded) != 27:
        raise ValueError("This ablation requires exactly 27 ambiguous train IDs")
    return sorted(excluded)


def filtered_train(partitions, excluded):
    train = partitions["train"]
    train_ids = {str(r["observation_id"]) for r in train}
    if len(set(excluded)) != len(excluded) or not set(excluded) <= train_ids:
        raise ValueError("Overlay may remove only unique original train IDs")
    return [r for r in train if str(r["observation_id"]) not in set(excluded)]


def verify_fit_rows(rows, expected, excluded):
    ids = [str(r["observation_id"]) for r in rows]
    if (
        len(ids) != len(set(ids))
        or set(ids) != set(expected)
        or set(ids) & set(excluded)
    ):
        raise ValueError("Fit membership differs from the train-only exclusion policy")


def select_arm(scores):
    if set(scores) != set(ARMS) or any(
        not np.isfinite(value["MAE_VND"]) for value in scores.values()
    ):
        raise ValueError("All four finite validation MAEs are required")
    return min(
        scores,
        key=lambda name: (
            scores[name]["MAE_VND"],
            not name.startswith("original_"),
            name,
        ),
    )


def fit_overlay_models(feature_contract, fit_x, fit_rows):
    u1 = fit_structural("u1_baseline", feature_contract, fit_x, fit_rows)
    print("Fitted excluded27 U1", flush=True)
    cat = fit_structural("cat_absolute_total", feature_contract, fit_x, fit_rows)
    print("Fitted excluded27 CatBoost (fixed configuration)", flush=True)
    columns = [list(fit_x.columns), list(fit_x.columns)]
    return {
        "excluded27_u1": u1,
        "excluded27_blend": BlendedU1Predictor([u1, cat], [0.75, 0.25], columns),
    }


def score_arm(rows, prediction, path):
    return {
        "metrics": score_predictions(rows, prediction, path),
        "segments": segment_metrics(rows, prediction),
    }


def run(args):
    if args.stage == "validate" and args.output.exists():
        raise FileExistsError("Use a fresh ablation output directory")
    if args.stage == "evaluate" and (args.output / "evaluation_started.json").exists():
        raise FileExistsError(
            "Test evaluation already started for this frozen selection"
        )
    rows, covariates, _, sources = load_historical_cohort(args.data_root)
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    partitions = validate_manifest(rows, manifest, sources)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    review = json.loads(args.review.read_text(encoding="utf-8"))
    if (
        review["audit_sha256"] != sha(args.audit)
        or audit["manifest_sha256"] != sha(args.split_manifest)
        or audit["source_sha256"] != sources
        or audit["corpus_sha256"] != sha(args.data_root / CORPUS)
    ):
        raise ValueError("Frozen source audit, review or cohort changed")
    excluded = exclusion_ids(partitions, audit, review)
    train = filtered_train(partitions, excluded)
    controls = {
        "original_u1": (args.baseline_run, "validation_predictions.csv"),
        "original_blend": (
            args.blend_run,
            "validation_baseline_plus_cat_absolute_total_0.25.csv",
        ),
    }
    root = Path(__file__).resolve().parents[1]
    code_files = [
        Path(__file__),
        root / "scripts/tune_u1_validation.py",
        root / "scripts/run_final_4model_round.py",
        root / "scripts/run_ppsqm_feature_models.py",
        root / "scripts/run_apartment_pipeline_update.py",
        root / "src/avm/modeling/structural_u1.py",
        root / "src/avm/modeling/blended_u1.py",
        root / "src/avm/modeling/unit_price_features.py",
        root / "src/avm/modeling/reference_features.py",
        root / "configs/anchors/corrected_t00_20261010.toml",
    ]
    previous = json.loads(
        (args.blend_run / "selection.json").read_text(encoding="utf-8")
    )
    if previous["checksums"]["sources"] != sources or previous["checksums"][
        "manifest"
    ] != sha(args.split_manifest):
        raise ValueError("Original blend uses a different cohort or split")
    previous_code = {
        key.replace("\\", "/"): value
        for key, value in previous["checksums"]["code"].items()
    }
    for relative in (
        "src/avm/modeling/structural_u1.py",
        "src/avm/modeling/blended_u1.py",
    ):
        if not same_code(root / relative, previous_code[relative]):
            raise ValueError("Original blend architecture changed")
    checksums = {
        "manifest": sha(args.split_manifest),
        "sources": sources,
        "audit": sha(args.audit),
        "review": sha(args.review),
        "code": {str(p.relative_to(root)): sha(p) for p in code_files},
        "control_predictions": {
            name: {
                part: sha(directory / filename)
                for part, filename in (
                    ("validation", val_file),
                    ("test", "test_predictions.csv"),
                )
            }
            for name, (directory, val_file) in controls.items()
        },
    }
    feature_contract = contract()
    if args.stage == "validate":
        args.output.mkdir(parents=True, exist_ok=False)
        write(
            args.output / "protocol.json",
            {
                "checksums": checksums,
                "arms": list(ARMS),
                "excluded_train_ids": excluded,
                "train_before": len(partitions["train"]),
                "train_after": len(train),
                "validation_n": len(partitions["validation"]),
                "test_n": len(partitions["test"]),
                "selection_metric": "validation MAE_VND",
                "seed": 42,
                "blend_weights": [0.75, 0.25],
                "test_evaluations_this_run": 0,
                "test_fit_policy": "Original train plus validation, removing only 27 original train IDs",
                "limitation": "Source-audit ablation on an already used internal holdout",
            },
        )
        print(
            f"Rebuilding donor features for {len(train)} train / {len(partitions['validation'])} validation",
            flush=True,
        )
        fit_rows, fit_x, query_x, feature_audit = prepare_matrices(
            train, partitions["validation"], feature_contract, covariates
        )
        verify_fit_rows(fit_rows, [r["observation_id"] for r in train], excluded)
        models = fit_overlay_models(feature_contract, fit_x, fit_rows)
        results = {}
        for name, model in models.items():
            results[name] = score_arm(
                partitions["validation"],
                model.predict(query_x),
                args.output / f"validation_{name}.csv",
            )
        for name, (directory, val_file) in controls.items():
            checked_predictions(directory / val_file, partitions["validation"])
            prediction = pd.read_csv(
                directory / val_file
            ).prediction_ppsqm_vnd.to_numpy()
            results[name] = score_arm(
                partitions["validation"],
                prediction,
                args.output / f"validation_{name}.csv",
            )
        scores = {name: r["metrics"] for name, r in results.items()}
        write(
            args.output / "selection.json",
            {
                "checksums": checksums,
                "protocol_sha256": sha(args.output / "protocol.json"),
                "selected": select_arm(scores),
                "validation": results,
                "feature_audit": feature_audit,
                "test_evaluations_before_selection": 0,
            },
        )
        print(
            json.dumps({"selected": select_arm(scores), "validation": scores}),
            flush=True,
        )
        return
    selection_path = args.output / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (
        selection["checksums"] != checksums
        or selection["protocol_sha256"] != sha(args.output / "protocol.json")
        or selection["selected"]
        != select_arm({k: v["metrics"] for k, v in selection["validation"].items()})
    ):
        raise ValueError("Frozen selection, protocol or inputs changed")
    selection_hash = sha(selection_path)
    with (args.output / "evaluation_started.json").open(
        "x", encoding="utf-8"
    ) as handle:
        json.dump({"selection_sha256": selection_hash}, handle)
    final_fit = train + partitions["validation"]
    print(
        f"Refitting {len(final_fit)} rows; all {len(partitions['test'])} test IDs unchanged",
        flush=True,
    )
    fit_rows, fit_x, query_x, feature_audit = prepare_matrices(
        final_fit, partitions["test"], feature_contract, covariates
    )
    verify_fit_rows(fit_rows, [r["observation_id"] for r in final_fit], excluded)
    models = fit_overlay_models(feature_contract, fit_x, fit_rows)
    results = {}
    for name, model in models.items():
        joblib.dump(model, args.output / f"{name}.joblib", compress=3)
        results[name] = score_arm(
            partitions["test"], model.predict(query_x), args.output / f"test_{name}.csv"
        )
    for name, (directory, _) in controls.items():
        path = directory / "test_predictions.csv"
        checked_predictions(path, partitions["test"])
        results[name] = score_arm(
            partitions["test"],
            pd.read_csv(path).prediction_ppsqm_vnd.to_numpy(),
            args.output / f"test_{name}.csv",
        )
    if (
        sha(selection_path) != selection_hash
        or sha(args.split_manifest) != checksums["manifest"]
    ):
        raise ValueError("Selection or split changed during test evaluation")
    write(
        args.output / "result.json",
        {
            "selected": selection["selected"],
            "test": results,
            "selection_sha256": selection_hash,
            "checksums": checksums,
            "final_fit_n": len(final_fit),
            "excluded_train_n": len(excluded),
            "feature_audit": feature_audit,
            "test_evaluation_passes": 1,
            "model_sha256": {
                name: sha(args.output / f"{name}.joblib") for name in models
            },
        },
    )
    print(
        json.dumps(
            {
                "selected": selection["selected"],
                "test": {k: v["metrics"] for k, v in results.items()},
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "evaluate"))
    for name in (
        "data-root",
        "split-manifest",
        "audit",
        "review",
        "baseline-run",
        "blend-run",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
