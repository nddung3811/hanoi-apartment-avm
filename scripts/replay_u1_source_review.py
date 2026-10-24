"""Verify unchanged-label source review using existing frozen prediction artifacts.

This is a prediction replay on a previously used holdout, not a fresh model fit.
Validation selects between the original U1 and the previous validation blend.
The evaluate stage subsequently scores both, without changing that selection.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_apartment_pipeline_update import sha, write
from scripts.audit_high_value_sources import CORPUS
from scripts.run_ppsqm_feature_models import dual_metrics
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.tune_u1_validation import validate_manifest


def checked_predictions(path, rows):
    frame = pd.read_csv(path)
    ids = [str(row["observation_id"]) for row in rows]
    if frame.observation_id.astype(str).tolist() != ids:
        raise ValueError("Prediction IDs/order differ from fixed partition")
    truth = np.array([row["asking_price_vnd"] for row in rows])
    area = np.array([row["area_m2"] for row in rows])
    unit = frame.prediction_ppsqm_vnd.to_numpy()
    if not np.isfinite(unit).all() or (unit <= 0).any():
        raise ValueError("Predictions must be positive and finite")
    if not np.array_equal(frame.target_total_vnd.to_numpy(), truth):
        raise ValueError("Prediction labels differ from unchanged source cohort")
    if not np.allclose(frame.prediction_total_vnd, unit * area, rtol=1e-12, atol=0.01):
        raise ValueError("Prediction price/area pairing differs")
    return dual_metrics(truth, area, unit)


def run(args):
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    review = json.loads(args.review.read_text(encoding="utf-8"))
    if review["audit_sha256"] != sha(args.audit) or review["corrections"]:
        raise ValueError("Replay requires a frozen review with zero numerical changes")
    expected = {r["observation_id"] for r in audit["records"] if r["flags"]}
    decisions = review["decisions"]
    if (
        len(decisions) != len(expected)
        or {r["observation_id"] for r in decisions} != expected
        or any(
            r["decision"] not in {"retain_supported_pair", "retain_unresolved"}
            or not r.get("reason")
            for r in decisions
        )
    ):
        raise ValueError(
            "Every flagged observation requires an explicit review decision"
        )
    rows, _, _, sources = load_historical_cohort(args.data_root)
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    partitions = validate_manifest(rows, manifest, sources)
    if (
        sources != audit["source_sha256"]
        or sha(args.split_manifest) != audit["manifest_sha256"]
    ):
        raise ValueError("Audited cohort/split changed")
    if sha(args.data_root / CORPUS) != audit["corpus_sha256"]:
        raise ValueError("Audited source corpus changed")
    snapshots = {r["snapshot"]: r["snapshot_sha256"] for r in audit["records"]}
    data_root = args.data_root.resolve()
    for relative, expected_hash in snapshots.items():
        path = (data_root / relative).resolve()
        if not path.is_relative_to(data_root) or sha(path) != expected_hash:
            raise ValueError("Audited source snapshot changed")
    candidates = {
        "u1_baseline": (args.baseline_run, "validation_predictions.csv"),
        "previous_validation_blend": (
            args.blend_run,
            "validation_baseline_plus_cat_absolute_total_0.25.csv",
        ),
    }
    checksums = {
        "audit": sha(args.audit),
        "review": sha(args.review),
        "manifest": sha(args.split_manifest),
        "sources": sources,
        "runner": sha(Path(__file__)),
        "validation_predictions": {
            name: sha(root / filename) for name, (root, filename) in candidates.items()
        },
    }
    if args.stage == "validate":
        args.output.mkdir(parents=True, exist_ok=False)
        scores = {
            name: checked_predictions(root / filename, partitions["validation"])
            for name, (root, filename) in candidates.items()
        }
        selected = min(scores, key=lambda name: (scores[name]["MAE_VND"], name))
        write(
            args.output / "selection.json",
            {
                "checksums": checksums,
                "validation": scores,
                "selected": selected,
                "selection_metric": "validation MAE_VND",
                "test_scored_this_replay": False,
                "mode": "Unchanged-label prediction replay; historical holdout already used",
            },
        )
        print(json.dumps({"selected": selected, "validation": scores}))
        return
    selection_path = args.output / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["checksums"] != checksums or selection["selected"] != min(
        selection["validation"],
        key=lambda name: (selection["validation"][name]["MAE_VND"], name),
    ):
        raise ValueError("Frozen replay selection changed")
    selection_hash = sha(selection_path)
    with (args.output / "evaluation_started.json").open(
        "x", encoding="utf-8"
    ) as handle:
        json.dump({"selection_sha256": selection_hash}, handle)
    # Test prediction contents are first loaded after validation selection is frozen.
    scores, high_value, prediction_hashes = {}, {}, {}
    for name, (root, _) in candidates.items():
        path = root / "test_predictions.csv"
        prediction_hashes[name] = sha(path)
        scores[name] = checked_predictions(path, partitions["test"])
        frame = pd.read_csv(path)
        mask = np.array([r["asking_price_vnd"] >= 20e9 for r in partitions["test"]])
        subset = [
            r for r, include in zip(partitions["test"], mask, strict=True) if include
        ]
        high_value[name] = dual_metrics(
            np.array([r["asking_price_vnd"] for r in subset]),
            np.array([r["area_m2"] for r in subset]),
            frame.prediction_ppsqm_vnd.to_numpy()[mask],
        )
    if sha(selection_path) != selection_hash:
        raise ValueError("Selection changed during test replay")
    write(
        args.output / "result.json",
        {
            "selected": selection["selected"],
            "test": scores,
            "test_ge20bn": high_value,
            "selection_sha256": selection_hash,
            "test_prediction_sha256": prediction_hashes,
            "numeric_changes": 0,
            "split_sizes": {k: len(v) for k, v in partitions.items()},
            "mode": selection["mode"],
        },
    )
    print(json.dumps({"selected": selection["selected"], "test": scores}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["validate", "evaluate"])
    for name in (
        "data-root",
        "split-manifest",
        "audit",
        "review",
        "baseline-run",
        "blend-run",
        "output",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
