"""Validate target-free routing to high-value experts on the unchanged U1 split."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from avm.modeling.high_value_u1 import (
    EXPERTS,
    ROUTES,
    STRENGTHS,
    THRESHOLD,
    HighValueGate,
    HighValueU1Predictor,
    fit_experts,
    high_value_mask,
    mix_units,
)
from scripts.replay_u1_source_review import checked_predictions
from scripts.run_apartment_pipeline_update import contract, sha, write
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.run_u1_structural_review import segment_metrics
from scripts.run_u1_train_exclusion_review import same_code
from scripts.tune_u1_validation import (
    prepare_matrices,
    score_predictions,
    validate_manifest,
)


def candidates():
    return {
        f"{expert}_{route}_{strength}": {
            "expert": expert,
            "route": route,
            "strength": strength,
        }
        for expert in EXPERTS
        for route in ROUTES
        for strength in STRENGTHS
    }


def choose(scores, names):
    if not names or any(
        not np.isfinite(scores[name]["metrics"]["MAE_VND"]) for name in names
    ):
        raise ValueError("Finite validation MAEs required")
    return min(
        names,
        key=lambda name: (
            scores[name]["metrics"]["MAE_VND"],
            name not in {"original_blend", "original_u1"},
            name,
        ),
    )


def control_prediction(path, rows):
    checked_predictions(path, rows)
    return pd.read_csv(path).prediction_ppsqm_vnd.to_numpy()


def cached_validation(path, partitions, sources, manifest_hash, root):
    cache = joblib.load(path)
    metadata = cache["checksums"]
    if (
        metadata["manifest"] != manifest_hash
        or metadata["source"] != sources
        or not same_code(
            root / "src/avm/modeling/structural_u1.py", metadata["feature_code"]
        )
        or not same_code(path.parent / "executed_runner.py", metadata["runner"])
    ):
        raise ValueError("Validation cache provenance differs")
    expected = sorted(partitions["train"], key=lambda r: str(r["observation_id"]))
    actual = cache["fit_rows"]
    for name in (
        "observation_id",
        "asking_price_vnd",
        "area_m2",
        "property_cluster_id",
        "source_listing_id",
    ):
        if [r[name] for r in actual] != [r[name] for r in expected]:
            raise ValueError("Validation cache fit rows differ")
    if len(cache["fit_x"]) != len(expected) or len(cache["validation_x"]) != len(
        partitions["validation"]
    ):
        raise ValueError("Validation cache dimensions differ")
    areas = np.array([r["area_m2"] for r in partitions["validation"]])
    if not np.allclose(
        np.exp(cache["validation_x"].area_log.astype(float)), areas, rtol=1e-12
    ):
        raise ValueError("Validation cache query order/areas differ")
    return actual, cache["fit_x"], cache["validation_x"]


def routing_report(rows, base, probability):
    truth_high = high_value_mask(rows, len(base))
    area = np.array([r["area_m2"] for r in rows])
    result = {}
    for name, routed in {
        "base20": base * area >= THRESHOLD,
        "probability_at_0.5": probability >= 0.5,
    }.items():
        result[name] = {
            "true_positive": int((routed & truth_high).sum()),
            "false_positive": int((routed & ~truth_high).sum()),
            "false_negative": int((~routed & truth_high).sum()),
            "true_negative": int((~routed & ~truth_high).sum()),
        }
    result["mean_probability_high"] = float(probability[truth_high].mean())
    result["mean_probability_other"] = float(probability[~truth_high].mean())
    return result


def score(rows, prediction, path):
    return {
        "metrics": score_predictions(rows, prediction, path),
        "segments": segment_metrics(rows, prediction),
    }


def run(args):
    if args.stage == "validate" and args.output.exists():
        raise FileExistsError("Use a fresh specialist output directory")
    if args.stage == "evaluate" and (args.output / "evaluation_started.json").exists():
        raise FileExistsError("Test evaluation already started")
    rows, covariates, _, sources = load_historical_cohort(args.data_root)
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    partitions = validate_manifest(rows, manifest, sources)
    root = Path(__file__).resolve().parents[1]
    previous = json.loads(
        (args.blend_run / "selection.json").read_text(encoding="utf-8")
    )
    if previous["checksums"]["sources"] != sources or previous["checksums"][
        "manifest"
    ] != sha(args.split_manifest):
        raise ValueError("Global base uses a different cohort/split")
    old_code = {
        k.replace("\\", "/"): v for k, v in previous["checksums"]["code"].items()
    }
    for relative in (
        "src/avm/modeling/structural_u1.py",
        "src/avm/modeling/blended_u1.py",
    ):
        if not same_code(root / relative, old_code[relative]):
            raise ValueError("Global base architecture changed")
    controls = {
        "original_u1": (args.baseline_run, "validation_predictions.csv"),
        "original_blend": (
            args.blend_run,
            "validation_baseline_plus_cat_absolute_total_0.25.csv",
        ),
    }
    code = [Path(__file__), root / "src/avm/modeling/high_value_u1.py"] + [
        root / p
        for p in (
            "scripts/tune_u1_validation.py",
            "scripts/run_final_4model_round.py",
            "scripts/run_ppsqm_feature_models.py",
            "scripts/run_apartment_pipeline_update.py",
            "src/avm/modeling/structural_u1.py",
            "src/avm/modeling/blended_u1.py",
            "src/avm/modeling/unit_price_features.py",
            "src/avm/modeling/reference_features.py",
            "configs/anchors/corrected_t00_20261010.toml",
        )
    ]
    checksums = {
        "manifest": sha(args.split_manifest),
        "sources": sources,
        "validation_cache": sha(args.validation_cache),
        "validation_cache_creator": sha(
            args.validation_cache.parent / "executed_runner.py"
        ),
        "base_model": sha(args.blend_run / "selected_model.joblib"),
        "code": {str(p.relative_to(root)): sha(p) for p in code},
        "controls": {
            name: {
                "validation": sha(directory / filename),
                "test": sha(directory / "test_predictions.csv"),
            }
            for name, (directory, filename) in controls.items()
        },
    }
    definitions, feature_contract = candidates(), contract()
    if args.stage == "validate":
        args.output.mkdir(parents=True, exist_ok=False)
        write(
            args.output / "protocol.json",
            {
                "checksums": checksums,
                "candidates": definitions,
                "controls": list(controls),
                "selection_metric": "whole-validation MAE_VND",
                "expert_training_threshold_vnd": THRESHOLD,
                "seed": 42,
                "test_policy": "Evaluate frozen overall winner, best specialist by validation MAE, and two controls",
                "test_evaluations_before_selection": 0,
                "routing": "Predicted global price or learned fit-only probability; never query true price",
                "data_policy": "Original cohort, including all 27 previously audited ambiguous train rows",
            },
        )
        fit_rows, fit_x, query_x = cached_validation(
            args.validation_cache, partitions, sources, checksums["manifest"], root
        )
        query_rows = partitions["validation"]
        print(
            f"Fitting experts on {int(high_value_mask(fit_rows, len(fit_rows)).sum())} high-value train rows",
            flush=True,
        )
    else:
        selection_path = args.output / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if (
            selection["checksums"] != checksums
            or selection["protocol_sha256"] != sha(args.output / "protocol.json")
            or selection["selected"]
            != choose(selection["validation"], list(selection["validation"]))
            or selection["best_specialist"]
            != choose(selection["validation"], list(definitions))
        ):
            raise ValueError("Frozen specialist selection or source changed")
        selection_hash = sha(selection_path)
        with (args.output / "evaluation_started.json").open(
            "x", encoding="utf-8"
        ) as handle:
            json.dump({"selection_sha256": selection_hash}, handle)
        query_rows = partitions["test"]
        print("Building final fit-only references for unchanged test IDs", flush=True)
        fit_rows, fit_x, query_x, feature_audit = prepare_matrices(
            partitions["train"] + partitions["validation"],
            query_rows,
            feature_contract,
            covariates,
        )
        joblib.dump(
            {
                "fit_rows": fit_rows,
                "fit_x": fit_x,
                "test_x": query_x,
                "checksums": checksums,
            },
            args.output / "test_matrices.joblib",
            compress=3,
        )
    experts = fit_experts(feature_contract, fit_x, fit_rows)
    print("Fitted two high-value experts", flush=True)
    gate = HighValueGate(feature_contract).fit(fit_x, fit_rows)
    print("Fitted high-value gate", flush=True)
    probability = gate.predict_probability(query_x)
    area = np.array([r["area_m2"] for r in query_rows])
    predictions = {
        name: control_prediction(
            directory
            / (filename if args.stage == "validate" else "test_predictions.csv"),
            query_rows,
        )
        for name, (directory, filename) in controls.items()
    }
    base = predictions["original_blend"]
    expert_predictions = {
        name: model.predict(query_x) for name, model in experts.items()
    }
    names = (
        list(definitions)
        if args.stage == "validate"
        else sorted(
            {selection["selected"], selection["best_specialist"]} - set(controls)
        )
    )
    for name in names:
        definition = definitions[name]
        predictions[name] = mix_units(
            base,
            expert_predictions[definition["expert"]],
            probability,
            area,
            definition["route"],
            definition["strength"],
        )
    scores = {
        name: score(query_rows, prediction, args.output / f"{args.stage}_{name}.csv")
        for name, prediction in predictions.items()
    }
    diagnostics = routing_report(query_rows, base, probability)
    pd.DataFrame(
        {
            "observation_id": [r["observation_id"] for r in query_rows],
            "probability": probability,
            "base_total_vnd": base * area,
        }
    ).to_csv(args.output / f"{args.stage}_routing.csv", index=False)
    if args.stage == "validate":
        write(
            args.output / "selection.json",
            {
                "checksums": checksums,
                "protocol_sha256": sha(args.output / "protocol.json"),
                "validation": scores,
                "selected": choose(scores, list(scores)),
                "best_specialist": choose(scores, list(definitions)),
                "routing": diagnostics,
                "expert_fit_n": int(high_value_mask(fit_rows, len(fit_rows)).sum()),
                "test_evaluations_before_selection": 0,
            },
        )
        print(
            json.dumps(
                {
                    "selected": choose(scores, list(scores)),
                    "best_specialist": choose(scores, list(definitions)),
                    "validation_mae": {
                        k: v["metrics"]["MAE_VND"] for k, v in scores.items()
                    },
                }
            ),
            flush=True,
        )
        return
    base_model = joblib.load(args.blend_run / "selected_model.joblib")
    if not np.allclose(base_model.predict(query_x), base, rtol=1e-10, atol=0.01):
        raise ValueError("Rebuilt test features differ from frozen base predictions")
    definition = definitions[selection["best_specialist"]]
    model = HighValueU1Predictor(
        base_model,
        experts[definition["expert"]],
        gate,
        definition["route"],
        definition["strength"],
    )
    if not np.allclose(
        model.predict(query_x), predictions[selection["best_specialist"]], rtol=1e-12
    ):
        raise ValueError("Persisted mixture inference differs")
    joblib.dump(model, args.output / "best_specialist_model.joblib", compress=3)
    if (
        sha(args.output / "selection.json") != selection_hash
        or sha(args.split_manifest) != checksums["manifest"]
    ):
        raise ValueError("Frozen selection or split changed during test")
    write(
        args.output / "result.json",
        {
            "selected": selection["selected"],
            "best_specialist": selection["best_specialist"],
            "test": scores,
            "routing": diagnostics,
            "selection_sha256": selection_hash,
            "checksums": checksums,
            "feature_audit": feature_audit,
            "fit_n": len(fit_rows),
            "expert_fit_n": int(high_value_mask(fit_rows, len(fit_rows)).sum()),
            "model_sha256": sha(args.output / "best_specialist_model.joblib"),
            "test_evaluation_passes": 1,
        },
    )
    print(
        json.dumps(
            {
                "selected": selection["selected"],
                "best_specialist": selection["best_specialist"],
                "test_mae": {k: v["metrics"]["MAE_VND"] for k, v in scores.items()},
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
        "validation-cache",
        "baseline-run",
        "blend-run",
        "output",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
