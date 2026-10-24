"""Freeze log-linear hedonic alternatives, train-only stress checks, then test."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from avm.modeling.extrapolating_u1 import HedonicUnitPredictor, RoutedHedonicPredictor
from avm.modeling.high_value_u1 import mix_units
from scripts.run_apartment_pipeline_update import sha, write
from scripts.run_final_4model_round import (
    _assert_no_identity_overlap,
    _identity_components,
)
from scripts.run_u1_frozen_split import load_historical_cohort
from scripts.run_u1_high_value_review import (
    cached_validation,
    choose,
    control_prediction,
    score,
)
from scripts.run_u1_train_exclusion_review import same_code
from scripts.tune_u1_validation import validate_manifest


def experts():
    return {
        f"ridge_min{minimum}_alpha{alpha}": {
            "minimum_price": minimum * 1e9,
            "alpha": float(alpha),
        }
        for minimum in (10, 20)
        for alpha in (1, 10)
    }


def candidates():
    return {
        f"{expert}_mix{strength}": {"expert": expert, "strength": strength}
        for expert in experts()
        for strength in (0.5, 1.0)
    }


def stress_partition(rows, threshold=40e9):
    components = _identity_components(rows)
    groups = {
        components[str(r["observation_id"])]
        for r in rows
        if r["asking_price_vnd"] >= threshold
    }
    query = np.array([components[str(r["observation_id"])] in groups for r in rows])
    fit_rows = [r for r, selected in zip(rows, query, strict=True) if not selected]
    query_rows = [r for r, selected in zip(rows, query, strict=True) if selected]
    if not fit_rows or not query_rows:
        raise ValueError("Stress split requires fit and heldout identity groups")
    _assert_no_identity_overlap(fit_rows, query_rows, "hedonic_train_stress")
    return query, fit_rows, query_rows


def train_experts(features, rows):
    return {
        name: HedonicUnitPredictor(features.columns, **definition).fit(features, rows)
        for name, definition in experts().items()
    }


def final_cache(path, partitions, sources, manifest_hash, root, base_hash):
    cache = joblib.load(path)
    metadata = cache["checksums"]
    if (
        metadata["sources"] != sources
        or metadata["manifest"] != manifest_hash
        or metadata["base_model"] != base_hash
    ):
        raise ValueError("Final feature cache provenance differs")
    for relative, value in metadata["code"].items():
        if not same_code(root / relative, value):
            raise ValueError("Final feature cache creator/helper code changed")
    expected = sorted(
        partitions["train"] + partitions["validation"],
        key=lambda r: str(r["observation_id"]),
    )
    for name in (
        "observation_id",
        "asking_price_vnd",
        "area_m2",
        "source_listing_id",
        "property_cluster_id",
    ):
        if [r[name] for r in cache["fit_rows"]] != [r[name] for r in expected]:
            raise ValueError("Final feature cache fit rows differ")
    if len(cache["test_x"]) != len(partitions["test"]) or not np.allclose(
        np.exp(cache["test_x"].area_log.astype(float)),
        [r["area_m2"] for r in partitions["test"]],
        rtol=1e-12,
    ):
        raise ValueError("Final feature cache test dimensions/order differ")
    return cache["fit_rows"], cache["fit_x"], cache["test_x"]


def run(args):
    if args.stage == "validate" and args.output.exists():
        raise FileExistsError("Use a fresh extrapolation output directory")
    if args.stage == "evaluate" and (args.output / "evaluation_started.json").exists():
        raise FileExistsError("Test evaluation already started")
    rows, _, _, sources = load_historical_cohort(args.data_root)
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    partitions = validate_manifest(rows, manifest, sources)
    root = Path(__file__).resolve().parents[1]
    previous = json.loads(
        (args.specialist_run / "result.json").read_text(encoding="utf-8")
    )
    if previous["checksums"]["sources"] != sources or previous["checksums"][
        "manifest"
    ] != sha(args.split_manifest):
        raise ValueError("Previous specialist uses different data/split")
    controls = {
        "original_u1": (
            args.baseline_run / "validation_predictions.csv",
            args.baseline_run / "test_predictions.csv",
        ),
        "original_blend": (
            args.blend_run / "validation_baseline_plus_cat_absolute_total_0.25.csv",
            args.blend_run / "test_predictions.csv",
        ),
        "previous_specialist": (
            args.specialist_run / f"validate_{previous['best_specialist']}.csv",
            args.specialist_run / f"evaluate_{previous['best_specialist']}.csv",
        ),
    }
    code = [Path(__file__), root / "src/avm/modeling/extrapolating_u1.py"] + [
        root / relative
        for relative in (
            "src/avm/modeling/high_value_u1.py",
            "scripts/run_u1_high_value_review.py",
            "scripts/run_u1_train_exclusion_review.py",
            "scripts/tune_u1_validation.py",
            "scripts/run_ppsqm_feature_models.py",
            "scripts/run_final_4model_round.py",
        )
    ]
    checksums = {
        "manifest": sha(args.split_manifest),
        "sources": sources,
        "validation_cache": sha(args.validation_cache),
        "validation_creator": sha(args.validation_cache.parent / "executed_runner.py"),
        "test_cache": sha(args.test_cache),
        "base_model": sha(args.blend_run / "selected_model.joblib"),
        "previous_result": sha(args.specialist_run / "result.json"),
        "code": {str(p.relative_to(root)): sha(p) for p in code},
        "controls": {
            name: {"validation": sha(val), "test": sha(test)}
            for name, (val, test) in controls.items()
        },
    }
    definitions = candidates()
    if args.stage == "validate":
        args.output.mkdir(parents=True, exist_ok=False)
        write(
            args.output / "protocol.json",
            {
                "checksums": checksums,
                "experts": experts(),
                "candidates": definitions,
                "controls": list(controls),
                "routing": "Frozen global blend prediction >=20bn; no query target",
                "selection_metric": "whole-validation MAE_VND",
                "stress_threshold_vnd": 40e9,
                "stress_policy": "Entire listing/property components held out from original train; diagnostics only",
                "price_features": "No reference price, reference support or price-derived products in hedonic model",
                "test_policy": "Frozen overall winner and best new candidate, plus three controls",
                "original_data_and_split_unchanged": True,
            },
        )
        fit_rows, fit_x, query_x = cached_validation(
            args.validation_cache, partitions, sources, checksums["manifest"], root
        )
        query_rows = partitions["validation"]
        heldout, stress_fit, stress_query = stress_partition(fit_rows)
        print(
            f"Train-only stress: {len(stress_fit)} fit, {len(stress_query)} heldout rows",
            flush=True,
        )
        stress_models = train_experts(fit_x.loc[~heldout], stress_fit)
        high_mask = np.array([r["asking_price_vnd"] >= 40e9 for r in stress_query])
        high_rows = [r for r, keep in zip(stress_query, high_mask, strict=True) if keep]
        stress_scores = {}
        for name, model in stress_models.items():
            prediction = model.predict(fit_x.loc[heldout])
            stress_scores[name] = score(
                high_rows, prediction[high_mask], args.output / f"stress_{name}.csv"
            )
        write(
            args.output / "stress.json",
            {
                "fit_n": len(stress_fit),
                "heldout_n": len(stress_query),
                "heldout_ge40bn_n": len(high_rows),
                "scores": stress_scores,
                "identity_overlap_count": 0,
                "used_for_selection": False,
            },
        )
    else:
        selection_path = args.output / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if (
            selection["checksums"] != checksums
            or selection["protocol_sha256"] != sha(args.output / "protocol.json")
            or selection["selected"]
            != choose(selection["validation"], list(selection["validation"]))
            or selection["best_new"]
            != choose(selection["validation"], list(definitions))
        ):
            raise ValueError("Frozen extrapolation selection/protocol changed")
        selection_hash = sha(selection_path)
        with (args.output / "evaluation_started.json").open(
            "x", encoding="utf-8"
        ) as handle:
            json.dump({"selection_sha256": selection_hash}, handle)
        fit_rows, fit_x, query_x = final_cache(
            args.test_cache,
            partitions,
            sources,
            checksums["manifest"],
            root,
            checksums["base_model"],
        )
        query_rows = partitions["test"]
    models = train_experts(fit_x, fit_rows)
    print("Fitted four hedonic experts", flush=True)
    predictions = {
        name: control_prediction(
            paths[0 if args.stage == "validate" else 1], query_rows
        )
        for name, paths in controls.items()
    }
    base = predictions["original_blend"]
    area = np.array([r["area_m2"] for r in query_rows])
    names = (
        list(definitions)
        if args.stage == "validate"
        else sorted({selection["selected"], selection["best_new"]} - set(controls))
    )
    expert_predictions = {
        name: model.predict(query_x) for name, model in models.items()
    }
    for name in names:
        definition = definitions[name]
        predictions[name] = mix_units(
            base,
            expert_predictions[definition["expert"]],
            np.zeros(len(base)),
            area,
            "base20",
            definition["strength"],
        )
    scores = {
        name: score(query_rows, p, args.output / f"{args.stage}_{name}.csv")
        for name, p in predictions.items()
    }
    fit_summary = {
        name: {
            "fit_n": model.fit_n,
            "total_area_elasticity": model.total_area_elasticity,
        }
        for name, model in models.items()
    }
    if args.stage == "validate":
        write(
            args.output / "selection.json",
            {
                "checksums": checksums,
                "protocol_sha256": sha(args.output / "protocol.json"),
                "validation": scores,
                "selected": choose(scores, list(scores)),
                "best_new": choose(scores, list(definitions)),
                "fit_summary": fit_summary,
                "test_evaluations_before_selection": 0,
            },
        )
        print(
            json.dumps(
                {
                    "selected": choose(scores, list(scores)),
                    "best_new": choose(scores, list(definitions)),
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
        raise ValueError("Final cached features differ from frozen base inference")
    definition = definitions[selection["best_new"]]
    model = RoutedHedonicPredictor(
        base_model, models[definition["expert"]], definition["strength"]
    )
    if not np.allclose(
        model.predict(query_x), predictions[selection["best_new"]], rtol=1e-12
    ):
        raise ValueError("Mixture inference mismatch")
    joblib.dump(model, args.output / "best_new_model.joblib", compress=3)
    if (
        sha(selection_path) != selection_hash
        or sha(args.split_manifest) != checksums["manifest"]
    ):
        raise ValueError("Selection/split changed during test")
    write(
        args.output / "result.json",
        {
            "selected": selection["selected"],
            "best_new": selection["best_new"],
            "test": scores,
            "checksums": checksums,
            "selection_sha256": selection_hash,
            "fit_summary": fit_summary,
            "fit_n": len(fit_rows),
            "model_sha256": sha(args.output / "best_new_model.joblib"),
            "test_evaluation_passes": 1,
        },
    )
    print(
        json.dumps(
            {
                "selected": selection["selected"],
                "best_new": selection["best_new"],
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
        "test-cache",
        "baseline-run",
        "blend-run",
        "specialist-run",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
