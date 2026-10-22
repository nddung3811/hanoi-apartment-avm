"""Eight post-selection decomposition fits; no test prediction or promotion."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from avm.modeling.historical_t00 import historical_matrix_hash
from scripts.eda_ppsqm_feature_study import OLD, OUT, ROOT
from scripts.run_apartment_pipeline_update import contract, lines, read, sha, write
from scripts.run_final_4model_round import _assert_no_identity_overlap
from scripts.run_ppsqm_feature_models import dual_metrics, fit_predictor, inputs

CLOSEOUT = OUT.parent / "closeout_for_slides_20261019"
MODES = {
    "D1_source_only": ("U1_rooms_attributes", "U0_base"),
    "D2_ratios_only": ("U0_base", "U1_rooms_attributes"),
}


def diagnostic_inputs(matrix, ids, c, mode, covariates):
    """Select recovery independently of the feature-builder arm."""
    input_arm, builder_arm = MODES[mode]
    return inputs(matrix, ids, c, input_arm, covariates), builder_arm


def main():
    directory = CLOSEOUT / "diagnostics"
    directory.mkdir(exist_ok=True)
    if (directory / "COMPLETE.json").exists():
        raise FileExistsError("Completed diagnostic must not be overwritten")
    pins = read(OUT / "code_frozen_before_cv.json")
    for rel, digest in pins.items():
        assert sha(ROOT / rel) == digest, rel
        assert sha(OUT / "source_snapshot" / rel) == digest
    index = pd.read_csv(OUT / "artifact_hashes.csv")
    for row in index.itertuples():
        assert sha(OUT / row.path) == row.sha256, row.path
    write(
        directory / "PLAN_BEFORE_FITS.json",
        dict(
            modes=MODES,
            outer_query_folds=[1, 2, 3, 4],
            fit_scope="all other original folds, including discovery fold0",
            seed="42+fold_id",
            max_fits=8,
            bootstrap_replicates=2000,
            bootstrap_seed=42,
            post_selection_diagnostic=True,
            no_test_inference=True,
            primary_unchanged="ExtraTreesRegressor/U1_rooms_attributes",
            source_hashes_verified=len(index),
        ),
    )
    c = contract()
    cov = pd.read_csv(OUT / "dev_a_targetfree_covariates.csv").set_index(
        "observation_id"
    )
    rows = lines(OLD / "DEV_A/development_rows.jsonl")
    byid = {r["observation_id"]: r for r in rows}
    foldmap = {
        r["observation_id"]: r["fold_id"]
        for r in lines(OLD / "DEV_A/fold_assignments.jsonl")
    }
    cfg = read(OUT / "MODEL_CONFIGURATION_FROZEN.json")["configs"][
        "ExtraTreesRegressor"
    ]
    cache = read(OLD / "fold_feature_cache_attempt_004/feature_cache_manifest.json")
    predictions, scores, audits = [], [], []
    for entry in cache["families"]["DEV_A"]["folds"]:
        fold = entry["fold_id"]
        if fold == 0:
            continue
        cachepath = OLD / entry["matrix_npz_path"]
        assert sha(cachepath) == entry["matrix_npz_sha256"]
        z = np.load(cachepath, allow_pickle=True)
        for split in ["fit", "query"]:
            assert (
                historical_matrix_hash(z[f"{split}_34"])
                == entry[f"{split}_matrix_34_sha256"]
            )
        fitids, qids = z["fit_observation_ids"], z["query_observation_ids"]
        fitrows = [byid[str(o)] for o in fitids]
        qrows = [byid[str(o)] for o in qids]
        _assert_no_identity_overlap(fitrows, qrows, f"diagnostic_fold{fold}")
        assert all(foldmap[str(o)] == fold for o in qids)
        assert {str(o) for o in fitids} == {o for o, f in foldmap.items() if f != fold}
        for mode in MODES:
            x, builder_arm = diagnostic_inputs(z["fit_34"], fitids, c, mode, cov)
            q, _ = diagnostic_inputs(z["query_34"], qids, c, mode, cov)
            path = directory / f"{mode}__fold{fold}.joblib"
            if path.exists():
                raise FileExistsError(path)
            model = fit_predictor(
                "ExtraTreesRegressor", cfg, c, builder_arm, 42 + fold, x, fitrows
            )
            joblib.dump(model, path, compress=3)
            pp = model.predict(q)
            assert np.array_equal(pp, joblib.load(path).predict(q))
            for r, v in zip(qrows, pp, strict=True):
                predictions.append(
                    dict(
                        observation_id=r["observation_id"],
                        fold_id=fold,
                        method=mode,
                        prediction_ppsqm_vnd=float(v),
                        prediction_total_vnd=float(v * r["area_m2"]),
                        target_total_vnd=r["asking_price_vnd"],
                        target_ppsqm_vnd=r["asking_price_vnd"] / r["area_m2"],
                    )
                )
            mm = dual_metrics(
                np.array([r["asking_price_vnd"] for r in qrows]),
                np.array([r["area_m2"] for r in qrows]),
                pp,
            )
            scores.append(dict(method=mode, fold_id=fold, **mm))
            base = model.pipeline.named_steps["preprocessor"].named_transformers_[
                "base"
            ]
            n = int(
                base.named_transformers_["numeric"]
                .named_steps["scaler"]
                .n_samples_seen_
            )
            assert n == len(fitrows)
            audits.append(
                dict(
                    method=mode,
                    fold_id=fold,
                    fit_N=n,
                    query_N=len(qrows),
                    seed=42 + fold,
                    input_arm=MODES[mode][0],
                    builder_arm=builder_arm,
                    saved_reload_exact=True,
                    cache_sha256=sha(cachepath),
                    model_sha256=sha(path),
                )
            )
            print(mode, fold, mm["MAPE_percent"], flush=True)
    assert len(audits) == 8
    pred = pd.DataFrame(predictions)
    assert pred.groupby("method").size().eq(6289).all()
    assert not pred.duplicated(["method", "observation_id"]).any()
    pred.to_csv(directory / "diagnostic_predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(directory / "diagnostic_fold_metrics.csv", index=False)
    pd.DataFrame(audits).to_csv(directory / "fit_audit.csv", index=False)
    write(directory / "COMPLETE.json", dict(additional_fits=8, primary_unchanged=True))


if __name__ == "__main__":
    main()
