"""Report province MAPE from frozen predictions; never refit or select models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.eda_ppsqm_feature_study import OLD, OUT
from scripts.run_apartment_pipeline_update import lines, read, sha, write


def main():
    done = read(OUT / "RUN_COMPLETE.json")
    family, arm = done["primary"], done["arm"]
    destination = OUT / "province_metrics"
    destination.mkdir(exist_ok=True)
    oof_path = OUT / f"OOF_{family}__{arm}.csv"
    prediction_path = OUT / "test_targetfree_predictions.csv"
    cov_path = OUT / "dev_a_targetfree_covariates.csv"
    test_path = OLD / "HISTORICAL_TEST/targetfree_inference_rows.jsonl"
    labels_path = (
        OLD
        / "closeout_v2/sol_review/replay_geo_repair_v1"
        / "corrected_scored_predictions.jsonl"
    )
    oof = pd.read_csv(oof_path).merge(
        pd.read_csv(cov_path)[["observation_id", "city"]],
        on="observation_id",
        validate="one_to_one",
    )
    test = pd.read_csv(prediction_path)
    test = test[test.model_family == family].merge(
        pd.DataFrame(lines(test_path))[["observation_id", "city"]],
        on="observation_id",
        validate="one_to_one",
    )
    labels = pd.DataFrame(lines(labels_path))
    labels = labels[labels.version == "V2"]
    assert labels.groupby("observation_id").target_vnd.nunique().eq(1).all()
    labels = labels[["observation_id", "target_vnd"]].drop_duplicates()
    test = test.merge(
        labels[["observation_id", "target_vnd"]],
        on="observation_id",
        validate="one_to_one",
    )
    assert len(oof) == done["train_N"] and len(test) == done["test_N"]
    oof["ape_percent"] = (
        abs(oof.prediction_total_vnd / oof.target_total_vnd - 1) * 100
    )
    test["ape_percent"] = (
        abs(test.prediction_total_vnd / test.target_vnd - 1) * 100
    )
    assert np.isfinite(oof.ape_percent).all()
    assert np.isfinite(test.ape_percent).all()
    rows = []
    for scope, frame in [
        ("OOF_all5", oof),
        ("OOF_confirmation", oof[oof.fold_id != 0]),
        ("historical_test", test),
    ]:
        for city, group in [("ALL", frame), *frame.groupby("city", dropna=False)]:
            rows.append(
                dict(
                    scope=scope,
                    city=city,
                    N=len(group),
                    MAPE_percent=group.ape_percent.mean(),
                    MdAPE_percent=group.ape_percent.median(),
                    Within20_percent=(group.ape_percent <= 20).mean() * 100,
                    small_sample=len(group) < 30,
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(destination / "province_metrics_long.csv", index=False)
    wide = result.pivot(
        index="city", columns="scope", values=["N", "MAPE_percent"]
    )
    wide.columns = [f"{scope}__{metric}" for metric, scope in wide.columns]
    wide.to_csv(destination / "province_metrics_comparison.csv")
    for scope, frame in [("OOF_all5", oof), ("historical_test", test)]:
        sub = result[(result.scope == scope) & (result.city != "ALL")]
        assert sub.N.sum() == len(frame)
        assert np.isclose(
            np.average(sub.MAPE_percent, weights=sub.N), frame.ape_percent.mean()
        )
    write(
        destination / "verification.json",
        dict(
            status="PASS",
            model_family=family,
            arm=arm,
            source_hashes={
                str(p): sha(p)
                for p in [oof_path, prediction_path, cov_path, test_path, labels_path]
            },
            checks="unique joins, expected counts, finite APE, weighted totals",
            limits=[
                "all5 OOF includes discovery fold0",
                "confirmation excludes new discovery but was used historically",
                "historical test already exposed; small groups are unstable",
                "city uses frozen source geography without boundary remapping",
            ],
        ),
    )
    print(wide.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
