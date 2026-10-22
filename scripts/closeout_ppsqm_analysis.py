"""Post-freeze metrics, paired decomposition and error descriptions."""

from __future__ import annotations

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.closeout_ppsqm_diagnostics import CLOSEOUT
from scripts.eda_ppsqm_feature_study import OLD, OUT, ROOT, SOURCE
from scripts.run_apartment_pipeline_update import contract, lines, read, sha, write
from scripts.run_ppsqm_feature_models import dual_metrics

DIRECTORY = CLOSEOUT / "analysis"
FAMILY = "ExtraTreesRegressor"
ARM = "U1_rooms_attributes"


def save_csv(name, frame):
    frame.to_csv(DIRECTORY / name, index=False, encoding="utf-8-sig")


def score(frame):
    return dual_metrics(
        frame.target_total_vnd.to_numpy(),
        frame.area_m2.to_numpy(),
        frame.prediction_ppsqm_vnd.to_numpy(),
    )


def all_predictions():
    train = pd.DataFrame(lines(OLD / "DEV_A/development_rows.jsonl"))
    meta = train.set_index("observation_id")
    methods = {}
    for name, arm in [("U0", "U0_base"), ("U1", ARM), ("U3", "U3_area_context")]:
        path = OUT / f"OOF_{FAMILY}__{arm}.csv"
        d = pd.read_csv(path)
        d["source_prediction_path"] = str(path)
        methods[name] = d
    for name, d in pd.read_csv(
        CLOSEOUT / "diagnostics/diagnostic_predictions.csv"
    ).groupby("method"):
        d = d.copy()
        d["source_prediction_path"] = str(
            CLOSEOUT / "diagnostics/diagnostic_predictions.csv"
        )
        methods[name] = d
    base = read(OLD / "selected_final_configs_frozen_v1.json")["primary_model"]
    oldpath = OLD / base["oof_predictions_path"]
    assert sha(oldpath) == base["oof_predictions_sha256"]
    old = pd.DataFrame(lines(oldpath)).set_index("observation_id")
    template = methods["U0"].copy()
    template["prediction_total_vnd"] = old.loc[
        template.observation_id, "prediction_vnd"
    ].to_numpy()
    template["prediction_ppsqm_vnd"] = (
        template.prediction_total_vnd
        / meta.loc[template.observation_id, "area_m2"].to_numpy()
    )
    template["source_prediction_path"] = str(oldpath)
    methods["old_total"] = template
    reference = pd.read_csv(OUT / "reference_oof_predictions.csv")
    reference = reference.merge(
        methods["U1"][["observation_id", "target_total_vnd", "target_ppsqm_vnd"]],
        on="observation_id",
        validate="one_to_one",
    )
    reference["prediction_total_vnd"] = (
        reference.prediction_ppsqm_vnd
        * meta.loc[reference.observation_id, "area_m2"].to_numpy()
    )
    reference["source_prediction_path"] = str(OUT / "reference_oof_predictions.csv")
    methods["reference"] = reference
    for family in ["LightGBM", "XGBoost", "CatBoost"]:
        path = OUT / f"OOF_{family}__{ARM}.csv"
        methods[family] = pd.read_csv(path).assign(source_prediction_path=str(path))
    records = []
    for name, data in methods.items():
        d = data.copy()
        d["area_m2"] = meta.loc[d.observation_id, "area_m2"].to_numpy()
        d["property_cluster_id"] = meta.loc[
            d.observation_id, "property_cluster_id"
        ].to_numpy()
        d["method"] = name
        for scope, sub in [("selection_6289", d[d.fold_id != 0]), ("all5_7842", d)]:
            if scope == "all5_7842" and name.startswith("D"):
                continue
            assert len(sub) == (6289 if scope == "selection_6289" else 7842)
            records.append(
                dict(
                    method=name,
                    scope=scope,
                    **score(sub),
                    source_prediction_path=sub.source_prediction_path.iloc[0],
                )
            )
        methods[name] = d
    testrows = pd.DataFrame(
        lines(OLD / "HISTORICAL_TEST/targetfree_inference_rows.jsonl")
    )
    labelpath = OLD / (
        "closeout_v2/sol_review/replay_geo_repair_v1/corrected_scored_predictions.jsonl"
    )
    labels = pd.DataFrame(lines(labelpath))
    labels = labels[labels.version == "V2"]
    assert labels.groupby("observation_id").target_vnd.nunique().eq(1).all()
    labels = labels[["observation_id", "target_vnd"]].drop_duplicates()
    prediction_path = OUT / "test_targetfree_predictions.csv"
    test = pd.read_csv(prediction_path).merge(
        labels, on="observation_id", validate="many_to_one"
    )
    test = test.rename(columns={"target_vnd": "target_total_vnd"})
    test["target_ppsqm_vnd"] = test.target_total_vnd / test.area_m2
    for family, d in test.groupby("model_family"):
        assert len(d) == 1229
        records.append(
            dict(
                method="U1" if family == FAMILY else family,
                scope="test_1229",
                **score(d),
                source_prediction_path=str(prediction_path),
            )
        )
    result = pd.DataFrame(records)
    save_csv("metrics_by_scope_and_unit.csv", result)
    selected = result[result.method.isin(["U1", "LightGBM", "XGBoost", "CatBoost"])]
    save_csv("final_four_model_comparison.csv", selected)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    labels_vn = {"U1": "ExtraTrees", "reference": "Tham chiếu trung vị"}
    plots = []
    for ax, scope, title in [
        (axes[0], "selection_6289", "Đánh giá chéo · 6.289 quan sát"),
        (axes[1], "test_1229", "Tập test · 1.229 quan sát"),
    ]:
        sub = result[
            (result.scope == scope)
            & result.method.isin(["U1", "LightGBM", "XGBoost", "CatBoost", "reference"])
        ].sort_values("MAPE_percent", ascending=False)
        plots.append(sub)
        ax.barh(
            [labels_vn.get(v, v) for v in sub.method],
            sub.MAPE_percent,
            color=["#e58a33" if v == "U1" else "#2479a8" for v in sub.method],
        )
        ax.set_title(title, fontsize=19)
        ax.set_xlabel("MAPE (%)", fontsize=15)
        ax.tick_params(labelsize=13)
        ax.set_xlim(0, sub.MAPE_percent.max() * 1.2)
        for j, r in enumerate(sub.itertuples()):
            ax.text(
                r.MAPE_percent + 0.1,
                j,
                f"{r.MAPE_percent:.2f}%",
                va="center",
                fontsize=13,
            )
    fig.suptitle("So sánh mô hình dự báo đơn giá", fontsize=23)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ["png", "svg"]:
        fig.savefig(DIRECTORY / f"four_models_comparison.{ext}", dpi=160)
    plt.close(fig)
    save_csv("four_models_plot.csv", pd.concat(plots, ignore_index=True))
    # Compare recomputed figures with the frozen publications, not with rounded text.
    existing = pd.read_csv(OUT / "oof_metrics.csv")
    for r in existing.itertuples():
        method = "U1" if r.model_family == FAMILY else r.model_family
        scope = "selection_6289" if r.scope.startswith("confirmation") else "all5_7842"
        row = result[(result.method == method) & (result.scope == scope)].iloc[0]
        for metric in ["MAPE_percent", "MAE_VND", "RMSE_VND_per_m2"]:
            assert np.isclose(row[metric], getattr(r, metric), rtol=1e-12)
    existing = pd.read_csv(OUT / "test_metrics.csv")
    for r in existing.itertuples():
        method = "U1" if r.model_family == FAMILY else r.model_family
        row = result[(result.method == method) & (result.scope == "test_1229")].iloc[0]
        assert np.isclose(row.MAPE_percent, r.MAPE_percent, rtol=1e-12)
    return methods, test[test.model_family == FAMILY].copy(), train, testrows


def paired(methods):
    ids = methods["U1"].loc[lambda d: d.fold_id != 0, "observation_id"].tolist()
    candidates = {k: d.set_index("observation_id").loc[ids] for k, d in methods.items()}
    pairs = [
        ("old_total", "U0"),
        ("U0", "U1"),
        ("old_total", "U1"),
        ("U1", "U3"),
        ("U0", "D1_source_only"),
        ("U0", "D2_ratios_only"),
        ("D1_source_only", "U1"),
        ("D2_ratios_only", "U1"),
    ]
    intervals, comparisons, perrow = [], [], []
    for baseline, candidate in pairs:
        a, b = candidates[baseline], candidates[candidate]
        assert (a.target_total_vnd == b.target_total_vnd).all()
        y = a.target_total_vnd.to_numpy()
        ape_a = abs(a.prediction_total_vnd.to_numpy() / y - 1) * 100
        ape_b = abs(b.prediction_total_vnd.to_numpy() / y - 1) * 100
        delta = ape_a - ape_b
        rows = pd.DataFrame(
            dict(
                observation_id=ids,
                fold_id=a.fold_id.to_numpy(),
                cluster=a.property_cluster_id.to_numpy(),
                baseline=baseline,
                candidate=candidate,
                baseline_APE=ape_a,
                candidate_APE=ape_b,
                improvement_pp=delta,
                result=np.where(
                    delta > 1e-10, "win", np.where(delta < -1e-10, "loss", "tie")
                ),
            )
        )
        perrow.append(rows)
        for fold, sub in [("all", rows), *rows.groupby("fold_id")]:
            comparisons.append(
                dict(
                    baseline=baseline,
                    candidate=candidate,
                    fold_id=fold,
                    N=len(sub),
                    MAPE_improvement_pp=sub.improvement_pp.mean(),
                    wins=(sub.result == "win").sum(),
                    losses=(sub.result == "loss").sum(),
                    ties=(sub.result == "tie").sum(),
                )
            )
        table = rows.groupby("cluster").agg(
            total=("improvement_pp", "sum"), N=("cluster", "size")
        )
        sums, counts = table.total.to_numpy(), table.N.to_numpy()
        rng = np.random.default_rng(42)
        boot = []
        for _ in range(20):
            draw = rng.integers(0, len(table), size=(100, len(table)))
            boot.extend(sums[draw].sum(axis=1) / counts[draw].sum(axis=1))
        intervals.append(
            dict(
                baseline=baseline,
                candidate=candidate,
                N=len(rows),
                clusters=len(table),
                improvement_pp=delta.mean(),
                CI_low_pp=np.quantile(boot, 0.025),
                CI_high_pp=np.quantile(boot, 0.975),
                replicates=2000,
                seed=42,
                sign="positive = candidate lower MAPE",
                scope="selection_6289; post-selection diagnostic",
                limits="fixed predictions; no refitting or spatial-block uncertainty",
            )
        )
    save_csv("paired_comparisons.csv", pd.DataFrame(comparisons))
    save_csv("paired_cluster_intervals.csv", pd.DataFrame(intervals))
    save_csv("paired_row_outcomes.csv", pd.concat(perrow, ignore_index=True))
    folds = []
    for name, frame in candidates.items():
        for fold, sub in frame.groupby("fold_id"):
            folds.append(dict(method=name, fold_id=fold, **score(sub)))
    save_csv("metrics_by_fold.csv", pd.DataFrame(folds))


def query_context(train, testrows):
    c = contract()
    byid = train.set_index("observation_id")
    records = []

    def append(matrix, ids, fitids, scope, path, fold):
        digest = sha(path)
        testmeta = testrows.set_index("observation_id")
        projects = set(byid.loc[list(map(str, fitids)), "project_id"].dropna())
        for o, vector in zip(ids, matrix, strict=True):
            values = dict(zip(c.logical_order, vector, strict=True))
            raw = (
                byid.loc[str(o)] if scope == "selection_6289" else testmeta.loc[str(o)]
            )
            project = raw.project_id
            present = pd.notna(project) and str(project) not in {
                "",
                "UNKNOWN",
                "RARE_PROJECT",
                "None",
            }
            records.append(
                dict(
                    observation_id=str(o),
                    scope=scope,
                    fold_id=fold,
                    support_clusters=int(
                        np.rint(
                            np.expm1(float(values["reference_support_clusters_log1p"]))
                        )
                    ),
                    fallback=values["reference_fallback_level"],
                    project_status="missing_project"
                    if not present
                    else "seen_project"
                    if project in projects
                    else "unseen_project_with_id",
                    reference_ppsqm_vnd=float(
                        np.exp(float(values["reference_ppsqm_log"]))
                    ),
                    context_source_path=str(path),
                    context_source_sha256=digest,
                )
            )

    for fold in [1, 2, 3, 4]:
        path = (
            OLD
            / "fold_feature_cache_attempt_004/DEV_A"
            / f"fold_{fold}/fold_feature_matrices.npz"
        )
        z = np.load(path, allow_pickle=True)
        append(
            z["query_34"],
            z["query_observation_ids"],
            z["fit_observation_ids"],
            "selection_6289",
            path,
            fold,
        )
    path = (
        OLD
        / "closeout_v2/sol_review/replay_geo_repair_v1/report_dependents_corrected"
        / "corrected_historical_query_matrices.npz"
    )
    z = np.load(path, allow_pickle=True)
    frames = joblib.load(OUT / "final_input_matrices.joblib")
    cached = pd.DataFrame(
        z["matrix34"], index=z["observation_ids"], columns=c.logical_order
    )
    for col in ["reference_ppsqm_log", "reference_support_clusters_log1p"]:
        assert np.allclose(
            cached.loc[frames["test_ids"], col].astype(float),
            frames["test"][col].astype(float),
        )
    append(
        z["matrix34"], z["observation_ids"], train.observation_id, "test_1229", path, -1
    )
    return pd.DataFrame(records)


def errors(methods, test, train, testrows):
    context = query_context(train, testrows)
    cov = pd.read_csv(OUT / "dev_a_targetfree_covariates.csv")
    frames = joblib.load(OUT / "final_input_matrices.joblib")
    slices, tails, cases, enriched = [], [], [], []
    # Fixed descriptive boundaries before any subgroup scores are inspected.
    price_edges = train.asking_price_vnd.quantile([0, 0.2, 0.4, 0.6, 0.8, 1]).to_numpy(
        copy=True
    )
    price_edges[0], price_edges[-1] = -np.inf, np.inf
    write(
        DIRECTORY / "ERROR_ANALYSIS_RULES.json",
        dict(
            min_display_N=30,
            area_edges=[0, 40, 60, 80, 100, 130, 200, "inf"],
            small_area_groups=(
                "merge adjacent low to high until N>=30; "
                "trailing group joins previous; per scope"
            ),
            price_quantiles=(
                "train 7842 total asking-price quintiles; fixed edges apply to test"
            ),
            price_edges_internal_VND=price_edges[1:-1].tolist(),
            support_edges=[0, 5, 20, 50, 100, "inf"],
            support_note="descriptive bins only, no reference-engine changes",
            tail_cases=(
                "confirmation; union top5 APE and top5 total absolute error; "
                "de-duplicate clusters"
            ),
        ),
    )
    ledger = pd.read_csv(SOURCE / "attribute_room_change_ledger.csv")
    policy_path = ROOT / (
        "reports/avm/data_cleaning_v2_design_20261014/final_policy/"
        "data_cleaning_v2_all_rows.csv"
    )
    policy = pd.read_csv(policy_path).set_index("observation_id")
    assert policy.index.is_unique
    policy_hash = sha(policy_path)
    for scope, frame, meta in [
        ("selection_6289", methods["U1"].query("fold_id != 0"), train),
        ("test_1229", test, testrows),
    ]:
        d = frame.copy()
        if "area_m2" in d:
            d = d.drop(columns="area_m2")
        d = d.merge(
            meta[
                [
                    "observation_id",
                    "source_listing_id",
                    "property_cluster_id",
                    "city",
                    "district",
                    "project_id",
                    "area_m2",
                    "bedrooms",
                    "bathrooms",
                ]
            ].rename(
                columns={
                    "bedrooms": "bedrooms_original",
                    "bathrooms": "bathrooms_original",
                }
            ),
            on="observation_id",
            validate="one_to_one",
            suffixes=("_existing", ""),
        )
        d = d.merge(
            context[context.scope == scope].drop(columns=["scope", "fold_id"]),
            on="observation_id",
            validate="one_to_one",
        )
        if scope == "selection_6289":
            recovered = cov.set_index("observation_id")
        else:
            recovered = frames["test"].copy()
            recovered.index = frames["test_ids"]
        for col in ["bedrooms", "bathrooms"]:
            initial = pd.to_numeric(d[col + "_original"], errors="coerce")
            after = pd.to_numeric(
                recovered.loc[d.observation_id, col], errors="coerce"
            ).to_numpy()
            d[col + "_recovery"] = np.where(
                initial.notna(),
                "original_present",
                np.where(np.isfinite(after), "recovered", "still_missing"),
            )
        d["area_band"] = pd.cut(
            d.area_m2, [0, 40, 60, 80, 100, 130, 200, np.inf], right=False
        ).astype(str)
        d["price_quintile"] = pd.cut(
            d.target_total_vnd,
            price_edges,
            labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
            include_lowest=True,
        ).astype(str)
        d["support_band"] = pd.cut(
            d.support_clusters.clip(lower=0), [0, 5, 20, 50, 100, np.inf], right=False
        ).astype(str)
        d["APE_percent"] = abs(d.prediction_total_vnd / d.target_total_vnd - 1) * 100
        d["absolute_error_VND"] = abs(d.prediction_total_vnd - d.target_total_vnd)
        d["squared_error_VND2"] = (d.prediction_total_vnd - d.target_total_vnd) ** 2
        d["scope"] = scope
        enriched.append(d)
        for col in [
            "city",
            "area_band",
            "price_quintile",
            "support_band",
            "fallback",
            "bedrooms_recovery",
            "bathrooms_recovery",
            "project_status",
        ]:
            for group, sub in d.groupby(col, observed=True, dropna=False):
                slices.append(
                    dict(
                        scope=scope,
                        slice=col,
                        group=str(group),
                        main_eligible=len(sub) >= 30,
                        **score(sub),
                    )
                )
        area_groups = []
        pending = []
        for band in pd.cut(
            d.area_m2, [0, 40, 60, 80, 100, 130, 200, np.inf], right=False
        ).cat.categories:
            pending.append(str(band))
            if d.area_band.isin(pending).sum() >= 30:
                area_groups.append(pending)
                pending = []
        if pending:
            if area_groups:
                area_groups[-1].extend(pending)
            else:
                area_groups.append(pending)
        for group in area_groups:
            sub = d[d.area_band.isin(group)]
            slices.append(
                dict(
                    scope=scope,
                    slice="area_band_merged",
                    group=" + ".join(group),
                    main_eligible=len(sub) >= 30,
                    **score(sub),
                )
            )
        for ranking in ["APE_percent", "absolute_error_VND"]:
            ranked = d.sort_values([ranking, "observation_id"], ascending=[False, True])
            for fraction in [0.01, 0.05]:
                top = ranked.head(int(np.ceil(len(d) * fraction)))
                tails.append(
                    dict(
                        scope=scope,
                        ranking=ranking,
                        fraction=fraction,
                        N=len(d),
                        top_N=len(top),
                        absolute_error_share_percent=100
                        * top.absolute_error_VND.sum()
                        / d.absolute_error_VND.sum(),
                        squared_error_share_percent=100
                        * top.squared_error_VND2.sum()
                        / d.squared_error_VND2.sum(),
                    )
                )
        if scope == "selection_6289":
            chosen = (
                pd.concat(
                    [
                        d.sort_values([key, "observation_id"], ascending=[False, True])
                        .drop_duplicates("property_cluster_id")
                        .head(5)
                        for key in ["APE_percent", "absolute_error_VND"]
                    ]
                )
                .drop_duplicates("property_cluster_id")
                .head(10)
            )
            for r in chosen.to_dict("records"):
                evidence = ledger[ledger.observation_id == r["observation_id"]]
                snapshots = (
                    evidence[["snapshot_path", "snapshot_sha256"]]
                    .dropna()
                    .drop_duplicates()
                )
                verified = []
                for item in snapshots.itertuples():
                    path = ROOT / item.snapshot_path
                    verified.append(path.exists() and sha(path) == item.snapshot_sha256)
                r["ledger_rows"] = len(evidence)
                r["ledger_evidence"] = " | ".join(
                    sorted(evidence.evidence.dropna().astype(str).unique())
                )
                r["snapshot_paths"] = " | ".join(snapshots.snapshot_path.astype(str))
                r["snapshot_hashes_match"] = bool(verified) and all(verified)
                r["verified_scope"] = (
                    "existing attribute/room ledger only; no new price adjudication"
                )
                r["price_label_status"] = "NOT_RE_ADJUDICATED"
                if r["observation_id"] in policy.index:
                    decision = policy.loc[r["observation_id"]]
                    for field in [
                        "proposed_action",
                        "rule_ids",
                        "evidence_json",
                        "current_value_source",
                        "snapshot_sha256",
                    ]:
                        r["existing_cleaning_" + field] = decision[field]
                    r["existing_cleaning_path"] = str(policy_path)
                    r["existing_cleaning_sha256"] = policy_hash
                r["interpretation"] = (
                    "large error is not evidence of an incorrect asking-price label"
                )
                cases.append(r)
    save_csv("error_slices.csv", pd.DataFrame(slices))
    save_csv("tail_contribution.csv", pd.DataFrame(tails))
    save_csv("tail_case_notes.csv", pd.DataFrame(cases))
    save_csv("error_analysis_rows.csv", pd.concat(enriched, ignore_index=True))
    s = pd.DataFrame(slices)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    for ax, col, title in [
        (axes[0], "city", "Sai số theo tỉnh/thành"),
        (axes[1], "support_band", "Sai số theo số nhóm hỗ trợ tham chiếu"),
    ]:
        sub = s[
            (s.scope == "selection_6289") & (s.slice == col) & s.main_eligible
        ].copy()
        if col == "city":
            sub = sub.nlargest(8, "N").sort_values("N")
        else:
            order = [
                "[0.0, 5.0)",
                "[5.0, 20.0)",
                "[20.0, 50.0)",
                "[50.0, 100.0)",
                "[100.0, inf)",
            ]
            sub = sub.set_index("group").loc[order].reset_index()
        label_map = {
            "Hanoi": "Hà Nội",
            "Binh Duong": "Bình Dương",
            "Da Nang": "Đà Nẵng",
            "Ho Chi Minh City": "TP.HCM",
            "Hung Yen": "Hưng Yên",
            "Khanh Hoa": "Khánh Hòa",
            "Hai Phong": "Hải Phòng",
            "Ba Ria Vung Tau": "Bà Rịa–Vũng Tàu",
            "[0.0, 5.0)": "Dưới 5 nhóm",
            "[5.0, 20.0)": "5–19 nhóm",
            "[20.0, 50.0)": "20–49 nhóm",
            "[50.0, 100.0)": "50–99 nhóm",
            "[100.0, inf)": "Từ 100 nhóm",
        }
        ax.barh(
            [label_map.get(v, v) for v in sub.group], sub.MAPE_percent, color="#2479a8"
        )
        ax.set_title(title, fontsize=17)
        ax.set_xlabel("MAPE (%)", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.set_xlim(0, max(sub.MAPE_percent) * 1.45)
        for j, r in enumerate(sub.itertuples()):
            ax.text(
                r.MAPE_percent + 0.15,
                j,
                f"{r.MAPE_percent:.2f}% · n={r.N}",
                va="center",
                fontsize=11,
            )
    fig.suptitle("Sai số trên phần đánh giá chéo dùng chọn phương án", fontsize=21)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ["png", "svg"]:
        fig.savefig(DIRECTORY / f"error_market_support.{ext}", dpi=160)
    plt.close(fig)
    plot = pd.concat(
        [
            s[
                (s.scope == "selection_6289") & (s.slice == "city") & s.main_eligible
            ].nlargest(8, "N"),
            s[
                (s.scope == "selection_6289")
                & (s.slice == "support_band")
                & s.main_eligible
            ],
        ],
        ignore_index=True,
    )
    save_csv("error_market_support_plot.csv", plot)
    # Verify weighted province means equal overall MAPE for both populations.
    for scope, d in zip(["selection_6289", "test_1229"], enriched, strict=True):
        sub = s[(s.scope == scope) & (s.slice == "city")]
        assert sub.N.sum() == len(d)
        assert np.isclose(
            np.average(sub.MAPE_percent, weights=sub.N), d.APE_percent.mean()
        )


def main():
    DIRECTORY.mkdir(exist_ok=True)
    methods, test, train, testrows = all_predictions()
    paired(methods)
    errors(methods, test, train, testrows)
    write(
        DIRECTORY / "verification.json",
        dict(
            status="PASS",
            metrics_recomputed=True,
            weighted_city_totals_match=True,
            identical_pair_IDs=6289,
            context=(
                "OOF outer-query cache; test full-training donor query matrix "
                "verified against saved X"
            ),
            no_new_fits=True,
            no_test_driven_selection=True,
        ),
    )
    print("POST-FREEZE ANALYSIS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
