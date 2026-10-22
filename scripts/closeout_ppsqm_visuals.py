"""Post-freeze slide EDA and cached SHAP. No fit, no SHAP recomputation."""
# ruff: noqa: E501 -- Vietnamese report paragraphs and provenance paths.

from __future__ import annotations

import gc
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

from scripts.eda_ppsqm_feature_study import OLD, OUT, ROOT, SOURCE, train_frame
from scripts.run_apartment_pipeline_update import contract, lines, read, sha, write
from scripts.run_ppsqm_feature_models import inputs

DEST = ROOT / "reports/avm/ppsqm_feature_study/closeout_for_slides_20261019/visuals"
NAMES = dict(
    zip(
        contract().logical_order,
        [
            "Diện tích (log)",
            "Số phòng ngủ",
            "Số phòng tắm",
            "Số cụm căn trong dự án (log)",
            "Đơn giá tham chiếu (log)",
            "Số cụm hỗ trợ tham chiếu (log)",
            "Diện tích × giá tham chiếu (log)",
            "Khoảng cách trung tâm",
            "Khoảng cách đường lớn",
            "Khoảng cách sân bay",
            "Khoảng cách bờ biển",
            "Khoảng cách hồ",
            "Khoảng cách sông",
            "Mật độ POI 1 km",
            "Đa dạng POI 1 km",
            "Mật độ đường 1 km",
            "Công viên 1 km",
            "Trường học 1 km",
            "Bệnh viện 2 km",
            "TTTM 3 km",
            "Ga đô thị 2 km",
            "POI văn hóa 3 km",
            "Cờ thiếu quận/huyện",
            "Quận/huyện",
            "Tỉnh/thành",
            "Tầng căn",
            "Nội thất",
            "Pháp lý công bố",
            "Hướng nhà",
            "Hướng ban công",
            "Loại diện tích",
            "Dự án",
            "Tòa/tháp",
            "Cấp tham chiếu",
        ],
        strict=True,
    )
)
NAMES.update(
    dict(
        area_per_bedroom="Diện tích/phòng ngủ",
        bedrooms_per_100sqm="Phòng ngủ/100 m²",
        bathrooms_per_100sqm="Phòng tắm/100 m²",
        bathrooms_per_bedroom="Phòng tắm/phòng ngủ",
        studio_zero_observed="Cờ ghi nhận 0 phòng ngủ",
    )
)
FAMILIES = {
    "unit/structure": "Cấu trúc căn",
    "reference/project": "Dự án và tham chiếu",
    "unit/source_attributes": "Thuộc tính nguồn",
    "geography": "Địa bàn",
    "GEO/POI": "GEO và tiện ích",
}


def csv(name, frame):
    frame.to_csv(DEST / name, index=False, encoding="utf-8-sig")


def main():
    if DEST.exists() and "--refresh-own-output" not in sys.argv:
        raise FileExistsError(
            "Use a new destination; outputs may not overwrite old runs"
        )
    DEST.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 16,
            "axes.titlesize": 21,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 14,
        }
    )
    required = [
        "PROTOCOL_BEFORE_EDA_VI.md",
        "LITERATURE_AND_HYPOTHESES_VI.md",
        "EDA_FINDINGS_VI.md",
        "DISCOVERIES_AND_FEATURE_DECISIONS_VI.md",
        "FEATURE_SPEC_FROZEN.json",
        "MODEL_CONFIGURATION_FROZEN.json",
        "feature_inventory.csv",
        "feature_dimensions.csv",
        "feature_arm_comparison.csv",
        "target_change_comparison.csv",
        "oof_metrics.csv",
        "oof_fold_metrics.csv",
        "test_metrics.csv",
        "paired_improvement_intervals.csv",
        "reference_oof_predictions.csv",
        "test_targetfree_predictions.csv",
        "predictions_frozen_before_test_scoring.json",
        "confirmation_error_slices.csv",
        "shap_audit.json",
        "verification.json",
        "artifact_hashes.csv",
    ]
    # Read the documentation and manifests, not only a past prose summary.
    source_hashes = {}
    for rel in required:
        p = OUT / rel
        p.read_text(encoding="utf-8-sig")
        source_hashes[str(p.relative_to(ROOT))] = sha(p)
    for rel in ["DEV_A/development_rows.jsonl", "DEV_A/fold_assignments.jsonl"]:
        source_hashes[str((OLD / rel).relative_to(ROOT))] = sha(OLD / rel)
    source_hashes[
        str((SOURCE / "attribute_room_change_ledger.csv").relative_to(ROOT))
    ] = sha(SOURCE / "attribute_room_change_ledger.csv")
    write(DEST / "source_hashes.json", source_hashes)
    assets = []

    def save(
        name, table, question, population, n, units, axis, finding, appendix=False
    ):
        csv(name + ".csv", table)
        fig = plt.gcf()
        fig.set_size_inches(14.4, 8.1)
        fig.tight_layout(pad=1.7)
        for ext in ("png", "svg"):
            fig.savefig(DEST / f"{name}.{ext}", dpi=160)
        plt.close(fig)
        assets.append(
            dict(
                asset=name + ".png",
                svg=name + ".svg",
                question=question,
                population=population,
                observation_N=n,
                population_N=n,
                backing_rows=len(table),
                units=units,
                axis_limits=axis,
                finding=finding,
                appendix=appendix,
                plot_data=name + ".csv",
                plot_data_sha256=sha(DEST / (name + ".csv")),
                source_hash_manifest="source_hashes.json",
                source_hash_manifest_sha256=sha(DEST / "source_hashes.json"),
            )
        )

    df = train_frame()
    df["ppsqm_million"] = df.asking_price_vnd / df.area_m2 / 1e6
    csv("eda_population_all_train.csv", df)
    summary = (
        df[["area_m2", "ppsqm_million"]]
        .describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.95, 0.99])
        .T.reset_index()
    )
    csv("distribution_statistics.csv", summary)
    fig, ax = plt.subplots(1, 2)
    for a, f, label in zip(
        ax,
        ["area_m2", "ppsqm_million"],
        ["Diện tích (m²)", "Đơn giá (triệu đồng/m²)"],
        strict=True,
    ):
        x = np.sort(df[f].dropna())
        a.plot(x, np.arange(1, len(x) + 1) / len(x) * 100, lw=3, color="#167d9a")
        a.set_xscale("log")
        a.set_xlabel(label + " · thang log")
        a.set_ylabel("Tỷ lệ tích lũy (%)")
        a.set_ylim(0, 101)
        a.grid(alpha=0.2)
    fig.suptitle("Diện tích và đơn giá có đuôi dài", y=1.01)
    save(
        "01_distribution",
        df[["observation_id", "area_m2", "ppsqm_million"]],
        "Diện tích và đơn giá phân bố ra sao?",
        "Toàn train, mô tả sau chốt",
        len(df),
        "m²; triệu đồng/m²; %",
        "Log X, toàn bộ min–max; Y 0–101%",
        f"Trung vị diện tích {df.area_m2.median():.1f} m²; đơn giá {df.ppsqm_million.median():.2f} triệu/m²; không loại ngoại lệ.",
    )
    hn = df[df.city == "Hanoi"].copy()
    assert len(hn) > 0
    hn["area_group"] = pd.cut(
        hn.area_m2,
        [0, 45, 65, 85, 110, np.inf],
        labels=["≤45", "45–65", "65–85", "85–110", ">110"],
    )
    groups = [(str(k), v) for k, v in hn.groupby("area_group", observed=True)]
    fig, ax = plt.subplots()
    ax.boxplot(
        [v.ppsqm_million for _, v in groups],
        tick_labels=[f"{k}\nN={len(v)}" for k, v in groups],
        showfliers=False,
    )
    ax.set_xlabel("Nhóm diện tích (m²)")
    ax.set_ylabel("Đơn giá (triệu đồng/m²)")
    ax.set_title("Hà Nội: đơn giá khác nhau theo nhóm diện tích")
    area_stats = (
        hn.groupby("area_group", observed=True)
        .agg(
            N=("observation_id", "size"),
            median_ppsqm_million=("ppsqm_million", "median"),
            median_bedrooms=("bedrooms", "median"),
            q25_ppsqm=("ppsqm_million", lambda x: x.quantile(0.25)),
            q75_ppsqm=("ppsqm_million", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    csv("hanoi_area_band_summary.csv", area_stats)
    save(
        "02_hanoi_structure",
        hn[["observation_id", "area_group", "area_m2", "bedrooms", "ppsqm_million"]],
        "Trong Hà Nội, cơ cấu diện tích và đơn giá khác nhau ra sao?",
        "Train Hà Nội, sau chốt",
        len(hn),
        "m²; triệu đồng/m²",
        "Box 25–75%; whisker 1,5 IQR; ẩn điểm ngoại lệ, không loại khỏi bảng",
        "Chênh lệch mô tả, chưa điều chỉnh dự án/vị trí; tỷ lệ dùng chung diện tích không là premium độc lập.",
    )
    # Choose district by N, then projects by N; never choose by price separation.
    raw_path = (
        ROOT
        / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
    )
    raw = pd.DataFrame(read(raw_path)["records"])
    names = (
        raw.dropna(subset=["project_id", "project_name_raw"])
        .groupby("project_id")
        .project_name_raw.agg(lambda x: x.value_counts().index[0])
        .to_dict()
    )
    source_hashes[str(raw_path.relative_to(ROOT))] = sha(raw_path)
    valid = hn[hn.project_id.notna() & ~hn.project_id.isin(["UNKNOWN", "RARE_PROJECT"])]
    district = (
        valid.groupby("district")
        .size()
        .sort_values(ascending=False, kind="stable")
        .index[0]
    )
    local = valid[valid.district == district]
    counts = (
        local.groupby("project_id").size().sort_values(ascending=False, kind="stable")
    )
    chosen = counts[counts >= 20].head(5).index
    project = local[local.project_id.isin(chosen)].copy()
    project["project_name"] = project.project_id.map(names)
    assert project.project_name.notna().all(), "Project display name not verified"
    csv(
        "project_selection_by_count.csv",
        counts.rename("N")
        .reset_index()
        .assign(
            district=district,
            selected=lambda x: x.project_id.isin(chosen),
            project_name=lambda x: x.project_id.map(names),
        ),
    )
    fig, ax = plt.subplots()
    ax.boxplot(
        [project.loc[project.project_id == p, "ppsqm_million"] for p in chosen],
        orientation="horizontal",
        tick_labels=[f"{names[p]}\nN={counts[p]}" for p in chosen],
        showfliers=False,
    )
    ax.set_xlabel("Đơn giá (triệu đồng/m²)")
    ax.set_title(f"{district}: các dự án nhiều quan sát nhất")
    save(
        "03_within_district_projects",
        project[
            [
                "observation_id",
                "district",
                "project_id",
                "project_name",
                "area_m2",
                "ppsqm_million",
            ]
        ],
        "Đơn giá giữa dự án khác nhau đến đâu trong cùng địa bàn?",
        f"Train Hà Nội / {district}; top 5 dự án N≥20",
        len(project),
        "triệu đồng/m²",
        "Box 25–75%; whisker 1,5 IQR; ẩn điểm ngoại lệ",
        "Chọn quận theo N có mã dự án, dự án theo N; tên đối chiếu snapshot modeling_dataset, chưa điều chỉnh cơ cấu căn.",
    )
    assets[-1]["population_N"] = len(hn)
    assets[-1]["eligible_district_N"] = len(local)
    assets[-1]["group_N"] = len(chosen)
    geo = hn.dropna(subset=["distance_primary_center_m", "ppsqm_million"]).copy()
    geo["center_km"] = geo.distance_primary_center_m / 1000
    geo["distance_bin"] = pd.cut(
        geo.center_km, [0, 3, 6, 9, 12, 18, 30, 100], include_lowest=True
    )
    stat = (
        geo.groupby("distance_bin", observed=True)
        .agg(
            N=("observation_id", "size"),
            median_distance_km=("center_km", "median"),
            median_ppsqm_million=("ppsqm_million", "median"),
            q25=("ppsqm_million", lambda x: x.quantile(0.25)),
            q75=("ppsqm_million", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    csv("hanoi_geo_all_bins.csv", stat)
    display = stat[stat.N >= 30]
    fig, ax = plt.subplots()
    ax.errorbar(
        display.median_distance_km,
        display.median_ppsqm_million,
        yerr=[
            display.median_ppsqm_million - display.q25,
            display.q75 - display.median_ppsqm_million,
        ],
        fmt="o-",
        capsize=6,
        lw=2.5,
        color="#167d9a",
    )
    for r in display.itertuples():
        ax.annotate(
            f"N={r.N}",
            (r.median_distance_km, r.median_ppsqm_million),
            xytext=(4, 12),
            textcoords="offset points",
            fontsize=12,
        )
    ax.set_xlabel("Khoảng cách tới trung tâm (km)")
    ax.set_ylabel("Đơn giá (triệu đồng/m²)")
    ax.set_title("Hà Nội: đơn giá theo khoảng cách trung tâm")
    ax.grid(alpha=0.2)
    save(
        "04_hanoi_geo",
        display,
        "GEO có tín hiệu trong cùng thị trường không?",
        "Train Hà Nội có khoảng cách; chỉ vẽ bin N≥30",
        int(display.N.sum()),
        "km; triệu đồng/m²",
        "Điểm trung vị; thanh IQR; bin cố định 0/3/6/9/12/18/30/100km",
        "Quan hệ mô tả trong Hà Nội; không phải tác động nhân quả hoặc đã kiểm soát dự án/diện tích.",
    )
    assets[-1]["population_N"] = len(hn)
    assets[-1]["eligible_N"] = len(geo)
    frames = joblib.load(OUT / "final_input_matrices.joblib")
    inv = pd.read_csv(OUT / "feature_inventory.csv")
    inv["name_vi"] = inv.feature.map(NAMES)
    inv["family_vi"] = inv.group.map(FAMILIES)
    inv["active_or_constant"] = np.where(inv.nonconstant, "active", "constant")
    inv["source"] = np.where(
        inv.group.eq("reference/project"),
        "row identity or fit-only donor pool",
        np.where(
            inv.group.eq("GEO/POI"),
            "existing frozen OSM/GEO contract",
            "observation / normalized source ledger",
        ),
    )
    inv.loc[inv.feature.eq("project_id"), "fit_scope"] = (
        "row identity; vocabulary fit on outer-training"
    )
    inv.loc[inv.feature.eq("project_cluster_count_log1p"), "learned_from_targets"] = (
        False
    )
    inv.loc[
        inv.feature.eq("reference_support_clusters_log1p"), "learned_from_targets"
    ] = False
    inv["target_dependency_note"] = np.where(
        inv.feature.isin(["reference_ppsqm_log", "area_times_reference_price_log"]),
        "Uses donor prices only; training inner-group crossfit, query outer-fit donors",
        np.where(
            inv.feature.isin(
                ["reference_support_clusters_log1p", "reference_fallback_level"]
            ),
            "No numeric price aggregation; donor eligibility/fallback depends on priced donor pool",
            "No query target",
        ),
    )
    inv["formula"] = inv.apply(lambda r: formula(r.feature, r.formula), axis=1)
    inv["target_derived"] = inv.learned_from_targets
    csv("feature_inventory_final.csv", inv)
    families = (
        inv.groupby("family_vi")
        .agg(logical_fields=("feature", "size"), active_fields=("nonconstant", "sum"))
        .reset_index()
    )
    families["constant_fields"] = families.logical_fields - families.active_fields
    seal = read(OUT / "predictions_frozen_before_test_scoring.json")
    encoded = next(
        p["encoded_order"]
        for p in seal["pipelines"]
        if p["model_family"] == "ExtraTreesRegressor"
    )
    full_mapping = []
    for name in encoded:
        tail = str(name).split("__")[-1].removeprefix("missingindicator_")
        match = next(
            f
            for f in sorted(inv.feature, key=len, reverse=True)
            if tail == f or tail.startswith(f + "_")
        )
        full_mapping.append(
            dict(
                encoded=name,
                logical=match,
                name_vi=NAMES[match],
                family=inv.set_index("feature").loc[match, "family_vi"],
            )
        )
    families["encoded_columns_full_fit"] = families.family_vi.map(
        pd.DataFrame(full_mapping).family.value_counts()
    )
    assert families.encoded_columns_full_fit.sum() == 669
    csv("encoded_mapping_full_fit.csv", pd.DataFrame(full_mapping))
    csv("feature_groups_for_slide.csv", families)
    # Raw-source availability and model-locked constants must remain separate.
    ledger = pd.read_csv(SOURCE / "attribute_room_change_ledger.csv")
    missing = []
    for population, key, idkey, oldrel in [
        ("Train", "train", "train_ids", "DEV_A/development_rows.jsonl"),
        (
            "Tập test",
            "test",
            "test_ids",
            "HISTORICAL_TEST/targetfree_inference_rows.jsonl",
        ),
    ]:
        baseline = (
            pd.DataFrame(lines(OLD / oldrel))
            .set_index("observation_id")
            .loc[frames[idkey]]
        )
        modelin = frames[key]
        for f in [
            "bedrooms",
            "bathrooms",
            "listing_furniture",
            "listing_house_orientation",
            "listing_balcony_orientation",
            "area_basis",
            "listing_floor",
            "listing_building_tower",
            "listing_legal_status_claim",
        ]:
            orig = (
                baseline[f]
                if f in baseline
                else pd.Series(np.nan, index=baseline.index)
            )
            raw_value_present = int(observed(orig).sum())
            # Raw unnormalized text is not the frozen U0 model input.
            before = (
                int((~observed(orig)).sum())
                if f in ["bedrooms", "bathrooms"]
                else len(baseline)
            )
            records = ledger[
                (ledger.population.eq("DEV_A" if key == "train" else "HISTORICAL_TEST"))
                & ledger.field.eq(f)
            ]
            after = int((~observed(modelin[f])).sum())
            constant = f in [
                "listing_floor",
                "listing_building_tower",
                "listing_legal_status_claim",
            ]
            missing.append(
                dict(
                    population=population,
                    field=f,
                    name_vi=NAMES[f],
                    N=len(baseline),
                    original_missing=before,
                    original_missing_scope="frozen U0 model input, before recovery",
                    raw_unvalidated_value_present_N=raw_value_present,
                    reliable_source_candidates=len(records),
                    model_recovered=max(0, before - after),
                    missing_before_imputer=after,
                    normalized_source_available_N=(len(baseline) - after)
                    if f in ["bedrooms", "bathrooms"]
                    else len(records),
                    model_status="locked constant; not exploited"
                    if constant
                    else "active",
                    missing_after_numeric_imputer=0
                    if f in ["bedrooms", "bathrooms"]
                    else None,
                    note="UNKNOWN is encoded category, not fabricated source observation"
                    if f not in ["bedrooms", "bathrooms"]
                    else "M0 median and missing mask fit on outer-training; imputation is not recovery",
                )
            )
    missing = pd.DataFrame(missing)
    assert (
        missing.original_missing - missing.model_recovered
        == missing.missing_before_imputer
    ).all()
    csv("missing_recovery.csv", missing)
    v = missing[(missing.population == "Train") & (missing.model_status == "active")]
    fig, ax = plt.subplots()
    ax.barh(
        v.name_vi,
        (v.N - v.original_missing) / v.N * 100,
        label="Đã có ban đầu",
        color="#167d9a",
    )
    ax.barh(
        v.name_vi,
        v.model_recovered / v.N * 100,
        left=(v.N - v.original_missing) / v.N * 100,
        label="Khôi phục từ nguồn",
        color="#f3a43b",
    )
    ax.barh(
        v.name_vi,
        v.missing_before_imputer / v.N * 100,
        left=(v.N - v.missing_before_imputer) / v.N * 100,
        label="Còn thiếu trước điền",
        color="#d7dde3",
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tỷ lệ quan sát (%)")
    ax.set_title("Thông tin khôi phục và phần còn thiếu trong train")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=12)
    save(
        "05_missing_recovery",
        v,
        "Thiếu thông tin ở đâu, khôi phục chắc chắn bao nhiêu?",
        "Train; các trường nguồn đang thay đổi trong mô hình",
        7842,
        "% quan sát",
        "X 0–100%; trước bước điền thiếu",
        "Tầng/pháp lý/tòa-tháp khóa hằng không nằm trong hình; availability nguồn riêng ở bảng.",
    )
    explain(inv, frames, df, save)
    for fold in range(5):
        path = OUT / f"shap/fold{fold}.npz"
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
    for r in read(DEST / "shap_cache_reuse_audit.json")["folds"]:
        path = (
            OUT
            / f"models/ExtraTreesRegressor__U1_rooms_attributes__fold{r['fold']}.joblib"
        )
        source_hashes[str(path.relative_to(ROOT))] = r["model_hash"]
    # Update source manifest before finalizing asset references.
    write(DEST / "source_hashes.json", source_hashes)
    for a in assets:
        a["source_hash_manifest_sha256"] = sha(DEST / "source_hashes.json")
    csv("asset_manifest.csv", pd.DataFrame(assets))
    write(
        DEST / "visuals_verification.json",
        dict(
            no_fit=True,
            no_SHAP_recomputation=True,
            train_N=len(df),
            hanoi_N=len(hn),
            logical_N=len(inv),
            active_N=int(inv.nonconstant.sum()),
            full_fit_encoded_N=669,
            images=len(assets),
            all_assets_exist=True,
        ),
    )


def observed(s):
    return s.notna() & ~s.astype(str).isin(["UNKNOWN", "None", "nan", ""])


def formula(f, default):
    if default != "existing frozen source/reference/GEO contract":
        return default
    if f in ["bedrooms", "bathrooms"]:
        return "Observed room count; fill only source-audited recovery, then fit-only M0 median"
    if f == "project_cluster_count_log1p":
        return "ln(1 + donor property-cluster count for project)"
    if f == "reference_support_clusters_log1p":
        return "ln(1 + eligible unique donor clusters at chosen fallback level)"
    if f == "reference_fallback_level":
        return "project / district / city / global chosen by frozen donor support thresholds"
    if f == "district_missing":
        return "1 if district absent else 0"
    if f.startswith("distance_"):
        return "Distance in meters from frozen GEO snapshot"
    if f == "poi_density_1km":
        return "OSM POI count / (pi * 1 km²), POI/km²"
    if f == "poi_diversity_1km":
        return "Normalized Shannon entropy of POI categories within 1 km, 0–1"
    if f == "road_density_1km":
        return "Major-road length in meters within 1 km / pi km², m/km²"
    if f.endswith(("_1km", "_2km", "_3km")):
        return "Frozen OSM count within indicated radius"
    if f in ["listing_floor", "listing_legal_status_claim", "listing_building_tower"]:
        return "UNKNOWN throughout final U1; retained schema column, not active information"
    return "Normalized row-level category from frozen contract; OHE vocabulary learned on fit rows"


def explain(inv, frames, df, save):
    c = contract()
    cov = pd.read_csv(OUT / "dev_a_targetfree_covariates.csv").set_index(
        "observation_id"
    )
    oof = pd.read_csv(
        OUT / "OOF_ExtraTreesRegressor__U1_rooms_attributes.csv"
    ).set_index("observation_id")
    logical = inv.feature.tolist()
    lookup = inv.set_index("feature")
    values = []
    raws = []
    records = []
    mapping = []
    audits = []
    for fold in range(5):
        z = np.load(OUT / f"shap/fold{fold}.npz", allow_pickle=True)
        assert list(z["logical_order"]) == logical
        path = (
            OUT / f"models/ExtraTreesRegressor__U1_rooms_attributes__fold{fold}.joblib"
        )
        digest = sha(path)
        assert str(z["pipeline_sha256"]) == digest
        p = joblib.load(path)
        pre = p.pipeline.named_steps["preprocessor"]
        for name in pre.get_feature_names_out():
            tail = str(name).split("__")[-1].removeprefix("missingindicator_")
            match = next(
                f
                for f in sorted(logical, key=len, reverse=True)
                if tail == f or tail.startswith(f + "_")
            )
            mapping.append(
                dict(
                    fold=fold,
                    encoded=name,
                    logical=match,
                    name_vi=NAMES[match],
                    family=lookup.loc[match, "family_vi"],
                )
            )
        baseline = float(
            np.mean(
                [
                    t.tree_.value[0].ravel()[0]
                    for t in p.pipeline.named_steps["regressor"].estimators_
                ]
            )
        )
        ids = list(map(str, z["observation_ids"]))
        frozen = np.load(
            OLD
            / f"fold_feature_cache_attempt_004/DEV_A/fold_{fold}/fold_feature_matrices.npz",
            allow_pickle=True,
        )
        positions = {str(k): i for i, k in enumerate(frozen["query_observation_ids"])}
        q = inputs(
            frozen["query_34"][[positions[i] for i in ids]],
            ids,
            c,
            "U1_rooms_attributes",
            cov,
        )
        pred = p.predict(q)
        additive = baseline + z["values"].sum(axis=1)
        err = float(np.max(abs(additive - np.log(pred))))
        assert err < 1e-7 and np.allclose(
            pred, oof.loc[ids, "prediction_ppsqm_vnd"], rtol=1e-12
        )
        audits.append(
            dict(
                fold=fold,
                N=len(ids),
                model_hash=digest,
                expected_value_log_ppsqm=baseline,
                max_additivity_error=err,
            )
        )
        values.extend(z["values"])
        raws.extend(z["raw"])
        for i, oid in enumerate(ids):
            r = q.iloc[i]
            records.append(
                dict(
                    observation_id=oid,
                    fold_id=fold,
                    model_hash=digest,
                    expected_value_log_ppsqm=baseline,
                    reference_ppsqm=float(np.exp(float(r.reference_ppsqm_log))),
                    support_clusters=float(
                        np.expm1(float(r.reference_support_clusters_log1p))
                    ),
                    fallback=r.reference_fallback_level,
                )
            )
        del p
        gc.collect()
    sv = np.asarray(values)
    raw = np.asarray(raws, dtype=object)
    sample = pd.DataFrame(records)
    csv("shap_sample_all1000.csv", sample)
    mask = sample.fold_id.ne(0).to_numpy()
    sv8 = sv[mask]
    raw8 = raw[mask]
    s8 = sample[mask].reset_index(drop=True)
    assert len(s8) == 800
    csv("shap_encoded_logical_family_mapping.csv", pd.DataFrame(mapping))
    rank = inv[["feature", "name_vi", "family_vi"]].copy()
    all_rank = rank.copy()
    all_rank["mean_abs_SHAP_log_ppsqm"] = abs(sv).mean(axis=0)
    csv(
        "shap_ranking_all1000.csv",
        all_rank.sort_values("mean_abs_SHAP_log_ppsqm", ascending=False),
    )
    rank["mean_abs_SHAP_log_ppsqm"] = abs(sv8).mean(axis=0)
    rank = rank.sort_values("mean_abs_SHAP_log_ppsqm", ascending=False)
    csv("shap_ranking_800.csv", rank)
    group = (
        rank.groupby("family_vi")
        .mean_abs_SHAP_log_ppsqm.sum()
        .sort_values(ascending=False)
        .rename("sum_mean_abs_log_ppsqm")
        .reset_index()
    )
    group["attribution_share_percent"] = (
        group.sum_mean_abs_log_ppsqm / group.sum_mean_abs_log_ppsqm.sum() * 100
    )
    csv("shap_group_attribution.csv", group)
    top = rank.head(10).iloc[::-1]
    fig, ax = plt.subplots()
    ax.barh(top.name_vi, top.mean_abs_SHAP_log_ppsqm, color="#167d9a")
    ax.set_xlabel("Trung bình |SHAP| · ln(đồng/m²)")
    ax.set_title("Thông tin nào đóng góp nhiều vào dự đoán đơn giá?")
    save(
        "06_shap_ranking",
        rank,
        "Các biến đóng góp dự đoán ra sao?",
        "800 OOF đã cache, fold 1–4, 200 dòng/fold",
        800,
        "ln(VND/m²)",
        "Top 10 mean absolute logical SHAP",
        f"Nhóm {group.iloc[0].family_vi} chiếm {group.iloc[0].attribution_share_percent:.2f}% tổng mean |SHAP|; không phải % giá hoặc tác động nhân quả.",
    )
    fig, ax = plt.subplots()
    rng = np.random.default_rng(42)
    points = []
    for pos, feature in enumerate(rank.feature.head(10)):
        j = logical.index(feature)
        v = sv8[:, j]
        y = pos + rng.uniform(-0.27, 0.27, len(v))
        color = (
            pd.to_numeric(pd.Series(raw8[:, j]), errors="coerce")
            .rank(pct=True)
            .to_numpy()
            if lookup.loc[feature, "type"] == "numeric"
            else np.full(len(v), np.nan)
        )
        valid = np.isfinite(color)
        if valid.any():
            ax.scatter(
                v[valid],
                y[valid],
                c=color[valid],
                cmap="coolwarm",
                vmin=0,
                vmax=1,
                s=12,
                alpha=0.6,
            )
        if (~valid).any():
            ax.scatter(v[~valid], y[~valid], color="gray", s=12, alpha=0.5)
        points.extend(
            dict(
                observation_id=oid,
                feature=feature,
                name_vi=NAMES[feature],
                SHAP_log_ppsqm=float(val),
                feature_value=raw8[i, j],
                color_percentile=float(color[i]),
                display_y=float(y[i]),
            )
            for i, (oid, val) in enumerate(zip(s8.observation_id, v, strict=True))
        )
    ax.set_yticks(range(10), rank.name_vi.head(10))
    ax.invert_yaxis()
    ax.axvline(0, lw=1, color="black")
    ax.set_xlabel("SHAP · ln(đồng/m²)")
    ax.set_title("SHAP đơn giá: hướng và độ phân tán đóng góp")
    fig.text(0.63, 0.015, "Xanh: giá trị thấp · Đỏ: cao · Xám: nhóm/thiếu", fontsize=11)
    save(
        "07_shap_beeswarm",
        pd.DataFrame(points),
        "Giá trị đầu vào đi cùng hướng SHAP nào?",
        "Cùng 800 OOF fold 1–4",
        800,
        "ln(VND/m²)",
        "Top 10; jitter seed42; màu thứ hạng giá trị số",
        "Biến tương quan chia attribution; SHAP thấp không chứng minh vô ích. Không dùng SHAP chọn lại biến.",
    )
    examples = s8.merge(
        oof.reset_index(), on=["observation_id", "fold_id"], validate="one_to_one"
    ).merge(df, on=["observation_id", "fold_id"], validate="one_to_one")
    examples["APE_percent"] = (
        abs(examples.prediction_ppsqm_vnd / examples.target_ppsqm_vnd - 1) * 100
    )
    median = float(examples.APE_percent.median())
    typical = (
        examples.assign(distance_to_median=abs(examples.APE_percent - median))
        .sort_values(["distance_to_median", "observation_id"])
        .iloc[0]
    )
    tail = examples.sort_values(
        ["APE_percent", "observation_id"], ascending=[False, True]
    ).iloc[0]
    selected = pd.DataFrame([typical, tail])
    selected["role"] = [
        "typical: closest APE to sample median; tie ID",
        "tail: highest APE in cached confirmation sample; tie ID",
    ]
    selected = selected.rename(
        columns={
            "target_ppsqm_vnd": "actual_ppsqm",
            "prediction_ppsqm_vnd": "predicted_ppsqm",
            "target_total_vnd": "actual_total",
            "prediction_total_vnd": "predicted_total",
        }
    )
    csv("prediction_examples.csv", selected)
    waterfalls = []
    for role, r in zip(["typical", "tail"], [typical, tail], strict=True):
        ix = int(s8.index[s8.observation_id.eq(r.observation_id)][0])
        v = sv8[ix]
        order = np.argsort(abs(v))[::-1]
        chosen = order[:8]
        other = float(v[order[8:]].sum())
        table = pd.DataFrame(
            [
                dict(
                    role=role,
                    observation_id=r.observation_id,
                    fold_id=int(r.fold_id),
                    model_hash=r.model_hash,
                    feature=f,
                    name_vi=NAMES[f],
                    SHAP_log_ppsqm=float(v[j]),
                    feature_value=raw8[ix, j],
                    baseline_log_ppsqm=r.expected_value_log_ppsqm,
                    predicted_log_ppsqm=float(np.log(r.prediction_ppsqm_vnd)),
                )
                for j, f in enumerate(logical)
            ]
        )
        csv(f"local_shap_{role}_all39.csv", table)
        waterfalls.extend(table.to_dict("records"))
        show = [*v[chosen], other]
        labels = [*[NAMES[logical[j]] for j in chosen], "Các biến còn lại"]
        starts = np.r_[
            r.expected_value_log_ppsqm,
            r.expected_value_log_ppsqm + np.cumsum(show)[:-1],
        ]
        fig, ax = plt.subplots()
        ax.barh(
            range(9),
            show,
            left=starts,
            color=["#dc6a55" if a > 0 else "#167d9a" for a in show],
        )
        ax.set_yticks(range(9), labels)
        ax.invert_yaxis()
        ax.axvline(r.expected_value_log_ppsqm, color="gray", ls="--")
        ax.set_xlabel("Cộng dồn trên ln(đồng/m²)")
        ax.margins(x=0.04)
        ax.set_title(
            "Giải thích một dự đoán"
            + (" điển hình" if role == "typical" else " sai số lớn")
            + f"\nGiá chào {r.target_ppsqm_vnd / 1e6:.2f} · Dự đoán {r.prediction_ppsqm_vnd / 1e6:.2f} triệu đồng/m²"
        )
        save(
            f"08_local_shap_{role}",
            table,
            "Một dự đoán được điều chỉnh từ baseline fold ra sao?",
            f"Một OOF từ sample cố định; fold {int(r.fold_id)}",
            1,
            "ln(VND/m²)",
            "Top8 + phần còn lại; baseline đúng fold",
            f"Quy tắc chọn: {selected.iloc[0 if role == 'typical' else 1].role}; APE={r.APE_percent:.3f}%; không thay đánh giá toàn tập.",
            appendix=role == "tail",
        )
    write(
        DEST / "shap_cache_reuse_audit.json",
        dict(
            unit="ln(VND/m²)",
            cached_rows=1000,
            main_rows=800,
            folds=audits,
            no_fit=True,
            no_SHAP_recomputation=True,
            group_definition="sum of per-logical-field mean absolute SHAP; not abs of summed group SHAP",
            example_rule="Typical closest APE to 800-sample median, tie ID; tail highest APE in same sample, tie ID",
        ),
    )


def finish_notes():
    """Check slide table consistency and write descriptions from saved outputs."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 14,
        }
    )
    # Explicit human-readable log ticks; reserve room for the two-panel title.
    dist = pd.read_csv(DEST / "01_distribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 8.1))
    for ax, field, label, ticks in zip(
        axes,
        ["area_m2", "ppsqm_million"],
        ["Diện tích (m²) · thang log", "Đơn giá (triệu đồng/m²) · thang log"],
        [[25, 50, 100, 200, 450], [10, 25, 50, 100, 250, 700]],
        strict=True,
    ):
        x = np.sort(dist[field])
        ax.plot(x, np.arange(1, len(x) + 1) / len(x) * 100, lw=3, color="#167d9a")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel(label)
        ax.set_ylabel("Tỷ lệ tích lũy (%)")
        ax.set_ylim(0, 101)
        ax.grid(alpha=0.2)
    fig.suptitle("Diện tích và đơn giá có đuôi dài", y=0.96, fontsize=21)
    fig.tight_layout(rect=(0, 0, 1, 0.93), pad=1.7)
    for ext in ["png", "svg"]:
        fig.savefig(DEST / f"01_distribution.{ext}", dpi=160)
    plt.close(fig)
    manifest = pd.read_csv(DEST / "asset_manifest.csv")
    population = pd.read_csv(DEST / "eda_population_all_train.csv")
    hanoi = population[population.city.eq("Hanoi")]
    for i, r in manifest.iterrows():
        data = pd.read_csv(DEST / r.plot_data)
        assert len(data) == r.backing_rows
        assert sha(DEST / r.plot_data) == r.plot_data_sha256
        assert (DEST / r.asset).exists() and (DEST / r.svg).exists()
        manifest.loc[i, "population_N"] = r.observation_N
        if r.asset == "04_hanoi_geo.png":
            manifest.loc[i, "population_N"] = len(hanoi)
            manifest.loc[i, "eligible_N"] = (
                hanoi.distance_primary_center_m.notna().sum()
            )
        if r.asset == "03_within_district_projects.png":
            manifest.loc[i, "population_N"] = len(hanoi)
            manifest.loc[i, "group_N"] = data.project_id.nunique()
    csv("asset_manifest.csv", manifest)
    groups = pd.read_csv(DEST / "feature_groups_for_slide.csv")
    assert groups.logical_fields.sum() == 39
    assert groups.active_fields.sum() == 36
    assert groups.encoded_columns_full_fit.sum() == 669
    missing = pd.read_csv(DEST / "missing_recovery.csv")
    assert (
        missing.original_missing - missing.model_recovered
        == missing.missing_before_imputer
    ).all()
    selected = pd.read_csv(DEST / "prediction_examples.csv")
    notes = """# Gợi ý đọc hình EDA và SHAP

Tất cả EDA mới ở đây là mô tả sau chốt, không dùng để sửa hoặc chọn lại mô hình.
Các hình PNG/SVG có cùng dữ liệu; CSV giữ độ chính xác gốc và đầy đủ quan sát.

## Bốn EDA chính (slide 9–12)

1. `01_distribution`: ECDF toàn train 7.842 dòng. Trung vị diện tích 66 m², đơn giá 55,339806 triệu đồng/m². P99 lần lượt 188,2242 m² và 218,029187 triệu đồng/m². Trục X log hiển thị toàn min–max; không xóa hay cắt ngoại lệ. Đây là toàn train, khác với con số discovery 1.553 dòng ở báo cáo trước.
2. `02_hanoi_structure`: 1.572 căn Hà Nội. Trung vị đơn giá theo nhóm ≤45/45–65/65–85/85–110/>110 m² lần lượt 71,93/71,43/77,61/86,11/105,96 triệu đồng/m². N tương ứng 90/283/471/384/344. Bảng `hanoi_area_band_summary.csv` bổ sung trung vị số phòng. Không coi đây là premium diện tích độc lập: nhóm dự án và vị trí vẫn khác nhau; target và tỷ lệ phòng có chung diện tích. Diện tích/phòng ngủ và phòng ngủ/100 m² nghịch đảo khi mẫu số hợp lệ.
3. `03_within_district_projects`: chọn quận có nhiều quan sát có mã dự án nhất tại Hà Nội, rồi tối đa 5 dự án nhiều quan sát nhất với N≥20. Kết quả là Nam Từ Liêm và 3 dự án, tổng 86 quan sát: The Sapphire–Vinhomes Smart City (34), Lumi Hanoi (32), Masteri West Heights (20). Trung vị đơn giá tương ứng 62,84/72,99/80,62 triệu đồng/m². Tên đối chiếu `project_name_raw` theo mã dự án trong snapshot modeling_dataset; không chọn theo chênh giá. Cơ cấu căn chưa được điều chỉnh.
4. `04_hanoi_geo`: Hà Nội có 1.480 dòng có khoảng cách; chỉ vẽ các bin N≥30, tổng 1.447 dòng. Các bin 3–6/6–9/9–12/12–18 km có trung vị đơn giá 98,875/85,840/68,889/71,574 triệu đồng/m², N=378/600/287/182. Thanh là IQR, không phải khoảng tin cậy. Bin còn lại vẫn giữ ở CSV. Quan hệ không hoàn toàn đơn điệu; chưa kiểm soát vị trí dự án hoặc diện tích, không suy nhân quả.

## Thiếu và khôi phục (slide 6)

`05_missing_recovery`: trước khôi phục là đầu vào mô hình U0 đã khóa, không phải tỷ lệ giá trị raw source. Số phòng ngủ thiếu 710 → khôi phục 170 → còn 540; phòng tắm 1.091 → 173 → 918, sau đó M0 điền median và thêm mask trong đúng phần học. Nội thất/hướng/loại diện tích được chuẩn hóa từ nguồn thành 3.884/2.363/2.471/263 giá trị; phần còn lại UNKNOWN.

Tầng, pháp lý và tòa/tháp là ba trường hằng trong U1. Không hiển thị chúng như nguồn thô thiếu 100%. Ledger có 1.438 tầng và 346 tòa/tháp chuẩn hóa trong train nhưng U1 không khai thác. Cột raw_unvalidated_value_present_N chỉ đếm giá trị thô hiện diện, chưa khẳng định đúng ngữ nghĩa hoặc tương đương nhãn chuẩn hóa. Bảng tách riêng dữ liệu nguồn, khôi phục vào X và bước điền thiếu. UNKNOWN không biến thành quan sát nguồn đã biết sau OHE.

## Đặc trưng và SHAP (slide 14, 19)

39 trường logic, 36 thay đổi, 669 cột mã hóa full-fit. Cột encoded theo fold có thể khác số lượng do vocabulary fit-only; mapping ghi từng fold. Các cột UNKNOWN hằng vẫn nằm trong schema nhưng không được gọi là thông tin đang khai thác. GEO mật độ POI là POI/km², mật độ đường là m/km², đa dạng POI là entropy Shannon chuẩn hóa 0–1.

SHAP chính lọc đúng 800 dòng fold 1–4 từ cache cũ, 200 dòng/fold; không lấy lại mẫu hoặc tính SHAP. Bảng 1.000 dòng gồm fold 0 nằm ở hồ sơ bổ sung. Ranking/beeswarm top 10 có tên tiếng Việt. Attribution nhóm tính tổng mean |SHAP| từng biến logic, sau khi cộng encoded vào logical. Nhóm dự án và tham chiếu chiếm 75,824033% tổng đại lượng này; GEO/tiện ích 9,301690%, địa bàn 9,201836%, cấu trúc căn 4,349278%, thuộc tính nguồn 1,323164%. Đây không là phần trăm giá hoặc quan hệ nhân quả. Đơn giá tham chiếu đứng đầu trong mẫu, tiếp theo biến log(diện tích × đơn giá tham chiếu); mô hình dùng mốc giá donor rồi điều chỉnh theo căn/địa bàn. Biến tương quan có thể chia attribution; không loại biến theo SHAP.

## Ví dụ (slide 20 và phụ lục)

Điển hình nghĩa là APE gần trung vị của mẫu 800 nhất, tie theo ID; không đại diện mặt bằng giá hoặc loại căn phổ biến. Trường hợp sai số lớn là APE cao nhất trong cùng mẫu cache, không phải cao nhất toàn 6.289 dòng. Không dùng các ví dụ thay cho đánh giá toàn tập hoặc kết luận nên mua.

`prediction_examples.csv` có ID/city/district/project, diện tích/phòng, thực tế/dự đoán đơn giá và tổng giá, giá tham chiếu, support/fallback, fold và model hash. `local_shap_*_all39.csv` giữ đủ 39 đóng góp. Waterfall top 8 + phần còn lại cộng trên ln(VND/m²), baseline lấy trung bình root value các cây của đúng model fold và kiểm lại bằng dự báo OOF; sai số cộng dồn dưới 1e-7. Không dùng baseline full-fit để giải thích fold khác.
"""
    for r in selected.itertuples():
        notes += f"\n- {r.role}: `{r.observation_id}`, {r.city}, {r.district}, {r.area_m2:g} m²; giá chào {r.actual_ppsqm / 1e6:.6f}, dự đoán {r.predicted_ppsqm / 1e6:.6f}, tham chiếu {r.reference_ppsqm / 1e6:.6f} triệu đồng/m²; APE {r.APE_percent:.6f}%; fold {r.fold_id}.\n"
    (DEST / "VISUAL_FINDINGS_AND_STORYBOARD.md").write_text(notes, encoding="utf-8")


if __name__ == "__main__":
    main()
    finish_notes()
