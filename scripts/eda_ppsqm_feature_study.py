"""Discovery EDA before unit-price feature selection; no test labels accessed."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.run_apartment_pipeline_update import OLD, ROOT, lines, sha, write

SOURCE = ROOT / "reports/avm/apartment_pipeline_update/run_20261019_002"
OUT = ROOT / "reports/avm/ppsqm_feature_study/run_20261019_001"
ATTRS = [
    "listing_floor",
    "listing_furniture",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "area_basis",
]


def train_frame():
    rows = lines(OLD / "DEV_A/development_rows.jsonl")
    keep = [
        "observation_id",
        "source_listing_id",
        "property_cluster_id",
        "city",
        "district",
        "project_id",
        "observation_type",
        "origin_group",
        "source",
        "area_m2",
        "bedrooms",
        "bathrooms",
        "asking_price_vnd",
        "latitude",
        "longitude",
        "observed_at",
        "listing_posting_date",
        "project_num_floors",
        "distance_primary_center_m",
        "distance_major_road_m",
        "distance_lake_m",
        "distance_coast_m",
        "schools_1km",
        "malls_3km",
        "parks_1km",
        "hospitals_2km",
        "urban_rail_stations_2km",
        "poi_density_1km",
    ]
    df = pd.DataFrame([{k: r.get(k) for k in keep} for r in rows]).sort_values(
        "observation_id"
    )
    folds = {
        r["observation_id"]: r["fold_id"]
        for r in lines(OLD / "DEV_A/fold_assignments.jsonl")
    }
    assert (
        len(df) == 7842
        and df.observation_id.is_unique
        and set(folds) == set(df.observation_id)
    )
    df["fold_id"] = df.observation_id.map(folds)
    ledger = pd.read_csv(SOURCE / "attribute_room_change_ledger.csv")
    ledger = ledger[ledger.population == "DEV_A"]
    for f in ATTRS:
        df[f] = df.observation_id.map(
            ledger[ledger.field == f].set_index("observation_id")["new"]
        )
    for f in ["bedrooms", "bathrooms"]:
        df[f + "_original_missing"] = df[f].isna()
        corrections = df.observation_id.map(
            ledger[ledger.field == f].set_index("observation_id")["new"]
        )
        df[f] = df[f].fillna(pd.to_numeric(corrections, errors="coerce"))
    assignment = pd.read_csv(SOURCE / "attribute_assignment_audit.csv")
    types = (
        assignment[assignment.population == "DEV_A"]
        .drop_duplicates("observation_id")
        .set_index("observation_id")
        .observation_type
    )
    df["observation_type"] = df.observation_id.map(types).fillna("unknown")
    assert df.area_m2.gt(0).all() and df.asking_price_vnd.gt(0).all()
    return df.reset_index(drop=True)


def candidate_features(df):
    """Target-independent formulas only; EDA price columns are never inputs."""
    x = df.copy()
    x["area_log"] = np.log(x.area_m2)
    x["floor_exact"] = pd.to_numeric(
        x.listing_floor.astype(str).str.extract(r"^exact_(\d+)$", expand=False),
        errors="coerce",
    )
    positive_beds = x.bedrooms.where(x.bedrooms > 0)
    x["area_per_bedroom"] = x.area_m2 / positive_beds
    x["bedrooms_per_100sqm"] = x.bedrooms / x.area_m2 * 100
    x["bathrooms_per_100sqm"] = x.bathrooms / x.area_m2 * 100
    x["bathrooms_per_bedroom"] = x.bathrooms / positive_beds
    x["floor_per_100sqm"] = x.floor_exact / x.area_m2 * 100
    x["floor_x_log_area"] = x.floor_exact * x.area_log
    x["floor_x_log_center_distance"] = x.floor_exact * np.log1p(
        x.distance_primary_center_m
    )
    x["floor_x_log_lake_distance"] = x.floor_exact * np.log1p(x.distance_lake_m)
    x["studio_zero_observed"] = (x.bedrooms == 0).astype(float)
    x["area_band"] = pd.cut(
        x.area_m2, [0, 40, 60, 80, 100, 130, 200, np.inf], right=False
    ).astype(str)
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "FEATURE_SPEC_FROZEN.json").exists():
        raise FileExistsError(
            "Feature specification frozen; do not reopen discovery EDA"
        )
    (OUT / "eda").mkdir(exist_ok=True)
    plan = """# Phạm vi và tiêu chí hoàn thành

Giữ DEV_A 7.842/test lịch sử 1.229, ID/cluster/listing và folds cũ. Không đọc nhãn test trong EDA hoặc chọn đặc trưng. Không sửa PPTX/LaTeX/artifact cũ.

EDA có nhãn trước chọn biến chỉ dùng fold 0 (phần discovery cố định, không lựa fold theo điểm). Toàn DEV_A được phân tích không nhãn về coverage, phân bố đầu vào và identity. Không dùng giá toàn DEV_A, residual, giá/m² hay trung bình giá của chính dự án làm predictor. Hình target-aware discovery không được gọi là thống kê toàn DEV_A.

Sau tổng hợp EDA/paper mới đóng băng feature specification và số arms. So log(total price) gốc với log(price/m²) cùng X để tách tác dụng đổi target; sau đó thử nhóm thuộc tính/đặc trưng có căn cứ, không search tràn lan. So sánh xác nhận trên folds 1–4; fold 0 đã dùng discovery được báo riêng. OOF đủ 5 folds chỉ dùng đối chiếu và phải ghi rõ discovery exposure. Việc chọn model/arm theo CV vẫn có selection bias; test lịch sử đã từng xem không là kiểm định mới độc lập.

Scaler/imputer/encoding và mọi thống kê nhóm fit trong outer-training; reference của training crossfit bên trong, query bỏ target, loại cùng listing/cluster. Giữ seed 42+fold; full-fit42. Không dùng project global median price hay nhân nhãn vào feature. Floor range không thành midpoint, tầng tòa không thành tầng căn; ratio chia phòng 0 phải NaN. Tầng/m² chỉ là phép tương tác thử nghiệm, không diễn giải là đại lượng vật lý.

Hoàn thành khi có nhiều EDA và backing CSV, tổng hợp phát hiện–bằng chứng–giới hạn, feature decisions đóng băng trước CV, so sánh target/features, bốn model đơn giá, pipeline có đơn vị rõ, dự báo test đóng băng trước chấm, kiểm tra leakage/saved reload và hướng dẫn slide. Không hứa cải thiện điểm.
"""
    (OUT / "PROTOCOL_BEFORE_EDA_VI.md").write_text(plan, encoding="utf-8")
    df = candidate_features(train_frame())
    discovery = df[df.fold_id == 0].copy()
    for f in ("asking_price_vnd", "area_m2"):
        assert np.isfinite(df[f]).all()
    discovery["ppsqm_vnd"] = discovery.asking_price_vnd / discovery.area_m2
    discovery["price_billion"] = discovery.asking_price_vnd / 1e9
    discovery["ppsqm_million"] = discovery.ppsqm_vnd / 1e6
    discovery["log_ppsqm"] = np.log(discovery.ppsqm_vnd)
    # For descriptive confounding checks only; NEVER exported to model X.
    discovery["within_city_log_ppsqm"] = discovery.log_ppsqm - discovery.groupby(
        "city"
    ).log_ppsqm.transform("median")
    manifest = []
    findings = []
    plt.rcParams.update(
        {
            "font.size": 15,
            "axes.titlesize": 19,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
        }
    )

    def save(name, data, title, units, population="discovery fold0", caveat=""):
        data.to_csv(OUT / "eda" / f"{name}.csv", index=False, encoding="utf-8-sig")
        fig = plt.gcf()
        fig.set_size_inches(12.8, 7.2)
        plt.title(title)
        population_n = 7842 if population.startswith("DEV_A") else len(discovery)
        n = (
            data.observation_id.nunique()
            if "observation_id" in data
            else int(data.N.sum())
            if "N" in data
            else population_n
        )
        fig.text(
            0.02,
            0.012,
            f"{population} | N={n:,}; population={population_n:,} | {caveat}"[:185],
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(OUT / "eda" / f"{name}.png", dpi=160)
        plt.close(fig)
        manifest.append(
            dict(
                name=name,
                population=population,
                N=n,
                population_N=population_n,
                backing_rows=len(data),
                units=units,
                caveat=caveat,
                figure=f"eda/{name}.png",
                data=f"eda/{name}.csv",
            )
        )

    # 1. Full DEV_A target-free coverage and sampling composition.
    inspect_cols = [
        "area_m2",
        "bedrooms",
        "bathrooms",
        *ATTRS,
        "floor_exact",
        "project_id",
        "latitude",
        "longitude",
        "distance_primary_center_m",
    ]
    missing = df[inspect_cols].isna().mean().sort_values() * 100
    plt.barh(missing.index, missing.values)
    plt.xlabel("Thiếu sau khôi phục nguồn (%)")
    save(
        "01_missing",
        pd.DataFrame({"feature": missing.index, "missing_percent": missing.values}),
        "Độ phủ đầu vào — toàn DEV_A",
        "percent",
        "DEV_A target-free; denominator7842",
        "N ghi số biến; mẫu số mỗi biến=7.842",
    )
    counts = (
        df.groupby(["city", "observation_type"], dropna=False)
        .size()
        .unstack(fill_value=0)
    )
    counts.sum(axis=1).sort_values().tail(10).plot.barh()
    plt.xlabel("Số quan sát")
    save(
        "02_market_sampling",
        counts.reset_index(),
        "Phân bố mẫu theo địa bàn",
        "observations",
        "DEV_A target-free;7842",
        "Top10 thành phố theo N; CSV giữ mọi nhóm",
    )
    source_missing = df.groupby(["city", "observation_type"], dropna=False)[
        ["bedrooms_original_missing", "bathrooms_original_missing"]
    ].agg(["size", "mean"])
    source_missing.to_csv(OUT / "eda/room_missing_by_market_type.csv")
    # 2. Distributions on original and log scales; no outlier removal.
    qrows = []
    for col, label in [
        ("area_m2", "Diện tích (m²)"),
        ("price_billion", "Giá chào (tỷ VND)"),
        ("ppsqm_million", "Đơn giá (triệu VND/m²)"),
    ]:
        v = discovery[col]
        qrows.append(
            dict(
                feature=col,
                **{
                    f"q{q}": float(v.quantile(q))
                    for q in [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]
                },
            )
        )
        for log in [False, True]:
            vals = np.log(v) if log else v
            upper = vals.quantile(0.99)
            plt.hist(vals[vals <= upper], bins=35, color="#2374ab")
            plt.xlabel(("ln " if log else "") + label)
            plt.ylabel("Số quan sát")
            save(
                f"03_{col}_{'log' if log else 'raw'}",
                discovery[["observation_id", col]],
                "Phân bố " + label,
                label,
                caveat=f"Hiển thị ≤P99={upper:.3g}; CSV toàn bộ discovery",
            )
    pd.DataFrame(qrows).to_csv(OUT / "eda/quantiles.csv", index=False)
    # 3. Pairwise/conditional area, rooms, floor effects.
    for col, label in [
        ("area_m2", "Diện tích (m²)"),
        ("area_per_bedroom", "Diện tích/phòng ngủ (m²/phòng)"),
        ("bedrooms_per_100sqm", "Phòng ngủ/100m²"),
        ("bathrooms_per_100sqm", "Phòng tắm/100m²"),
        ("floor_exact", "Tầng căn chính xác"),
        ("floor_per_100sqm", "Tầng căn/100m² (tương tác thử)"),
    ]:
        sample = discovery[
            ["observation_id", col, "ppsqm_million", "within_city_log_ppsqm"]
        ].dropna()
        if len(sample) < 10:
            continue
        plt.scatter(sample[col], sample.ppsqm_million, s=16, alpha=0.4)
        plt.xlabel(label)
        plt.ylabel("Đơn giá (triệu VND/m²)")
        save(
            "04_" + col,
            sample,
            label + " và đơn giá",
            "mixed; source units in columns",
            caveat="Không cắt điểm; tương quan mô tả, không nhân quả",
        )
        findings.append(
            dict(
                feature=col,
                N=len(sample),
                spearman_ppsqm=sample[col].corr(
                    sample.ppsqm_million, method="spearman"
                ),
                spearman_city_centered=sample[col].corr(
                    sample.within_city_log_ppsqm, method="spearman"
                ),
            )
        )
    # 4. Correlation matrices and market-centred sensitivity.
    numeric = [
        "area_log",
        "bedrooms",
        "bathrooms",
        "area_per_bedroom",
        "bedrooms_per_100sqm",
        "bathrooms_per_100sqm",
        "floor_exact",
        "floor_per_100sqm",
        "distance_primary_center_m",
        "distance_lake_m",
        "schools_1km",
        "malls_3km",
        "log_ppsqm",
        "within_city_log_ppsqm",
    ]
    corr = discovery[numeric].corr(method="spearman")
    plt.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    plt.xticks(range(len(numeric)), numeric, rotation=90, fontsize=9)
    plt.yticks(range(len(numeric)), numeric, fontsize=10)
    plt.colorbar(label="Spearman rho")
    save(
        "05_spearman",
        corr.reset_index(),
        "Tương quan đơn biến và sau trừ median thành phố",
        "Spearman rho",
        caveat="Median giá chỉ dùng EDA; tuyệt đối không là predictor",
    )
    # 5. Market, rooms, floor categories and source attributes.
    for col, minn in [
        ("city", 30),
        ("area_band", 25),
        ("bedrooms", 25),
        ("bathrooms", 25),
        ("listing_floor", 15),
        ("listing_furniture", 20),
        ("listing_house_orientation", 20),
        ("listing_balcony_orientation", 20),
        ("area_basis", 15),
        ("observation_type", 20),
    ]:
        counts = discovery[col].value_counts()
        groups = list(counts[counts >= minn].head(10).index)
        if not groups:
            continue
        vals = [discovery.loc[discovery[col] == g, "ppsqm_million"] for g in groups]
        plt.boxplot(vals, tick_labels=[str(g) for g in groups], showfliers=False)
        plt.xticks(rotation=20)
        plt.ylabel("Đơn giá (triệu VND/m²)")
        sub = discovery[discovery[col].isin(groups)][
            ["observation_id", col, "ppsqm_million", "city", "area_m2"]
        ].copy()
        sub = sub.loc[:, ~sub.columns.duplicated()]
        save(
            "06_group_" + col,
            sub,
            "Đơn giá theo " + col,
            "million VND/m²",
            caveat=f"Nhóm N≥{minn}; top10 N; râu1.5IQR ẩn outlier, không xóa dữ liệu",
        )
    # 6. Within-market area bands, reducing between-city composition effects.
    markets = discovery.city.value_counts().head(3).index
    for i, market in enumerate(markets):
        sub = discovery[discovery.city == market]
        table = (
            sub.groupby("area_band", observed=True)
            .agg(
                N=("observation_id", "size"),
                median_ppsqm=("ppsqm_million", "median"),
                median_area=("area_m2", "median"),
            )
            .reset_index()
        )
        table = table[table.N >= 10].sort_values("median_area")
        plt.plot(table.median_area, table.median_ppsqm, "o-")
        plt.xlabel("Median diện tích trong nhóm (m²)")
        plt.ylabel("Median đơn giá (triệu VND/m²)")
        save(
            f"07_area_market_{i}",
            table,
            f"{market}: diện tích và đơn giá",
            "m²; million VND/m²",
            caveat="Nhóm diện tích cố định; N≥10; N footer là số nhóm",
        )
    # 7. Geography/amenities, with source-quality caveats.
    for col in [
        "distance_primary_center_m",
        "distance_lake_m",
        "distance_coast_m",
        "schools_1km",
        "malls_3km",
        "parks_1km",
    ]:
        sub = discovery[
            ["observation_id", "city", col, "ppsqm_million", "within_city_log_ppsqm"]
        ].dropna()
        plt.scatter(np.log1p(sub[col]), sub.ppsqm_million, s=14, alpha=0.35)
        plt.xlabel("ln(1 + " + col + ")")
        plt.ylabel("Đơn giá (triệu VND/m²)")
        save(
            "08_geo_" + col,
            sub,
            "GEO/tiện ích và đơn giá",
            "raw units in CSV; log1p on X",
            caveat="Gộp thị trường có confounding; xem bảng city-centred",
        )
        findings.append(
            dict(
                feature=col,
                N=len(sub),
                spearman_ppsqm=sub[col].corr(sub.ppsqm_million, method="spearman"),
                spearman_city_centered=sub[col].corr(
                    sub.within_city_log_ppsqm, method="spearman"
                ),
            )
        )
    sub = discovery[
        ["observation_id", "latitude", "longitude", "ppsqm_million"]
    ].dropna()
    if len(sub):
        color = np.log(sub.ppsqm_million)
        plt.scatter(
            sub.longitude, sub.latitude, c=color, cmap="viridis", s=16, alpha=0.6
        )
        plt.colorbar(label="ln(đơn giá triệu VND/m²)")
        plt.xlabel("Kinh độ")
        plt.ylabel("Vĩ độ")
        save(
            "09_geo_map",
            sub,
            "Phân bố địa lý và đơn giá",
            "degrees; million VND/m²",
            caveat="Điểm GEO nguồn hỗn hợp; không là đánh giá ngoại suy không gian",
        )
    # 8. Cluster deduplication sensitivity and missing-not-at-random diagnostics.
    reps = discovery.sort_values(
        ["source_listing_id", "observation_id"]
    ).drop_duplicates("property_cluster_id")
    sensitivity = pd.DataFrame(
        [
            dict(
                population="all discovery",
                N=len(discovery),
                median_ppsqm=discovery.ppsqm_million.median(),
            ),
            dict(
                population="one representative/cluster",
                N=len(reps),
                median_ppsqm=reps.ppsqm_million.median(),
            ),
        ]
    )
    sensitivity.to_csv(OUT / "eda/cluster_weight_sensitivity.csv", index=False)
    for col in ["bedrooms_original_missing", "bathrooms_original_missing"]:
        table = (
            discovery.groupby(col)
            .agg(
                N=("observation_id", "size"),
                median_ppsqm=("ppsqm_million", "median"),
                median_area=("area_m2", "median"),
            )
            .reset_index()
        )
        table.to_csv(OUT / "eda" / f"{col}_outcome.csv", index=False)
    # 9. Temporal coverage only; historical snapshots are not future observations.
    dates = pd.to_datetime(
        discovery.listing_posting_date,
        errors="coerce",
        utc=True,
        format="mixed",
        dayfirst=True,
    )
    temporal = discovery[["observation_id", "ppsqm_million"]].copy()
    temporal["month"] = dates.dt.strftime("%Y-%m")
    temporal = (
        temporal.dropna()
        .groupby("month")
        .agg(N=("observation_id", "size"), median_ppsqm=("ppsqm_million", "median"))
        .reset_index()
    )
    temporal.to_csv(OUT / "eda/temporal_coverage.csv", index=False)
    # 10. Fold identities and project overlap audit, without labels.
    audits = []
    for f in range(5):
        fit = df[df.fold_id != f]
        q = df[df.fold_id == f]
        listing = set(fit.source_listing_id) & set(q.source_listing_id)
        cluster = set(fit.property_cluster_id) & set(q.property_cluster_id)
        assert not listing and not cluster
        projects = set(fit.project_id.dropna())
        audits.append(
            dict(
                fold=f,
                fit_N=len(fit),
                query_N=len(q),
                listing_overlap=len(listing),
                cluster_overlap=len(cluster),
                query_project_seen_N=int(q.project_id.isin(projects).sum()),
                interpretation="within-market/property-disjoint; not project/spatial extrapolation",
            )
        )
    pd.DataFrame(audits).to_csv(
        OUT / "eda/fold_identity_and_project_audit.csv", index=False
    )
    pd.DataFrame(findings).to_csv(OUT / "eda/candidate_associations.csv", index=False)
    pd.DataFrame(manifest).to_csv(
        OUT / "eda_asset_manifest.csv", index=False, encoding="utf-8-sig"
    )
    coverage = pd.DataFrame(
        [
            dict(
                feature=f,
                DEV_A_observed=int(df[f].notna().sum()),
                discovery_observed=int(discovery[f].notna().sum()),
            )
            for f in inspect_cols
            + [
                "area_per_bedroom",
                "bedrooms_per_100sqm",
                "bathrooms_per_100sqm",
                "floor_per_100sqm",
                "floor_x_log_area",
            ]
        ]
    )
    coverage.to_csv(OUT / "eda/candidate_coverage.csv", index=False)
    # Do NOT persist hidden target values from folds1–4 in EDA frame.
    safe = df.drop(columns=["asking_price_vnd"])
    safe.to_csv(OUT / "dev_a_targetfree_covariates.csv", index=False)
    discovery.to_csv(OUT / "eda/discovery_rows.csv", index=False)
    write(
        OUT / "EDA_COMPLETE.json",
        dict(
            discovery_fold=0,
            discovery_N=len(discovery),
            confirmation_N=len(df) - len(discovery),
            DEV_A_N=len(df),
            target_aware_EDA_ids=sorted(discovery.observation_id),
            test_accessed=False,
            figure_count=len(manifest),
            source_hashes={
                str(p.relative_to(ROOT)): sha(p)
                for p in [
                    OLD / "DEV_A/development_rows.jsonl",
                    OLD / "DEV_A/fold_assignments.jsonl",
                    SOURCE / "attribute_room_change_ledger.csv",
                ]
            },
            caveat="Discovery selection separated from folds1–4; historical data/existing OOF have been inspected in prior work; not a fresh independent validation.",
        ),
    )
    report = f"""# Tổng hợp EDA discovery

Đã xuất {len(manifest)} hình và backing CSV, cộng các bảng missing/source/cluster/time/fold. Target-aware EDA chỉ gồm {len(discovery)} dòng fold0. Toàn bộ 7.842 DEV_A được dùng cho coverage/identity/đầu vào không nhãn. Folds1–4 gồm {len(df) - len(discovery)} dòng dành so sánh xác nhận; test không truy cập.

Đơn giá = asking_price_vnd / area_m2; log đơn giá là ln(VND/m²). Đây là giá chào, không phải giao dịch. MAPE tổng giá và đơn giá bằng nhau theo từng dòng nếu cùng area và pred_total=pred_ppsqm*area; MAE/RMSE khác đơn vị nên phải báo cả hai. Chuyển nhãn log(total) sang log(ppsqm) có thể thay quy tắc học, không tự làm sai số tốt hơn.

Quantiles: `eda/quantiles.csv`; liên hệ raw và city-centred: `candidate_associations.csv`; source coverage: `candidate_coverage.csv`. Median giá theo city chỉ là thao tác mô tả trong discovery, không được đưa vào feature. Categorical comparisons bị trộn thị trường/diện tích/source; không kết luận premium nhân quả.

Số tầng chính xác: {int(df.floor_exact.notna().sum())}/7.842, discovery {int(discovery.floor_exact.notna().sum())}. Floor range/relative vẫn categorical, không giả làm exact. Building floors chưa bảo đảm liên kết đúng tháp nên chưa dùng để tạo relative-floor. Ratio floor/area là tương tác thực nghiệm, cần ablation, không phải công thức định giá có sẵn.

Area/room ratios giữ NaN nếu phòng thiếu hoặc bedroom0 ở mẫu số; zero không tự đổi thành thiếu ở cột gốc. Chỉ khôi phục từ ledger bằng chứng của run002, không đọc số phòng từ giá. Đánh giá outlier và missing là chẩn đoán, không xóa dòng.

Grouped folds không chung listing/property cluster. Cùng project và vùng lân cận vẫn có thể xuất hiện ở hai phía: đó là bài toán nội suy thị trường, chưa chứng minh dự báo dự án/địa bàn mới. Timestamp coverage không cho phép gọi đây là kiểm định tương lai.

Chưa fit mô hình tại bước này. Bước kế tiếp đọc kết quả này cùng paper, ghi FEATURE_SPEC_FROZEN.json và quyết định thêm/bỏ từng biến trước CV.
"""
    (OUT / "EDA_FINDINGS_VI.md").write_text(report, encoding="utf-8")
    print(
        "EDA COMPLETE",
        len(manifest),
        "figures; discovery",
        len(discovery),
        "confirmation",
        len(df) - len(discovery),
        flush=True,
    )


if __name__ == "__main__":
    main()
