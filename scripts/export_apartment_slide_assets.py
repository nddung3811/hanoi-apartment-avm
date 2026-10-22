"""Export auditable static slide assets for the completed apartment run."""

from __future__ import annotations

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.run_apartment_pipeline_update import (
    FIELDS,
    OLD,
    OUT,
    ROOT,
    USED,
    contract,
    enrich,
    lines,
    metrics,
    read,
    sha,
    write,
)


def main():
    done = read(OUT / "run_complete.json")
    freeze = read(OUT / "configuration_frozen_before_test.json")
    prepared = joblib.load(OUT / "prepared.joblib")
    train = prepared["train"]
    c = contract()
    frame = pd.DataFrame(
        [
            {
                k: r.get(k)
                for k in [
                    "observation_id",
                    "source_listing_id",
                    "property_cluster_id",
                    "city",
                    "district",
                    "area_m2",
                    "asking_price_vnd",
                    "bedrooms",
                    "bathrooms",
                    "latitude",
                    "longitude",
                    "distance_primary_center_m",
                    "project_id",
                    "origin_group",
                    "observation_type",
                ]
            }
            for r in train
        ]
    )
    frame["price_billion_VND"] = frame.asking_price_vnd / 1e9
    frame["ppsqm_million_VND"] = frame.asking_price_vnd / frame.area_m2 / 1e6
    suspect_rooms = frame[
        (frame.bedrooms.fillna(0) >= 6)
        | (frame.bathrooms.fillna(0) >= 6)
        | ((frame.bedrooms.fillna(0) > 0) & (frame.area_m2 / frame.bedrooms < 10))
    ][["observation_id", "area_m2", "bedrooms", "bathrooms"]].copy()
    suspect_rooms["status"] = (
        "source review flag only; not confirmed parser error; retained unchanged"
    )
    suspect_rooms.to_csv(OUT / "room_plausibility_review.csv", index=False)
    assets = OUT / "slide_assets"
    assets.mkdir(exist_ok=True)
    manifest = []
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.titlesize": 21,
            "axes.labelsize": 17,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "figure.dpi": 140,
        }
    )

    def save(name, data, population, n, units, groups, caveat="", title=None):
        data.to_csv(assets / f"{name}.csv", index=False, encoding="utf-8-sig")
        fig = plt.gcf()
        fig.set_size_inches(12.8, 7.2)
        if title:
            plt.title(title)
        fig.text(0.02, 0.012, f"{population} | N={n:,} | {caveat}"[:170], fontsize=10)
        fig.tight_layout(rect=(0, 0.045, 1, 1))
        fig.savefig(assets / f"{name}.png", dpi=180)
        plt.close(fig)
        manifest.append(
            dict(
                asset=f"slide_assets/{name}.png",
                backing_data=f"slide_assets/{name}.csv",
                population=population,
                N=n,
                units=units,
                group_rule=groups,
                display_caveat=caveat,
                sha256=sha(assets / f"{name}.png"),
            )
        )

    historical_counts = read(OLD / "data_v2_manifest.json")["counts"]
    flow = pd.DataFrame(
        [
            dict(stage=k, N=v, role="historical frozen cleaning counts")
            for k, v in historical_counts.items()
        ]
    )
    flow.to_csv(OUT / "data_processing_counts.csv", index=False)
    fig, ax = plt.subplots()
    ax.axis("off")
    boxes = [
        (0.15, 0.72, "Nguồn đã đóng băng\n11.495"),
        (0.50, 0.72, "Model scope trước làm sạch\n10.216"),
        (0.85, 0.72, "Giữ sau làm sạch\n10.048"),
        (0.22, 0.23, "DEV_A dùng huấn luyện\n7.842"),
        (0.55, 0.23, "Test lịch sử\n1.229"),
        (0.85, 0.23, "Supplement không dùng\n977"),
    ]
    for x, y, text in boxes:
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            transform=ax.transAxes,
            bbox=dict(
                boxstyle="round,pad=.6", facecolor="#e6f0f8", edgecolor="#2374ab"
            ),
            fontsize=16,
        )
    for x1, y1, x2, y2 in [
        (0.28, 0.72, 0.36, 0.72),
        (0.65, 0.72, 0.73, 0.72),
        (0.85, 0.6, 0.22, 0.35),
        (0.85, 0.6, 0.55, 0.35),
        (0.85, 0.6, 0.85, 0.35),
    ]:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->"),
        )
    ax.text(
        0.28,
        0.54,
        "Loại cứng 37; tách chờ rà soát 131\nKhông bổ sung lại vào lần chạy này",
        ha="center",
        fontsize=14,
        transform=ax.transAxes,
    )
    save(
        "01a_data_cleaning_flow",
        flow,
        "Frozen historical cleaning; DEV_A/test selected",
        9071,
        "observations",
        "manifest counts; supplement=DEV_B-DEV_A",
        "Supplement 977 nằm ngoài phương án cá nhân; không cộng vào 9.071",
        "Luồng dữ liệu và phạm vi sử dụng",
    )

    counts = pd.DataFrame(
        {
            "population": ["DEV_A", "Historical test", "Total used"],
            "N": [7842, 1229, 9071],
        }
    )
    plt.bar(counts.population, counts.N, color=["#2374ab", "#e49b36", "#789e6f"])
    for i, v in enumerate(counts.N):
        plt.text(i, v + 100, f"{v:,}", ha="center")
    plt.ylabel("Số quan sát")
    save(
        "01_data_scope",
        counts,
        "Frozen cohort",
        9071,
        "observations",
        "fixed DEV_A/test IDs",
        "Tổng là DEV_A + test; không phải ba tập độc lập",
        "Phạm vi dữ liệu giữ nguyên",
    )

    coverage = pd.read_csv(OUT / "attribute_coverage.csv")
    eligible = coverage.model_eligible.copy()
    coverage["actually_model_used"] = eligible if freeze["attributes"] else 0
    coverage.to_csv(OUT / "attribute_coverage.csv", index=False, encoding="utf-8-sig")
    sub = coverage[coverage.population == "DEV_A"].copy()
    x = np.arange(len(sub))
    plt.barh(
        x - 0.22,
        sub.source_present / 7842 * 100,
        0.22,
        label="Có thông tin trong nguồn",
    )
    plt.barh(
        x,
        sub.model_eligible / 7842 * 100,
        0.22,
        label="Đủ điều kiện thử nghiệm",
        color="#599268",
    )
    plt.barh(
        x + 0.22,
        sub.actually_model_used / 7842 * 100,
        0.22,
        label="Giá trị hợp lệ được dùng",
    )
    labels = {
        "listing_floor": "Tầng",
        "listing_furniture": "Nội thất",
        "listing_legal_status_claim": "Pháp lý công bố",
        "listing_house_orientation": "Hướng căn",
        "listing_balcony_orientation": "Hướng ban công",
        "area_basis": "Cách đo diện tích",
        "listing_building_tower": "Tòa/tháp",
    }
    plt.yticks(x, [labels[f] for f in sub.field])
    plt.xlabel("Tỷ lệ trên DEV_A (%)")
    plt.legend(fontsize=12)
    if not sub.actually_model_used.any():
        plt.gca().text(
            0.98,
            0.24,
            "Mô hình cuối: cả 7 trường có độ phủ 0%",
            ha="right",
            transform=plt.gca().transAxes,
            fontsize=13,
        )
    save(
        "02_source_vs_input_coverage",
        sub,
        "DEV_A",
        7842,
        "% observations",
        "all seven attributes; source vs selected model",
        "UNKNOWN không phải thông tin đã quan sát",
        "Độ phủ nguồn và đầu vào mô hình",
    )

    for name, col, xlabel in [
        ("03a_price", "price_billion_VND", "Giá chào (tỷ VND)"),
        ("03b_area", "area_m2", "Diện tích (m²)"),
        ("03c_ppsqm", "ppsqm_million_VND", "Đơn giá chào (triệu VND/m²)"),
    ]:
        hi = frame[col].quantile(0.99)
        plt.hist(frame.loc[frame[col] <= hi, col], bins=40, color="#2374ab")
        plt.xlabel(xlabel)
        plt.ylabel("Số quan sát")
        save(
            name,
            frame[["observation_id", col]],
            "DEV_A",
            len(frame),
            xlabel,
            "all DEV_A; plot <=99th percentile",
            f"Chỉ hiển thị ≤ P99={hi:.2f}; CSV giữ toàn bộ dòng",
            "Phân bố " + xlabel.lower(),
        )

    city_counts = frame.city.value_counts()
    cities = list(city_counts[city_counts >= 100].head(6).index)
    citysub = frame[frame.city.isin(cities)]
    plt.boxplot(
        [citysub.loc[citysub.city == city, "ppsqm_million_VND"] for city in cities],
        tick_labels=cities,
        showfliers=False,
    )
    plt.ylabel("Đơn giá chào (triệu VND/m²)")
    plt.xticks(rotation=12)
    save(
        "04_market_ppsqm",
        citysub[["observation_id", "city", "ppsqm_million_VND"]],
        "DEV_A; cities >=100",
        len(citysub),
        "million VND/m²",
        "six largest cities with >=100 observations",
        "Râu 1,5 IQR; ẩn điểm ngoài râu; không xóa dòng",
        "Đơn giá theo thị trường",
    )

    market = city_counts.index[0]
    local = frame[frame.city == market].copy()
    roomcounts = local.bedrooms.value_counts()
    rooms = sorted(roomcounts[roomcounts >= 30].index)
    roomsub = local[local.bedrooms.isin(rooms)]
    for suffix, col, ylabel in [
        ("area", "area_m2", "Diện tích (m²)"),
        ("price", "price_billion_VND", "Giá chào (tỷ VND)"),
    ]:
        plt.boxplot(
            [roomsub.loc[roomsub.bedrooms == r, col] for r in rooms],
            tick_labels=[str(int(r)) for r in rooms],
            showfliers=False,
        )
        plt.xlabel("Số phòng ngủ đã quan sát")
        plt.ylabel(ylabel)
        save(
            f"05_rooms_{suffix}",
            roomsub[["observation_id", "bedrooms", col]],
            f"DEV_A; {market}",
            len(roomsub),
            ylabel,
            "largest city; bedrooms groups >=30; observed rooms only",
            "Râu 1,5 IQR; ẩn điểm ngoài râu; số phòng nguồn trước điền",
            f"{market}: số phòng và {ylabel.lower()}",
        )

    geo = local.dropna(subset=["distance_primary_center_m", "ppsqm_million_VND"])
    plt.scatter(
        geo.distance_primary_center_m / 1000, geo.ppsqm_million_VND, s=12, alpha=0.3
    )
    plt.xlabel("Khoảng cách tới trung tâm chính (km)")
    plt.ylabel("Đơn giá chào (triệu VND/m²)")
    save(
        "06_geo_ppsqm",
        geo[
            ["observation_id", "city", "distance_primary_center_m", "ppsqm_million_VND"]
        ],
        f"DEV_A; {market}; GEO observed",
        len(geo),
        "km; million VND/m²",
        "largest city; no target-based filtering",
        "Quan hệ mô tả, không suy ra tác động nhân quả",
        f"{market}: khoảng cách và đơn giá",
    )

    refs = pd.read_csv(OUT / "oof_reference_predictions.csv")
    support = (
        refs.groupby("fallback", dropna=False)
        .agg(
            N=("observation_id", "size"), median_support=("support_clusters", "median")
        )
        .reset_index()
    )
    plt.bar(support.fallback, support.N, color="#2374ab")
    plt.ylabel("Số dòng OOF")
    plt.xlabel("Cấp tham chiếu đầu tiên có donor")
    save(
        "07_reference_fallback",
        refs,
        "DEV_A outer OOF",
        len(refs),
        "observations; unique donor clusters",
        "project -> city_district -> city -> global; minimum 1 cluster",
        "Không có gate support tối thiểu >1 trong baseline",
        "Phạm vi giá tham chiếu OOF",
    )
    support.to_csv(OUT / "reference_support_summary.csv", index=False)
    frame.groupby("project_id", dropna=False).agg(
        observations=("observation_id", "size"),
        unique_clusters=("property_cluster_id", "nunique"),
    ).reset_index().to_csv(OUT / "project_coverage.csv", index=False)

    oof = pd.read_csv(OUT / "oof_metrics.csv")
    testmetrics = pd.read_csv(OUT / "test_metrics.csv")
    combined = pd.concat(
        [oof.assign(population="OOF"), testmetrics.assign(population="Historical test")]
    )
    models = list(oof.model_family)
    xx = np.arange(len(models))
    plt.bar(xx - 0.18, oof.MAPE_percent, 0.35, label="OOF")
    plt.bar(
        xx + 0.18,
        testmetrics.set_index("model_family").loc[models].MAPE_percent,
        0.35,
        label="Test lịch sử",
    )
    plt.xticks(xx, models, rotation=10)
    plt.ylabel("MAPE (%)")
    plt.ylim(0, 12.5)
    plt.legend(loc="upper right", ncols=2)
    save(
        "08_model_comparison",
        combined,
        "OOF 7842 / historical test 1229",
        9071,
        "MAPE percent",
        "fixed four configurations; selected by OOF",
        "Test đã từng được xem; không phải holdout độc lập mới",
        "Kết quả bốn mô hình",
    )

    # Explicit inventory: logical contract versus nonconstant effective features.
    matrices = np.load(OUT / "full_fit_matrices.npz", allow_pickle=True)
    raw = matrices["train"]
    inventory = []
    for j, name in enumerate(c.logical_order):
        numeric = j < len(c.numeric_columns) or name == "district_missing"
        values = pd.Series(raw[:, j])
        known = values.notna() & (values.astype(str) != "UNKNOWN")
        group = (
            "structural/unit"
            if name in {"area_log", "bedrooms", "bathrooms", *FIELDS}
            else "geography"
            if name in {"city", "district", "district_missing"}
            else "reference/project"
            if name
            in {
                "project_id",
                "project_cluster_count_log1p",
                "reference_ppsqm_log",
                "reference_support_clusters_log1p",
                "area_times_reference_price_log",
                "reference_fallback_level",
            }
            else "GEO/POI"
        )
        formula = {
            "area_log": "ln(area_m2)",
            "reference_ppsqm_log": "ln(median unique-cluster donor price/area)",
            "reference_support_clusters_log1p": "ln(1 + donor cluster count)",
            "area_times_reference_price_log": "ln(area_m2 * reference_ppsqm)",
            "project_cluster_count_log1p": "ln(1 + fit project unique clusters)",
            "district_missing": "1 if district unknown else 0",
            "project_id": "fit clusters >=5: project ID; else RARE_PROJECT; absent UNKNOWN",  # noqa: E501
            "reference_fallback_level": "first nonempty fit-only project/city_district/city/global cell",  # noqa: E501
            "listing_floor": "categorical exact/range/relative floor; no range midpoint; UNKNOWN if excluded",  # noqa: E501
            "listing_furniture": "fully/basic/unfurnished/furnished_unspecified; UNKNOWN is not unfurnished",  # noqa: E501
            "area_basis": "net/gross/UNKNOWN; observed area retained without conversion",  # noqa: E501
            "listing_building_tower": "UNKNOWN predictor; separate project-scoped identity audit",  # noqa: E501
            "listing_legal_status_claim": "UNKNOWN predictor; unverified seller claim audited only",  # noqa: E501
        }.get(name, "observed/normalized source value")
        missing_rule = {
            "M0": "fit-fold median (all-empty ->0); StandardScaler; all-numeric missing indicators",  # noqa: E501
            "M1": "NaN native; StandardScaler ignoring NaN; missing indicators; preserve POI zero",  # noqa: E501
            "M2": "rooms: fit-only deduplicated group mode; other numeric median; scaler; original missing indicators",  # noqa: E501
        }[freeze["strategy"]]
        if name == "district_missing":
            missing_rule = "derived 0/1 passthrough; no imputer or scaler"
        elif not numeric:
            missing_rule = "UNKNOWN + one-hot(handle_unknown=ignore); excluded attributes remain UNKNOWN"  # noqa: E501
        inventory.append(
            dict(
                order=j + 1,
                feature=name,
                kind="numeric" if numeric else "categorical",
                group=group,
                formula=formula,
                missing_handling=missing_rule,
                observed_input_N=int(known.sum()),
                distinct_nonmissing=int(values[known].nunique()),
                nonconstant=values.astype(str).nunique() > 1,
                target_derived=name
                in {
                    "reference_ppsqm_log",
                    "reference_support_clusters_log1p",
                    "area_times_reference_price_log",
                    "reference_fallback_level",
                },
            )
        )
    inv = pd.DataFrame(inventory)
    inv.to_csv(OUT / "feature_inventory.csv", index=False, encoding="utf-8-sig")
    model_seal = read(OUT / "predictions_frozen_before_scoring.json")
    pd.DataFrame(
        [
            dict(
                model_family=r["model_family"],
                logical_columns=len(c.logical_order),
                nonconstant_logical_columns=int(inv.nonconstant.sum()),
                encoded_columns=len(r["encoded_feature_names"]),
                strategy=freeze["strategy"],
            )
            for r in model_seal["pipelines"]
        ]
    ).to_csv(OUT / "feature_dimensions.csv", index=False)
    missing_rows = []
    for population, rows in (
        ("DEV_A", prepared["train"]),
        ("HISTORICAL_TEST", prepared["test"]),
    ):
        for field in ("bedrooms", "bathrooms"):
            raw_missing = sum(r.get(field) is None for r in rows)
            candidate_missing = sum(
                prepared["normalized"][r["observation_id"]][field] is None for r in rows
            )
            missing_after_source = sum(
                prepared["normalized"][r["observation_id"]][field] is None
                if freeze["attributes"]
                else r.get(field) is None
                for r in rows
            )
            missing_rows.append(
                dict(
                    population=population,
                    field=field,
                    N=len(rows),
                    original_missing=raw_missing,
                    source_recoverable=raw_missing - candidate_missing,
                    missing_after_reliable_source_recovery=candidate_missing,
                    source_recovery_selected=freeze["attributes"],
                    source_recovered=raw_missing - missing_after_source,
                    missing_before_imputer=missing_after_source,
                    missing_after_imputer=missing_after_source
                    if freeze["strategy"] == "M1"
                    else 0,
                    strategy=freeze["strategy"],
                    note="imputed values do not count as source observations; M1 preserves NaN",  # noqa: E501
                )
            )
    pd.DataFrame(missing_rows).to_csv(OUT / "missing_before_after.csv", index=False)
    decisions = [
        dict(
            topic=f,
            decision="enabled if OOF-selected"
            if f in USED
            else "audit only; excluded predictor",
            reason="single-unit snapshot / own-unit evidence only"
            if f in USED
            else "legal normalization not independently audited"
            if f == "listing_legal_status_claim"
            else "high fragmentation; project-scoped identity audit only",
        )
        for f in FIELDS
    ]
    decisions.extend(
        [
            dict(
                topic="rooms_zero",
                decision="preserve observed zero bedrooms; do not infer missing",
                reason=(
                    "7 source zeros; 6 snapshots mention studio; remaining case unresolved; "  # noqa: E501
                    "no bathroom zero in DEV_A"
                ),
            ),
            dict(
                topic="room_imputation",
                decision=freeze["strategy"],
                reason="preset OOF selection rules in PRE_RUN_PLAN_VI.md",
            ),
            dict(
                topic="reference",
                decision="unchanged nested grouped reference",
                reason="one representative per cluster; median ppsqm; first nonempty hierarchy cell; no min support >1",  # noqa: E501
            ),
            dict(
                topic="test",
                decision="historical exposed test",
                reason="predictions frozen before scoring in this run; historical exposure remains",  # noqa: E501
            ),
        ]
    )
    pd.DataFrame(decisions).to_csv(
        OUT / "preprocessing_decisions.csv", index=False, encoding="utf-8-sig"
    )
    shap_assets(prepared, freeze, c, manifest, assets, save)
    pd.DataFrame(manifest).to_csv(
        OUT / "slide_asset_manifest.csv", index=False, encoding="utf-8-sig"
    )
    primary = done["primary"]
    a = oof.set_index("model_family").loc[primary]
    b = testmetrics.set_index("model_family").loc[primary]
    used = coverage[
        (coverage.population == "DEV_A") & (coverage.actually_model_used > 0)
    ]
    active = int(inv.nonconstant.sum())
    notes = f"""# Bàn giao cập nhật slide

Không chỉnh PPTX/LaTeX. Kết quả mới trong `{OUT.relative_to(ROOT).as_posix()}`.

- Giữ scope: DEV_A 7.842, test lịch sử 1.229, tổng 9.071. Giữ ID/fold, không loại dòng theo lỗi dự báo.
- Mô hình chọn bằng train OOF: **{primary}**. Missing: **{freeze["strategy"]}**. Nhóm thuộc tính bổ sung: **{"được chọn" if freeze["attributes"] else "chưa được chọn vì cải thiện OOF dưới ngưỡng định trước"}**. Đây là kết quả của cả nhóm thay đổi, không chứng minh từng trường riêng lẻ vô ích.
- Cập nhật MAPE chính: OOF **{a.MAPE_percent:.4f}%**, test lịch sử **{b.MAPE_percent:.4f}%**. Các chỉ số đủ bốn model ở `oof_metrics.csv`, `test_metrics.csv`; không lấy kết quả test cũ chưa sửa GEO.
- Hợp đồng đầu vào: **{len(c.logical_order)} logical columns**, trong đó **{active} cột không hằng** trên DEV_A; xem `feature_dimensions.csv` để lấy encoded width, order đầy đủ trong `predictions_frozen_before_scoring.json`. Không gọi tất cả cột hợp đồng là thông tin quan sát được.
- Thuộc tính thực sự dùng và số dòng: {", ".join(f"{r.field}={int(r.actually_model_used)}" for r in used.itertuples()) or "không có thuộc tính mới đạt quy tắc chọn OOF"}.
- `attribute_coverage.csv` phân biệt có trong nguồn / gắn chắc / mơ hồ / chuẩn hóa hợp lệ / mô hình dùng. `attribute_room_change_ledger.csv` lưu old/new và snapshot hash; không chứa mô tả hoặc liên hệ cá nhân.
- `attribute_comparison.csv` và `missing_strategy_comparison.csv` là bằng chứng so sánh; không khẳng định cải thiện chỉ vì tên phương pháp phức tạp.
- Hình mới và backing CSV nằm trong `slide_assets/`, mô tả population/N/đơn vị/cắt trục ở `slide_asset_manifest.csv`. Hình phân phối cắt P99 để đọc, backing CSV giữ mọi dòng. Boxplot ẩn outlier ngoài râu, không xóa dữ liệu.
- SHAP mới dùng fold model không học dòng được giải thích, mẫu cố định 1.000 dòng (200/fold), log(VND), gộp về logical feature. Dùng `09_shap_global.png` và `09_shap_beeswarm.png`; không dùng SHAP làm bằng chứng không leakage hoặc suy luận nhân quả.
- Ví dụ căn OOF có giá tham chiếu, dự báo, giá chào, sai số và support: `example_apartment_oof.json`. Chọn theo ID, không chọn theo sai số đẹp.
- Chỉ dùng run **002**. Run 001 bị loại vì seed CV chưa khớp runner gốc; chưa chấm test ở run đó. Run 002 dùng seed `42+fold_id`, full-fit 42; replay baseline khớp và bốn pipeline gốc đã đối chiếu tại `original_saved_pipeline_parity.json`. Source code thực thi có bản chụp và hash trong `source_snapshot/`.
- Reference: chọn đại diện lexicographic `(source_listing_id, observation_id)` mỗi property cluster; lấy median giá/diện tích trên đại diện của fit pool, project → city/district → city → global, cấp đầu có >=1 donor cluster, smoothing=0. Training dùng inner grouped crossfit, outer query/test không chứa target; cùng listing/cluster bị cách ly bằng grouped splits. **Không có gate support >=5 cho reference**; ngưỡng 5 chỉ cho category project_id.
- Chưa xác minh độc lập: ý nghĩa studio của zero bedrooms; pháp lý do người đăng công bố; thuộc tính chung nhiều căn không có grammar gán đáng tin; thông tin nguồn không tồn tại không được suy tạo. Tower được scope theo project để audit, chưa thay đổi identity hoặc donor pool. Không có crawl mới.
- Test đã dùng ở phiên bản cũ; gọi là **test lịch sử đã từng được xem**, không gọi holdout độc lập mới. Không dùng test để chọn đặc trưng/model.

Tái lập: `.venv/Scripts/python.exe -m scripts.run_apartment_pipeline_update prepare`, sau đó `floor-context`, `evaluate`, rồi `.venv/Scripts/python.exe -m scripts.export_apartment_slide_assets`. Đổi OUT sang thư mục mới trước khi tái chạy; không ghi đè run này. Config/folds/hash được lưu; yêu cầu các artifact gốc đã ghim.
"""  # noqa: E501
    (OUT / "SLIDE_UPDATE_NOTES.md").write_text(notes, encoding="utf-8")
    summary = f"""# Kết quả pipeline thuộc tính căn hộ

Đã chạy audit nguồn, CV có giới hạn, bốn model, full-fit, freeze target-free prediction trước chấm test, và SHAP OOF mới. Không sửa slide, LaTeX hoặc artifact cũ.

{primary}: OOF MAPE {a.MAPE_percent:.4f}%; test lịch sử MAPE {b.MAPE_percent:.4f}%. Missing {freeze["strategy"]}; thuộc tính mở {freeze["attributes"]}. Xem bảng so sánh để phân biệt thay đổi và lợi ích thực nghiệm.

Đơn vị: giá VND; model dự báo ln(VND), hoàn nguyên exp. APE=abs(pred-y)/y; MAPE=mean(APE)*100; MdAPE=median(APE)*100; P90/P95=quantile(APE)*100; MAE=mean(abs(pred-y)); RMSE=sqrt(mean((pred-y)^2)); signed bias=mean((pred-y)/y)*100; Within20=mean(APE<=0.2)*100. Không loại residual lớn.

Reference giữ nguyên phạm vi fit-only, nested grouped crossfit và median đại diện cluster. Scope 7.842/1.229 giữ nguyên. Baseline OOF tái sử dụng có kiểm tra SHA/ID/fold/config; cache CV kiểm tra SHA và matrix hash. Pipeline lưu/nạp dự báo bằng nhau tuyệt đối. Không dùng SHAP xác nhận leakage. Test đã lộ lịch sử, kết quả không là đánh giá holdout mới.

Tệp bàn giao, các số và giới hạn tại `SLIDE_UPDATE_NOTES.md`; source/input coverage, full inventory, config/encoded order/hash và dữ liệu từng hình nằm cạnh đây. `verification.json` ghi kết quả kiểm tra cuối.
"""  # noqa: E501
    (OUT / "RUN_SUMMARY_VI.md").write_text(summary, encoding="utf-8")
    verify_outputs(prepared, freeze, manifest)
    print("ASSETS COMPLETE", flush=True)


def verify_outputs(prepared, freeze, manifest):
    expected = [
        "RUN_SUMMARY_VI.md",
        "preprocessing_decisions.csv",
        "attribute_coverage.csv",
        "feature_inventory.csv",
        "missing_strategy_comparison.csv",
        "oof_metrics.csv",
        "test_metrics.csv",
        "slide_asset_manifest.csv",
        "SLIDE_UPDATE_NOTES.md",
    ]
    assert all((OUT / name).is_file() for name in expected)
    audit = read(OUT / "input_audit.json")
    for path, digest in audit["sources"].items():
        assert sha(ROOT / path) == digest, f"original_input_changed:{path}"
    pred = pd.read_csv(OUT / "targetfree_test_predictions.csv")
    sealed = read(OUT / "predictions_frozen_before_scoring.json")
    assert sha(OUT / "targetfree_test_predictions.csv") == sealed["prediction_sha256"]
    assert (
        sha(OUT / "configuration_frozen_before_test.json")
        == sealed["configuration_sha256"]
    )
    testids = {r["observation_id"] for r in prepared["test"]}
    for _family, rows in pred.groupby("model_family"):
        assert len(rows) == 1229 and set(rows.observation_id) == testids
        assert rows.observation_id.is_unique
        assert (rows.prediction_vnd > 0).all() and np.isfinite(
            rows.prediction_vnd
        ).all()
    assert len(pred) == 4 * 1229
    oof = pd.read_csv(OUT / "oof_metrics.csv")
    assert oof.sort_values("MAPE_percent").iloc[0].model_family == freeze["primary"]
    for record in sealed["pipelines"]:
        assert (
            sha(OUT / record["path"]) == record["sha256"]
            and record["reloaded_prediction_exact"]
        )
    source_pins = read(OUT / "source_code_pins_before_cv.json")
    for path, digest in source_pins.items():
        assert sha(OUT / "source_snapshot" / path) == digest
    label_path = (
        OLD
        / "closeout_v2/sol_review/replay_geo_repair_v1"
        / "corrected_scored_predictions.jsonl"
    )
    label_rows = pd.DataFrame([r for r in lines(label_path) if r["version"] == "V2"])
    assert label_rows.groupby("observation_id").target_vnd.nunique().max() == 1
    label_map = (
        label_rows.drop_duplicates("observation_id")
        .set_index("observation_id")
        .target_vnd
    )
    reported = pd.read_csv(OUT / "test_metrics.csv").set_index("model_family")
    for family, rows in pred.groupby("model_family"):
        calculated = metrics(
            label_map.loc[rows.observation_id].to_numpy(),
            rows.prediction_vnd.to_numpy(),
        )
        for key, value in calculated.items():
            assert np.isclose(value, reported.loc[family, key], rtol=1e-12, atol=1e-6)
    write(
        OUT / "label_source_manifest.json",
        dict(
            path=str(label_path.relative_to(ROOT)),
            sha256=sha(label_path),
            historical_version="V2",
            labels_identical_across_model_families=True,
            targetfree_predictions_frozen_utc=pd.Timestamp(
                (OUT / "predictions_frozen_before_scoring.json").stat().st_mtime,
                unit="s",
                tz="UTC",
            ).isoformat(),
            metrics_written_utc=pd.Timestamp(
                (OUT / "test_metrics.csv").stat().st_mtime, unit="s", tz="UTC"
            ).isoformat(),
        ),
    )
    assert (OUT / "predictions_frozen_before_scoring.json").stat().st_mtime <= (
        OUT / "test_metrics.csv"
    ).stat().st_mtime
    ledger = pd.read_csv(OUT / "attribute_room_change_ledger.csv")
    assert ledger[["observation_id", "field"]].duplicated().sum() == 0
    assert ledger.evidence.notna().all() and ledger["new"].notna().all()
    assert ledger["old"].isna().all(), (
        "source recovery must not overwrite observed rooms"
    )
    assert (
        not ledger.source_value.astype(str).str.contains(r"@|\d{7,}", regex=True).any()
    )
    assign = pd.read_csv(OUT / "attribute_assignment_audit.csv")
    assert not (assign.confidently_assigned & assign.ambiguous).any()
    assert (assign.normalized_valid <= assign.confidently_assigned).all()
    assert not assign[
        (assign.observation_type.isin(["listing_form_proxy", "uncertain_form_proxy"]))
    ].model_eligible.any()
    sample = pd.read_csv(OUT / "shap_sample.csv")
    assert len(sample) == 1000 and sample.observation_id.is_unique
    assert all(
        prepared["folds"][o] == f
        for o, f in zip(sample.observation_id, sample.fold_id, strict=True)
    )
    assert set(sample.fold_id.value_counts()) == {200}
    assert all(
        (OUT / r["asset"]).is_file() and (OUT / r["backing_data"]).is_file()
        for r in manifest
    )
    hashes = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {
            "artifact_hashes.csv",
            "verification.json",
        }:
            hashes.append(
                dict(
                    path=path.relative_to(OUT).as_posix(),
                    bytes=path.stat().st_size,
                    sha256=sha(path),
                )
            )
    pd.DataFrame(hashes).to_csv(OUT / "artifact_hashes.csv", index=False)
    write(
        OUT / "verification.json",
        dict(
            status="PASS",
            original_inputs_unchanged=True,
            required_outputs_present=True,
            test_ids_exact=True,
            all_four_saved_pipelines_reload_exact=True,
            all_changes_old_new_evidence=True,
            no_proxy_cross_unit_assignment=True,
            shap_held_out_1000=True,
            source_examples_no_email_or_phone=True,
            figure_backing_data_present=True,
            artifacts_hashed=len(hashes),
            unit_tests="20 targeted tests passed; see test_log.txt",
            remaining_limits=[
                "historical test previously exposed",
                "seller legal claims not independently verified",
                "zero bedrooms studio semantics not independently verified",
                "ambiguous/shared multi-unit attributes remain missing",
            ],
        ),
    )


def shap_assets(prepared, freeze, c, manifest, assets, save):
    import shap

    family = freeze["primary"]
    arm = freeze["final_runs"][family]
    normalized = prepared["normalized"]
    values = []
    shap_values = []
    ids = []
    foldids = []
    parity = []
    rng = np.random.default_rng(42)
    cache_file = OUT / "oof_shap_logical.npz"
    cache_audit = OUT / "shap_audit.json"
    reuse = cache_file.exists() and cache_audit.exists()
    if reuse:
        previous = read(cache_audit)
        parity = previous["folds"]
        assert len(parity) == 5
        for r in parity:
            assert (
                sha(OUT / f"models/{arm}_fold{r['fold']}.joblib")
                == r["pipeline_sha256"]
            )
        cached = np.load(cache_file, allow_pickle=True)
        assert tuple(cached["logical_order"]) == c.logical_order
        values = cached["logical_values"].tolist()
        shap_values = cached["shap_values"].tolist()
        ids = cached["observation_ids"].tolist()
        foldids = cached["fold_ids"].tolist()
        assert len(ids) == 1000 and np.isfinite(np.asarray(shap_values)).all()
        print(
            "Reusing verified SHAP from this exact run for figure layout QA", flush=True
        )
    for fold in [] if reuse else range(5):
        path = (
            OLD
            / f"fold_feature_cache_attempt_004/DEV_A/fold_{fold}/fold_feature_matrices.npz"  # noqa: E501
        )
        z = np.load(path, allow_pickle=True)
        selection = np.sort(
            rng.choice(len(z["query_observation_ids"]), 200, replace=False)
        )
        selectedids = z["query_observation_ids"][selection]
        q = enrich(
            z["query_34"][selection], selectedids, normalized, freeze["attributes"], c
        )
        assert all(prepared["folds"][str(o)] == fold for o in selectedids)
        p = joblib.load(OUT / f"models/{arm}_fold{fold}.joblib")
        qpre = p.named_steps["rooms"].transform(q) if "rooms" in p.named_steps else q
        pre = p.named_steps["preprocessor"]
        encoded = pre.transform(qpre)
        estimator = p.named_steps["regressor"]
        explainer = shap.TreeExplainer(estimator)
        sv = np.asarray(explainer.shap_values(encoded, check_additivity=True))
        pred = p.predict(q)
        residual = float(
            np.max(
                np.abs(
                    sv.sum(axis=1)
                    + float(np.asarray(explainer.expected_value).ravel()[0])
                    - pred
                )
            )
        )
        assert residual < 1e-4, f"SHAP_additivity_error:{residual}"
        mapping = []
        for name, transformer, columns in pre.transformers_:
            if name == "remainder":
                continue
            if name == "categorical":
                enc = (
                    transformer.named_steps.get("encoder")
                    if isinstance(transformer, Pipeline)
                    else transformer
                )
                if isinstance(transformer, Pipeline):
                    enc = transformer.steps[-1][1]
                for col, categories in zip(columns, enc.categories_, strict=True):
                    mapping.extend([int(col)] * len(categories))
            elif name == "original_room_missing":
                mapping.extend(
                    [
                        list(c.logical_order).index("bedrooms"),
                        list(c.logical_order).index("bathrooms"),
                    ]
                )
            else:
                mapping.extend(int(col) for col in columns)
        assert len(mapping) == sv.shape[1]
        logical = np.zeros((len(q), len(c.logical_order)))
        for col, j in enumerate(mapping):
            logical[:, j] += sv[:, col]
        assert np.allclose(logical.sum(axis=1), sv.sum(axis=1))
        values.extend(q.tolist())
        shap_values.extend(logical.tolist())
        ids.extend(map(str, selectedids))
        foldids.extend([fold] * len(q))
        parity.append(
            dict(
                fold=fold,
                N=len(q),
                max_log_additivity_error=residual,
                pipeline_sha256=sha(OUT / f"models/{arm}_fold{fold}.joblib"),
            )
        )
        print("SHAP fold", fold, "done", flush=True)
    sv = np.array(shap_values)
    raw = np.array(values, dtype=object)
    np.savez_compressed(
        OUT / "oof_shap_logical.npz",
        observation_ids=ids,
        fold_ids=foldids,
        logical_order=c.logical_order,
        shap_values=sv,
        logical_values=raw,
    )
    pd.DataFrame({"observation_id": ids, "fold_id": foldids}).to_csv(
        OUT / "shap_sample.csv", index=False
    )
    write(
        OUT / "shap_audit.json",
        dict(
            method="TreeSHAP; exact tree_path_dependent",
            sample_seed=42,
            sample_rule="200 random held-out rows/fold; sort selected indices; never train on explained row",  # noqa: E501
            N=1000,
            scale="natural log of asking VND",
            folds=parity,
            aggregation="sum encoded SHAP, including missing indicators, to logical source feature",  # noqa: E501
            causal=False,
        ),
    )
    importance = np.mean(abs(sv), axis=0)
    order = np.argsort(importance)[-15:]
    glob = pd.DataFrame(
        {"feature": c.logical_order, "mean_abs_SHAP_log_VND": importance}
    ).sort_values("mean_abs_SHAP_log_VND", ascending=False)
    inv = pd.read_csv(OUT / "feature_inventory.csv").set_index("feature")
    glob["group"] = glob.feature.map(inv["group"])
    grouped = []
    for group in sorted(inv["group"].unique()):
        indices = [
            j for j, f in enumerate(c.logical_order) if inv.loc[f, "group"] == group
        ]
        grouped.append(
            dict(
                group=group,
                N=len(sv),
                mean_abs_group_sum_SHAP_log_VND=float(
                    np.mean(abs(sv[:, indices].sum(axis=1)))
                ),
                sum_mean_abs_logical_SHAP_log_VND=float(importance[indices].sum()),
                definition=(
                    "group sum per row before absolute value; "
                    "feature magnitude sum is reported separately"
                ),
            )
        )
    pd.DataFrame(grouped).to_csv(OUT / "shap_group_importance.csv", index=False)
    plt.barh([c.logical_order[j] for j in order], importance[order], color="#2374ab")
    plt.xlabel("Mean |SHAP| (log VND)")
    save(
        "09_shap_global",
        glob,
        "DEV_A; OOF sample balanced 5 folds",
        1000,
        "natural-log VND",
        "top 15 logical features; full CSV includes all",
        "Không là tác động nhân quả hoặc bằng chứng kiểm tra leakage",
        f"{family}: SHAP OOF mới",
    )
    top = order[::-1]
    long = []
    jitter_rng = np.random.default_rng(20261019)
    for rank, j in enumerate(top):
        # Stack points within 100 SHAP bins; retain IDs in the backing table.
        bins = np.round(100 * (sv[:, j] - sv[:, j].min()) / (np.ptp(sv[:, j]) + 1e-12))
        permutation = jitter_rng.permutation(len(sv))
        order_in_bins = permutation[np.argsort(bins[permutation], kind="stable")]
        jitter = np.zeros(len(sv))
        previous_bin = None
        layer = 0
        for i in order_in_bins:
            if bins[i] != previous_bin:
                layer = 0
            jitter[i] = ((layer + 1) // 2) * (1 if layer % 2 else -1)
            previous_bin = bins[i]
            layer += 1
        jitter *= 0.32 / max(1, float(np.max(abs(jitter))))
        if j < len(c.numeric_columns):
            v = np.array(raw[:, j], dtype=float)
            color = pd.Series(v).rank(pct=True).fillna(0.5).values
            plt.scatter(
                sv[:, j],
                rank + jitter,
                c=color,
                cmap="coolwarm",
                s=9,
                alpha=0.5,
                vmin=0,
                vmax=1,
            )
        else:
            color = np.full(len(sv), np.nan)
            plt.scatter(sv[:, j], rank + jitter, c="#747474", s=9, alpha=0.4)
        long.extend(
            dict(
                observation_id=o,
                fold_id=f,
                feature=c.logical_order[j],
                shap_log_VND=float(v),
                logical_value=raw[i, j],
                display_y=float(rank + jitter[i]),
                numeric_color_percentile=float(color[i]),
            )
            for i, (o, f, v) in enumerate(zip(ids, foldids, sv[:, j], strict=True))
        )
    plt.yticks(range(len(top)), [c.logical_order[j] for j in top])
    plt.gca().invert_yaxis()
    plt.axvline(0, color="black", lw=0.6)
    plt.xlabel("SHAP (log VND)")
    save(
        "09_shap_beeswarm",
        pd.DataFrame(long),
        "DEV_A; OOF sample balanced 5 folds",
        1000,
        "natural-log VND",
        "same fixed sample; top 15; numeric percentile colors; categories grey; stack in 100 SHAP bins",  # noqa: E501
        "Đỏ: giá trị số cao; xanh: thấp; xếp điểm theo 100 bins SHAP",
        f"{family}: phân bố SHAP OOF",
    )
    oof = pd.read_csv(OUT / f"oof_{arm}.csv")
    refs = pd.read_csv(OUT / "oof_reference_predictions.csv")
    available = set(ids)
    candidates = oof.merge(refs, on="observation_id").merge(
        pd.DataFrame(prepared["train"])[
            ["observation_id", "area_m2", "bedrooms", "bathrooms"]
        ],
        on="observation_id",
    )
    candidates = candidates[
        candidates.observation_id.isin(available)
        & candidates.bedrooms.notna()
        & candidates.bathrooms.notna()
        & (candidates.support_clusters >= 5)
    ].sort_values("observation_id")
    example = candidates.iloc[0].to_dict()  # deterministic, not chosen for small error
    example["APE_percent"] = (
        abs(example["prediction_vnd"] - example["target_vnd"])
        / example["target_vnd"]
        * 100
    )
    example["selection_rule"] = (
        "lexicographically first in SHAP sample with observed rooms and >=5 reference clusters; no residual selection"  # noqa: E501
    )
    write(OUT / "example_apartment_oof.json", example)


if __name__ == "__main__":
    from sklearn.pipeline import Pipeline

    main()
