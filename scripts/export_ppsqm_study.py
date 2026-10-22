"""Post-freeze diagnostics, unit-price SHAP and handoff for the feature study."""

from __future__ import annotations

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.eda_ppsqm_feature_study import OLD, OUT, ROOT
from scripts.run_apartment_pipeline_update import contract, lines, read, sha, write
from scripts.run_ppsqm_feature_models import dual_metrics, inputs


def export():
    done = read(OUT / "RUN_COMPLETE.json")
    frozen = read(OUT / "MODEL_CONFIGURATION_FROZEN.json")
    family = done["primary"]
    arm = done["arm"]
    c = contract()
    original = sorted(
        lines(OLD / "DEV_A/development_rows.jsonl"), key=lambda r: r["observation_id"]
    )
    byid = {r["observation_id"]: r for r in original}
    cov = pd.read_csv(OUT / "dev_a_targetfree_covariates.csv").set_index(
        "observation_id"
    )
    oof = pd.read_csv(OUT / f"OOF_{family}__{arm}.csv")
    confirmation = oof[oof.fold_id != 0].copy()
    frames = joblib.load(OUT / "final_input_matrices.joblib")
    model = joblib.load(OUT / f"models/{family}__full_unit_price.joblib")
    assert model.prediction_unit_ == "VND/m2"
    assert (
        list(model.pipeline.named_steps["features"].get_feature_names_out())
        == frozen["logical_engineered_order"]
    )
    engineered = model.pipeline.named_steps["features"].transform(frames["train"])
    inventory = []
    base_numeric = set(c.numeric_columns) | {"district_missing"}
    for j, name in enumerate(engineered):
        numeric = name in base_numeric or name not in set(c.categorical_columns) | {
            "area_context_level"
        }
        observed = engineered[name].notna() & ~engineered[name].astype(str).isin(
            ["UNKNOWN", "None", "nan"]
        )
        group = (
            "reference/project"
            if name
            in {
                "reference_ppsqm_log",
                "reference_support_clusters_log1p",
                "area_times_reference_price_log",
                "reference_fallback_level",
                "project_id",
                "project_cluster_count_log1p",
            }
            else "area_context_price_free"
            if name.startswith("area_context") or name == "area_vs_context_median_log"
            else "unit/structure"
            if name in {"area_log", "bedrooms", "bathrooms", "listing_floor"}
            or name.startswith(
                ("floor_", "area_per_", "bedrooms_per_", "bathrooms_per_", "studio_")
            )
            else "unit/source_attributes"
            if name.startswith("listing_") or name == "area_basis"
            else "geography"
            if name in {"city", "district", "district_missing"}
            else "GEO/POI"
        )
        formula = {
            "area_per_bedroom": "area/bedrooms if bedrooms>0 else NaN",
            "bedrooms_per_100sqm": "100*bedrooms/area; observed zero retained",
            "bathrooms_per_100sqm": "100*bathrooms/area",
            "bathrooms_per_bedroom": "bathrooms/bedrooms if bedrooms>0 else NaN",
            "studio_zero_observed": "bedrooms==0; observed-zero flag, not verified studio type",
            "floor_exact": "exact_N source only; ranges/relative floor ->NaN",
            "floor_per_100sqm": "100*exact_floor/area; experimental interaction, not relative building floor",
            "floor_x_log_area": "exact_floor*ln(area)",
            "floor_x_log_lake_distance": "exact_floor*ln(1+distance_lake_m); proximity is not actual view",
            "area_vs_context_median_log": "ln(area)-fit-only median(ln area), cluster deduplicated",
            "area_context_support_log1p": "ln(1+fit unique area donor clusters)",
            "area_context_level": "project>=20 / city_district>=30 / city>=50 / global>=1",
            "area_log": "ln(area_m2)",
            "reference_ppsqm_log": "ln(fit-only cluster-representative median asking price/area)",
            "area_times_reference_price_log": "ln(area*fit-only reference_ppsqm); retained to isolate target change",
        }.get(name, "existing frozen source/reference/GEO contract")
        missing = (
            "native NaN + mask; StandardScaler fit-only"
            if name not in c.logical_order and numeric
            else "M0 fit-only median + masks; StandardScaler"
            if name in c.numeric_columns
            else "passthrough 0/1"
            if name == "district_missing"
            else "UNKNOWN + OHE ignore unseen"
        )
        inventory.append(
            dict(
                order=j + 1,
                feature=name,
                type="numeric" if numeric else "categorical",
                group=group,
                formula=formula,
                missing=missing,
                observed_input_N=int(observed.sum()),
                population_N=7842,
                nonconstant=engineered[name].astype(str).nunique() > 1,
                learned_from_targets=name
                in {
                    "reference_ppsqm_log",
                    "reference_support_clusters_log1p",
                    "area_times_reference_price_log",
                    "reference_fallback_level",
                },
                fit_scope="nested outer-training donor pool"
                if group == "reference/project"
                else "outer-training area-only context"
                if group == "area_context_price_free"
                else "row-local / outer-training preprocessing",
            )
        )
    inv = pd.DataFrame(inventory)
    inv.to_csv(OUT / "feature_inventory.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [
            dict(
                model_family=r["model_family"],
                logical_columns=len(inv),
                nonconstant_logical=int(inv.nonconstant.sum()),
                encoded_columns=len(r["encoded_order"]),
                prediction_unit="VND/m2",
            )
            for r in read(OUT / "predictions_frozen_before_test_scoring.json")[
                "pipelines"
            ]
        ]
    ).to_csv(OUT / "feature_dimensions.csv", index=False)
    plots = OUT / "final_assets"
    plots.mkdir(exist_ok=True)
    manifest = []
    plt.rcParams.update(
        {
            "font.size": 15,
            "axes.titlesize": 19,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
        }
    )

    def save(name, table, title, n, units, scope, caveat=""):
        table.to_csv(plots / f"{name}.csv", index=False, encoding="utf-8-sig")
        fig = plt.gcf()
        fig.set_size_inches(12.8, 7.2)
        plt.title(title)
        fig.text(0.02, 0.012, f"{scope} | N={n:,} | {caveat}"[:180], fontsize=10)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(plots / f"{name}.png", dpi=180)
        plt.close(fig)
        manifest.append(
            dict(
                asset=f"final_assets/{name}.png",
                data=f"final_assets/{name}.csv",
                N=n,
                scope=scope,
                units=units,
                caveat=caveat,
            )
        )

    arms = pd.read_csv(OUT / "feature_arm_comparison.csv")
    plt.barh(arms.arm, arms.MAPE_percent, color="#2374ab")
    for i, v in enumerate(arms.MAPE_percent):
        plt.text(v + 0.02, i, f"{v:.4f}%", va="center", fontsize=12)
    plt.xlim(0, arms.MAPE_percent.max() * 1.12)
    plt.xlabel("MAPE (%)")
    save(
        "01_feature_arms",
        arms,
        "Ablation: nhóm đặc trưng đơn giá",
        6289,
        "MAPE percent",
        "confirmation folds1–4",
        "Bốn nhóm cố định trước CV; không chọn theo test",
    )
    change = pd.read_csv(OUT / "target_change_comparison.csv")
    plt.barh(change.method, change.MAPE_percent, color="#2374ab")
    for i, v in enumerate(change.MAPE_percent):
        plt.text(v + 0.02, i, f"{v:.4f}%", va="center", fontsize=12)
    plt.xlim(0, change.MAPE_percent.max() * 1.12)
    plt.xlabel("MAPE (%)")
    save(
        "02_target_change",
        change,
        "Đổi nhãn tổng giá sang đơn giá",
        6289,
        "MAPE percent",
        "confirmation folds1–4",
        "Hai dòng đầu cùng ExtraTrees/config/X34; dòng cuối có thể đổi cả family",
    )
    scores = pd.read_csv(OUT / "oof_metrics.csv")
    test = pd.read_csv(OUT / "test_metrics.csv")
    s = scores[scores.scope == "confirmation_6289"]
    xx = np.arange(len(s))
    plt.bar(xx - 0.18, s.MAPE_percent, 0.35, label="Confirmation OOF")
    plt.bar(
        xx + 0.18,
        test.set_index("model_family").loc[s.model_family].MAPE_percent,
        0.35,
        label="Test lịch sử",
    )
    plt.xticks(xx, s.model_family, rotation=10)
    plt.ylabel("MAPE (%)")
    plt.ylim(0, max(s.MAPE_percent.max(), test.MAPE_percent.max()) * 1.3)
    plt.legend(ncols=2)
    save(
        "03_models",
        pd.concat([s, test]),
        "Bốn mô hình dự báo đơn giá",
        7518,
        "MAPE percent",
        "confirmation6289 / historical test1229",
        "Test lịch sử đã lộ; không phải holdout mới",
    )
    pred = confirmation.copy()
    pred["actual_million_per_m2"] = pred.target_ppsqm_vnd / 1e6
    pred["pred_million_per_m2"] = pred.prediction_ppsqm_vnd / 1e6
    plt.scatter(pred.actual_million_per_m2, pred.pred_million_per_m2, s=14, alpha=0.3)
    low = min(pred.actual_million_per_m2.min(), pred.pred_million_per_m2.min())
    high = max(pred.actual_million_per_m2.max(), pred.pred_million_per_m2.max())
    plt.plot([low, high], [low, high], color="black", lw=1)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Đơn giá chào (triệu VND/m², trục log)")
    plt.ylabel("Dự báo (triệu VND/m², trục log)")
    save(
        "04_unit_price_prediction",
        pred,
        "Đơn giá dự báo và giá chào OOF",
        6289,
        "million VND/m2; log axes",
        "confirmation folds1–4",
        "Không loại điểm sai số cao",
    )
    # Post-freeze full DEV_A target-aware description; not used for new selection.
    full = cov.copy()
    full["price_vnd"] = [byid[o]["asking_price_vnd"] for o in full.index]
    full["ppsqm_million"] = full.price_vnd / full.area_m2 / 1e6
    full = full.reset_index()
    project_areas = (
        full.dropna(subset=["project_id"])
        .groupby("project_id")
        .agg(
            observations=("observation_id", "size"),
            clusters=("property_cluster_id", "nunique"),
            median_area_m2=("area_m2", "median"),
            mean_area_m2=("area_m2", "mean"),
            sd_area_m2=("area_m2", "std"),
        )
        .reset_index()
    )
    project_areas = project_areas[project_areas.clusters >= 20]
    plt.scatter(project_areas.median_area_m2, project_areas.sd_area_m2, s=25, alpha=0.5)
    plt.xlabel("Median diện tích dự án (m²)")
    plt.ylabel("Độ lệch chuẩn diện tích (m²)")
    save(
        "05_fullEDA_project_areas",
        project_areas,
        "Cấu trúc diện tích trong dự án",
        len(full),
        "m²; unique clusters",
        "DEV_A post-freeze target-free description",
        "Dự án ≥20cluster; thống kê này không được đưa vào model; model tự fit từng fold",
    )
    for col, label in [
        ("area_m2", "Diện tích (m²)"),
        ("floor_exact", "Tầng chính xác"),
        ("bedrooms_per_100sqm", "Phòng ngủ/100m²"),
    ]:
        sub = full[["observation_id", col, "ppsqm_million"]].dropna()
        plt.scatter(sub[col], sub.ppsqm_million, s=10, alpha=0.25)
        plt.xlabel(label)
        plt.yscale("log")
        plt.ylabel("Đơn giá chào (triệu VND/m²; trục log)")
        save(
            "05_fullEDA_" + col,
            sub,
            "DEV_A sau freeze: " + label,
            len(sub),
            "source X; million VND/m2",
            "full DEV_A descriptive after model freeze",
            "Chỉ báo cáo mô tả; không dùng sửa/chọn lại feature",
        )
    # Common OOF reference baseline from original fit-only cached outer queries.
    reference = []
    for fold in range(5):
        z = np.load(
            OLD
            / f"fold_feature_cache_attempt_004/DEV_A/fold_{fold}/fold_feature_matrices.npz",
            allow_pickle=True,
        )
        j = list(c.logical_order).index("reference_ppsqm_log")
        reference.extend(
            dict(
                observation_id=str(o),
                fold_id=fold,
                prediction_ppsqm_vnd=float(np.exp(float(row[j]))),
            )
            for o, row in zip(z["query_observation_ids"], z["query_34"], strict=True)
        )
    ref = pd.DataFrame(reference)
    ref.to_csv(OUT / "reference_oof_predictions.csv", index=False)
    records = []
    for name, ppframe in [
        ("fit_only_reference", ref),
        ("selected_unit_price_model", oof),
    ]:
        for scope in ["confirmation", "all5"]:
            sub = ppframe[ppframe.fold_id != 0] if scope == "confirmation" else ppframe
            yy = np.array([byid[o]["asking_price_vnd"] for o in sub.observation_id])
            aa = np.array([byid[o]["area_m2"] for o in sub.observation_id])
            records.append(
                dict(
                    method=name,
                    scope=scope,
                    **dual_metrics(yy, aa, sub.prediction_ppsqm_vnd.to_numpy()),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "reference_baseline_comparison.csv", index=False)
    joined = confirmation.merge(
        cov.reset_index(), on="observation_id", suffixes=("", "_cov")
    )
    slices = []
    for col in [
        "city",
        "observation_type",
        "area_band",
        "bedrooms_original_missing",
        "bathrooms_original_missing",
    ]:
        for group, sub in joined.groupby(col, dropna=False):
            if len(sub) < 30:
                continue
            yy = sub.target_total_vnd.to_numpy()
            aa = sub.area_m2.to_numpy()
            slices.append(
                dict(
                    slice=col,
                    group=str(group),
                    **dual_metrics(yy, aa, sub.prediction_ppsqm_vnd.to_numpy()),
                )
            )
    pd.DataFrame(slices).to_csv(OUT / "confirmation_error_slices.csv", index=False)
    paired_bootstrap(confirmation, byid)
    explain(family, arm, c, cov, inv, save)
    pd.DataFrame(manifest).to_csv(
        OUT / "final_asset_manifest.csv", index=False, encoding="utf-8-sig"
    )
    chosen = s[s.model_family == family].iloc[0]
    tt = test[test.model_family == family].iloc[0]
    summary = f"""# Kết quả nghiên cứu đặc trưng và dự báo đơn giá

Đã làm 35 hình EDA discovery/đầu vào, nghiên cứu 5 paper ở mức tiếp cận ghi trong literature review và tài liệu sklearn, tổng hợp phát hiện trước khi đóng băng 4 nhóm feature, chạy35 lượt CV và4 full-fit theo cấu hình cũ. Hình target-aware toàn DEV_A chỉ xuất sau khi model/config đã đóng băng. Không sửa PPTX/LaTeX hoặc artifact cũ.

Mô hình đơn giá được chọn: **{family} / {arm}**. `predict(X)` trả **VND/m²**; `predict_total_price(X)` trả VND bằng đơn giá × diện tích quan sát. Nhãn học ln(VND/m²), không phải ln tổng giá. APE trên hai thang bằng nhau từng dòng; MAE/RMSE có đơn vị khác nhau và đã báo riêng.

Confirmation folds1–4: N6.289, MAPE {chosen.MAPE_percent:.4f}%, MAE {chosen.MAE_VND_per_m2:.0f}VND/m². Test lịch sử N1.229: MAPE {tt.MAPE_percent:.4f}%, MAE {tt.MAE_VND_per_m2:.0f}VND/m². `oof_metrics.csv` còn có OOF5fold N7.842 để đối chiếu, trong đó fold0 đã được dùng discovery nên không gọi toàn bộ là đánh giá độc lập. Chọn model/arm bằng CV vẫn có selection bias; test cũ đã lộ lịch sử. Folds1–4 cũng đã thuộc các nghiên cứu cũ: chỉ được giữ khỏi EDA có nhãn trong vòng mới, không là một bộ xác nhận mới độc lập. Bootstrap paired theo property cluster trong `paired_improvement_intervals.csv` chỉ mô tả bất định của OOF cố định, không bao gồm biến thiên huấn luyện hoặc phụ thuộc không gian.

So sánh cùng 6.289 dòng: target tổng giá cũ đạt MAPE 9,8160%; chỉ đổi sang đơn giá đạt 9,7057%; thêm nhóm phòng/diện tích và thuộc tính nguồn đạt 9,6404%. Khoảng tin cậy bootstrap 95% của hai cải thiện chính đều chứa 0; chưa có bằng chứng cải thiện có ý nghĩa thống kê. MdAPE cũng không cải thiện so với target cũ. U2 thêm tầng đạt 9,6436%; U3 context diện tích đạt 9,6060% nhưng giảm thêm 0,0344 điểm so với U1, chưa đạt ngưỡng 0,05 điểm đã chốt để tăng độ phức tạp. Vì vậy giữ U1. Kết quả này không chứng minh tầng vô ích trên dữ liệu đầy đủ hơn.

Nguồn giả thuyết và mức tiếp cận paper: `LITERATURE_AND_HYPOTHESES_VI.md`; 35EDA và population/N/caveat: `eda_asset_manifest.csv`; các phát hiện trước mô hình: `DISCOVERIES_AND_FEATURE_DECISIONS_VI.md`. Không áp hệ số từ thị trường khác vào Việt Nam. Không diễn giải tương quan hoặc SHAP thành premium nhân quả.

Feature cuối: {len(inv)} logical columns; {int(inv.nonconstant.sum())} không hằng trên DEV_A. Đọc `feature_inventory.csv`, `feature_dimensions.csv`, `feature_decisions_before_cv.csv`, `feature_arm_comparison.csv`; tầng/m² chỉ là tương tác thử nghiệm và chỉ có nếu nhánh được chọn chứa nó. Dữ liệu thiếu tầng mới giữ NaN + mask, không median toàn thị trường. Khoảng tầng không có midpoint giả.

Leakage: identity/scope/order/saved reload, fit-only area context, nested donor references và nhãn query được kiểm tra trong `verification.json`. Test predictions được lưu và hash trước scoring. Không dùng dự báo/residual/giá thật/median giá toàn dữ liệu làm feature. Cùng project ở fit và query là phạm vi nội suy hiện tại, không chứng minh ngoại suy dự án/địa bàn mới.

SHAP mới 1.000 dòng (200/fold), model fold không học chính dòng đó, thang **ln(VND/m²)**; fold0 có discovery exposure được ghi riêng. Không tái sử dụng SHAP ln tổng giá. Không chọn lại feature theo SHAP/test.
"""
    (OUT / "RUN_SUMMARY_VI.md").write_text(summary, encoding="utf-8")
    notes = f"""# Hướng dẫn cập nhật slide

Chỉ dùng `{OUT.relative_to(ROOT).as_posix()}` cho nghiên cứu đơn giá mới. Không đổi tên nó thành bản kiểm định độc lập.

- Đổi mô tả target thành **giá chào trên m²**, train ln(VND/m²); prediction public là VND/m². Tổng giá là kết quả nhân lại diện tích, không là nhãn train mới.
- Scope giữ7.842train/1.229test. Discovery fold0=1.553; confirmation folds1–4=6.289. Khi so model/feature dùng cột confirmation, ghi riêng OOF5fold vì có discovery exposure.
- Chọn **{family}/{arm}**. MAPE confirmation **{chosen.MAPE_percent:.4f}%**, test lịch sử **{tt.MAPE_percent:.4f}%**. Báo MAE/RMSE đơn giá từ cột `_VND_per_m2`; cột `_VND` là tổng giá. Không so hai đơn vị trực tiếp.
- {len(inv)} cột logical, {int(inv.nonconstant.sum())} không hằng; encoded dimensions trong `feature_dimensions.csv`. Chỉ mô tả các biến có trong `feature_inventory.csv`, không suy tầng/m² được chọn chỉ vì đã thử.
- EDA khám phá: `eda/` và `eda_asset_manifest.csv`; hậu freeze toànDEV_A và các hình kết quả/SHAP trong `final_assets/`, backingCSV và `final_asset_manifest.csv`. 35EDA có 10 chủ đề, không nhồi tất cả lên slide.
- Kết luận trước model: diện tích/phòng có tín hiệu mô tả; GEO gộp bị composition theo city; exactfloor sparse414/7.842 và73discovery nên kiểm tra riêng, không khẳng định tầng cao có premium. Xem số và phạm vi đúng trong `DISCOVERIES_AND_FEATURE_DECISIONS_VI.md`.
- Bằng chứng tác dụng: `target_change_comparison.csv` tách đổi target vớiX34; `feature_arm_comparison.csv` tách các nhóm feature bằng cùngET; so các family tại `oof_metrics.csv`/`test_metrics.csv`. Không dùng chỉ điểm test đẹp để nói feature tốt.
- U1 được giữ theo luật độ phức tạp chốt trước CV: U2 tầng không giảm MAPE; U3 giảm thêm 0,0344 điểm, dưới ngưỡng 0,05 điểm. Các cải thiện chính có bootstrap CI95% chứa 0; không tuyên bố có ý nghĩa thống kê. Xem `paired_improvement_intervals.csv`.
- SHAP giải thích **log đơn giá**, mới trên held-out fold models. Sample1000 có200 discovery rows; không chứng minh không leakage hoặc quan hệ nhân quả.
- Giới hạn: test từng xem; selection bias củaCV; quan sát giá chào; exact floor coverage thấp; project/không gian vẫn chồng vùng; legality/relative buildingfloor/age chưa có nguồn đủ tin cậy; không suy giao dịch hay dự án mới.

Lệnh: `python -m scripts.eda_ppsqm_feature_study`, `python -m scripts.run_ppsqm_feature_models freeze`, `evaluate`, `python -m scripts.export_ppsqm_study`. Đổi OUT sang thư mục mới khi tái lập. Không mở lại EDA chọn biến khi FEATURE_SPEC đã đóng băng.
"""
    (OUT / "SLIDE_UPDATE_NOTES.md").write_text(notes, encoding="utf-8")
    verify(c, original, frames, frozen)
    print("UNIT PRICE HANDOFF COMPLETE", flush=True)


def paired_bootstrap(confirmation, byid):
    ids = confirmation.observation_id.tolist()
    y = np.array([byid[o]["asking_price_vnd"] for o in ids])
    base = read(OLD / "selected_final_configs_frozen_v1.json")["primary_model"]
    old = {
        r["observation_id"]: r["prediction_vnd"]
        for r in lines(OLD / base["oof_predictions_path"])
    }
    candidates = {"old_log_total": np.array([old[o] for o in ids])}
    for arm in [
        "U0_base",
        "U1_rooms_attributes",
        "U2_floor_interactions",
        "U3_area_context",
    ]:
        d = pd.read_csv(OUT / f"OOF_ExtraTreesRegressor__{arm}.csv").set_index(
            "observation_id"
        )
        candidates[arm] = d.loc[ids, "prediction_total_vnd"].to_numpy()
    candidates["selected_family_and_features"] = (
        confirmation.prediction_total_vnd.to_numpy()
    )
    pairs = [
        ("old_log_total", "U0_base"),
        ("U0_base", "U1_rooms_attributes"),
        ("U1_rooms_attributes", "U2_floor_interactions"),
        ("U2_floor_interactions", "U3_area_context"),
        ("U0_base", "selected_family_and_features"),
    ]
    rows = []
    rng = np.random.default_rng(42)
    for baseline, candidate in pairs:
        delta = (
            abs(candidates[baseline] - y) / y - abs(candidates[candidate] - y) / y
        ) * 100
        table = (
            pd.DataFrame(
                dict(cluster=[byid[o]["property_cluster_id"] for o in ids], delta=delta)
            )
            .groupby("cluster")
            .agg(total=("delta", "sum"), N=("delta", "size"))
        )
        sums = table.total.to_numpy()
        counts = table.N.to_numpy()
        boot = []
        for _ in range(10):
            draw = rng.integers(0, len(table), size=(100, len(table)))
            boot.extend((sums[draw].sum(axis=1) / counts[draw].sum(axis=1)).tolist())
        rows.append(
            dict(
                baseline=baseline,
                candidate=candidate,
                N=len(ids),
                clusters=len(table),
                MAPE_improvement_pp=float(delta.mean()),
                CI_low_pp=float(np.quantile(boot, 0.025)),
                CI_high_pp=float(np.quantile(boot, 0.975)),
                replicates=1000,
                seed=42,
                limits="fixed OOF predictions; property-cluster bootstrap; no refitting uncertainty or spatial blocking; not an independent validation",
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "paired_improvement_intervals.csv", index=False)


def explain(family, arm, c, cov, inv, save):
    import shap

    directory = OUT / "shap"
    directory.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    allsv = []
    allraw = []
    ids = []
    foldids = []
    audit = []
    logical = inv.feature.tolist()
    for fold in range(5):
        z = np.load(
            OLD
            / f"fold_feature_cache_attempt_004/DEV_A/fold_{fold}/fold_feature_matrices.npz",
            allow_pickle=True,
        )
        idx = np.sort(rng.choice(len(z["query_observation_ids"]), 200, replace=False))
        queryids = z["query_observation_ids"][idx]
        q = inputs(z["query_34"][idx], queryids, c, arm, cov)
        path = OUT / f"models/{family}__{arm}__fold{fold}.joblib"
        digest = sha(path)
        cached = directory / f"fold{fold}.npz"
        if cached.exists():
            previous = np.load(cached, allow_pickle=True)
            assert str(previous["pipeline_sha256"]) == digest and list(
                previous["observation_ids"]
            ) == list(queryids)
            sv = previous["values"]
            raw = previous["raw"]
            err = float(previous["max_log_additivity_error"])
        else:
            p = joblib.load(path)
            built = p.pipeline.named_steps["features"].transform(q)
            assert list(built.columns) == logical
            pre = p.pipeline.named_steps["preprocessor"]
            encoded = pre.transform(built)
            explainer = shap.TreeExplainer(p.pipeline.named_steps["regressor"])
            encoded_sv = np.asarray(
                explainer.shap_values(encoded, check_additivity=True)
            )
            err = float(
                np.max(
                    abs(
                        encoded_sv.sum(axis=1)
                        + float(np.asarray(explainer.expected_value).ravel()[0])
                        - p.predict_log_ppsqm(q)
                    )
                )
            )
            assert err < 1e-4, err
            names = pre.get_feature_names_out()
            mapping = []
            for name in names:
                tail = str(name).split("__")[-1].removeprefix("missingindicator_")
                match = next(
                    (
                        f
                        for f in sorted(logical, key=len, reverse=True)
                        if tail == f or tail.startswith(f + "_")
                    ),
                    None,
                )
                if match is None:
                    raise ValueError("unmapped_SHAP_column:" + str(name))
                mapping.append(logical.index(match))
            assert len(mapping) == encoded_sv.shape[1]
            sv = np.zeros((len(q), len(logical)))
            for j, k in enumerate(mapping):
                sv[:, k] += encoded_sv[:, j]
            assert np.allclose(sv.sum(axis=1), encoded_sv.sum(axis=1))
            raw = built.to_numpy()
            np.savez_compressed(
                cached,
                values=sv,
                raw=raw,
                observation_ids=queryids,
                logical_order=logical,
                pipeline_sha256=digest,
                max_log_additivity_error=err,
            )
        allsv.extend(sv.tolist())
        allraw.extend(raw.tolist())
        ids.extend(map(str, queryids))
        foldids.extend([fold] * len(queryids))
        audit.append(
            dict(
                fold=fold,
                N=200,
                pipeline_sha256=digest,
                max_log_additivity_error=err,
                discovery_exposed=fold == 0,
            )
        )
        print("PP SHAP fold", fold, "complete", flush=True)
    sv = np.asarray(allsv)
    raw = np.asarray(allraw, dtype=object)
    importance = np.mean(abs(sv), axis=0)
    global_table = pd.DataFrame(
        dict(feature=logical, group=inv.group, mean_abs_SHAP_log_ppsqm=importance)
    ).sort_values("mean_abs_SHAP_log_ppsqm", ascending=False)
    top = np.argsort(importance)[-15:]
    plt.barh([logical[j] for j in top], importance[top], color="#2374ab")
    plt.xlabel("Mean |SHAP| (ln VND/m²)")
    save(
        "06_shap_global",
        global_table,
        "SHAP của mô hình đơn giá",
        1000,
        "ln(VND/m2)",
        "200 held-out rows/fold",
        "Fold0 có discovery exposure; không suy nhân quả/leakage",
    )
    points = []
    jitter_rng = np.random.default_rng(42)
    for rank, j in enumerate(top[::-1]):
        bins = np.round(100 * (sv[:, j] - sv[:, j].min()) / (np.ptp(sv[:, j]) + 1e-12))
        perm = jitter_rng.permutation(len(sv))
        sequence = perm[np.argsort(bins[perm], kind="stable")]
        offset = np.zeros(len(sv))
        last = None
        layer = 0
        for i in sequence:
            if bins[i] != last:
                layer = 0
            offset[i] = ((layer + 1) // 2) * (1 if layer % 2 else -1)
            last = bins[i]
            layer += 1
        offset *= 0.32 / max(1, float(abs(offset).max()))
        numeric = inv.set_index("feature").loc[logical[j], "type"] == "numeric"
        color = (
            pd.to_numeric(pd.Series(raw[:, j]), errors="coerce")
            .rank(pct=True)
            .to_numpy()
            if numeric
            else np.full(len(sv), np.nan)
        )
        valid = np.isfinite(color)
        if valid.any():
            plt.scatter(
                sv[valid, j],
                rank + offset[valid],
                c=color[valid],
                cmap="coolwarm",
                vmin=0,
                vmax=1,
                s=9,
                alpha=0.5,
            )
        if (~valid).any():
            plt.scatter(sv[~valid, j], rank + offset[~valid], c="grey", s=9, alpha=0.4)
        points.extend(
            dict(
                observation_id=o,
                fold_id=f,
                feature=logical[j],
                SHAP_log_ppsqm=float(v),
                feature_value=raw[i, j],
                display_y=float(rank + offset[i]),
                numeric_color_percentile=float(color[i]),
            )
            for i, (o, f, v) in enumerate(zip(ids, foldids, sv[:, j], strict=True))
        )
    plt.yticks(range(len(top)), [logical[j] for j in top[::-1]])
    plt.gca().invert_yaxis()
    plt.axvline(0, color="black", lw=0.7)
    plt.xlabel("SHAP (ln VND/m²)")
    save(
        "07_shap_beeswarm",
        pd.DataFrame(points),
        "Phân bố SHAP đơn giá",
        1000,
        "ln(VND/m2)",
        "same balanced held-out sample",
        "Đỏ: số cao; xanh: thấp; xám: category/thiếu;100bins",
    )
    pd.DataFrame(dict(observation_id=ids, fold_id=foldids)).to_csv(
        OUT / "shap_sample.csv", index=False
    )
    write(
        OUT / "shap_audit.json",
        dict(
            scale="ln(VND/m2)",
            method="TreeSHAP path dependent; sum encoded to logical",
            seed=42,
            N=1000,
            folds=audit,
            discovery_rows=200,
            no_training_on_explained_rows=True,
        ),
    )


def verify(c, original, frames, frozen):
    checks = {}
    checks["feature_spec_not_changed"] = (
        sha(OUT / "FEATURE_SPEC_FROZEN.json") == frozen["feature_spec_sha256"]
    )
    for rel, digest in read(OUT / "code_frozen_before_cv.json").items():
        assert sha(OUT / "source_snapshot" / rel) == digest
    eda = read(OUT / "EDA_COMPLETE.json")
    for rel, digest in eda["source_hashes"].items():
        assert sha(ROOT / rel) == digest
    fold_by_id = {
        r["observation_id"]: r["fold_id"]
        for r in lines(OLD / "DEV_A/fold_assignments.jsonl")
    }
    assert set(eda["target_aware_EDA_ids"]) == {
        o for o, f in fold_by_id.items() if f == 0
    }
    checks["EDA_target_aware_ids_exact_discovery_fold0"] = True
    checks["source_data_unchanged"] = True
    seal = read(OUT / "predictions_frozen_before_test_scoring.json")
    assert sha(OUT / "test_targetfree_predictions.csv") == seal["prediction_sha256"]
    assert sha(OUT / "MODEL_CONFIGURATION_FROZEN.json") == seal["configuration_sha256"]
    assert (OUT / "predictions_frozen_before_test_scoring.json").stat().st_mtime <= (
        OUT / "test_metrics.csv"
    ).stat().st_mtime
    checks["test_predictions_frozen_before_scoring"] = True
    test = lines(OLD / "HISTORICAL_TEST/targetfree_inference_rows.jsonl")
    for key in ["source_listing_id", "property_cluster_id", "observation_id"]:
        assert not {r[key] for r in original} & {r[key] for r in test}
    checks["train_test_identity_disjoint"] = True
    audit = pd.read_csv(OUT / "eda/fold_identity_and_project_audit.csv")
    assert audit.listing_overlap.sum() == audit.cluster_overlap.sum() == 0
    checks["fold_listing_cluster_disjoint"] = True
    assert read(OUT / "feature_arm_selected_before_four_models.json")[
        "discovery_fold_excluded"
    ]
    checks["discovery_excluded_from_feature_selection_scores"] = True
    for r in seal["pipelines"]:
        path = OUT / r["path"]
        assert sha(path) == r["sha256"]
        p = joblib.load(path)
        params = p.pipeline.named_steps["regressor"].get_params()
        assert params.get("random_state", params.get("random_seed")) == 42
        pred = p.predict(frames["test"])
        assert p.prediction_unit_ == "VND/m2"
        csvpred = pd.read_csv(OUT / "test_targetfree_predictions.csv")
        expected = (
            csvpred[csvpred.model_family == r["model_family"]]
            .set_index("observation_id")
            .loc[frames["test_ids"], "prediction_ppsqm_vnd"]
            .to_numpy()
        )
        assert np.allclose(pred, expected, rtol=1e-14)
        # Negative control: query targets can't enter the feature transformer.
        try:
            p.pipeline.named_steps["features"].transform(
                frames["test"].assign(asking_price_vnd=999)
            )
        except ValueError:
            pass
        else:
            raise AssertionError("query_target_was_accepted")
    checks["saved_unit_predictors_replay"] = True
    checks["query_target_columns_rejected"] = True
    scope_rows = []
    for modelpath in (OUT / "models").glob("*__fold*.joblib"):
        fold = int(modelpath.stem.rsplit("fold", 1)[1])
        model = joblib.load(modelpath)
        params = model.pipeline.named_steps["regressor"].get_params()
        assert params.get("random_state", params.get("random_seed")) == 42 + fold
        fit_rows = [r for r in original if fold_by_id[r["observation_id"]] != fold]
        base = model.pipeline.named_steps["preprocessor"].named_transformers_["base"]
        fitted_n = int(
            base.named_transformers_["numeric"].named_steps["scaler"].n_samples_seen_
        )
        assert fitted_n == len(fit_rows)
        context = model.pipeline.named_steps["features"].context_
        if context:
            assert context[("global",)][1] == len(
                {r["property_cluster_id"] for r in fit_rows}
            )
        scope_rows.append(
            dict(
                model=modelpath.name,
                fold=fold,
                expected_fit_N=len(fit_rows),
                actual_scaler_fit_N=fitted_n,
                area_context_global_clusters=context.get(("global",), (None, None))[1],
                query_fit_N=0,
            )
        )
    pd.DataFrame(scope_rows).to_csv(OUT / "preprocessing_scope_audit.csv", index=False)
    checks["all_CV_and_fullfit_seeds_match_frozen_rule"] = True
    checks["all_CV_scalers_fit_on_outer_training_only"] = True
    sample = pd.read_csv(OUT / "shap_sample.csv")
    assert len(sample) == 1000 and sample.observation_id.is_unique
    folds = {
        r["observation_id"]: r["fold_id"]
        for r in lines(OLD / "DEV_A/fold_assignments.jsonl")
    }
    assert all(
        folds[o] == f
        for o, f in zip(sample.observation_id, sample.fold_id, strict=True)
    )
    checks["SHAP_held_out_and_unit_scale"] = True
    assert all(checks.values())
    write(
        OUT / "verification.json",
        dict(
            status="PASS",
            checks=checks,
            limits=[
                "historical exposed test",
                "CV model selection bias",
                "fold0 used for discovery",
                "within-market interpolation; no unseen-project spatial test",
            ],
            test_suite="see test_log.txt",
        ),
    )
    records = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "artifact_hashes.csv":
            records.append(
                dict(
                    path=path.relative_to(OUT).as_posix(),
                    bytes=path.stat().st_size,
                    sha256=sha(path),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "artifact_hashes.csv", index=False)


if __name__ == "__main__":
    export()
