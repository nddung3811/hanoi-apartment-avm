"""Bounded unit-price models after discovery-only EDA and feature freeze."""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling.historical_t00 import historical_matrix_hash
from avm.modeling.preprocessing import build_historical_preprocessor
from avm.modeling.unit_price_features import (
    CONTEXT_FEATURES,
    FLOOR_FEATURES,
    ROOM_FEATURES,
    UnitPriceFeatureBuilder,
    UnitPricePredictor,
)
from scripts.eda_ppsqm_feature_study import ATTRS, OLD, OUT, ROOT, SOURCE
from scripts.run_apartment_pipeline_update import (
    contract,
    lines,
    metrics,
    read,
    sha,
    write,
)
from scripts.run_final_4model_round import (
    _assert_no_identity_overlap,
    _build_estimator,
    _build_outer_query_matrices,
    _build_training_matrices,
    _historical_replay_geo_row,
)

ARMS = ["U0_base", "U1_rooms_attributes", "U2_floor_interactions", "U3_area_context"]


def csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def freeze():
    assert (OUT / "EDA_COMPLETE.json").exists()
    if (OUT / "FEATURE_SPEC_FROZEN.json").exists():
        raise FileExistsError("already frozen")
    decisions = []
    for name in ROOM_FEATURES:
        decisions.append(
            dict(
                feature=name,
                arm="U1+",
                decision="test",
                evidence="discovery room/area associations; valid denominators; source-supported rooms",
                fit_scope="row-local; no learned price",
                limitations="correlated deterministic transforms; no causal interpretation",
            )
        )
    for name in FLOOR_FEATURES:
        decisions.append(
            dict(
                feature=name,
                arm="U2+",
                decision="test separately",
                evidence="floor414/7842;73 discovery; domain floor/landscape interaction hypothesis",
                fit_scope="row-local; exact floors only",
                limitations="sparse; weak discovery association; keep NaN, no global floor median",
            )
        )
    for name in [*CONTEXT_FEATURES, "area_context_level"]:
        decisions.append(
            dict(
                feature=name,
                arm="U3",
                decision="test separately",
                evidence="market composition and area heterogeneity",
                fit_scope="outer fit only; deduplicated clusters; area_log medians",
                limitations="project>=20,city_district>=30,city>=50,global>=1; no prices",
            )
        )
    for name, reason in [
        ("relative_floor", "building floors not safely linked to unit tower"),
        ("building_age", "completion year/source precision not established"),
        ("seller_legal_claim", "normalization not independently audited"),
        ("tower_predictor", "fragmentation; identity audit only"),
        ("price_per_sqm_input", "is target"),
        ("global_project_median_price", "leaks validation targets"),
        (
            "temporal_predictors",
            "snapshot/posting semantics insufficient for future inference",
        ),
    ]:
        decisions.append(
            dict(
                feature=name,
                arm="none",
                decision="exclude",
                evidence=reason,
                fit_scope="none",
                limitations=reason,
            )
        )
    csv("feature_decisions_before_cv.csv", decisions)
    spec = dict(
        target="ln(asking_price_vnd / area_m2)",
        prediction_unit="VND/m2",
        total_prediction="predict_ppsqm * observed_area_m2",
        discovery_fold=0,
        confirmation_folds=[1, 2, 3, 4],
        all_fold_OOF="includes discovery-exposed fold0; descriptive comparator only",
        arms=ARMS,
        room_features=list(ROOM_FEATURES),
        floor_features=list(FLOOR_FEATURES),
        context_features=list(CONTEXT_FEATURES) + ["area_context_level"],
        imputation="base numeric M0 unchanged; engineered numeric native NaN + indicators; no floor median; OHE unknown ignore",
        selection="Start U0; higher-complexity arm needs confirmation MAPE -0.05 percentage points, improve>=3/4 folds, P95 rise<=0.5 pp, Within20 drop<=0.5pp. Compare sequentially to current selected simpler arm. Model family by minimum confirmation OOF MAPE.",
        cv_seed="42+fold_id",
        full_fit_seed=42,
        expected_train=7842,
        expected_test=1229,
        max_cv_fits=35,
        full_fit_count=4,
        EDA_sha256=sha(OUT / "EDA_COMPLETE.json"),
        decisions_sha256=sha(OUT / "feature_decisions_before_cv.csv"),
        labels_not_used_in_feature_builder=True,
        test_labels_accessed=False,
        created_utc=pd.Timestamp.now(tz="UTC").isoformat(),
    )
    write(OUT / "FEATURE_SPEC_FROZEN.json", spec)
    finding = """# Phát hiện và quyết định sau EDA, trước CV

1. Discovery 1.553 dòng: median diện tích 66m², median đơn giá 55,93 triệu VND/m². P99 đơn giá khoảng 210 triệu, max708,33 triệu: đuôi dài; xem thang log và báo P95/RMSE, không loại dòng theo giá hoặc sai số.
2. Area–đơn giá rho0,342, sau city-centering0,201. Area/phòng ngủ rho0,291 →0,213; mật độ phòng ngủ rho−0,290 →−0,211. Thử nhóm cấu trúc phòng/diện tích, không giữ cả biến vì tên hay hoặc rho lớn đơn thuần; ablation xác nhận tác dụng cả nhóm.
3. Khoảng cách trung tâm rho−0,542 →−0,208, hồ −0,351 →−0,081, bờ biển0,094 →−0,026. Nhiều quan hệ gộp có composition/confounding. Giữ GEO gốc trong baseline để cô lập việc đổi nhãn; tương tác tầng–hồ chỉ là nhánh thử theo paper, không nhận là view thực tế.
4. Exact floor414/7.842, discovery73. Rho tầng với đơn giá −0,075 và city-centred0,041, chưa có bằng chứng premium ổn định. U2 kiểm tra riêng numeric exact/range category và tương tác; tầng thiếu giữ NaN + mask, không median toàn thị trường.
5. Một đại diện/cluster discovery1.525 so1.553 dòng, median đơn giá55,873 so55,926 triệu. Không thấy thay đổi lớn ở median này, nhưng chưa chứng minh repost không ảnh hưởng mọi chỉ số. Fit context chỉ một cluster một phiếu.
6. Fold listing/cluster overlap=0 ở cả5. Phần lớn query còn có project trong fit (xem audit). Phạm vi là nội suy thị trường, không kiểm định dự án/thị trường mới.
7. U0 chỉ đổi target log tổng giá→log đơn giá với cùng34X. U1 thêm khôi phục phòng và thuộc tính nguồn (chưa tầng), ratios cấu trúc. U2 thêm tầng/100m² và tương tác tầng. U3 thêm area-context fit-only. Không dùng giá/m² thật, tổng giá thật hoặc median giá toàn dữ liệu làm đầu vào. Reference giá cũ chỉ dùng nested fit donors đã kiểm chứng.

Đã chốt bốn arms, cấu hình cũ và luật chọn trước khi chạy. Không mở thêm feature theo test, residual hoặc SHAP. Folds1–4 dùng lựa chọn; OOF5fold có fold0discovery phải ghi đúng lịch sử. Điểm chọn qua CV có selection bias; test lịch sử đã lộ không là ước lượng mới độc lập.
"""
    (OUT / "DISCOVERIES_AND_FEATURE_DECISIONS_VI.md").write_text(
        finding, encoding="utf-8"
    )
    print("FEATURE SPEC FROZEN", flush=True)


def build_pipeline(family, cfg, c, arm, seed):
    builder = UnitPriceFeatureBuilder(c.logical_order, arm)
    numerical = []
    if arm != "U0_base":
        numerical.extend(ROOM_FEATURES)
    if arm in ARMS[2:]:
        numerical.extend(FLOOR_FEATURES)
    if arm == "U3_area_context":
        numerical.extend(CONTEXT_FEATURES)
    parts = [("base", build_historical_preprocessor(c), list(c.logical_order))]
    if numerical:
        parts.extend(
            [
                ("engineered", StandardScaler(), numerical),
                ("engineered_missing", MissingIndicator(features="all"), numerical),
            ]
        )
    if arm == "U3_area_context":
        parts.append(
            (
                "context_category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["area_context_level"],
            )
        )
    return Pipeline(
        [
            ("features", builder),
            ("preprocessor", ColumnTransformer(parts, sparse_threshold=0)),
            ("regressor", _build_estimator(family, cfg, seed)),
        ]
    )


def inputs(matrix, ids, c, arm, covariates):
    x = pd.DataFrame(matrix.copy(), columns=c.logical_order)
    if arm != "U0_base":
        source = covariates.loc[list(map(str, ids))]
        for name in ["bedrooms", "bathrooms"]:
            x[name] = pd.to_numeric(source[name], errors="coerce").to_numpy()
        for name in ATTRS:
            if name == "listing_floor" and arm == "U1_rooms_attributes":
                continue
            x[name] = source[name].fillna("UNKNOWN").astype(str).to_numpy()
    return x


def fit_predictor(family, cfg, c, arm, seed, x, rows):
    p = build_pipeline(family, cfg, c, arm, seed)
    y = np.array([r["asking_price_vnd"] / r["area_m2"] for r in rows])
    kwargs = {"features__cluster_ids": [r["property_cluster_id"] for r in rows]}
    p.fit(x, np.log(y), **kwargs)
    return UnitPricePredictor(p, c.logical_order)


def dual_metrics(price, area, pp):
    a = metrics(price, pp * area)
    b = metrics(price / area, pp)
    assert np.isclose(a["MAPE_percent"], b["MAPE_percent"], rtol=1e-12)
    return {
        **a,
        "MAE_VND_per_m2": b["MAE_VND"],
        "RMSE_VND_per_m2": b["RMSE_VND"],
        "target_unit": "VND/m2",
        "total_unit": "VND",
    }


def evaluate():
    if (OUT / "predictions_frozen_before_test_scoring.json").exists():
        raise FileExistsError("Already frozen/scored; no repeat model selection")
    spec = read(OUT / "FEATURE_SPEC_FROZEN.json")
    assert spec["arms"] == ARMS
    write(
        OUT / "code_frozen_before_cv.json",
        {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                ROOT / "scripts/run_ppsqm_feature_models.py",
                ROOT / "src/avm/modeling/unit_price_features.py",
                ROOT / "scripts/eda_ppsqm_feature_study.py",
                ROOT / "src/avm/modeling/reference_features.py",
                ROOT / "scripts/run_final_4model_round.py",
            ]
        },
    )
    c = contract()
    rows = sorted(
        lines(OLD / "DEV_A/development_rows.jsonl"), key=lambda r: r["observation_id"]
    )
    assert len(rows) == spec["expected_train"]
    byid = {r["observation_id"]: r for r in rows}
    ids = list(byid)
    y = np.array([r["asking_price_vnd"] for r in rows])
    area = np.array([r["area_m2"] for r in rows])
    folds = {
        r["observation_id"]: r["fold_id"]
        for r in lines(OLD / "DEV_A/fold_assignments.jsonl")
    }
    confirm = np.array([folds[o] != 0 for o in ids])
    covariates = pd.read_csv(OUT / "dev_a_targetfree_covariates.csv").set_index(
        "observation_id"
    )
    assert not {"asking_price_vnd", "ppsqm_vnd", "log_ppsqm"} & set(covariates.columns)
    configs = read(OLD / "selected_final_configs_frozen_v1.json")["selected_models"]
    manifest = read(OLD / "fold_feature_cache_attempt_004/feature_cache_manifest.json")
    caches = {}
    for r in manifest["families"]["DEV_A"]["folds"]:
        path = OLD / r["matrix_npz_path"]
        assert sha(path) == r["matrix_npz_sha256"]
        z = np.load(path, allow_pickle=True)
        assert historical_matrix_hash(z["fit_34"]) == r["fit_matrix_34_sha256"]
        assert historical_matrix_hash(z["query_34"]) == r["query_matrix_34_sha256"]
        _assert_no_identity_overlap(
            [byid[str(o)] for o in z["fit_observation_ids"]],
            [byid[str(o)] for o in z["query_observation_ids"]],
            f"unitprice_{r['fold_id']}",
        )
        assert all(folds[str(o)] == r["fold_id"] for o in z["query_observation_ids"])
        caches[r["fold_id"]] = {
            k: z[k]
            for k in [
                "fit_34",
                "query_34",
                "fit_observation_ids",
                "query_observation_ids",
            ]
        }
    modeldir = OUT / "models"
    modeldir.mkdir(exist_ok=True)
    results = {}
    oof_all = []
    fold_metrics = []

    def cv(arm, family):
        name = f"{family}__{arm}"
        pred = {}
        folds_result = {}
        for f in [1, 2, 3, 4, 0]:
            z = caches[f]
            fitids = z["fit_observation_ids"]
            qids = z["query_observation_ids"]
            x = inputs(z["fit_34"], fitids, c, arm, covariates)
            q = inputs(z["query_34"], qids, c, arm, covariates)
            path = modeldir / f"{name}__fold{f}.joblib"
            if path.exists():
                p = joblib.load(path)
            else:
                p = fit_predictor(
                    family,
                    configs[family],
                    c,
                    arm,
                    42 + f,
                    x,
                    [byid[str(o)] for o in fitids],
                )
                joblib.dump(p, path, compress=3)
            pp = p.predict(q)
            assert np.array_equal(pp, joblib.load(path).predict(q))
            pred.update(zip(map(str, qids), pp, strict=True))
            yy = np.array([byid[str(o)]["asking_price_vnd"] for o in qids])
            aa = np.array([byid[str(o)]["area_m2"] for o in qids])
            mm = dual_metrics(yy, aa, pp)
            folds_result[f] = mm
            fold_metrics.append(
                dict(
                    arm=arm,
                    model_family=family,
                    fold=f,
                    role="discovery-exposed" if f == 0 else "confirmation",
                    **mm,
                )
            )
            print(name, "fold", f, mm["MAPE_percent"], flush=True)
        pp = np.array([pred[o] for o in ids])
        r = dict(
            arm=arm,
            model_family=family,
            confirmation=dual_metrics(y[confirm], area[confirm], pp[confirm]),
            all5=dual_metrics(y, area, pp),
            folds=folds_result,
        )
        results[name] = r
        records = [
            dict(
                observation_id=o,
                fold_id=folds[o],
                arm=arm,
                model_family=family,
                prediction_ppsqm_vnd=float(v),
                prediction_total_vnd=float(v * a),
                target_ppsqm_vnd=float(t / a),
                target_total_vnd=float(t),
            )
            for o, v, a, t in zip(ids, pp, area, y, strict=True)
        ]
        oof_all.extend(records)
        csv(f"OOF_{name}.csv", records)
        write(OUT / "cv_progress.json", results)
        return r

    arms = {arm: cv(arm, "ExtraTreesRegressor") for arm in ARMS}
    chosen = arms[ARMS[0]]
    for arm in ARMS[1:]:
        candidate = arms[arm]
        a, b = candidate["confirmation"], chosen["confirmation"]
        improved = sum(
            candidate["folds"][f]["MAPE_percent"] < chosen["folds"][f]["MAPE_percent"]
            for f in [1, 2, 3, 4]
        )
        if (
            a["MAPE_percent"] <= b["MAPE_percent"] - 0.05
            and improved >= 3
            and a["P95_APE_percent"] <= b["P95_APE_percent"] + 0.5
            and a["Within20_percent"] >= b["Within20_percent"] - 0.5
        ):
            chosen = candidate
    arm = chosen["arm"]
    final = {"ExtraTreesRegressor": chosen}
    write(
        OUT / "feature_arm_selected_before_four_models.json",
        dict(
            arm=arm,
            selection_folds=[1, 2, 3, 4],
            discovery_fold_excluded=True,
            arms={a: r["confirmation"] for a, r in arms.items()},
        ),
    )
    for family in ["LightGBM", "XGBoost", "CatBoost"]:
        final[family] = cv(arm, family)
    primary = min(final, key=lambda f: final[f]["confirmation"]["MAPE_percent"])
    freeze = dict(
        arm=arm,
        primary=primary,
        configs=configs,
        selection_scope="confirmation folds1–4 only",
        feature_spec_sha256=sha(OUT / "FEATURE_SPEC_FROZEN.json"),
        prediction_unit="VND/m2",
        target="ln(VND/m2)",
        cv_seed="42+fold",
        full_seed=42,
        logical_input_order=list(c.logical_order),
        logical_engineered_order=UnitPriceFeatureBuilder(c.logical_order, arm)
        .get_feature_names_out()
        .tolist(),
        test_history="previously exposed historical test; no new independent holdout",
        created_utc=pd.Timestamp.now(tz="UTC").isoformat(),
    )
    write(OUT / "MODEL_CONFIGURATION_FROZEN.json", freeze)
    csv(
        "feature_arm_comparison.csv",
        [dict(arm=a, **r["confirmation"]) for a, r in arms.items()],
    )
    csv(
        "oof_metrics.csv",
        [
            dict(model_family=f, scope=s, **r[key])
            for f, r in final.items()
            for s, key in [
                ("confirmation_6289", "confirmation"),
                ("all5_7842_discovery_exposed", "all5"),
            ]
        ],
    )
    csv("oof_fold_metrics.csv", fold_metrics)
    old = read(OLD / "selected_final_configs_frozen_v1.json")["primary_model"]
    baseline = lines(OLD / old["oof_predictions_path"])
    assert sha(OLD / old["oof_predictions_path"]) == old["oof_predictions_sha256"]
    oldmap = {r["observation_id"]: r["prediction_vnd"] for r in baseline}
    oldpp = np.array([oldmap[o] / a for o, a in zip(ids, area, strict=True)])
    csv(
        "target_change_comparison.csv",
        [
            dict(
                method="old_log_total_same_X34",
                **dual_metrics(y[confirm], area[confirm], oldpp[confirm]),
            ),
            dict(method="new_log_ppsqm_same_X34", **arms["U0_base"]["confirmation"]),
            dict(method="selected_ppsqm_features", **final[primary]["confirmation"]),
        ],
    )
    # Only now load target-free test rows. No test labels have been used.
    test = lines(OLD / "HISTORICAL_TEST/targetfree_inference_rows.jsonl")
    assert len(test) == 1229
    _assert_no_identity_overlap(rows, test, "unitprice_full_test")
    rawtest = [_historical_replay_geo_row(r) for r in test]
    full, _, train_audit = _build_training_matrices(
        rows, c, include_profile=False, audit_path=None
    )
    query, _, query_audit = _build_outer_query_matrices(
        rows, rawtest, c, include_profile=False, outer_fold=-1, audit_path=None
    )
    # Frozen source corrections are target-free; don't re-parse after seeing test.
    prepared = joblib.load(SOURCE / "prepared.joblib")
    testcov = []
    for r in test:
        norm = prepared["normalized"][r["observation_id"]]
        testcov.append(dict(observation_id=r["observation_id"], **norm))
    testcov = pd.DataFrame(testcov).set_index("observation_id")
    testids = [r["observation_id"] for r in test]
    fullx = inputs(full, ids, c, arm, covariates)
    queryx = inputs(query, testids, c, arm, testcov)
    joblib.dump(
        dict(train=fullx, test=queryx, train_ids=ids, test_ids=testids),
        OUT / "final_input_matrices.joblib",
        compress=3,
    )
    forecasts = []
    modelmeta = []
    for family in final:
        p = fit_predictor(family, configs[family], c, arm, 42, fullx, rows)
        path = modeldir / f"{family}__full_unit_price.joblib"
        joblib.dump(p, path, compress=3)
        pp = p.predict(queryx)
        assert np.array_equal(pp, joblib.load(path).predict(queryx))
        total = p.predict_total_price(queryx)
        forecasts.extend(
            dict(
                model_family=family,
                observation_id=o,
                area_m2=float(a),
                prediction_ppsqm_vnd=float(v),
                prediction_total_vnd=float(t),
            )
            for o, a, v, t in zip(
                testids, np.exp(queryx.area_log.astype(float)), pp, total, strict=True
            )
        )
        modelmeta.append(
            dict(
                model_family=family,
                path=str(path.relative_to(OUT)),
                sha256=sha(path),
                prediction_unit="VND/m2",
                saved_reload_exact=True,
                encoded_order=p.pipeline.named_steps["preprocessor"]
                .get_feature_names_out()
                .tolist(),
            )
        )
        print("FULL FIT", family, flush=True)
    csv("test_targetfree_predictions.csv", forecasts)
    write(
        OUT / "predictions_frozen_before_test_scoring.json",
        dict(
            prediction_sha256=sha(OUT / "test_targetfree_predictions.csv"),
            configuration_sha256=sha(OUT / "MODEL_CONFIGURATION_FROZEN.json"),
            pipelines=modelmeta,
            train_reference_audit=train_audit,
            test_reference_audit=query_audit,
            created_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        ),
    )
    scored = lines(
        OLD
        / "closeout_v2/sol_review/replay_geo_repair_v1/corrected_scored_predictions.jsonl"
    )
    labels = {
        r["observation_id"]: r["target_vnd"] for r in scored if r["version"] == "V2"
    }
    assert set(labels) == set(testids)
    fframe = pd.DataFrame(forecasts)
    testmetrics = []
    for family, ff in fframe.groupby("model_family"):
        yy = np.array([labels[o] for o in ff.observation_id])
        aa = ff.area_m2.to_numpy()
        pp = ff.prediction_ppsqm_vnd.to_numpy()
        testmetrics.append(
            dict(
                model_family=family,
                scope="historical_exposed_test",
                **dual_metrics(yy, aa, pp),
            )
        )
    csv("test_metrics.csv", testmetrics)
    write(
        OUT / "RUN_COMPLETE.json",
        dict(
            primary=primary,
            arm=arm,
            train_N=7842,
            test_N=1229,
            discovery_N=1553,
            confirmation_N=6289,
            prediction_unit="VND/m2",
            no_test_driven_selection=True,
        ),
    )
    print("UNIT PRICE MODELS COMPLETE", primary, arm, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "evaluate"])
    {"freeze": freeze, "evaluate": evaluate}[parser.parse_args().stage]()
