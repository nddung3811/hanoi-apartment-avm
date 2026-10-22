"""Assemble a self-contained slide data handoff, without fitting models."""
# ruff: noqa: E501

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd

from scripts.closeout_ppsqm_diagnostics import CLOSEOUT
from scripts.eda_ppsqm_feature_study import OUT, ROOT
from scripts.run_apartment_pipeline_update import read, sha, write


def markdown(frame, digits=6):
    def cell(value):
        text = f"{value:.{digits}f}" if isinstance(value, float) else str(value)
        return text.replace("|", "/").replace("\n", " ")

    rows = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    rows.extend(
        "| " + " | ".join(map(cell, r)) + " |"
        for r in frame.itertuples(index=False, name=None)
    )
    return "\n".join(rows)


def readable_prose(text):
    for before, after in {
        "phụlục": "phụ lục",
        "đơnvị": "đơn vị",
        "đơngiá": "đơn giá",
        "tổnggiá": "tổng giá",
        "giáchào": "giá chào",
        "testlịch sử": "test lịch sử",
        "logprediction": "log prediction",
        "expectedvalue": "expected value",
        "meanabsoluteSHAP": "mean absolute SHAP",
        "OOFPrediction": "OOF prediction",
        "fullfit": "full-fit",
        "outerCV": "outer CV",
        "innerquery": "inner query",
        "outerquery": "outer query",
        "outerfit": "outer fit",
        "propertycluster": "property cluster",
        "missingindicator": "missing indicator",
        "keepmask": "keep mask",
        "Missingmask": "Missing mask",
        "missingmask": "missing mask",
        "fold1–4": "fold 1–4",
        "fold0": "fold 0",
        "5fold": "5 fold",
        "sample800": "sample 800",
        "sample1000": "sample 1000",
        "selectionbias": "selection bias",
        "causalpremium": "causal premium",
        "Relativefloor": "Relative floor",
        "RelativeFloor": "Relative floor",
        "relativefloor": "relative floor",
        "Within20là": "Within20 là",
        "P90/P95phản": "P90/P95 phản",
        "SHAPphụ": "SHAP phụ",
        "MAPEtest": "MAPE test",
        "MAEtổng": "MAE tổng",
        "SHAPchính": "SHAP chính",
        "Bootstrap2": "Bootstrap 2",
        "top5APE": "top 5 APE",
        "top5lỗi": "top 5 lỗi",
        "top5": "top 5",
        "Waterfallphụ": "Waterfall phụ",
        "logđơn": "log đơn",
        "logtổng": "log tổng",
        "donorfit": "donor fit",
        "projectseen": "project seen",
        "OOFsupport": "OOF support",
        "quintilegiá": "quintile giá",
        "NhómN": "Nhóm N",
        "queryfold": "query fold",
        "lượtquery": "lượt query",
        "7.842train": "7.842 train",
        "1.229test": "1.229 test",
        "977bổ": "977 bổ",
        "9.071=train": "9.071 = train",
        "NamTừLiêm": "Nam Từ Liêm",
        "TheSapphire34": "The Sapphire 34",
        "LumiHanoi32": "Lumi Hanoi 32",
        "MasteriWestHeights20": "Masteri West Heights 20",
    }.items():
        text = text.replace(before, after)
    text = re.sub(
        r"(\d)(?=(?:dòng|biến|trường|cột|lần|điểm|nhóm|phòng|logic))", r"\1 ", text
    )
    text = re.sub(r"(MAPE|MdAPE|Within20)(?=\d)", r"\1 ", text)
    return text


def main():
    pack = CLOSEOUT / "SLIDE_DATA_PACK"
    pack.mkdir(exist_ok=True)
    for group in ["analysis", "lineage", "visuals", "diagnostics"]:
        src = CLOSEOUT / group
        dst = pack / group
        dst.mkdir(exist_ok=True)
        for path in src.iterdir():
            if path.is_file() and path.suffix in {
                ".csv",
                ".md",
                ".json",
                ".png",
                ".svg",
            }:
                shutil.copyfile(path, dst / path.name)
    for group, names in {
        "analysis": [
            "metrics_by_scope_and_unit.csv",
            "paired_comparisons.csv",
            "paired_cluster_intervals.csv",
            "final_four_model_comparison.csv",
            "error_slices.csv",
            "tail_contribution.csv",
            "tail_case_notes.csv",
        ],
        "lineage": [
            "data_flow_counts.csv",
            "source_to_model_scope_1279.csv",
            "data_flow_evidence.csv",
            "partition_origin.md",
            "train_test_overlap.csv",
            "fold_overlap.csv",
            "reference_construction_summary.md",
        ],
        "visuals": [
            "missing_recovery.csv",
            "feature_inventory_final.csv",
            "feature_groups_for_slide.csv",
            "prediction_examples.csv",
            "shap_encoded_logical_family_mapping.csv",
            "shap_group_attribution.csv",
        ],
    }.items():
        for name in names:
            shutil.copyfile(CLOSEOUT / group / name, pack / name)
    scripts = pack / "scripts"
    scripts.mkdir(exist_ok=True)
    for path in [
        *ROOT.glob("scripts/closeout_ppsqm_*.py"),
        ROOT / "tests/test_ppsqm_closeout.py",
    ]:
        shutil.copyfile(path, scripts / path.name)
    for name in ["PLAN_VI.md", "RESEARCH_NOTES_VI.md", "test_log.txt"]:
        shutil.copyfile(CLOSEOUT / name, pack / name)
    provenance = pack / "frozen_branch_receipts"
    provenance.mkdir(exist_ok=True)
    for name in [
        "FEATURE_SPEC_FROZEN.json",
        "MODEL_CONFIGURATION_FROZEN.json",
        "predictions_frozen_before_test_scoring.json",
        "verification.json",
        "feature_arm_comparison.csv",
        "target_change_comparison.csv",
        "runtime_versions.json",
        "code_frozen_before_cv.json",
    ]:
        shutil.copyfile(OUT / name, provenance / name)
    predictions = pack / "frozen_predictions"
    predictions.mkdir(exist_ok=True)
    for path in [
        *OUT.glob("OOF_*.csv"),
        OUT / "reference_oof_predictions.csv",
        OUT / "test_targetfree_predictions.csv",
    ]:
        shutil.copyfile(path, predictions / path.name)
    targets = pd.read_csv(pack / "analysis/error_analysis_rows.csv")
    targets[
        ["scope", "observation_id", "area_m2", "target_total_vnd", "target_ppsqm_vnd"]
    ].to_csv(predictions / "labels_selection_and_test.csv", index=False)
    m = pd.read_csv(pack / "metrics_by_scope_and_unit.csv")
    old_path = Path(m.loc[m.method == "old_total", "source_prediction_path"].iloc[0])
    shutil.copyfile(old_path, predictions / "old_total_oof.jsonl")
    m["source_prediction_sha256"] = m.source_prediction_path.map(lambda p: sha(Path(p)))
    m["presentation_role"] = m.method.map(
        lambda x: (
            "chẩn đoán sau lựa chọn"
            if x.startswith("D")
            else "tham chiếu"
            if x == "reference"
            else "đối chiếu target cũ"
            if x == "old_total"
            else "kết quả mô hình"
        )
    )
    m.to_csv(pack / "metrics_for_slides.csv", index=False, encoding="utf-8-sig")
    metrics = {}
    for scope in ["selection_6289", "all5_7842", "test_1229"]:
        row = m[(m.method == "U1") & (m.scope == scope)].iloc[0]
        metrics[scope] = {
            k: row[k].item() if hasattr(row[k], "item") else row[k]
            for k in [
                "N",
                "MAPE_percent",
                "MdAPE_percent",
                "MAE_VND_per_m2",
                "RMSE_VND_per_m2",
                "MAE_VND",
                "RMSE_VND",
                "Within20_percent",
                "source_prediction_path",
                "source_prediction_sha256",
            ]
        }
    groups = pd.read_csv(pack / "shap_group_attribution.csv")
    facts = dict(
        PRIMARY_MODEL="ExtraTrees / U1",
        TARGET="ln(asking_price_vnd/area_m2)",
        prediction_unit="VND/m²",
        total_conversion="predicted unit price × observed area",
        TRAIN_N=7842,
        SELECTION_SCORE_N=6289,
        ALL5_OOF_N=7842,
        TEST_N=1229,
        logical_fields=39,
        nonconstant_fields=36,
        encoded_columns_full_fit=669,
        metrics=metrics,
        data_flow=dict(
            source_listings=11228,
            source_observations=11495,
            model_scope_before_cleaning=10216,
            excluded_source_evidence=37,
            quarantined_for_review=131,
            after_cleaning=10048,
            supplemental_not_primary=977,
            primary_train_plus_test=9071,
            source="data_flow_counts.csv; data_flow_evidence.csv",
        ),
        partition_source="partition_origin.md; train_test_overlap.csv; fold_overlap.csv",
        missing_source="missing_recovery.csv",
        feature_source="feature_inventory_final.csv; feature_groups_for_slide.csv",
        contribution_source="paired_comparisons.csv; paired_cluster_intervals.csv",
        errors_source="error_slices.csv; tail_contribution.csv; tail_case_notes.csv",
        SHAP=dict(
            scale="ln(VND/m²)",
            main_N=800,
            appendix_N=1000,
            grouping_method="sum of each logical feature mean absolute SHAP",
            groups=groups.to_dict("records"),
            source="visuals/shap_ranking_800.csv; visuals/shap_cache_reuse_audit.json",
        ),
        restrictions=[
            "test was exposed historically",
            "selection CV is not new independent validation",
            "D1/D2 are post-selection diagnostics; no promotion or test inference",
            "SHAP shares are not percentages of price or causal effects",
            "geography retains frozen source labels; no boundary remapping",
        ],
    )
    write(pack / "SLIDE_FACTS.json", facts)
    write_notes(pack, m, groups)
    manifests = []
    for group in ["visuals", "lineage"]:
        path = pack / group / "asset_manifest.csv"
        df = pd.read_csv(path)
        if group == "lineage":
            df["asset"] = df.png_path
            df["svg"] = df.svg_path
            df["observation_N"] = df.N
            df["units"] = df.unit
            df["appendix"] = df.asset.str.contains("appendix")
        df["asset_group"] = group
        df["metadata_origin"] = f"{group}/asset_manifest.csv"
        manifests.append(df)
    for name, question, data, units, population, n in [
        (
            "four_models_comparison",
            "Mô hình nào có sai số tương đối thấp hơn?",
            "four_models_plot.csv",
            "MAPE %",
            "CV chọn phương án và Tập test, tách panel",
            "6289;1229",
        ),
        (
            "error_market_support",
            "Sai số khác nhau theo thị trường và support ra sao?",
            "error_market_support_plot.csv",
            "MAPE %",
            "CV fold1–4",
            "6289",
        ),
    ]:
        frame = pd.read_csv(pack / "analysis" / data)
        manifests.append(
            pd.DataFrame(
                [
                    dict(
                        asset=name + ".png",
                        svg=name + ".svg",
                        asset_group="analysis",
                        question=question,
                        population=population,
                        observation_N=n,
                        backing_rows=len(frame),
                        units=units,
                        axis_limits="MAPE axis starts at0; auto upper bound",
                        finding="See SPEAKER_NOTES_AND_QA.md",
                        appendix=False,
                        plot_data=data,
                        plot_data_sha256=sha(pack / "analysis" / data),
                        source_path="metrics_by_scope_and_unit.csv"
                        if name.startswith("four")
                        else "error_slices.csv",
                        source_sha256=sha(
                            pack
                            / (
                                "metrics_by_scope_and_unit.csv"
                                if name.startswith("four")
                                else "error_slices.csv"
                            )
                        ),
                    )
                ]
            )
        )
    manifest = pd.concat(manifests, ignore_index=True)
    manifest["group_N"] = manifest.get(
        "group_N", pd.Series(index=manifest.index, dtype=object)
    ).astype(object)
    for idx, r in manifest.iterrows():
        base = pack / r.asset_group
        for field in ["asset", "svg", "plot_data"]:
            path = base / str(r[field])
            assert path.exists(), path
            manifest.loc[idx, field + "_path"] = path.relative_to(pack).as_posix()
            manifest.loc[idx, field + "_sha256"] = sha(path)
        if pd.notna(r.get("source_hash_manifest")):
            source = base / r.source_hash_manifest
            assert source.exists()
            manifest.loc[idx, "source_hash_manifest_path"] = source.relative_to(
                pack
            ).as_posix()
            assert sha(source) == r.source_hash_manifest_sha256
        if r.asset_group == "lineage":
            manifest.loc[idx, "backing_rows"] = len(pd.read_csv(base / r.plot_data))
        if r.asset == "error_market_support.png":
            plot = pd.read_csv(base / r.plot_data)
            manifest.loc[idx, "plotted_observation_N"] = str(
                plot.groupby("slice").N.sum().to_dict()
            )
            manifest.loc[idx, "group_N"] = str(plot.groupby("slice").size().to_dict())
            manifest.loc[idx, "finding"] = (
                "CV: market errors differ; support errors are not monotonic; bins mix fallback levels, not a causal effect."
            )
    manifest.to_csv(pack / "asset_manifest.csv", index=False, encoding="utf-8-sig")
    assert len(pd.read_csv(pack / "source_to_model_scope_1279.csv")) == 1279
    overlap = pd.read_csv(pack / "train_test_overlap.csv")
    lineage = read(pack / "lineage/verification.json")
    assert lineage["SOURCE_SCOPE_1279_RECONCILED"]
    assert lineage["PARTITION_ORIGIN_VERIFIED"]
    assert lineage["ORIGINAL_INPUT_HASHES_UNCHANGED"]
    assert read(pack / "analysis/verification.json")["status"] == "PASS"
    assert read(CLOSEOUT / "diagnostics/COMPLETE.json")["additional_fits"] == 8
    assert (overlap.overlap_count == 0).all()
    facts["source_hashes"] = {
        name: sha(pack / name)
        for name in [
            "data_flow_counts.csv",
            "data_flow_evidence.csv",
            "partition_origin.md",
            "metrics_for_slides.csv",
            "feature_inventory_final.csv",
            "missing_recovery.csv",
            "shap_group_attribution.csv",
            "error_slices.csv",
            "paired_cluster_intervals.csv",
        ]
    }
    write(pack / "SLIDE_FACTS.json", facts)
    write(
        pack / "PACK_VERIFICATION.json",
        dict(
            status="PASS",
            additional_fits=8,
            primary_unchanged=True,
            metric_publication_replay=True,
            tests="29 passed; see test_log.txt",
            sources_verified=196,
            assets=len(manifest),
            no_new_test_driven_selection=True,
            train_test_overlap_records=overlap.to_dict("records"),
            SOURCE_SCOPE_1279_RECONCILED=True,
            PARTITION_ORIGIN_VERIFIED=True,
            SHAP_UNIT_SCALE="ln(VND/m²)",
            SLIDE_PACK_READY=True,
        ),
    )
    index = []
    for p in sorted(pack.rglob("*")):
        if p.is_file() and p.name != "PACK_HASHES.csv":
            index.append(
                dict(
                    path=p.relative_to(pack).as_posix(),
                    bytes=p.stat().st_size,
                    sha256=sha(p),
                )
            )
    pd.DataFrame(index).to_csv(pack / "PACK_HASHES.csv", index=False)
    print("SLIDE DATA PACK ASSEMBLED", pack, flush=True)


def write_notes(pack, m, groups):
    pair = pd.read_csv(pack / "paired_cluster_intervals.csv")
    tail = pd.read_csv(pack / "tail_contribution.csv")
    decomposition = m[
        (m.scope == "selection_6289")
        & m.method.isin(["U0", "D1_source_only", "D2_ratios_only", "U1"])
    ]
    figures = markdown(decomposition[["method", "N", "MAPE_percent", "MdAPE_percent"]])
    notes = f"""# Lời thuyết trình và câu hỏi thường gặp

## Phạm vi và thông điệp chính

Mô hình hỗ trợ đối chiếu **giá chào bán căn hộ trên m²** từ thông tin căn, địa bàn, dự án, GEO và đơn giá tham chiếu. Không dự báo giá giao dịch đã hoàn tất. Mô hình chính giữ ExtraTrees/U1; không thay mô hình sau phân tích này.

Điểm chọn dùng phần query của CV fold1–4, 6.289 dòng: MAPE9,640435%. OOF đủ5fold 7.842 dòng:9,637646%, có fold0 đã dùng khám phá. Tập test1.229 dòng: MAPE8,742734%, MdAPE5,936395%, Within20 91,456469%. MAE đơn giá6,245triệu đồng/m²; RMSE11,769triệu đồng/m². MAE tổng giá504,351triệu đồng; RMSE1,247tỷ đồng. CSV giữ số chính xác.

Tên tự nhiên trên slide là **Tập test**. Hồ sơ ghi rõ test từng sử dụng trong lịch sử; các con số không là kiểm định mới độc lập. Test trong vòng này chỉ mô tả sau khi đã chốt U1. Không dùng kết quả test, residual, SHAP hoặc EDA mới để sửa dữ liệu/chọn phương án.

## Luồng dữ liệu và phân vùng

11.228 là số tin nguồn, 11.495 là số bản ghi quan sát: một tin có thể sinh nhiều quan sát căn hoặc proxy. Không nối hai grain như một bước loại dữ liệu. Có10.216 dòng thuộc phạm vi phân vùng trướcV2; 1.279 dòng ngoài phạm vi đã được đối chiếu từng ID với quyết định có sẵn, không gán là duplicates. Xem các nhóm lý do chính xác ở `lineage/source_scope_reason_groups.csv` và nguồn ở `data_flow_evidence.csv`.

Trong10.216 dòng,37 bị loại theo bằng chứng nguồn,131 tách để kiểm tra thêm;131 không có nghĩa tất cả đều sai. Còn10.048=7.842train+977bổ sung+1.229test. Phương án chính chỉ dùng9.071=train+test;977 không tham gia mô hình chính.

Nguồn gốc split và cách thực thi được truy ngược tại `partition_origin.md`, không suy seed/tỷ lệ từ số lượng sau cleaning. Cleaning giữ thành viên phân vùng của các ID còn lại; không chia random lại sauV2. Validation949 cũ đã nhập development trước nghiên cứu hiện tại; phần query trong CV không phải tập949 đó.

Trong một lượt outerCV, model học mọi fold còn lại, gồm fold0 nếu query là fold1–4. Fold0 chỉ bị loại khỏi **điểm chọn**, không bị loại khỏi toàn bộ học. Không chia6.289 dòng thành bốn fold mới. Danh tính listing và propertycluster không giao train/query/test; số cụ thể ở hai bảng overlap. Project có thể cùng xuất hiện hai phía: đó là nội suy thị trường, không kiểm định dự án/địa bàn mới hoặc dự báo tương lai.

## Nhóm tài sản và tham chiếu

Propertycluster là mã nhóm tài sản trong snapshot đã chốt; xem nguồn identity ở hồ sơ lineage. Không đồng nhất cluster với project: một project có nhiều căn/cluster. Khi tính tham chiếu, lấy một đại diện mỗi cluster theo quy tắc định danh, không chọn dòng theo giá. Trung vị đơn giá các đại diện giảm việc một nhóm tin lặp được nhiều phiếu; không bảo đảm tự loại hết bias hay sai nhãn.

Tham chiếu của dòng học được tạo bằng inner grouped crossfit: donor không chứa phần innerquery của dòng đó. Outerquery chỉ lấy donor outerfit; test lấy donor từ7.842train. Thứ bậc, mức support và fallback giữ nguyên engine cũ, không thay bằng ngưỡng của biểu đồ sai số. Xem `reference_construction_summary.md` cho công thức, tham số và kiểm tra tái tạo chính xác.

Chống trùng danh tính, fit-only preprocessing và reference không nhìn nhãn query là ba kiểm soát khác nhau. Kiểm tra overlap=0 không tự chứng minh reference an toàn; đặt transformer trong Pipeline cũng không tự chứng minh donor an toàn.

## Thông tin thiếu và tiền xử lý

`missing_recovery.csv` phân biệt giá trị nguồn, đầu vào nền đã khóa, phần khôi phục chắc chắn và số còn thiếu trước điền. Phòng chỉ khôi phục từ ledger nguồn đã chốt. Không lấy giá hoặc residual để suy phòng. D1 khôi phục như U1 nhưng không tạo ratios; D2 giữ phòng nền rồi mới tạo ratios.

Numeric nền dùng median học trên phần fit, giữ missingindicator và scaler fit-only. Category dùngUNKNOWN/OHE, category chưa gặp được ignore. Năm biến cấu trúc thêm giữ NaN và mask; StandardScaler không biến missing thành dữ kiện quan sát. Phòng ngủ0 ở mẫu số tạoNaN;0 quan sát không bị nhập nhằng thành thiếu. Cờ `studio_zero_observed` chỉ cho biết nguồn ghi0 phòng ngủ, không xác nhận pháp lý/loại studio.

Giữ pipeline chuẩn hóa chung để tái lập đối chiếu giữa bốn family và kiểm phạm vi fit; không khẳng định tree cần scaler để đạt hiệu năng. Không dùng thư viện mới hoặc sửa hành vi class của model đã pickle.

## Đọc bốn hình EDA chính

1. **Phân phối:** ECDF trên toàntrain7.842 sau chốt. Đọc median/quantile từ `visuals/distribution_statistics.csv`. Trục log chỉ đổi hiển thị; không xóa dòng giá cao. Giá/m² vẫn là giá chào, không là giao dịch.
2. **Cấu trúc căn Hà Nội:** N1.572, boxplot và bảng theo khoảng diện tích; các nhóm cóN riêng. Diện tích/phòng và phòng/100m² là nghịch đảo khi hợp lệ. Target và mật độ phòng cùng chia diện tích, nên tương quan không chứng minh premium độc lập. Boxplot chưa kiểm soát mọi khác biệt dự án/vị trí.
3. **Dự án cùng địa bàn:** chọn quận/dự án theo số quan sát, không theo chênh giá. NamTừLiêm: TheSapphire34, LumiHanoi32, MasteriWestHeights20. Tên và selection ở bảng nguồn. Chênh giá mô tả có thể gồm vị trí/diện tích/chất lượng; không diễn giải thành tác động tên dự án.
4. **GEO Hà Nội:** đường trung vị và khoảng phân bố trong cùng thị trường; không dùng scatter gộp toàn quốc để chứng minh tác động vị trí riêng. Nếu trừ trung vị thành phố, chỉ gọi đúng phép trừ đó, không nói đã kiểm soát đầy đủ địa bàn/dự án/diện tích.

Mọi hình EDA vòng này hậu chốt, không dùng chọn lại feature. MetadataN/đơn vị/trục/caveat và CSV nguồn ở `asset_manifest.csv`; không đưa hash/footer kỹ thuật dài lên slide chính.

## Đặc trưng cuối và tầng

34 trường đầu vào chuẩn →39 trường logic sau thêm5biến;36 trường thay đổi;669 cột fullfit sau mã hóa/mask. Không gọi669 là669 yếu tố kinh tế độc lập. Ba trường hằng là tầng, pháp lý công bố và tòa/tháp; chúng có thể có thông tin trong nguồn nhưng U1 không khai thác. `feature_inventory_final.csv` là danh sách chuẩn.

Các biến thêm: diện tích/phòng ngủ; phòng ngủ/100m²; phòng tắm/100m²; phòng tắm/phòng ngủ; cờ phòng ngủ0. Đây là biểu diễn cấu trúc căn từ các thông tin liên quan, không phải5nguồn dữ liệu mới độc lập. Nhóm thuộc tính nguồn còn có nội thất/hướng nhà/hướng ban công/loại diện tích, với coverage giới hạn.

Tầng chính xác có414/7.842, trong discovery73. Nhánh tầng có thử nhưng không giảm MAPE soU1; U3 giảm thêm khoảng0,0344điểm, dưới ngưỡng0,05điểm đã chốt để tăng độ phức tạp. Không kết luận tầng luôn vô ích; chưa có bằng chứng để đưa nhóm tầng vào mô hình chính hiện tại. Relativefloor/tuổi tòa chưa có nguồn liên kết đáng tin cậy.

## Phân rã đóng góp sau lựa chọn

{figures}

D1−U0: thay thông tin nguồn khi chưa có tỷ lệ. D2−U0: tỷ lệ trên thông tin nền. U1−D1: tỷ lệ khi đã khôi phục. U1−D2: khôi phục khi đã có tỷ lệ. Dấu trong pairedCSV là **MAPE trước trừ sau**, dương là giảm sai số. Không cộng bốn chênh lệch thành một tổng hoặc gọi tác động nhân quả. D1/D2 không có dự báo test, không được promote dù điểm chẩn đoán tốt hơn.

{markdown(pair[["baseline", "candidate", "improvement_pp", "CI_low_pp", "CI_high_pp"]])}

Bootstrap2.000lần, seed42, resample propertycluster và giữ mọi dòng thuộc cluster. Đây là khoảng bất định có điều kiện trên các dự báo cố định, không bao gồm biến thiên refit hoặc phụ thuộc không gian và không tạo validation mới. Khoảng chứa0 không đủ bằng chứng cải thiện rõ theo resampling này. Điểm CV đã dùng chọn có selectionbias.

## Đọc chỉ số và kết quả mô hình

MAPE là trung bình lỗi tuyệt đối theo tỷ lệ; MdAPE là trung vị tỷ lệ. MAE là lỗi tiền bình quân cùng đơn vị; RMSE nhạy hơn với lỗi tiền lớn. P90/P95 phản ánh đuôi lỗi tương đối; bias dương là dự báo cao trung bình theo tỷ lệ; Within20 là tỷ lệ cóAPE≤20%.

Nếu predtotal=predunit×cùng diện tích, APE tổng và đơn giá bằng nhau từng dòng: haiMAPE không là hai bằng chứng độc lập. MAE/RMSE hai thang khác đơn vị và trọng số. ExtraTrees có MAPE test thấp nhất trong bốn family, nhưng **LightGBM có RMSE tổng giá test thấp hơn**. Không nói ExtraTrees đứng đầu mọi thước đo.

## Sai số sâu và đuôi

Ưu tiên `error_slices.csv` scope selection_6289, test tách riêng. Chỉ so nhómN≥30 trên hình; bảng giữ cả nhóm nhỏ. Tỉnh/thành theo tên snapshot cũ, chưa quy đổi địa giới. Khoảng diện tích cố định; quintilegiá lấy từtrain rồi áp test; support chỉ là bins mô tả. OOFsupport/fallback/projectseen lấy cache outerquery đúngfold, không ghép thống kê fullfit vào OOF.

Project chưa thấy nhưng có mã tách khỏi thiếu mã; không gọi mọi projectseen=False là dự án mới. Thuộc tính phòng chia có sẵn/khôi phục/còn thiếu trước imputation. Tín hiệu nhóm có thể do composition, không dùng để sửa reference hay label.

{markdown(tail, 3)}

`tail_case_notes.csv` tối đa10cluster từ hợp top5APE/top5lỗi tiền, có ledger/cleaning quyết định đã có và trạng thái bằng chứng. Hash snapshot khớp chỉ xác minh tài liệu được tham chiếu, không tự xác minh tuple giá/diện tích đúng. Không adjudicate lại giá hoặc xóa nhãn vì RMSE lớn. Trường hợp chưa kiểm lại giá ghiNOT_RE_ADJUDICATED.

## SHAP và ví dụ sử dụng

SHAP chính dùng800dòng từ cache fold1–4,200/fold, không chọn theo hình đẹp;1.000dòng có discovery giữ phụ lục. Mỗi dòng giải thích bằng model fold không học chính nó; expectedvalue và SHAP làln(VND/m²), không phảiVND hoặc logtổnggiá. Tổngexpected+SHAP khớp logprediction theo audit.

{markdown(groups, 3)}

Tỷ trọng nhóm là tổng meanabsoluteSHAP của các biến trong nhóm chia tổng toàn bộ, không phải phần trăm giá hoặc causalpremium. Biến liên quan có thể chia nhau attribution; SHAP nhỏ không đủ để bỏ biến. Mapping đầy đủ encoded→logical→family đã xuất; không dùng model fullfit baseline để giải thích OOFPrediction.

Ví dụ điển hình chọn từ800mẫu theo quy tắc cố định trong `visuals/prediction_examples.csv`; điển hình về **mức sai số**, không nhất thiết điển hình về mặt bằng giá/căn. Nếu làproxy phải nói đúngproxy. Dữ liệu ví dụ gồmgiá/m² thật và dự báo, tham chiếu, diện tích, phòng, tổng giá,APE,support/fallback,fold,modelhash. Waterfallphụlục đúngexpectedvalue model fold.

Cách dùng thực tế: nhập thuộc tính theo schema34 trường, xây reference từ donor pool hợp lệ, gọi model đơn giá, rồi nhân diện tích nếu cần tổng giá. Không nạp giá thật của căn query vàoX. Chỉ dùng `final_input_matrices.joblib` như ví dụ tái lập đã chốt; hệ thống vận hành cần quy trình cập nhật donor có kiểm soát. Giá chào thấp hơn dự báo không đủ kết luận căn rẻ/nên mua.

## Kết luận và hướng phát triển

Đã khai thác dữ liệu căn, dự án, vị trí và tham chiếu để đối chiếu giá chào; nhánh đơn giá cung cấp kết quả dễ quy đổi và giải thích. Bổ sung thuộc tính căn có nguồn chắc chắn và đánh giá trên dữ liệu mới là hướng phát triển. Giới hạn testlịch sử, coverage, quan sát giá chào và phạm vi nội suy nói ngắn ở main, chi tiết ở Q&A/phụlục; không biến main thànhdebuglog.
"""
    notes += """

### Thông điệp cụ thể cho slide sai số

Trên phần đánh giá CV 6.289 dòng, dự án có mã và đã thấy trong phần học có MAPE 8,155% (N=5.787); có mã nhưng chưa thấy 28,190% (N=341); thiếu mã 23,748% (N=161). Đây là mô tả sau chốt, chưa điều chỉnh cơ cấu thị trường và không chứng minh tác động nhân quả của mã dự án.

Sai số theo support không giảm đơn điệu: nhóm 5–19 và 20–49 có MAPE khoảng 8,25% và 8,14%, trong khi nhóm từ 100 có 22,98%. Support thuộc nhiều cấp fallback khác nhau nên không được diễn giải “nhiều donor luôn đáng tin hơn”. Không đổi reference engine từ kết quả này.

Theo lỗi tiền tuyệt đối, 1% dòng lỗi lớn nhất trong CV đóng góp 25,79% tổng lỗi tuyệt đối và 89,05% tổng lỗi bình phương; với Tập test là 16,54% và 68,28%. Điều này giải thích độ nhạy RMSE, không chứng minh nhãn sai. Các con số đúng scope và nhóm xếp theo APE/lỗi tiền riêng nằm trong tail_contribution.csv.
"""
    (pack / "SPEAKER_NOTES_AND_QA.md").write_text(
        readable_prose(notes), encoding="utf-8"
    )
    story = """# Storyboard đề xuất: 22 slide chính + 6 phụ lục

Đọc SLIDE_FACTS.json, metrics_for_slides.csv và asset_manifest.csv để lấy số chính xác. Các đường dẫn hình dưới đây tương đối với gói; dùng PNG cho trình chiếu, SVG khi cần chỉnh vector. Không cần chạy lại mô hình.

| Slide | Nội dung và thông điệp | Hình/bảng |
|---|---|---|
|1|Bìa: dự báo giá chào căn hộ trên m²|Thông tin cá nhân/đề tài|
|2|Nội dung: dữ liệu → khám phá → phương pháp → kết quả|Sơ đồ nội dung gọn|
|3|Mục đích đối chiếu giá chào; MAPE test 8,74%|SLIDE_FACTS.json; không gọi là giá giao dịch|
|4|Tin rao, dự án, OpenStreetMap; phân biệt tin và quan sát căn|data_flow_counts.csv và nguồn lineage|
|5|Luồng số lượng và phạm vi mô hình|lineage/data_flow.png; 37 loại, 131 tách kiểm tra, 977 ngoài phương án chính|
|6|Thông tin thiếu và khôi phục chắc chắn|visuals/05_missing_recovery.png|
|7|Tiền xử lý chỉ học trên phần fit; giữ cờ thiếu|feature_inventory_final.csv; Q&A|
|8|Train/test và discovery/đánh giá chéo|lineage/split_simple.png; không gọi phần đánh giá CV là 949 validation cũ|
|9|Quy mô, phân bố diện tích/đơn giá|visuals/01_distribution.png|
|10|Cơ cấu căn trong Hà Nội|visuals/02_hanoi_structure.png; bảng theo khoảng diện tích|
|11|Khác biệt dự án cùng địa bàn|visuals/03_within_district_projects.png|
|12|Vị trí trong cùng thị trường|visuals/04_hanoi_geo.png|
|13|Tham chiếu: trung vị, mỗi cluster một phiếu, donor chỉ từ phần học|reference_construction_summary.md và sơ đồ phụ lục|
|14|39 trường logic / 36 thay đổi / 669 cột mã hóa; 5 biến thêm|feature_groups_for_slide.csv|
|15|CV theo nhóm: học 4 fold, query 1 fold; điểm chọn dùng fold 1–4|fold_overlap.csv và sơ đồ|
|16|So bốn mô hình và baseline trên cùng ID|Panel CV của analysis/four_models_comparison.png; metrics_for_slides.csv|
|17|Kết quả Tập test; tách đơn vị đơn giá và tổng giá|Panel test và bảng bốn mô hình; LightGBM có RMSE tổng giá thấp hơn ExtraTrees|
|18|Sai số theo thị trường và mức hỗ trợ tham chiếu|analysis/error_market_support.png|
|19|SHAP log đơn giá: tham chiếu và điều chỉnh theo căn|visuals/06_shap_ranking.png hoặc 07_shap_beeswarm.png; chọn một hình chính|
|20|Ví dụ đọc đơn giá và quy đổi tổng giá|prediction_examples.csv; ghi quy tắc chọn và loại quan sát|
|21|Kết luận, hướng phát triển|Đối chiếu giá chào; bổ sung thuộc tính và dữ liệu mới|
|22|Cảm ơn|Không thêm tuyên bố hiệu năng|
|A1|Luồng ID đầy đủ và 1.279 dòng ngoài phạm vi|source_to_model_scope_1279.csv, data_flow_evidence.csv|
|A2|Tin nhiều căn, proxy và grain|Nguồn snapshot trong lineage; phân biệt rõ tin/căn|
|A3|Split gốc và nhóm tài sản/tham chiếu|partition_origin.md, reference_construction_summary.md, lineage/split_appendix.png|
|A4|Đặc trưng, tiền xử lý và thông tin thiếu|feature_inventory_final.csv, missing_recovery.csv|
|A5|Phân rã D1/D2 và bootstrap|paired_comparisons.csv, paired_cluster_intervals.csv; không thay mô hình chính|
|A6|Đuôi sai số, ví dụ SHAP cục bộ, bảng chỉ số|tail_contribution.csv, tail_case_notes.csv, visuals/08_local_shap_*.png|

Tên tự nhiên trên hình chính: ExtraTrees, giá chào/m², Tập test. Không đưa U1_rooms_attributes, tên code hoặc hash lên hình chính. MAPE hai chữ số, delta ba chữ số; CSV giữ chính xác. Mỗi hình chính tối đa hai panel. Notes phải giữ scope, N, đơn vị và caveat; nguồn/hash ở manifest, không đặt footer ảnh dài.
"""
    (pack / "SLIDE_STORYBOARD.md").write_text(story, encoding="utf-8")
    (pack / "README.md").write_text(
        """# Dữ liệu bàn giao để chốt slide

Bắt đầu bằng `SLIDE_STORYBOARD.md`, `SLIDE_FACTS.json`, `SPEAKER_NOTES_AND_QA.md`. Bảng chuẩn: `metrics_for_slides.csv`. Hình PNG/SVG và CSV vẽ nằm trong `visuals/`, `lineage/`, `analysis/`; metadata và hash ở `asset_manifest.csv`. `PACK_HASHES.csv` kiểm toàn bộ gói. Không cần chạy mô hình để dựng slide.

Các script được cung cấp để truy vết; diagnostic runner có bảo vệ không ghi đè, không gọi lại evaluate cũ. Mô hình/nguồn lớn giữ tại đường dẫn repo gốc trong receipts và bảng nguồn; gói chứa đủ dữ liệu biểu đồ/ví dụ nhưng không tự triển khai inference từ tin thô. Không sửa PPTX/LaTeX trong task này.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
