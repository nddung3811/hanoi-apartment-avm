"""Create compact, append-only M0/MR complementarity evidence from saved OOF rows."""

# Narrative report strings are intentionally kept as readable prose.
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
COORD = Path(
    "reports/avm/round2_extension/run_20261012/research_coordination_attempt_001"
)
ATTEMPT = COORD / "m0_mr_complementarity_attempt_002"
ANALYSIS = ATTEMPT / "analysis.json"
PAIRED = ATTEMPT / "paired_m0_mr_oof_rows.jsonl"
OUT_JSON = ATTEMPT / "complementarity_supplement.json"
REPORT = ATTEMPT / "analysis_report_vi.md"
RECEIPT = ATTEMPT / "analysis_receipt.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(x: float) -> float:
    return 100.0 * x


def main() -> None:
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    rows = [
        json.loads(line) for line in PAIRED.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == analysis["scope"]["paired_rows"] == 8035
    assert len({row["observation_id"] for row in rows}) == len(rows)

    m0_ratio = np.asarray([r["m0_prediction_vnd"] / r["target_vnd"] for r in rows])
    mr_ratio = np.asarray([r["mr_prediction_vnd"] / r["target_vnd"] for r in rows])
    m0_log_residual = np.log(m0_ratio)
    mr_log_residual = np.log(mr_ratio)
    m0_ape = np.abs(m0_ratio - 1.0)
    mr_ape = np.abs(mr_ratio - 1.0)
    joint: dict[str, dict[str, int | float]] = {}
    for threshold in (0.2, 0.5, 1.0):
        m0_fail = m0_ape > threshold
        mr_fail = mr_ape > threshold
        key = f"ape_gt_{int(100 * threshold)}pct"
        joint[key] = {
            "both_fail": int(np.count_nonzero(m0_fail & mr_fail)),
            "m0_only_fail": int(np.count_nonzero(m0_fail & ~mr_fail)),
            "mr_only_fail": int(np.count_nonzero(~m0_fail & mr_fail)),
            "neither_fail": int(np.count_nonzero(~m0_fail & ~mr_fail)),
            "m0_failure_rate": float(np.mean(m0_fail)),
            "mr_failure_rate": float(np.mean(mr_fail)),
        }

    supplement = {
        "schema_version": "avm.m0-mr-complementarity-supplement.v1",
        "status": "COMPLETE_DESCRIPTIVE_NO_BLEND_DECISION",
        "scope": {
            "paired_rows": len(rows),
            "property_clusters": analysis["scope"]["property_clusters"],
            "folds": analysis["scope"]["folds"],
            "analysis_fits": 0,
            "heldout_access": False,
        },
        "source_analysis_sha256": sha256(ANALYSIS),
        "source_paired_rows_sha256": sha256(PAIRED),
        "residual_correlations": {
            "pearson_log_residual_m0_vs_mr": float(
                np.corrcoef(m0_log_residual, mr_log_residual)[0, 1]
            ),
            "pearson_absolute_ape_m0_vs_mr": float(np.corrcoef(m0_ape, mr_ape)[0, 1]),
            "definition": "log residual ln(prediction/target); APE abs(prediction-target)/target",
            "interpretation_limit": "Error co-movement is descriptive; it does not establish a causal mechanism or blend weights.",
        },
        "row_wins": {
            "m0_ape_wins": int(np.count_nonzero(m0_ape < mr_ape)),
            "mr_ape_wins": int(np.count_nonzero(mr_ape < m0_ape)),
            "ties": int(np.count_nonzero(m0_ape == mr_ape)),
            "median_ape_gain_when_m0_wins_fraction": float(
                np.median(mr_ape[m0_ape < mr_ape] - m0_ape[m0_ape < mr_ape])
            ),
            "median_ape_gain_when_mr_wins_fraction": float(
                np.median(m0_ape[mr_ape < m0_ape] - mr_ape[mr_ape < m0_ape])
            ),
        },
        "joint_failure_counts": joint,
        "project_support_count_0_vs_1": {
            "count_0": sum(
                int(row["project_outer_fit_support_count"] == 0) for row in rows
            ),
            "count_1": sum(
                int(row["project_outer_fit_support_count"] == 1) for row in rows
            ),
            "reported_bin": "0_1",
            "source_analysis_bin_label": "1 (analysis script pools counts <=1)",
        },
        "overall_point_metrics": analysis["overall"]["overall"],
        "overall_paired_cluster_bootstrap": analysis["overall"][
            "paired_cluster_bootstrap"
        ],
        "population_groups": analysis["population_groups"],
        "support_regimes": analysis["regime_summaries"],
        "support_availability": analysis["feature_support_availability"],
        "interpretation": "M0 is worse on MAPE, MdAPE, MAE, APE tails, within-10/20, and signed percentage bias overall; lower RMSE and higher R2 are tail-sensitive counter-metrics. Each of the three prespecified population groups also has higher MAPE and more APE losses than wins for M0. Saved support regimes provide no supported counterexample. Do not infer causality or estimate a blend from outer OOF.",
    }
    OUT_JSON.write_text(
        json.dumps(supplement, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    overall = analysis["overall"]["overall"]
    boot = analysis["overall"]["paired_cluster_bootstrap"]["metrics"]
    groups = analysis["population_groups"]
    lines = [
        "# So sánh bổ sung M0 và MR trên DEV OOF",
        "",
        "## Phạm vi và kiểm soát",
        "",
        "So sánh paired trên cùng 8.035 DEV OOF IDs, 5 fold và 7.752 property clusters. M0 dùng 30 raw features; MR là T00 với 34. Phân tích dùng các dự đoán đã lưu và pipeline replay; không fit thêm, không mở heldout target và không chọn subgroup theo residual.",
        "",
        "T00 là control. Chênh lệch dưới đây là M0 trừ MR; pp là percentage points. Bootstrap ghép cặp theo property cluster dùng chung 2.000 lần lấy mẫu, seed 42, giữ multiplicity trong cụm. Khoảng percentile mô tả độ nhạy lấy mẫu theo cụm, không phải ngưỡng promotion và không xử lý phụ thuộc không gian giữa các cụm.",
        "",
        "## Kết quả tổng thể",
        "",
        "| Metric | MR / T00 | M0 | Δ M0−MR | Bootstrap CI 95% Δ |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label, scale, unit in (
        ("mape_fraction", "MAPE", 100, "pp"),
        ("mdape_fraction", "MdAPE", 100, "pp"),
        ("mae_vnd", "MAE", 1, "₫"),
        ("p90_ape_fraction", "P90 APE", 100, "pp"),
        ("p95_ape_fraction", "P95 APE", 100, "pp"),
        ("within_10_fraction", "Trong ±10%", 100, "pp"),
        ("within_20_fraction", "Trong ±20%", 100, "pp"),
        ("signed_percentage_bias", "Bias phần trăm có dấu", 1, "pp"),
    ):
        c = overall["control"][key] * scale
        m = overall["candidate"][key] * scale
        d = overall["delta_candidate_minus_control_reported"][key]
        ci = boot[key]["ci95_percentile_reported"]
        if key == "mae_vnd":
            row = f"| {label} | ₫{c / 1e6:,.1f}M | ₫{m / 1e6:,.1f}M | +₫{d / 1e6:,.1f}M | [₫{ci[0] / 1e6:,.1f}M, ₫{ci[1] / 1e6:,.1f}M] |"
        else:
            row = f"| {label} | {c:.3f}{unit} | {m:.3f}{unit} | {d:+.3f}{unit} | [{ci[0]:+.3f}, {ci[1]:+.3f}]{unit} |"
        lines.append(row)
    lines.extend(
        [
            "",
            f"Point ΔMAPE là **{overall['delta_candidate_minus_control_reported']['mape_fraction']:+.3f}pp**; bootstrap mean Δ là **{boot['mape_fraction']['mean_delta_reported']:+.3f}pp** (CI [{boot['mape_fraction']['ci95_percentile_reported'][0]:+.3f}, {boot['mape_fraction']['ci95_percentile_reported'][1]:+.3f}]). M0 giảm RMSE khoảng ₫{abs(overall['delta_candidate_minus_control_reported']['rmse_vnd']) / 1e6:,.1f}M nhưng các MAE, MAPE/MdAPE, P90/P95 APE, within-10/20 và bias đều xấu hơn. RMSE/R² là counter-metrics chịu ảnh hưởng lớn của đuôi; chúng không đảo kết luận theo các lỗi phần trăm/MAE.",
            "",
            "M0 có APE nhỏ hơn ở 3.473/8.035 dòng; MR thắng 4.562. Median APE giảm ở các dòng M0 thắng là {:.2f}pp, trong khi median APE giảm ở các dòng MR thắng là {:.2f}pp. Tương quan Pearson giữa log residual là {:.3f}, giữa APE là {:.3f}; sai số hai model thường đi cùng nhau.".format(
                pct(supplement["row_wins"]["median_ape_gain_when_m0_wins_fraction"]),
                pct(supplement["row_wins"]["median_ape_gain_when_mr_wins_fraction"]),
                supplement["residual_correlations"]["pearson_log_residual_m0_vs_mr"],
                supplement["residual_correlations"]["pearson_absolute_ape_m0_vs_mr"],
            ),
            "",
            "| APE vượt ngưỡng | Cả hai lỗi | Chỉ M0 | Chỉ MR | Không lỗi | Tỷ lệ lỗi M0 / MR |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, label in (
        ("ape_gt_20pct", ">20%"),
        ("ape_gt_50pct", ">50%"),
        ("ape_gt_100pct", ">100%"),
    ):
        x = joint[k]
        lines.append(
            f"| {label} | {x['both_fail']:,} | {x['m0_only_fail']:,} | {x['mr_only_fail']:,} | {x['neither_fail']:,} | {pct(x['m0_failure_rate']):.2f}% / {pct(x['mr_failure_rate']):.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Ba nhóm cohort đã định trước",
            "",
            "| Nhóm | n (cụm) | MAPE MR → M0 (Δpp) | MdAPE Δpp | MAE Δ | P95 APE Δpp | Bias MR → M0 | M0 thắng / MR thắng |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ("old_overlap", "new_clean", "new_proxy"):
        result = groups[key]
        x = result["overall"]
        wins = result["row_wins_and_magnitudes"]
        row = (
            f"| {key} | {result['n_observations']:,} ({result['n_property_clusters']:,}) | "
            f"{pct(x['control']['mape_fraction']):.2f}% → {pct(x['candidate']['mape_fraction']):.2f}% ({x['delta_candidate_minus_control_reported']['mape_fraction']:+.2f}) | "
            f"{x['delta_candidate_minus_control_reported']['mdape_fraction']:+.2f} | ₫{x['delta_candidate_minus_control_reported']['mae_vnd'] / 1e6:+,.1f}M | "
            f"{x['delta_candidate_minus_control_reported']['p95_ape_fraction']:+.2f} | "
            f"{x['control']['signed_percentage_bias']:+.2f}% → {x['candidate']['signed_percentage_bias']:+.2f}% | "
            f"{wins['m0_ape_wins']:,} / {wins['mr_ape_wins']:,} |"
        )
        lines.append(row)
    lines.extend(
        [
            "",
            "`new_clean` MAPE Δ bootstrap 95% CI is [{:.2f}, {:.2f}]pp; its bias rises from +7.451% to +8.689%. Thus the reference-anchor anomaly does not produce a complementary M0 advantage on this DEV OOF comparison. This association does not establish why the errors occur.".format(
                *groups["new_clean"]["paired_cluster_bootstrap"]["metrics"][
                    "mape_fraction"
                ]["ci95_percentile_reported"]
            ),
            "",
            "## Dải hỗ trợ có sẵn",
            "",
            "Các dải được mô tả bằng raw saved scope của T00; không dựng lại reference engine. Dấu ΔMAPE dưới đây là pp; thắng/thua là số dòng theo APE và không bootstrap riêng từng lát.",
            "",
            "| Dải | n (cụm) | ΔMAPE pp | Bias Δ pp | M0 thắng / MR thắng |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    support = analysis["regime_summaries"]
    for regime, names in (
        ("project_support_band", ("1", "2_5", "6_20", "21_plus")),
        ("reference_support_band", ("0_1", "2_5", "6_20", "21_plus")),
        ("geo_missing_band", ("0", "4_plus")),
        ("reference_fallback_level", ("project", "city_district", "city")),
    ):
        for name in names:
            result = support[regime][name]
            delta = result["delta_candidate_minus_control_reported"]
            wins = result["row_wins_and_magnitudes"]
            lines.append(
                f"| {regime}: {name} | {result['n_observations']:,} ({result['n_property_clusters']:,}) | "
                f"{delta['mape_fraction']:+.2f} | {delta['signed_percentage_bias']:+.2f} | "
                f"{wins['m0_ape_wins']:,} / {wins['mr_ape_wins']:,} |"
            )
    lines.extend(
        [
            "",
            "M0 không có lợi thế ở các dải project support: ΔMAPE +1.23pp ở support=1, +4.26pp ở 2–5, +1.60pp ở 6–20 và +0.40pp ở 21+. Nhóm reference-support ≥21 gần trung tính hơn (−0.17pp) nhưng M0 vẫn có 1.262 thắng so với 1.380 thua; đây không phải bằng chứng về một chế độ thắng đủ rõ để cân nhắc blend. Các lát city/global rất nhỏ (87/1 dòng) và không diễn giải như kết quả ổn định. GEO missingness chỉ là proxy thiếu giá trị, không đo độ chính xác tọa độ/chất lượng nguồn. Effective sample size và selected-donor similarity không có trong artifacts; không chạy lại engine để tạo chúng.",
            "",
            "## Kết luận và giới hạn",
            "",
            "Phân loại: **M0 không cho tín hiệu bổ sung hữu ích so với MR trong dữ liệu OOF này; không mở thử nghiệm blend từ các kết quả outer OOF**. Đây là kết luận mô tả theo cohort/fold cố định, không phải tuyên bố nhân quả hay quyết định triển khai. Không ước lượng trọng số blend. T00 vẫn là model được giữ làm control; mọi quyết định promotion thuộc root.",
            "",
            "Nguồn và hashes đầy đủ nằm trong `analysis_receipt.json`; metrics/bootstrap và dải mô tả có thể tái dựng từ `analysis.json` và `paired_m0_mr_oof_rows.jsonl`.",
        ]
    )
    report_text = "\n".join(lines) + "\n"
    report_text = report_text.replace("support=1", "support=0–1")
    report_text = report_text.replace(
        "project_support_band: 1", "project_support_band: 0–1"
    )
    extra = [
        "",
        "### Làm rõ dải support và độ bất định RMSE",
        "",
        f"Nhãn project support `1` trong analysis JSON gom count 0 và 1 (điều kiện count <=1); cách ghi đúng là `0–1`. Trong 8.035 dòng có {supplement['project_support_count_0_vs_1']['count_0']} dòng count 0 và {supplement['project_support_count_0_vs_1']['count_1']} dòng count 1.",
        "",
        f"Khoảng bootstrap 95% cho ΔRMSE là [₫{boot['rmse_vnd']['ci95_percentile_reported'][0] / 1e6:,.1f}M, ₫{boot['rmse_vnd']['ci95_percentile_reported'][1] / 1e6:,.1f}M], bao gồm 0; point RMSE thấp hơn của M0 không phải cải thiện ổn định.",
        "",
        "| Ngưỡng | Chỉ M0 lỗi (% rows) | Chỉ MR lỗi (% rows) | Failure rate M0 / MR |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("ape_gt_20pct", ">20%"),
        ("ape_gt_50pct", ">50%"),
        ("ape_gt_100pct", ">100%"),
    ):
        x = joint[key]
        extra.append(
            f"| {label} | {pct(x['m0_only_fail'] / len(rows)):.2f}% | "
            f"{pct(x['mr_only_fail'] / len(rows)):.2f}% | "
            f"{pct(x['m0_failure_rate']):.2f}% / {pct(x['mr_failure_rate']):.2f}% |"
        )
    REPORT.write_text(report_text + "\n".join(extra) + "\n", encoding="utf-8")

    receipt = {
        "schema_version": "avm.m0-mr-complementarity-receipt.v1",
        "status": "COMPLETE_DESCRIPTIVE_NO_BLEND_DECISION",
        "classification": "M0_NO_USEFUL_COMPLEMENTARITY_SIGNAL; RETAIN_T00_CONTROL",
        "artifacts": {
            str(path.resolve().relative_to(ROOT)).replace("\\", "/"): sha256(
                path.resolve()
            )
            for path in (
                Path("scripts/analyze_data_v2_m0_mr_complementarity.py"),
                Path("scripts/summarize_data_v2_m0_mr_complementarity.py"),
                ANALYSIS,
                PAIRED,
                OUT_JSON,
                REPORT,
            )
        },
        "primary_fit_bindings": analysis["input_bindings"],
        "method": {
            "exact_paired_rows": 8035,
            "property_cluster_bootstrap_draws": 2000,
            "seed": 42,
            "bootstrap_scope": "overall and the three prespecified groups; support-regime summaries are descriptive point estimates only",
            "analysis_fit_count": 0,
            "heldout_targets_accessed": False,
        },
        "limitations": analysis["uncertainty_and_limitations"],
    }
    RECEIPT.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "receipt": str(RECEIPT),
                "report_sha256": sha256(REPORT),
                "receipt_sha256": sha256(RECEIPT),
                "supplement_sha256": sha256(OUT_JSON),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
