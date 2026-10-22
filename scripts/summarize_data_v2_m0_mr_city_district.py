"""Summarize the saved city_district fallback slice without refitting models."""

# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
ATTEMPT = Path(
    "reports/avm/round2_extension/run_20261012/research_coordination_attempt_001/m0_mr_complementarity_attempt_002"
)
ANALYSIS = ATTEMPT / "analysis.json"
PAIRED = ATTEMPT / "paired_m0_mr_oof_rows.jsonl"
SUPPLEMENT = ATTEMPT / "city_district_revision_supplement.json"
REPORT = ATTEMPT / "city_district_revision_vi.md"
RECEIPT = ATTEMPT / "city_district_revision_receipt.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {"n_observations": 0, "n_property_clusters": 0}
    target = np.asarray([float(r["target_vnd"]) for r in rows])
    m0 = np.asarray([float(r["m0_prediction_vnd"]) for r in rows])
    mr = np.asarray([float(r["mr_prediction_vnd"]) for r in rows])
    m0_signed = (m0 - target) / target
    mr_signed = (mr - target) / target
    m0_ape = np.abs(m0_signed)
    mr_ape = np.abs(mr_signed)
    m0_wins = m0_ape < mr_ape
    mr_wins = mr_ape < m0_ape
    m0_gain = mr_ape[m0_wins] - m0_ape[m0_wins]
    mr_gain = m0_ape[mr_wins] - mr_ape[mr_wins]
    return {
        "n_observations": len(rows),
        "n_property_clusters": len({str(r["property_cluster_id"]) for r in rows}),
        "mr": {
            "mape_pct": float(np.mean(mr_ape) * 100),
            "mdape_pct": float(np.median(mr_ape) * 100),
            "p95_ape_pct": float(np.quantile(mr_ape, 0.95) * 100),
            "signed_percentage_bias_pct": float(np.mean(mr_signed) * 100),
        },
        "m0": {
            "mape_pct": float(np.mean(m0_ape) * 100),
            "mdape_pct": float(np.median(m0_ape) * 100),
            "p95_ape_pct": float(np.quantile(m0_ape, 0.95) * 100),
            "signed_percentage_bias_pct": float(np.mean(m0_signed) * 100),
        },
        "delta_m0_minus_mr": {
            "mape_pp": float(np.mean(m0_ape - mr_ape) * 100),
            "mdape_pp": float((np.median(m0_ape) - np.median(mr_ape)) * 100),
            "p95_ape_pp": float(
                (np.quantile(m0_ape, 0.95) - np.quantile(mr_ape, 0.95)) * 100
            ),
            "signed_percentage_bias_pp": float(np.mean(m0_signed - mr_signed) * 100),
        },
        "ape_wins": {
            "m0": int(np.count_nonzero(m0_wins)),
            "mr": int(np.count_nonzero(mr_wins)),
            "ties": int(np.count_nonzero(~m0_wins & ~mr_wins)),
            "m0_win_ape_gain_pct_q10_q50_q90": [
                float(x * 100) for x in np.quantile(m0_gain, [0.1, 0.5, 0.9])
            ]
            if m0_gain.size
            else [],
            "mr_win_ape_gain_pct_q10_q50_q90": [
                float(x * 100) for x in np.quantile(mr_gain, [0.1, 0.5, 0.9])
            ]
            if mr_gain.size
            else [],
        },
    }


def main() -> None:
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    all_rows = [
        json.loads(line) for line in PAIRED.read_text(encoding="utf-8").splitlines()
    ]
    assert len(all_rows) == 8035
    tier_rows = [
        row for row in all_rows if row["reference_fallback_level"] == "city_district"
    ]
    groups = ("old_overlap", "new_clean", "new_proxy")
    by_group = {
        group: summarize([r for r in tier_rows if r["population_group"] == group])
        for group in groups
    }
    tier_summary = summarize(tier_rows)
    assert (
        tier_summary["n_observations"]
        == analysis["regime_summaries"]["reference_fallback_level"]["city_district"][
            "n_observations"
        ]
    )
    result = {
        "schema_version": "avm.m0-mr-city-district-revision.v1",
        "status": "COMPLETE_DESCRIPTIVE_SUBGROUP_SUPPLEMENT",
        "classification": "COUNTEREXAMPLE_TO_NO_REGIME_ADVANTAGE; NESTED_FIXED_BLEND_RESEARCH_MAY_BE_CONSIDERED_BY_ROOT",
        "scope": {
            "fallback_level": "city_district",
            "paired_dev_oof_rows": tier_summary["n_observations"],
            "property_clusters": tier_summary["n_property_clusters"],
            "analysis_fit_count": 0,
            "heldout_access": False,
        },
        "source_analysis_sha256": sha256(ANALYSIS),
        "source_paired_rows_sha256": sha256(PAIRED),
        "city_district_overall": tier_summary,
        "city_district_by_population_group": by_group,
        "population_group_all_tier_counts": {
            group: summarize([r for r in all_rows if r["population_group"] == group])[
                "n_observations"
            ]
            for group in groups
        },
        "interpretation": "City-district fallback is a measured counterexample: aggregate M0 MAPE is lower than MR in this 552-row slice. This supports examining a fixed global blend learned only inside nested inner scopes, but outer-OOF results do not set a blend weight or show that blending will improve. Group splits are descriptive and may be small; no causal claim.",
    }
    SUPPLEMENT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Bổ sung quyết định: fallback `city_district`",
        "",
        "## Lý do cập nhật",
        "",
        "Báo cáo paired tổng thể đã ghi các dải project support và fallback riêng. Lát `city_district` là phản ví dụ có ý nghĩa đối với câu kết luận rộng rằng không có regime nào M0 có lợi thế: M0 có MAPE thấp hơn MR trong lát này. Đây là phát hiện mô tả từ các OOF rows đã lưu, không phải bằng chứng rằng fixed blend sẽ cải thiện.",
        "",
        "| Slice | n (cụm) | MR MAPE / MdAPE / P95 / bias | M0 MAPE / MdAPE / P95 / bias | Δ MAPE / MdAPE / P95 / bias | M0 thắng / MR thắng | ΔAPE gain q10 / median / q90 khi thắng (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stat in [("city_district overall", tier_summary), *by_group.items()]:
        mr = stat["mr"]
        m0 = stat["m0"]
        delta = stat["delta_m0_minus_mr"]
        wins = stat["ape_wins"]
        lines.append(
            f"| {label} | {stat['n_observations']:,} ({stat['n_property_clusters']:,}) | "
            f"{mr['mape_pct']:.2f}% / {mr['mdape_pct']:.2f}% / {mr['p95_ape_pct']:.2f}% / {mr['signed_percentage_bias_pct']:+.2f}% | "
            f"{m0['mape_pct']:.2f}% / {m0['mdape_pct']:.2f}% / {m0['p95_ape_pct']:.2f}% / {m0['signed_percentage_bias_pct']:+.2f}% | "
            f"{delta['mape_pp']:+.2f} / {delta['mdape_pp']:+.2f} / {delta['p95_ape_pp']:+.2f} / {delta['signed_percentage_bias_pp']:+.2f}pp | "
            f"{wins['m0']} / {wins['mr']} | "
            f"M0 {', '.join(f'{x:.2f}' for x in wins['m0_win_ape_gain_pct_q10_q50_q90'])}; "
            f"MR {', '.join(f'{x:.2f}' for x in wins['mr_win_ape_gain_pct_q10_q50_q90'])} |"
        )
    lines.extend(
        [
            "",
            f"Trong toàn cohort, các nhóm lần lượt có old_overlap {result['population_group_all_tier_counts']['old_overlap']:,}, new_clean {result['population_group_all_tier_counts']['new_clean']:,} và new_proxy {result['population_group_all_tier_counts']['new_proxy']:,} dòng; bảng cho thấy từng nhóm trong fallback tier này.",
            "",
            "Diễn giải: đây là tín hiệu đủ để không loại bỏ khả năng complementarity bằng một nhận định tổng quát về mọi regime. Root có thể đánh giá một fixed global blend với trọng số học hoàn toàn trong nested inner scopes. Không chọn trọng số, không blend các outer OOF predictions và không mở dynamic gate từ phần phân tích này. Các subgroup nhỏ cần được xem là mô tả; profile block còn chưa được thử.",
            "",
            "Artifact chỉ sử dụng `paired_m0_mr_oof_rows.jsonl` và `analysis.json` đã pin trong report chính; không fit model hay truy cập heldout targets.",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    receipt = {
        "schema_version": "avm.m0-mr-city-district-revision-receipt.v1",
        "status": "COMPLETE_DESCRIPTIVE_SUBGROUP_SUPPLEMENT",
        "artifacts": {
            str(p.resolve().relative_to(ROOT)).replace("\\", "/"): sha256(p.resolve())
            for p in (
                Path("scripts/summarize_data_v2_m0_mr_city_district.py"),
                ANALYSIS,
                PAIRED,
                SUPPLEMENT,
                REPORT,
            )
        },
        "fit_and_scope_bindings": analysis["input_bindings"],
        "scope": result["scope"],
        "analysis_fit_count": 0,
        "heldout_access": False,
    }
    RECEIPT.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "report_sha256": sha256(REPORT),
                "receipt": str(RECEIPT),
                "receipt_sha256": sha256(RECEIPT),
                "supplement_sha256": sha256(SUPPLEMENT),
                "overall_tier": tier_summary,
                "by_population_group": by_group,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
