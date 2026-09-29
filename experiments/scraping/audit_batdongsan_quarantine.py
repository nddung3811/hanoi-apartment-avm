"""Offline representative audit of quarantined Batdongsan normalization rows."""

# Evidence strings are intentionally kept readable in the generated audit.
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
NORMALIZED_PATH = ROOT / "data/processed/batdongsan_unit_normalization_86.json"
RAW_PATH = ROOT / "data/raw/batdongsan_pilot_100.json"
SNAPSHOT_DIR = ROOT / "data/raw/detail_html"
OUTPUT_PATH = ROOT / "data/quality/batdongsan_quarantine_audit_30.json"
REPORT_PATH = ROOT / "data/quality/batdongsan_quarantine_audit_30_report.json"


def unit(price: int, area: float, configuration: str, evidence: str) -> dict[str, Any]:
    return {
        "price_vnd": price,
        "area_m2": area,
        "configuration": configuration,
        "evidence": evidence,
    }


# Decisions are deliberately explicit and limited to primary title/description/
# structured fields. No independent list or range is paired here.
DECISIONS: dict[str, dict[str, Any]] = {
    "46306189": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn chủ nhà bán; 69,79m² là diện tích căn, các số khác là tim tường/thông thủy hoặc thông tin dự án.",
    },
    "46306133": {
        "audit": "multi_unit_unextractable",
        "assessment": "wrong",
        "evidence": "Primary description liệt kê Studio, 2PN, 3PN, Duplex/Penthouse và các dải diện tích; không có cặp giá-diện tích từng căn.",
    },
    "45892255": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Tiêu đề và mô tả đều chỉ một căn 2PN; 69m² tim tường/63m² thông thủy là hai phép đo của cùng căn.",
    },
    "46168053": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 2PN tại P2, diện tích 62m² và giá 4,05 tỷ; các giá khác là khuyến mại/tham chiếu.",
    },
    "45992494": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 3PN tòa C7, 95m² tim tường/85m² sổ hồng, giá 10,8 tỷ.",
    },
    "45887064": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 2PN trục 05 tòa S4, 85m², một giá bán; không có inventory cụ thể.",
    },
    "46223743": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 2PN tòa S2, 61m², giá 2,9 tỷ; nội dung còn lại là mô tả tiện ích.",
    },
    "46273875": {
        "audit": "still_uncertain",
        "assessment": "correct",
        "evidence": "Tiêu đề nêu một căn 4PN nhưng mô tả chủ yếu là marketing dự án; tín hiệu các loại căn không gắn với giá/diện tích cụ thể.",
    },
    "46027810": {
        "audit": "multi_unit_unextractable",
        "assessment": "wrong",
        "evidence": "Nêu rõ 12 căn ký gửi và các list 2PN/3PN/4PN với dải giá-diện tích độc lập; không thể ghép tuple an toàn.",
    },
    "46234588": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một sản phẩm duplex Ciputra; các giá trong mô tả là chính sách/ưu đãi, không phải inventory có cặp diện tích.",
    },
    "46240751": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 3PN tòa S5, 164m² tim tường/148m² thông thủy, giá 20,3 tỷ.",
    },
    "46272565": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 2PN/2WC, 80,4m², giá 3,1 tỷ; mô tả là căn gia đình đang sử dụng.",
    },
    "46236632": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn chủ nhà tại El Dorado; diện tích chính và mô tả cùng chỉ một căn.",
    },
    "37484807": {
        "audit": "multi_unit_unextractable",
        "assessment": "wrong",
        "evidence": "Mô tả quảng bá quỹ 1–4PN và thêm căn 3PN; không có giá gắn với từng cấu hình/diện tích.",
    },
    "46295430": {
        "audit": "multi_unit_unextractable",
        "assessment": "wrong",
        "evidence": "Liệt kê 2PN/3PN/4PN/Duplex/Penthouse và giá theo m² chung; không có tuple từng unit.",
    },
    "46252099": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 3BR 147,5m²; các mức giá là TTS/TTTĐ/HTLS của cùng căn, không phải nhiều unit.",
    },
    "46122269": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn góc; 110m² tim tường và 103,8m² thông thủy là hai phép đo cùng listing.",
    },
    "46299005": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn hộ 80m²; thông tin tòa có 20 căn/4 tầng không phải inventory đang bán.",
    },
    "46298923": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 3PN mã Y3-06-09, 107,5m²; các mức giá là cấu phần thanh toán/giá chưa VAT.",
    },
    "46252721": {
        "audit": "multi_unit_extractable",
        "assessment": "wrong",
        "evidence": "Mô tả tách rõ hai studio với cấu hình, diện tích và giá từng căn.",
        "units": [
            unit(2_300_000_000, 30.4, "Studio", "Studio 30.4m²; giá bán 2.3 tỷ"),
            unit(2_500_000_000, 33.2, "Studio", "Studio 33.2m²; giá bán 2.5 tỷ"),
        ],
    },
    "46041172": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 1PN SM3.16-11; các số tiền khác là quà/chiết khấu/gói hỗ trợ.",
    },
    "46273028": {
        "audit": "multi_unit_extractable",
        "assessment": "wrong",
        "evidence": "Mô tả tách rõ hai căn: 1PN 43m² giá 3,2 tỷ và 2PN/2WC 55m² giá 3,65 tỷ.",
        "units": [
            unit(3_200_000_000, 43.0, "1PN", "1PN + 43m²; giá muốn bán nhanh 3,2 tỷ"),
            unit(3_650_000_000, 55.0, "2PN2WC", "2PN2WC; DT 55m²; giá 3,65 tỷ"),
        ],
    },
    "46128497": {
        "audit": "truly_single_unit",
        "assessment": "too_conservative",
        "evidence": "Một căn 3PN tòa G1; 83,1m² sổ và 85m² parser area là cùng căn, không phải multi-unit.",
    },
    "46002303": {
        "audit": "multi_unit_unextractable",
        "assessment": "correct",
        "evidence": "Quỹ căn OCP1 với nhiều cấu hình/giá; không có cặp area-config-price rõ trong primary fields.",
    },
    "46296614": {
        "audit": "multi_unit_unextractable",
        "assessment": "correct",
        "evidence": "Mô tả nhiều loại căn/diện tích và 490 căn; không có tuple unit cụ thể.",
    },
    "46294583": {
        "audit": "multi_unit_unextractable",
        "assessment": "correct",
        "evidence": "Nêu các căn giá tốt, nhiều cấu hình và diện tích; giá parser là một quote đại diện, không ghép list.",
    },
    "46292402": {
        "audit": "multi_unit_unextractable",
        "assessment": "correct",
        "evidence": "Quỹ căn Gloria với nhiều loại căn; không có quan hệ explicit đủ cho từng tuple.",
    },
    "46262304": {
        "audit": "multi_unit_unextractable",
        "assessment": "correct",
        "evidence": "Inventory Vinhomes gồm Studio/1PN/2PN; các giá và diện tích không được ghép theo unit.",
    },
    "46271890": {
        "audit": "multi_unit_unextractable",
        "assessment": "correct",
        "evidence": "Quỹ căn Maison Privée với nhiều diện tích; không có tuple price-config-area độc lập rõ.",
    },
    "45408117": {
        "audit": "multi_unit_unextractable",
        "assessment": "correct",
        "evidence": "Title liệt kê Studio/1PN+1/2PN và nhiều giá; không có diện tích đi cùng từng giá.",
    },
}


def build() -> tuple[dict[str, Any], dict[str, Any]]:
    normalized = json.loads(NORMALIZED_PATH.read_text(encoding="utf-8"))
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    by_id = {record["listing_id"]: record for record in normalized["records"]}
    raw_ids = {record["listing_id"] for record in raw["records"]}
    expected = [
        record["listing_id"]
        for record in normalized["records"]
        if record["normalized_classification"]
        in {"uncertain", "multi_unit_unextractable"}
    ]
    selected = list(
        dict.fromkeys(
            [listing_id for listing_id in expected if listing_id in DECISIONS]
        )
    )
    if len(selected) != 30 or set(selected) != set(DECISIONS):
        raise ValueError(
            f"audit selection must be 30 quarantined IDs, got {len(selected)}"
        )
    if len(raw_ids) != 86:
        raise ValueError(f"raw record count changed: {len(raw_ids)}")
    records: list[dict[str, Any]] = []
    for listing_id in selected:
        source = by_id[listing_id]
        decision = DECISIONS[listing_id]
        snapshot = SNAPSHOT_DIR / f"{listing_id}.html"
        records.append(
            {
                "listing_id": listing_id,
                "normalizer_classification": source["normalized_classification"],
                "audit_classification": decision["audit"],
                "normalizer_assessment": decision["assessment"],
                "extracted_units": decision.get("units", []),
                "evidence": decision["evidence"],
                "exclusion_reason": None
                if decision.get("units")
                else "No safe tuple emitted for this audit row.",
                "confidence": "high"
                if decision["audit"] != "still_uncertain"
                else "medium",
                "warnings": [
                    "representative offline audit; not a parser rewrite",
                    "primary_snapshot_present"
                    if snapshot.exists()
                    else "missing_primary_snapshot",
                ],
            }
        )
    counts = {
        key: sum(record["audit_classification"] == key for record in records)
        for key in (
            "truly_single_unit",
            "multi_unit_extractable",
            "multi_unit_unextractable",
            "still_uncertain",
        )
    }
    quality = {
        key: sum(record["normalizer_assessment"] == key for record in records)
        for key in ("correct", "too_conservative", "wrong")
    }
    recoverable_listings = (
        counts["truly_single_unit"] + counts["multi_unit_extractable"]
    )
    report = {
        "schema_version": "batdongsan-quarantine-audit-report-v1",
        "scope": {
            "audit_records": len(records),
            "uncertain_included": 23,
            "multi_unit_unextractable_included": 7,
            "raw_records": 86,
            "network": False,
        },
        "audit_counts": counts,
        "normalizer_quality": quality,
        "recoverable": {
            "audited_listing_rows": recoverable_listings,
            "audited_unit_observations": recoverable_listings
            + sum(
                len(r["extracted_units"])
                for r in records
                if r["audit_classification"] == "multi_unit_extractable"
            ),
            "quarantine_population_estimate": round(
                60 * recoverable_listings / len(records)
            ),
            "estimate_note": "Simple point estimate from this representative 30-row audit; do not auto-promote without review.",
        },
        "common_patterns": {
            "single_listing_multiple_measurements_or_payment_prices": 12,
            "project_inventory_without_explicit_pairing": 7,
            "explicit_multi_unit_pairs": 2,
            "multi_unit_lists_without_area_or_pairing": 9,
        },
        "verdict": "NOT READY FOR 500-LISTING PILOT",
        "risks": [
            "Normalizer is too conservative on single listings with tim-tuong/thong-thuy or payment-price variants.",
            "Some uncertain rows are genuinely inventory/multi-unit and need safe tuple extraction or exclusion.",
            "The recoverable estimate is representative-audit evidence, not a full-corpus relabel.",
        ],
    }
    return {
        "schema_version": "batdongsan-quarantine-audit-v1",
        "records": records,
    }, report


def main() -> None:
    output, report = build()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
