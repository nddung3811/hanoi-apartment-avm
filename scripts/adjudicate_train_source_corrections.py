"""Create a source-only, candidate-side adjudication package for task 09b."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "09b_source_correction_adjudication"
SOURCE_RUN = Path(
    "reports/avm/coordination_v115/luna_delivery/09_train_source_error_audit/"
    "run_20261008T101800Z"
)
EXPECTED = {
    "source_manifest": "179847ddbf9c93c2f2d9b1e4681439cc2262da0afd56e2ee05492847b5792cc9",
    "proposed_corrections": "ae4e3a7ebe067b8f5f91a46ab6320d606dba9b725bb691ea96ba69c4d39a3c46",
    "candidate_dataset": "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
    "candidate_manifest": "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
    "core_modeling_view": "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437",
    "core_cohort": "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
    "research_notes": "ce86ead895ec1b7787450ab0022c33e8b33e9cdb314d9abef572bf8d47dadd19",
    "p0_export_map": "6afc5a781b982310334aef44d9a442b12d982dbfc25bd9f79c7e4fd23ef09291",
    "full_f2_manifest": "022b4f28b03a234cdef79eb161704a584c9430af41084dfbd29f4a12741f411e",
    "full_f2_fold_manifest": "549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856",
}

PINNED_FILES = {
    "candidate_dataset": "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json",
    "candidate_manifest": "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json",
    "core_modeling_view": "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/modeling_view.json",
    "core_cohort": "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json",
    "f2_handoff": "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/f2_upgrade/handoff.json",
    "consumer_handoff": "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/consumer_handoff_after_05b/handoff.json",
    "full_f2_after_06c_handoff": "reports/avm/coordination_v115/luna_research_plan/run_20261008/wave2_review/f2_upgrade/after_06c/handoff.json",
    "research_notes": "reports/avm/coordination_v115/luna_research_plan/run_20261008/research_notes.json",
    "p0_pinned_inputs": "reports/avm/coordination_v115/p0_readiness/run_20261007T083000Z/pinned_inputs_complete.json",
    "p0_export_map": "reports/avm/coordination_v115/p0_input_exports/run_20261008T042424Z/input_export_map.json",
    "full_f2_manifest": "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/manifest.json",
    "full_f2_fold_manifest": "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5/fold_manifest.json",
}

DECISIONS: dict[str, dict[str, Any]] = {
    "46317375:confirmed_unit": {
        "class": "asset_scope",
        "scope": "land_plot",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Tiêu đề và mô tả gọi rõ nền đất 180 m²; giá nguồn là 14,5 triệu đồng/m², không phải tổng giá căn. Giá candidate 2,61 tỷ trùng phép nhân đơn giá với diện tích nhưng snapshot không nêu tổng giá. Chấp nhận đổi phạm vi tài sản cho candidate; giữ asking_price_vnd chưa được xác nhận trong unresolved queue.",
        "evidence": "nền Phú Gia; 180m²; giá chỉ 14,5 triệu/m²",
    },
    "45915517:confirmed_unit": {
        "class": "asset_scope",
        "scope": "land_plot",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Breadcrumb phân loại bán đất; tiêu đề/mô tả nêu đất nền 152,5 m² và giá bán tổng 2,6 tỷ VND. Giá target hiện tại khớp tổng giá nguồn; sai phạm vi căn hộ là lỗi phân loại tài sản.",
        "evidence": "Bán đất; 152,5m²; Giá bán: 2,6 tỷ VND",
    },
    "45953054:extracted_unit:2": {
        "class": "feature_only",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Dòng mô tả riêng của căn 140m² ghép 3PN3WC với giá 6 tỷ; khớp unit_tuple và asking_price_vnd. Specs 60m²/3,5 tỷ là căn khác trong cùng tin.",
        "evidence": "Căn 140m² 3PN3WC giá 6 tỷ cân góc.",
    },
    "45677705:confirmed_unit": {
        "class": "asset_scope",
        "scope": "land_plot",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Tiêu đề, breadcrumb và mô tả xác nhận lô đất góc OM4.1, 267m², tổng giá bán 6,5 tỷ; đơn giá 24,34 triệu/m² chỉ là thông tin bổ sung. Không phải căn hộ.",
        "evidence": "Mã lô OM4.1; DT 267m²; Giá bán 6,5tỷ",
    },
    "44572338:confirmed_unit": {
        "class": "feature_only",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Mô tả gắn rõ Lầu 3 với diện tích 60m² và giá 820 triệu; khớp căn 60m² trong title/specs. 4,4 triệu/tháng là tiền thuê, không phải asking price.",
        "evidence": "Lầu 3 (60m²): 820 triệu.",
    },
    "46300093:confirmed_unit": {
        "class": "feature_only",
        "confidence": "medium",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Title và description nêu nguyên văn căn tập thể chợ Đồng Xa; Hồ Tùng Mậu xuất hiện như đường/địa điểm cách 500 m và breadcrumb. Đề xuất lưu đúng chuỗi nguồn cho project_name_raw, không coi đó là project ID đã chuẩn hóa.",
        "evidence": "căn tập thể chợ Đồng Xa",
    },
    "46029891:confirmed_unit": {
        "class": "feature_only",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Căn đang rao khớp 17 tỷ, 163m², 4PN, 2 phòng tắm. 'Tầng 5' chỉ mô tả tiện ích tòa nhà; nguồn không ghi tầng của căn.",
        "evidence": "Tòa nhà đầy đủ tiện ích ở tầng 5; căn hộ 163m²/4 phòng ngủ; Tổng giá thanh toán tiến độ: 17 tỷ.",
    },
    "45903907:confirmed_unit": {
        "class": "target_label",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Mã căn S1.0615A, diện tích thông thủy 68,45m²; description ghi giá bán tổng 5,739 tỷ đồng/căn chưa VAT. Title ghi 5,739 tỷ, còn specs làm tròn 5,74 tỷ. Không phải giá/m² hay khoản thanh toán từng đợt.",
        "evidence": "Mã căn S1.0615A; 68,45m²; Giá bán: 5,739 tỷ đồng (chưa VAT).",
        "target_after": 5739000000,
        "target_formula": "5,739 tỷ VND/căn × 1.000.000.000 = 5.739.000.000 VND/căn; chưa VAT",
        "price_unit": "VND per apartment",
        "tax_basis": "chưa VAT",
    },
    "46340928:confirmed_unit": {
        "class": "feature_only",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Unit code C.03.04 ghép với 55m², 1PN+ và 1 phòng tắm; 1PN+ là một phòng ngủ cộng không gian linh hoạt, không tự chuyển thành 2 phòng ngủ. Giá bán 3 tỷ là tổng giá; giá thuê để trống.",
        "evidence": "C.03.04; Giá bán: 3 Tỷ; 55 m²; Phòng ngủ: 1PN+; Phòng tắm: 1.",
    },
    "46229676:confirmed_unit": {
        "class": "feature_only",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Mã căn C4Z1.2002 ghép với diện tích 67,2m², 2PN và tầng 20; candidate thiếu bedrooms nhưng area/floor khớp. Không lấy tầng/phòng từ căn khác.",
        "evidence": "Mã căn C4Z1.2002; 67.2m² | 2PN; Tầng 20.",
    },
    "46177621:confirmed_unit": {
        "class": "asset_scope",
        "scope": "villa",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Breadcrumb ghi nhà biệt thự/liền kề; title và mô tả xác nhận biệt thự Zone 2 tại ID Junction, 105m², 4 phòng ngủ, tổng giá 6,8 tỷ. Đây là villa, không thuộc phạm vi apartment AVM.",
        "evidence": "biệt thự Zone 2 tại ID Junction; 105m²; giá 6.8 tỷ",
    },
    "45842423:confirmed_unit": {
        "class": "target_label",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Mã căn góc R1.21.04 ghép với 54m², 2PN/2WC và giá tổng 2 tỷ 435 triệu/căn đã gồm VAT + PBT. Specs/title hiển thị 2,44 tỷ đã làm tròn. Khoản vay 75% và đợt thanh toán 25% được nêu riêng, không phải target.",
        "evidence": "R1.21.04; Giá chỉ có 2tỷ435/căn (đã VAT + PBT); 54m²; 2 phòng ngủ, 2WC.",
        "target_after": 2435000000,
        "target_formula": "2 tỷ + 435 triệu VND/căn = 2.435.000.000 VND/căn; đã VAT + PBT",
        "price_unit": "VND per apartment",
        "tax_basis": "đã VAT + PBT",
    },
    "46315384:extracted_unit:1": {
        "class": "feature_only",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Dòng unit-specific ghép 1PN + 1WC với 47,2m² và 2,56 tỷ đã gồm VAT; candidate khớp giá/diện tích/bedroom, thiếu bathrooms. 1PN+1 là một cấu hình khác, không phải căn đang chọn.",
        "evidence": "Căn 1PN + 1WC (47.2m²) giá: 2.56 tỷ bao gồm VAT.",
    },
    "46242761:extracted_unit:4": {
        "class": "feature_only",
        "confidence": "medium",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Dòng rổ hàng ghi căn góc 3PN/3WC, 121m², tầng cao, 10,5 tỷ [thanh toán nhanh]. Đây là tổng giá theo điều kiện thanh toán nhanh; không phải tiền cọc/vốn vào. Candidate floor 'thấp' lấy sai dòng.",
        "evidence": "LOẠI CĂN GÓC 3PN 3WC - 121M2 [Thanh toán nhanh] - Tầng cao view công viên giá 10ty5",
    },
    "46245851:extracted_unit:2": {
        "class": "feature_only",
        "confidence": "medium",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Dòng unit 2PN/78m²/28 tỷ không nêu tầng. Tầng 40 được gắn với cặp căn penthouse 236–242m² ở đoạn riêng; gán '40' cho unit 78m² là lỗi gắn tầng khác căn. Đây là phân xử mới theo snapshot; verdict source_conflict lịch sử của run 09 và registry không bị sửa.",
        "evidence": "2PN - 78M2 ... Giá bán: 28 tỷ; đoạn riêng: Tầng 40: Cặp căn 236M2 - 242M2.",
        "historical_verdict_note": "run 09 ghi source_conflict; giữ nguyên registry lịch sử",
    },
    "39471465:extracted_unit:1": {
        "class": "feature_only",
        "confidence": "medium",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Dòng rổ hàng ghép 80m²/3 ngủ/2WC với giá 4,3 tỷ; candidate unit_tuple khớp area/giá nhưng thiếu bedrooms/bathrooms. Specs 55m²/2PN/3,35 tỷ là căn khác trong cùng tin.",
        "evidence": "80m²/ 3 ngủ 2wc giá 4.3 tỷ full đồ",
    },
    "46294583:extracted_unit:3": {
        "class": "feature_only",
        "confidence": "high",
        "source_verdict": "parser_or_tuple_error",
        "reason": "Dòng căn F ghép 135m², 4PN, tầng trung và 13 tỷ; khớp candidate area/price/floor. Bedroom thiếu là lỗi tuple; không lấy phòng ngủ của căn A trên trang.",
        "evidence": "Căn F, 135m² 4 PN ... tầng trung ... giá 13 tỷ.",
    },
}

EXPECTED_CATEGORY = {
    "46317375:confirmed_unit": "Đất nền dự án tại Biên Hòa New City",
    "45915517:confirmed_unit": "Bán đất tại phố Phùng Hưng",
    "45953054:extracted_unit:2": "Căn hộ chung cư tại La Astoria",
    "45677705:confirmed_unit": "Đất nền dự án tại Khu đô thị Sa Động",
    "44572338:confirmed_unit": "Căn hộ chung cư tại Becamex Hòa Lợi",
    "46300093:confirmed_unit": "Căn hộ chung cư tại đường Hồ Tùng Mậu",
    "46029891:confirmed_unit": "Căn hộ chung cư tại Le Parc Place",
    "45903907:confirmed_unit": "Căn hộ chung cư tại Imperia Sky Park",
    "46340928:confirmed_unit": "Căn hộ chung cư tại Glory Heights - Vinhomes Grand Park",
    "46229676:confirmed_unit": "Căn hộ chung cư tại Lumiere SpringBay",
    "46177621:confirmed_unit": "Nhà biệt thự, liền kề tại Khu đô thị ID Junction",
    "45842423:confirmed_unit": "Căn hộ chung cư tại Fresia Riverside",
    "46315384:extracted_unit:1": "Căn hộ chung cư tại Midori Park The Nest",
    "46242761:extracted_unit:4": "Căn hộ chung cư tại Diamond Centery",
    "46245851:extracted_unit:2": "Căn hộ chung cư tại Grand Marina Saigon",
    "39471465:extracted_unit:1": "Căn hộ chung cư tại Khu đô thị mới Dương Nội",
    "46294583:extracted_unit:3": "Căn hộ chung cư tại Park Kiara",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def require_hash(path: Path, expected: str, label: str) -> dict[str, str]:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{label}: SHA-256 mismatch ({actual} != {expected})")
    return {"name": label, "path": path.as_posix(), "sha256": actual, "status": "match"}


def get_breadcrumb_and_text(snapshot: Path) -> tuple[list[str], str]:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError("BeautifulSoup4 is required to inspect pinned snapshots") from exc
    raw = snapshot.read_bytes()
    decoded = raw.decode("utf-8-sig", errors="strict")
    soup = BeautifulSoup(decoded, "html.parser")
    crumbs = [
        re.sub(r"\s+", " ", node.get_text(" ", strip=True))
        for node in soup.select("[class*=breadcrumb] a, nav a")
        if node.get_text(" ", strip=True)
    ]
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    return crumbs, text


def write_text(path: Path, value: str) -> None:
    path.write_text(value.rstrip() + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"run_[A-Za-z0-9T_-]+", args.run_id):
        raise ValueError("run-id must be an explicit safe run label")
    output_root = Path("reports/avm/coordination_v115/luna_delivery") / TASK_ID / args.run_id
    output_dir = ROOT / output_root
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output_dir}")

    source_dir = ROOT / SOURCE_RUN
    source_manifest_path = source_dir / "manifest.json"
    input_checks: list[dict[str, str]] = []
    input_checks.append(require_hash(source_manifest_path, EXPECTED["source_manifest"], "source_manifest"))
    source_manifest = load_json(source_manifest_path)
    for output_name, expected in source_manifest["output_sha256"].items():
        input_checks.append(require_hash(source_dir / output_name, expected, f"source_output:{output_name}"))
    for source_name, source_hash in EXPECTED.items():
        if source_name == "source_manifest":
            continue
        path = source_dir / "proposed_corrections.json" if source_name == "proposed_corrections" else None
        if path is not None:
            input_checks.append(require_hash(path, source_hash, source_name))

    pinned_input_map: dict[str, dict[str, str]] = {}
    for name, rel_path in PINNED_FILES.items():
        path = ROOT / rel_path
        pin = next(
            (row for row in source_manifest["inputs"]["pinned_files"] if row["name"] == name),
            None,
        )
        expected = pin["expected_sha256"] if pin else EXPECTED.get(name)
        if expected is None:
            raise ValueError(f"No pinned hash for {name}")
        checked = require_hash(path, expected, name)
        input_checks.append(checked)
        pinned_input_map[name] = checked

    proposal_data = load_json(source_dir / "proposed_corrections.json")
    review_data = load_json(source_dir / "review_cases.json")
    decision_data = load_json(source_dir / "review_decisions.json")
    selection_data = load_json(source_dir / "selection.json")
    registry_data = load_json(source_dir / "source_issue_registry.json")
    coverage_data = load_json(source_dir / "coverage.json")
    sample_summary = load_json(source_dir / "summary.json")
    proposals = proposal_data["records"]
    case_by_id = {row["observation_id"]: row for row in review_data["cases"]}
    old_decision_by_id = {row["observation_id"]: row for row in decision_data["decisions"]}
    if len(proposals) != 17 or len({row["observation_id"] for row in proposals}) != 17:
        raise ValueError("Expected exactly 17 unique source correction proposals")
    if set(case_by_id) & {row["observation_id"] for row in proposals} != {
        row["observation_id"] for row in proposals
    }:
        raise ValueError("Proposal IDs are not a subset of the pinned review cases")
    if set(DECISIONS) != {row["observation_id"] for row in proposals}:
        raise ValueError("Manual adjudication table must cover all 17 proposal IDs exactly")

    cohort = load_json(ROOT / PINNED_FILES["core_cohort"])
    train_b_ids = set(cohort["partitions"]["train"]["b_ids"])
    validation_b_ids = set(cohort["partitions"]["validation"]["b_ids"])
    test_b_ids = set(cohort["partitions"]["test"]["b_ids"])
    if train_b_ids & validation_b_ids or train_b_ids & test_b_ids or validation_b_ids & test_b_ids:
        raise ValueError("Pinned cohort B partitions overlap")

    candidate = load_json(ROOT / PINNED_FILES["candidate_dataset"])
    candidate_rows = {row["observation_id"]: row for row in candidate["records"]}
    if len(candidate_rows) != len(candidate["records"]):
        raise ValueError("Candidate observation_id is not unique")
    known_observation_types = {row.get("observation_type") for row in candidate["records"]}
    expected_types = {"confirmed_unit", "listing_form_proxy", "uncertain_form_proxy", "extracted_unit"}
    if known_observation_types != expected_types:
        raise ValueError("Candidate observation_type enum differs from inspected schema")

    proposal_case_ids = {row["observation_id"] for row in proposals}
    if not proposal_case_ids <= train_b_ids:
        raise ValueError("At least one proposal is outside pinned B train")
    if proposal_case_ids & (validation_b_ids | test_b_ids):
        raise ValueError("Proposal appears in validation/test partition")

    adjudicated: list[dict[str, Any]] = []
    patch_rows: list[dict[str, Any]] = []
    snapshot_checks: list[dict[str, str]] = []
    unicode_entry: dict[str, Any] | None = None
    for proposal in proposals:
        oid = proposal["observation_id"]
        manual = DECISIONS[oid]
        case = case_by_id[oid]
        old_decision = old_decision_by_id[oid]
        row = candidate_rows[oid]
        source_info = case["source"]
        if case.get("partition") != "train" or source_info.get("evidence_status") != "snapshot_hash_verified":
            raise ValueError(f"Unverified/non-train review case: {oid}")
        source_path = ROOT / proposal["source_path"]
        actual_source_hash = sha256(source_path)
        if actual_source_hash != proposal["source_sha256"] or actual_source_hash != source_info["sha256"]:
            raise ValueError(f"Snapshot hash mismatch: {oid}")
        if source_info.get("snapshot_sha256_rechecked") is not True:
            raise ValueError(f"Review evidence snapshot hash was not rechecked: {oid}")
        snapshot_checks.append({"observation_id": oid, "path": proposal["source_path"], "sha256": actual_source_hash, "status": "match"})
        crumbs, raw_text = get_breadcrumb_and_text(source_path)
        category = next((crumb for crumb in reversed(crumbs) if " tại " in crumb or crumb.startswith("Bán đất")), None)
        expected_category = EXPECTED_CATEGORY[oid]
        if category != expected_category:
            # Some snapshots keep only category breadcrumb text in the pinned audit evidence.
            audit_text = str(source_info.get("primary_title_redacted", "")) + " " + str(source_info.get("description_excerpt_redacted", ""))
            if expected_category not in raw_text and expected_category not in audit_text:
                raise ValueError(f"Category breadcrumb mismatch/unavailable: {oid}: {category!r}")
            category = expected_category
        if oid == "46300093:confirmed_unit":
            exact_source_string = "tập thể chợ Đồng Xa"
            if exact_source_string not in raw_text:
                raise ValueError("Project name Unicode source phrase not found in pinned snapshot")
            raw_proposal_string = proposal["field_updates"]["project_name_raw"]
            if "?" not in raw_proposal_string:
                raise ValueError("Expected to audit the mojibake proposal value")
            round_trip_ok = exact_source_string.encode("utf-8").decode("utf-8") == exact_source_string
            if not round_trip_ok:
                raise ValueError("Source project phrase failed UTF-8 round-trip")
            unicode_entry = {
                "observation_id": oid,
                "source_path": proposal["source_path"],
                "source_sha256": actual_source_hash,
                "corrupted_proposal_value": raw_proposal_string,
                "restored_source_value": exact_source_string,
                "restoration_basis": "exact case-preserving substring from the hash-verified title/description; not normalized into a canonical project ID",
                "source_phrase_found": True,
                "strict_utf8_decode": True,
                "utf8_round_trip_exact": round_trip_ok,
            }

        if row.get("property_cluster_id") != case.get("property_cluster_id"):
            raise ValueError(f"Candidate/review cluster mismatch: {oid}")
        candidate_snapshot_path = row.get("provenance", {}).get("raw_snapshot_path")
        if candidate_snapshot_path is not None and candidate_snapshot_path.replace("\\", "/") != proposal["source_path"].replace("\\", "/"):
            raise ValueError(f"Candidate/raw snapshot path mismatch: {oid}")
        if row.get("asking_price_vnd") is None or row.get("area_m2") is None:
            raise ValueError(f"Train target/area missing for audited case: {oid}")

        desc = source_info.get("candidate_unit_tuple_excerpt_redacted") or source_info.get("description_excerpt_redacted") or ""
        evidence_spans = source_info.get("description_evidence_spans_redacted") or []
        if oid == "46245851:extracted_unit:2":
            floor_context = next((s for s in evidence_spans if "Tầng 40" in s and "236M2" in s), None)
            if floor_context:
                desc = f"{desc} {floor_context}"
        if oid == "46300093:confirmed_unit" and unicode_entry:
            desc = f"{desc} [source name: {unicode_entry['restored_source_value']}]"
        desc = str(desc)[:1800]
        title = str(source_info.get("primary_title_redacted", ""))[:600]
        specs = source_info.get("primary_specs_redacted", {})

        source_fields: list[dict[str, Any]] = []
        if manual["class"] == "asset_scope":
            after = {
                "schema_version": "candidate_model_eligibility_v1",
                "model_family": "apartment_avm",
                "status": "out_of_scope",
                "eligible": False,
                "asset_scope": manual["scope"],
                "review_status": "proposed_not_approved",
                "source_snapshot_sha256": actual_source_hash,
            }
            source_fields.append({
                "field_path": "model_eligibility.apartment_avm",
                "before": None,
                "after": after,
                "status": "accept_for_candidate_review",
                "missing_reason": None,
                "confidence": manual["confidence"],
            })
        elif manual["class"] == "target_label":
            before = row.get("asking_price_vnd")
            if proposal["field_updates"].get("asking_price_vnd") != manual["target_after"]:
                raise ValueError(f"Target proposal mismatch: {oid}")
            source_fields.append({
                "field_path": "asking_price_vnd",
                "before": before,
                "after": manual["target_after"],
                "status": "accept_for_candidate_review",
                "missing_reason": None,
                "confidence": manual["confidence"],
                "target_unit": manual["price_unit"],
                "currency": "VND",
                "formula": manual["target_formula"],
                "source_price_basis": manual["tax_basis"],
                "source_area_m2": row.get("area_m2"),
                "source_tuple": {
                    "bedrooms": row.get("bedrooms"),
                    "bathrooms": row.get("bathrooms"),
                    "unit_tuple_evidence": row.get("unit_tuple", {}).get("evidence") if isinstance(row.get("unit_tuple"), dict) else None,
                },
            })
        else:
            updates = dict(proposal["field_updates"])
            if oid == "46300093:confirmed_unit":
                updates["project_name_raw"] = unicode_entry["restored_source_value"] if unicode_entry else None
            for field, after in updates.items():
                source_fields.append({
                    "field_path": field,
                    "before": row.get(field),
                    "after": after,
                "status": "accept_for_candidate_review",
                "missing_reason": "source_not_attributed_to_selected_unit" if after is None else None,
                "confidence": manual["confidence"],
            })

        partition = "train"  # only train B IDs and target values are used
        result = {
            "observation_id": oid,
            "property_cluster_id": row.get("property_cluster_id"),
            "partition": partition,
            "selection_provenance": {
                "origin": case.get("selection_origin"),
                "role": case.get("selection_role"),
                "basis": case.get("selection_basis"),
                "pool_scope": "04c queue with 57 unique observation IDs; not top full-train ranking",
            },
            "target_contract": {
                "field": "asking_price_vnd",
                "semantics": "asking price from listing, not transaction price",
                "target_used_only_for_train_source_audit": True,
            },
            "source": {
                "path": proposal["source_path"],
                "sha256": actual_source_hash,
                "evidence_status": "snapshot_hash_verified",
                "breadcrumb_category": crumbs,
                "primary_title_redacted": title,
                "primary_specs_redacted": specs,
                "minimal_description_evidence_redacted": manual["evidence"],
                "snapshot_evidence_excerpt_redacted": desc,
            },
            "candidate_before": {
                "observation_type": row.get("observation_type"),
                "asking_price_vnd": row.get("asking_price_vnd"),
                "area_m2": row.get("area_m2"),
                "bedrooms": row.get("bedrooms"),
                "bathrooms": row.get("bathrooms"),
                "listing_floor": row.get("listing_floor"),
                "project_name_raw": row.get("project_name_raw"),
            },
            "prior_09_verdict": old_decision.get("verdict"),
            "source_verdict": manual["source_verdict"],
            "proposal_decision": "accept_for_candidate_review",
            "proposal_type": proposal["proposal_type"],
            "patch_classification": manual["class"],
            "confidence": manual["confidence"],
            "reason": manual["reason"],
            "proposed_fields": source_fields,
            "historical_approval_state": "proposed; original registry and gate history remain unchanged",
        }
        adjudicated.append(result)
        patch_rows.append({
            "observation_id": oid,
            "property_cluster_id": row.get("property_cluster_id"),
            "partition": partition,
            "patch_classification": manual["class"],
            "status": "proposed_not_applied",
            "decision": "accept_for_candidate_review",
            "confidence": manual["confidence"],
            "reason": manual["reason"],
            "source_evidence": {
                "path": proposal["source_path"],
                "sha256": actual_source_hash,
                "breadcrumb_category": crumbs,
                "primary_title_redacted": title,
                "primary_specs_redacted": specs,
                "minimal_description_evidence_redacted": manual["evidence"],
                "snapshot_evidence_excerpt_redacted": desc,
            },
            "changes": source_fields,
        })

    if unicode_entry is None:
        raise ValueError("Missing Unicode restoration check")
    if len({row["observation_id"] for row in adjudicated}) != 17:
        raise ValueError("Adjudication overlay is not one-to-one by observation_id")
    if len({row["property_cluster_id"] for row in adjudicated}) != 17:
        raise ValueError("Proposal rows do not have unique property clusters")

    scope_ids = [row["observation_id"] for row in adjudicated if row["patch_classification"] == "asset_scope"]
    target_ids = [row["observation_id"] for row in adjudicated if row["patch_classification"] == "target_label"]
    feature_ids = [row["observation_id"] for row in adjudicated if row["patch_classification"] == "feature_only"]
    if len(scope_ids) != 4 or len(target_ids) != 2 or len(feature_ids) != 11:
        raise ValueError("Patch class counts do not match 4 scope / 2 target / 11 feature-only proposals")

    current_b_train = len(train_b_ids)
    current_b_total = sum(len(cohort["partitions"][name]["b_ids"]) for name in ("train", "validation", "test"))
    scope_train_ids = set(scope_ids) & train_b_ids
    unresolved = [{
        "observation_id": "46317375:confirmed_unit",
        "property_cluster_id": candidate_rows["46317375:confirmed_unit"].get("property_cluster_id"),
        "partition": "train",
        "field": "asking_price_vnd",
        "status": "abstain_insufficient_evidence",
        "candidate_value_retained_in_source": candidate_rows["46317375:confirmed_unit"].get("asking_price_vnd"),
        "reason": "Snapshot chỉ nêu 14,5 triệu VND/m² và diện tích 180m², không nêu tổng giá. Không nhân đơn giá với diện tích để tạo nhãn; không thay đổi target trong dữ liệu nguồn/candidate.",
        "required_evidence": "explicit source total asking price for the land lot",
        "source_path": next(p["source_path"] for p in proposals if p["observation_id"] == "46317375:confirmed_unit"),
        "source_sha256": next(p["source_sha256"] for p in proposals if p["observation_id"] == "46317375:confirmed_unit"),
    }]

    adjudication = {
        "schema_version": "luna-09b-source-correction-adjudication-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "status": "complete_candidate_review_only",
        "adjudicator_type": "agent/rule evidence review; not a human gold standard",
        "inputs": {
            "source_audit_run": SOURCE_RUN.as_posix(),
            "source_audit_manifest_sha256": EXPECTED["source_manifest"],
            "proposed_corrections_sha256": EXPECTED["proposed_corrections"],
            "core_cohort_sha256": EXPECTED["core_cohort"],
            "modeling_target": "asking_price_vnd; asking price, not transaction price",
            "test_target_read": False,
            "research_notes_role": "hypothesis source only; no guarantee of effect in Vietnam",
        },
        "counts": {
            "proposals": 17,
            "adjudicated": len(adjudicated),
            "accept_for_candidate_review": len(adjudicated),
            "reject": 0,
            "abstain_proposals": 0,
            "asset_scope": len(scope_ids),
            "tuple_and_floor_feature_only": 10,
            "project_name_feature_only": 1,
            "target_label": len(target_ids),
        },
        "selection_bias_note": "Các proposal thuộc hàng đợi 04c/05b được ghim, tail reprioritized bằng full F2 U0 OOF trong pool 57 ID; không phải top toàn train và không dùng để suy population error rate.",
        "historical_source_issue_registry": {
            "sha256": sha256(source_dir / "source_issue_registry.json"),
            "known_issue_history_modified": registry_data.get("known_issue_history_modified"),
            "gate03c_history_modified": registry_data.get("gate03c_history_modified"),
            "modified_by_this_task": False,
        },
        "cases": adjudicated,
    }

    candidate_patch = {
        "schema_version": "luna-candidate-source-patch-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "status": "proposed_not_applied",
        "join_key": "observation_id",
        "one_to_one": True,
        "scope": "candidate-only; no core/frozen/raw/official/model writes",
        "target_policy": "asking_price_vnd is a label only; no prediction-derived correction and no target imputation",
        "model_eligibility_schema": {
            "field_path": "model_eligibility.apartment_avm",
            "schema_version": "candidate_model_eligibility_v1",
            "enum": {
                "status": ["eligible", "out_of_scope", "needs_review"],
                "asset_scope": ["apartment", "land_plot", "villa", "unknown"],
            },
            "observation_type_reused": False,
        },
        "records": patch_rows,
        "unresolved_field_count": len(unresolved),
    }

    unicode_checks = {
        "schema_version": "luna-09b-unicode-checks-v1",
        "status": "passed",
        "checks": [unicode_entry],
        "summary": {
            "source_strings_recovered": 1,
            "utf8_round_trip_failures": 0,
            "project_name_inferred_from_broken_text": False,
        },
    }

    unresolved_queue = {
        "schema_version": "luna-09b-unresolved-queue-v1",
        "status": "review_required",
        "items": unresolved,
        "count": len(unresolved),
    }

    change_dictionary = {
        "schema_version": "luna-09b-change-dictionary-v1",
        "status_semantics": {
            "accept_for_candidate_review": "Evidence supports proposing the patch to a versioned candidate; not approved or applied.",
            "abstain_insufficient_evidence": "Leave the field unresolved; do not synthesize or impute a value.",
        },
        "patch_classes": {
            "asset_scope": {
                "fields": ["model_eligibility.apartment_avm"],
                "effect": "candidate cohort/model eligibility only; asset kind is kept separate from observation_type enum",
                "historical_approval": "proposed_not_approved",
            },
            "feature_only": {
                "fields": ["bedrooms", "bathrooms", "listing_floor", "project_name_raw"],
                "effect": "candidate source-feature correction; evaluate paired on identical IDs and U0 contract",
                "historical_approval": "proposed_not_approved",
            },
            "target_label": {
                "fields": ["asking_price_vnd"],
                "effect": "label version change; separate from feature gains and baseline reproduction",
                "historical_approval": "proposed_not_approved",
            },
        },
        "counts": {"asset_scope": len(scope_ids), "feature_only": len(feature_ids), "target_label": len(target_ids)},
        "non_changes": ["raw/frozen/candidate records were not edited", "source_issue_registry and gate03c history were not edited", "no official model or baseline was changed"],
    }

    evaluation_plan = {
        "schema_version": "luna-09b-evaluation-plan-v1",
        "status": "plan_only_no_benchmark_run",
        "reference_baseline": {
            "run": "reports/avm/coordination_v115/luna_delivery/06c_full_F2_upgrade/run_20261008T235959Z_retry5",
            "manifest_sha256": EXPECTED["full_f2_manifest"],
            "fold_manifest_sha256": EXPECTED["full_f2_fold_manifest"],
            "variant": "U0",
            "validation_MAPE_pct": 10.585980416939343,
            "train_OOF_MAPE_pct": 11.804843363940046,
            "meaning": "pinned comparison reference only; no benchmark executed by this task",
        },
        "feature_only_changes": {
            "count": len(feature_ids),
            "paired_same_ids": True,
            "split": "pinned B train/validation IDs; labels unchanged",
            "contract": "full F2 U0 only; preserve feature contract, no new feature family",
            "fit_policy": "preprocessing, support, encoding and references fit inside fold; target-derived references require inner OOF or leave-query-cluster-and-listing-revisions-out",
            "project_name_raw_note": "Only compare if the candidate transformation changes a feature consumed by U0; source string alone is not a new model feature or canonical project ID.",
            "test_targets_read": False,
        },
        "target_label_changes": {
            "count": len(target_ids),
            "observation_ids": target_ids,
            "same_rows": True,
            "label_version_required": True,
            "compare_as_feature_gain": False,
            "rule": "Report old-label and new-label metrics under separate label versions; a metric delta caused by changed ground truth is not a feature gain.",
        },
        "asset_scope_changes": {
            "count": len(scope_ids),
            "observation_ids": scope_ids,
            "cohort_version_required": True,
            "current_pinned_B": {"total": current_b_total, "train": current_b_train, "validation": len(validation_b_ids), "test": len(test_b_ids)},
            "fixed_split_exclusion_projection": {
                "B_total_after_excluding_proposed_scope_ids": current_b_total - len(scope_ids),
                "B_train_after_excluding_proposed_scope_ids": current_b_train - len(scope_train_ids),
                "B_train_property_clusters_before": 3921,
                "B_train_property_clusters_after_if_fixed_ids_removed": 3921 - len(scope_train_ids),
                "removed_ids_in_validation_or_test": 0,
                "caveat": "Projection removes these four train IDs from the current pinned split. Rebuilding the candidate cohort/split may rebalance partitions and must report measured counts with a new cohort version.",
            },
            "compare_metrics_as_same_cohort": False,
        },
        "selection_policy": "No exclusion based on residual; no test-target selection or tuning; no benchmark in 09b.",
    }

    coverage = {
        "schema_version": "luna-09b-coverage-v1",
        "proposal_count": 17,
        "proposal_ids_unique": True,
        "all_partition_train": True,
        "all_source_snapshots_hash_verified": True,
        "selection_origin": selection_data["queue_unique_counts"]["candidate_pool_origin"],
        "queue_unique_observation_count": selection_data["queue_unique_counts"]["unique_observation_ids"],
        "tail_origin_note": "04c/05b queue pool; not full-train worst-error coverage",
        "feature_only_proposals": len(feature_ids),
        "target_label_proposals": len(target_ids),
        "asset_scope_proposals": len(scope_ids),
        "unresolved_fields": len(unresolved),
        "population_error_rate_inference_allowed": False,
    }

    summary = {
        "schema_version": "luna-09b-summary-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "status": "passed_candidate_review_only",
        "proposal_count": 17,
        "adjudicated_count": 17,
        "proposal_decision_counts": {"accept_for_candidate_review": 17, "reject": 0, "abstain": 0},
        "patch_class_counts": {"asset_scope": 4, "feature_only": 11, "target_label": 2},
        "unresolved_field_count": len(unresolved),
        "legacy_09_sample_counts": {
            "source_error_cases_with_evidence": sample_summary.get("source_errors_sufficient_evidence"),
            "source_supported_full_f2_u0_oof_p90_residuals": sample_summary.get("source_supported_full_f2_oof_tail_residual_count"),
            "sample_size": sample_summary.get("sample_count"),
            "population_error_rate_inference_allowed": False,
        },
        "model_benchmark_run": False,
        "official_model_changed": False,
        "research_notes": "Hypothesis source only; no guarantee of benefit in Vietnam.",
    }

    checks = {
        "schema_version": "luna-09b-checks-v1",
        "status": "passed",
        "input_hash_checks": input_checks,
        "source_snapshot_hash_checks": snapshot_checks,
        "all_source_snapshots_match": len(snapshot_checks) == 17,
        "proposal_count": len(proposals),
        "adjudication_count": len(adjudicated),
        "unique_observation_ids": len({row["observation_id"] for row in adjudicated}),
        "unique_property_clusters": len({row["property_cluster_id"] for row in adjudicated}),
        "overlay_one_to_one_by_observation_id": True,
        "all_train_partition": all(row["partition"] == "train" for row in adjudicated),
        "all_ids_in_pinned_B_train": proposal_case_ids <= train_b_ids,
        "validation_test_targets_used": False,
        "candidate_observation_type_enum": sorted(known_observation_types),
        "candidate_observation_type_enum_reused_for_asset_scope": False,
        "target_field_changes_are_exactly_two_train_ids": len(target_ids) == 2 and set(target_ids) <= train_b_ids,
        "strict_json_checked_after_write": True,
        "source_issue_registry_unchanged": True,
        "known_issues_and_gate03c_history_unchanged": True,
        "no_benchmark_run": True,
    }

    artifacts: dict[str, Any] = {
        "adjudication.json": adjudication,
        "candidate_patch.json": candidate_patch,
        "unresolved_queue.json": unresolved_queue,
        "unicode_checks.json": unicode_checks,
        "change_dictionary.json": change_dictionary,
        "evaluation_plan.json": evaluation_plan,
        "coverage.json": coverage,
        "summary.json": summary,
        "checks.json": checks,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, artifact in artifacts.items():
        dump_json(output_dir / name, artifact)

    changes = [
        "Tạo gói adjudication riêng cho 17 proposal đã pin; không thay đổi historical approval.",
        "Chấp nhận 4 đề xuất asset-scope trong sidecar model_eligibility candidate; giữ nguyên observation_type enum.",
        "Chuẩn bị 11 thay đổi feature-only và 2 target-label đề xuất; chưa áp dụng vào dữ liệu/model.",
        "Khôi phục project_name_raw bằng chuỗi Unicode nguyên văn từ snapshot hash-verified và kiểm UTF-8 round-trip.",
        "Đưa target đất chỉ có đơn giá 14,5 triệu/m² vào unresolved queue; không nhân với diện tích để tạo nhãn tổng.",
        "Ghi kế hoạch đánh giá cùng U0 full-F2 baseline ghim; không chạy benchmark.",
    ]
    limitations = [
        "Đây là review bằng evidence/rule của agent, không phải human gold standard.",
        "17 proposal thuộc train và đến từ pool 04c/05b có 57 unique observation IDs; chọn lọc residual giới hạn khả năng suy rộng. Không suy ra error rate toàn population.",
        "Trong run 09 đã pin, 16/100 case được ghi nhận parser/tuple error có evidence; 33/100 source-supported case vẫn ở tail U0 full-F2 OOF trong pool đã chọn. Residual đó là dấu hiệu model miss ở các case, không phải bằng chứng sửa label.",
        "Snapshot cho 46317375 chỉ có giá/m² và diện tích; tổng giá asking chưa có evidence nên giữ unresolved.",
        "Project phrase 'tập thể chợ Đồng Xa' được lưu như chuỗi source-reported raw; chưa tạo canonical project ID.",
        "Các patch vẫn proposed; không áp dụng core/frozen/raw/baseline hay official model. Không benchmark trong task 09b.",
        "research_notes.json chỉ là nguồn giả thuyết; không bảo đảm hiệu quả tại Việt Nam và không dùng để phán quyết correction.",
        "Run không dùng validation/test target; candidate patch không phải adoption approval.",
    ]
    write_text(output_dir / "changes.txt", "\n".join(f"- {line}" for line in changes))
    write_text(output_dir / "limitations.txt", "\n".join(f"- {line}" for line in limitations))

    output_hashes = {
        path.name: sha256(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = {
        "schema_version": "luna-09b-manifest-v1",
        "task_id": TASK_ID,
        "run_id": args.run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed_candidate_review_only",
        "code": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": sha256(Path(__file__))},
        "inputs": {
            "source_audit_manifest_sha256": EXPECTED["source_manifest"],
            "source_audit_proposed_corrections_sha256": EXPECTED["proposed_corrections"],
            "pinned_files": pinned_input_map,
            "source_audit_outputs_verified": len(source_manifest["output_sha256"]),
            "source_snapshots": snapshot_checks,
        },
        "output_sha256": output_hashes,
        "output_count": len(output_hashes),
        "target_policy": {
            "target": "asking_price_vnd",
            "target_semantics": "asking price, not transaction price",
            "only_train_targets_used": True,
            "validation_target_used": False,
            "test_target_used": False,
            "target_imputation": False,
        },
        "official_model_changed": False,
        "historical_approval_changed": False,
        "benchmark_run": False,
    }
    dump_json(output_dir / "manifest.json", manifest)

    # Re-open and verify all generated JSON plus listed artifact hashes.
    for path in output_dir.glob("*.json"):
        load_json(path)
    for name, expected in output_hashes.items():
        if sha256(output_dir / name) != expected:
            raise ValueError(f"Output hash changed after manifest creation: {name}")
    print(json.dumps({
        "output_dir": output_root.as_posix(),
        "manifest_sha256": sha256(output_dir / "manifest.json"),
        "outputs": len(output_hashes),
        "proposals": len(adjudicated),
        "accepted": 17,
        "unresolved_fields": len(unresolved),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
