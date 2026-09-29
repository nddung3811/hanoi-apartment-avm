"""Build an auditable Hanoi candidate crosswalk from pinned, offline sources.

The 2024-09 and 2025-07 vintages are deliberately separate. A community-hosted
copy of NSO workbooks supplies *candidates*, not officially verified old codes.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from avm.administrative_names import normalize_admin_name

CURRENT_ROW = re.compile(
    r"^\s*(\d{1,3})\s+(\d{5})\s+((?:Phường|Xã)\s+.+?)\s+Thành phố Hà Nội\s*$"
)
CLAUSE_START = re.compile(r"^(\d{1,3})\. Sắp xếp ")
CLAUSE_TARGET = re.compile(
    r"thành (phường|xã) mới có tên gọi là (phường|xã)\s+(.+?)\s*\.$"
)
SOURCE_URLS = {
    "nq1286": "https://xaydungchinhsach.chinhphu.vn/nghi-quyet-so-1286-nq-ubtvqh15-ve-viec-sap-xep-don-vi-hanh-chinh-cap-xa-cua-thanh-pho-ha-noi-119241122151657096.htm",
    "nq1656": "https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm",
    "nso1027": "https://www.nso.gov.vn/wp-content/uploads/2025/06/Danh-sach-va-ma-so-cac-don-vi-hanh-chinh-cap-xa.pdf",
    "community_conversion": "https://raw.githubusercontent.com/zindont/vietnam-address-kit/main/data/source/conversion-table.xlsx",
    "community_reconciliation": "https://raw.githubusercontent.com/zindont/vietnam-address-kit/main/data/source/doi-chieu-2024-09-01.xls",
}
OVERRIDES = (
    Path(__file__).resolve().parents[2]
    / "reference/administrative/overrides/hanoi_nq1656_target_names_v1.json"
)


def load_target_name_overrides(
    path: Path, source_hashes: dict[str, str]
) -> dict[int, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "vn-admin-manual-override-v1":
        raise ValueError("unsupported manual override schema")
    if not payload.get("dataset_version"):
        raise ValueError("manual override lacks version")
    overrides: dict[int, dict[str, Any]] = {}
    for entry in payload.get("entries", []):
        number = entry["clause_number"]
        if number in overrides:
            raise ValueError(f"duplicate manual override for clause {number}")
        if source_hashes.get(entry["source_id"]) != entry["source_sha256"]:
            raise ValueError(f"manual override source hash mismatch at clause {number}")
        if not all(
            entry.get(field)
            for field in ("locator", "reason", "reviewed_by", "reviewed_on")
        ):
            raise ValueError(
                f"manual override lacks review provenance at clause {number}"
            )
        overrides[number] = entry
    return overrides


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_clauses(path: Path) -> list[dict[str, Any]]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    article = soup.select_one("div.detail-content.afcbc-body")
    if article is None:
        raise ValueError("NQ1656 article container not found")
    clauses = []
    for paragraph in article.find_all("p"):
        text = unicodedata.normalize("NFC", paragraph.get_text(" ", strip=True))
        number = CLAUSE_START.match(text)
        if number is None:
            continue
        target = CLAUSE_TARGET.search(text)
        if target is None:
            raise ValueError(f"NQ1656 clause {number.group(1)} has no target")
        if target.group(1) != target.group(2):
            raise ValueError(f"NQ1656 clause {number.group(1)} target level differs")
        clauses.append(
            {
                "number": int(number.group(1)),
                "text": text,
                "target_name": f"{target.group(2)} {target.group(3).strip()}",
                "target_name_key": normalize_admin_name(
                    f"{target.group(2)} {target.group(3).strip()}"
                ),
            }
        )
    if [item["number"] for item in clauses] != list(range(1, 127)):
        raise ValueError("NQ1656 must contain exactly clauses 1..126")
    return clauses


def extract_current_units(path: Path) -> list[dict[str, Any]]:
    from pypdf import PdfReader

    units: list[dict[str, Any]] = []
    for page_number, page in enumerate(PdfReader(path.open("rb")).pages, start=1):
        for line in (page.extract_text() or "").splitlines():
            match = CURRENT_ROW.match(unicodedata.normalize("NFC", line))
            if match is None:
                continue
            ordinal, code, name = match.groups()
            if int(ordinal) <= 126:
                units.append(
                    {
                        "id": f"new-ward-{code}",
                        "code": code,
                        "name": name.strip(),
                        "name_key": normalize_admin_name(name),
                        "level": "ward",
                        "parent_province_code": "01",
                        "code_status": "OFFICIAL_VERIFIED",
                        "source_refs": [
                            {
                                "source_id": "nso1027",
                                "locator": (
                                    f"Phụ lục I, trang {page_number}, STT {ordinal}"
                                ),
                            }
                        ],
                    }
                )
        if len(units) >= 126:
            break
    if len(units) != 126 or len({unit["code"] for unit in units}) != 126:
        raise ValueError(
            f"NSO 1027 Hanoi catalog has {len(units)} unique rows, expected 126"
        )
    return units


def extract_old_candidate_units(path: Path) -> list[dict[str, Any]]:
    import xlrd

    sheet = xlrd.open_workbook(str(path), on_demand=True).sheet_by_index(0)
    units: list[dict[str, Any]] = []
    for row_number in range(1, sheet.nrows):
        row = sheet.row_values(row_number)
        if row[0] != "01":
            continue
        code, name = str(row[2]), unicodedata.normalize("NFC", str(row[3]).strip())
        units.append(
            {
                "id": f"old-ward-{code}",
                "code": code,
                "name": name,
                "name_key": normalize_admin_name(name),
                "level": "ward",
                "code_status": "COMMUNITY_MIRROR_UNVERIFIED",
                "source_refs": [
                    {
                        "source_id": "community_reconciliation",
                        "locator": f"Sheet1, row {row_number + 1}",
                    }
                ],
            }
        )
    units.sort(key=lambda unit: str(unit["code"]))
    if len(units) != 579 or len({unit["code"] for unit in units}) != 579:
        raise ValueError(
            f"2024-09 Hanoi candidate catalog has {len(units)} rows, expected 579"
        )
    return units


def extract_candidate_edges(path: Path) -> list[dict[str, Any]]:
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = next(
        sheet for sheet in workbook if sheet.title.strip() == "Tổng hợp_không merge"
    )
    edges = []
    for row_number, row in enumerate(sheet.values, start=1):
        if row_number <= 3 or "Hà Nội" not in str(row[0]):
            continue
        note = unicodedata.normalize("NFC", str(row[5]).strip())
        if note.startswith("Nhập toàn bộ"):
            relation_type = "FULL"
        elif note.startswith("Nhập một phần"):
            relation_type = "PARTIAL"
        else:
            raise ValueError(
                f"conversion row {row_number}: unknown relation note {note}"
            )
        edges.append(
            {
                "intermediate_id": f"intermediate-ward-{row[4]}",
                "new_id": f"new-ward-{row[2]}",
                "old_name_claim": unicodedata.normalize("NFC", str(row[3]).strip()),
                "new_name_claim": unicodedata.normalize("NFC", str(row[1]).strip()),
                "relation_type": relation_type,
                "source_note": note,
                "source_row": row_number,
            }
        )
    workbook.close()
    edges.sort(key=lambda edge: (edge["intermediate_id"], edge["new_id"]))
    if len(edges) != 795:
        raise ValueError(
            f"candidate conversion has {len(edges)} Hanoi edges, expected 795"
        )
    return edges


def build_candidate_crosswalk(
    clauses: list[dict[str, Any]],
    current_units: list[dict[str, Any]],
    old_units: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    source_hashes: dict[str, str],
    *,
    overrides_path: Path = OVERRIDES,
) -> dict[str, Any]:
    """Keep candidates separate from verified claims; do not resolve a split."""

    current_units = deepcopy(current_units)
    old_units = deepcopy(old_units)

    overrides = load_target_name_overrides(overrides_path, source_hashes)
    clauses_by_number = {item["number"]: item for item in clauses}
    for number, entry in overrides.items():
        clause = clauses_by_number.get(number)
        if (
            clause is None
            or clause["target_name"] != entry["raw_target_name"]
            or (clause["target_name_key"] != entry["raw_target_name_key"])
        ):
            raise ValueError(f"manual override raw clause differs at {number}")
    clause_by_target = {
        overrides[item["number"]]["corrected_target_name_key"]
        if item["number"] in overrides
        else item["target_name_key"]: item
        for item in clauses
    }
    if len(clause_by_target) != 126:
        raise ValueError("NQ1656 target names are not unique")
    current_by_id = {unit["id"]: unit for unit in current_units}
    for current in current_units:
        clause = clause_by_target.get(current["name_key"])
        if clause is None:
            raise ValueError(f"NSO current unit lacks NQ1656 target: {current['name']}")
        override = overrides.get(clause["number"])
        if override is not None:
            if current["code"] != override["corroborating_code"]:
                raise ValueError("manual override target code differs")
            current["source_name_discrepancy"] = override["source_name_discrepancy"]
        current["source_refs"].append(
            {"source_id": "nq1656", "locator": f"Điều 1 khoản {clause['number']}"}
        )
    intermediate_by_id: dict[str, dict[str, Any]] = {}
    candidate_targets: dict[str, list[str]] = defaultdict(list)
    relations = []
    quarantined_candidate_edges = []
    for edge in edges:
        intermediate = intermediate_by_id.get(edge["intermediate_id"])
        target_unit = current_by_id.get(edge["new_id"])
        if target_unit is None:
            raise ValueError(f"candidate relation orphan: {edge['new_id']}")
        if intermediate is None:
            intermediate = {
                "id": edge["intermediate_id"],
                "code": edge["intermediate_id"].split("-")[-1],
                "name": edge["old_name_claim"],
                "name_key": normalize_admin_name(edge["old_name_claim"]),
                "level": "ward",
                "code_status": "COMMUNITY_MIRROR_UNVERIFIED",
                "source_refs": [
                    {
                        "source_id": "community_conversion",
                        "locator": f"Tổng hợp_không merge, row {edge['source_row']}",
                    }
                ],
            }
            intermediate_by_id[edge["intermediate_id"]] = intermediate
        elif normalize_admin_name(edge["old_name_claim"]) != intermediate["name_key"]:
            quarantined_candidate_edges.append(
                {
                    "source_row": edge["source_row"],
                    "claimed_old_code": edge["intermediate_id"].split("-")[-1],
                    "claimed_old_name": edge["old_name_claim"],
                    "existing_name_for_code": intermediate["name"],
                    "new_id": edge["new_id"],
                    "reason": "SAME_CANDIDATE_CODE_DIFFERENT_OLD_NAME",
                }
            )
            continue
        if normalize_admin_name(edge["new_name_claim"]) != target_unit["name_key"]:
            raise ValueError(
                f"current name/code conflict at conversion row {edge['source_row']}"
            )
        clause = clause_by_target[target_unit["name_key"]]
        old_name_in_clause = intermediate["name_key"] in normalize_admin_name(
            clause["text"]
        )
        refs = [
            {
                "source_id": "community_conversion",
                "locator": f"Tổng hợp_không merge, row {edge['source_row']}",
            }
        ]
        if old_name_in_clause:
            refs.append(
                {
                    "source_id": "nq1656",
                    "locator": (
                        f"Điều 1 khoản {clause['number']} (name corroboration only)"
                    ),
                }
            )
        relations.append(
            {
                "intermediate_id": edge["intermediate_id"],
                "new_id": edge["new_id"],
                "relation_type": edge["relation_type"],
                "effective_from": "2025-07-01",
                "source_refs": refs,
                "verification_status": "CANDIDATE_NOT_OFFICIALLY_VERIFIED",
                "nq_clause_name_match": old_name_in_clause,
                "source_note": edge["source_note"],
            }
        )
        candidate_targets[edge["intermediate_id"]].append(edge["new_id"])
    for intermediate in intermediate_by_id.values():
        targets = sorted(candidate_targets[intermediate["id"]])
        intermediate["candidate_target_ids"] = targets
        outgoing = [
            relation
            for relation in relations
            if relation["intermediate_id"] == intermediate["id"]
        ]
        intermediate["mapping_status"] = (
            "AMBIGUOUS_SPLIT"
            if len(targets) > 1
            else "AMBIGUOUS_INCOMPLETE"
            if outgoing[0]["relation_type"] == "PARTIAL"
            else "CANDIDATE_UNIQUE"
        )
    for old in old_units:
        # A matching numeric code does not prove continuity through the
        # separate 1286/NQ-UBTVQH15 rearrangement effective 2025-01-01.
        old["candidate_intermediate_ids"] = (
            [f"intermediate-ward-{old['code']}"]
            if f"intermediate-ward-{old['code']}" in intermediate_by_id
            else []
        )
        old["transition_status"] = "UNVERIFIED_2025_01_TRANSITION"
    sources = {
        key: {
            "url": url,
            "sha256": source_hashes[key],
            "kind": (
                "OFFICIAL"
                if key in {"nq1286", "nq1656", "nso1027"}
                else "COMMUNITY_MIRROR"
            ),
        }
        for key, url in SOURCE_URLS.items()
    }
    return {
        "schema_version": "hanoi-administrative-crosswalk-v2-candidate",
        "dataset_version": "hanoi-2025-07-01-candidate-v0.2",
        "coverage_status": (
            "579_2024_CANDIDATES_526_2025_CANDIDATES_126_CURRENT_"
            "UNVERIFIED_TRANSITIONS_NOT_PRODUCTION"
        ),
        "province_code": "01",
        "old_vintage": "2024-09-01",
        "intermediate_vintage": "2025-01-01",
        "current_vintage": "2025-07-01",
        "sources": sources,
        "old_units": old_units,
        "intermediate_units": sorted(
            intermediate_by_id.values(), key=lambda unit: unit["code"]
        ),
        "current_units": current_units,
        "relations": relations,
        "quarantined_candidate_edges": quarantined_candidate_edges,
    }
