"""Hanoi v0.2 adapter into the province-neutral administrative graph."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

from avm.administrative_temporal import (
    REGISTRY_VERSION,
    SCHEMA_VERSION,
    internal_unit_id,
    validate_graph,
)


def registry_from_hanoi_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Lift pinned v0.2 source provenance without upgrading community evidence."""

    metadata = {
        "nq1286": (
            "1286/NQ-UBTVQH15",
            "Hà Nội 2024 ward rearrangement",
            "Ủy ban Thường vụ Quốc hội",
            "2025-01-01",
            "REFERENCE_ONLY",
            "resolution-text-v0.2",
        ),
        "nq1656": (
            "1656/NQ-UBTVQH15",
            "Hà Nội 2025 ward rearrangement",
            "Ủy ban Thường vụ Quốc hội",
            "2025-07-01",
            "PARSED",
            "resolution-text-v0.2",
        ),
        "nso1027": (
            "1027/CTK-CSCL",
            "Danh sách và mã số đơn vị hành chính cấp xã",
            "Cục Thống kê",
            "2025-07-01",
            "PARSED",
            "pdf-table-v0.2",
        ),
        "community_conversion": (
            "vietnam-address-kit/conversion-table",
            "Community conversion candidate table",
            "Community mirror",
            "2025-07-01",
            "PARSED",
            "xlsx-v0.2",
        ),
        "community_reconciliation": (
            "vietnam-address-kit/doi-chieu-2024-09-01",
            "Community 2024 candidate catalog",
            "Community mirror",
            None,
            "PARSED",
            "xls-v0.2",
        ),
    }
    sources = []
    for source_id, (
        document_id,
        title,
        authority,
        effective,
        status,
        parser,
    ) in metadata.items():
        pinned = manifest["sources"][source_id]
        sources.append(
            {
                "source_id": source_id,
                "document_id": document_id,
                "title": title,
                "issuing_authority": authority,
                "kind": pinned["kind"],
                "effective_date": effective,
                "geographic_scope": (
                    ["VN-01"] if source_id in {"nq1286", "nq1656"} else ["VN"]
                ),
                "affected_levels": ["ward"],
                "url": pinned["url"],
                "local_raw_path": pinned["local_path"],
                "sha256": pinned["sha256"],
                "extraction_status": status,
                "parser_version": parser,
            }
        )
    reference = manifest["reference_only_document"]
    sources.append(
        {
            "source_id": "qd19",
            "document_id": "19/2025/QĐ-TTg",
            "title": "Danh mục và mã số các đơn vị hành chính Việt Nam",
            "issuing_authority": "Thủ tướng Chính phủ",
            "kind": "OFFICIAL",
            "effective_date": "2025-07-01",
            "geographic_scope": ["VN"],
            "affected_levels": ["province", "ward"],
            "url": reference["url"],
            "local_raw_path": reference["local_path"],
            "sha256": reference["sha256"],
            "extraction_status": "REFERENCE_ONLY",
            "parser_version": "not-parsed-v0.2",
        }
    )
    unavailable = manifest["excluded_source"]
    sources.append(
        {
            "source_id": "nso_conversion_unavailable",
            "document_id": "NSO conversion workbook (unavailable)",
            "title": "Bảng chuyển đổi đơn vị hành chính mới/cũ",
            "issuing_authority": "Cục Thống kê",
            "kind": "OFFICIAL",
            "effective_date": None,
            "geographic_scope": ["VN"],
            "affected_levels": ["ward"],
            "url": unavailable["url"],
            "local_raw_path": None,
            "sha256": None,
            "extraction_status": "UNAVAILABLE",
            "parser_version": "not-parsed-v0.2",
        }
    )
    return {
        "schema_version": REGISTRY_VERSION,
        "registry_version": "hanoi-pinned-v0.2-lift-v1",
        "sources": sources,
    }


def graph_from_hanoi_v0_2(
    legacy: dict[str, Any], registry: dict[str, Any]
) -> dict[str, Any]:
    """Adapt the old artifact; do not invent the missing 2024→2025 edges."""

    if legacy.get("schema_version") != "hanoi-administrative-crosswalk-v2-candidate":
        raise ValueError("expected Hanoi v0.2 candidate artifact")
    if legacy.get("province_code") != "01":
        raise ValueError("Hanoi adapter received a different province")
    vintages = (
        (
            "old_units",
            legacy["old_vintage"],
            None,
            "CATALOG_VINTAGE_NOT_LEGAL_EFFECTIVE",
        ),
        (
            "intermediate_units",
            legacy["intermediate_vintage"],
            "2025-06-30",
            "LEGAL_EFFECTIVE",
        ),
        ("current_units", legacy["current_vintage"], None, "LEGAL_EFFECTIVE"),
    )
    epochs = [
        {
            "id": vintage,
            "valid_from": vintage,
            "valid_to": valid_to,
            "validity_basis": basis,
            "geographic_scope": "VN-01",
        }
        for _, vintage, valid_to, basis in vintages
    ]
    units = []
    id_map: dict[str, str] = {}
    for catalog, vintage, valid_to, _ in vintages:
        for old in legacy[catalog]:
            code_verified = old["code_status"] == "OFFICIAL_VERIFIED"
            unit_id = internal_unit_id(
                epoch_id=vintage,
                level=old["level"],
                province_context="01",
                parent_id=None,
                name=old["name"],
                official_code=old["code"] if code_verified else None,
                source_record_key=old["id"] if not code_verified else None,
            )
            id_map[old["id"]] = unit_id
            units.append(
                {
                    "id": unit_id,
                    "legacy_id": old["id"],
                    "official_code": old["code"] if code_verified else None,
                    "code_claim": None if code_verified else old["code"],
                    "code_status": "OFFICIAL_VERIFIED"
                    if code_verified
                    else "UNVERIFIED_CANDIDATE",
                    "name": old["name"],
                    "name_key": old["name_key"],
                    "level": old["level"],
                    "parent_id": None,
                    "province_context": "01",
                    "epoch_id": vintage,
                    "valid_from": vintage,
                    "valid_to": valid_to,
                    "source_refs": old["source_refs"],
                    "verification_status": "OFFICIAL_VERIFIED"
                    if code_verified
                    else "CANDIDATE",
                    "mapping_status": old.get("mapping_status", "UNRESOLVED"),
                }
            )
    # All IDs are now known; retain the declared candidate set independently
    # so validation can detect a lost split branch.
    by_legacy = {unit["legacy_id"]: unit for unit in units}
    for old in legacy["intermediate_units"]:
        by_legacy[old["id"]]["candidate_target_ids"] = [
            id_map[target] for target in old["candidate_target_ids"]
        ]
    out_degree = Counter(edge["intermediate_id"] for edge in legacy["relations"])
    in_degree = Counter(edge["new_id"] for edge in legacy["relations"])
    relations = []
    for row_number, edge in enumerate(legacy["relations"], start=1):
        old = by_legacy[edge["intermediate_id"]]
        new = by_legacy[edge["new_id"]]
        transfer = edge["relation_type"]
        relation_type = (
            "SPLIT"
            if out_degree[edge["intermediate_id"]] > 1
            else "BOUNDARY_TRANSFER"
            if transfer == "PARTIAL"
            else "MERGE"
            if in_degree[edge["new_id"]] > 1
            else "UNCHANGED"
            if old["name_key"] == new["name_key"]
            else "RENAME"
        )
        relations.append(
            {
                "id": f"hanoi-v0.2-edge-{row_number:04d}",
                "source_unit_id": old["id"],
                "source_epoch_id": old["epoch_id"],
                "target_unit_id": new["id"],
                "target_epoch_id": new["epoch_id"],
                "relation_type": relation_type,
                "area_transfer": transfer,
                "effective_date": edge["effective_from"],
                "origin": "DIRECT",
                "verification_status": "CANDIDATE",
                "source_refs": edge["source_refs"],
                "evidence": (
                    "Community candidate row; official clause corroborates name only"
                ),
                "legacy_verification_status": edge["verification_status"],
            }
        )
    graph = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": f"{legacy['dataset_version']}-temporal-v1",
        "normalized_input_sha256": hashlib.sha256(
            json.dumps(legacy, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "source_registry_version": registry["registry_version"],
        "epochs": epochs,
        "units": units,
        "relations": relations,
        "limitations": [
            "2024-09 to 2025-01 relations absent; "
            "same candidate code is not continuity",
            "2025-01 to 2025-07 relations are community candidates, "
            "not official code-level verification",
            "No address or polygon resolution",
        ],
    }
    result = validate_graph(graph, registry)
    if not result.ok:
        raise ValueError("adapted graph invalid: " + "; ".join(result.errors[:10]))
    return graph
