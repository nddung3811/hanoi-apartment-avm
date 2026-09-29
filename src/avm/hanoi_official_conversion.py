"""Attest the Hanoi 2025 graph against the directly downloaded NSO workbook.

The legacy v0.2 artifacts stay immutable. This module promotes only claims
whose source rows agree with that artifact and preserves the workbook's own
code contradiction and all partial-area branches.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from avm.administrative_names import normalize_admin_name
from avm.administrative_temporal import validate_graph, validate_source_registry
from avm.hanoi_administrative_adapter import (
    graph_from_hanoi_v0_2,
    registry_from_hanoi_manifest,
)
from avm.hanoi_administrative_sources import extract_candidate_edges, sha256_file

SOURCE_ID = "nso_conversion_2025"
ROW_LOCATOR = re.compile(r"^Tổng hợp_không merge, row (\d+)$")


def _conversion_row(relation: dict[str, Any]) -> int:
    refs = relation.get("source_refs", [])
    matches = [
        ROW_LOCATOR.fullmatch(ref.get("locator", ""))
        for ref in refs
        if ref.get("source_id") == "community_conversion"
    ]
    if len(matches) != 1 or matches[0] is None:
        raise ValueError("legacy relation has no unique conversion row")
    return int(matches[0].group(1))


def build_official_hanoi_graph(
    legacy: dict[str, Any],
    legacy_manifest: dict[str, Any],
    attestation: dict[str, Any],
    raw_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build a new version without changing the historical candidate artifact."""

    if attestation.get("schema_version") != "vn-admin-official-source-attestation-v1":
        raise ValueError("unsupported official source attestation")
    if attestation.get("source_id") != SOURCE_ID or not attestation.get(
        "url", ""
    ).startswith("https://danhmuchanhchinh.nso.gov.vn/TAPTIN/"):
        raise ValueError("official workbook URL/source_id differs")
    if not raw_path.is_file() or raw_path.stat().st_size != attestation["size_bytes"]:
        raise ValueError("official workbook missing or size differs")
    official_hash = sha256_file(raw_path)
    mirror = legacy_manifest["sources"][attestation["mirror_source_id"]]
    if official_hash != attestation["sha256"] or official_hash != mirror["sha256"]:
        raise ValueError("official workbook SHA-256 differs from pinned source")

    official_edges = extract_candidate_edges(raw_path)
    if len(official_edges) != attestation["hanoi_rows_expected"]:
        raise ValueError("official workbook Hanoi row count differs")
    by_row = {edge["source_row"]: edge for edge in official_edges}
    if len(by_row) != len(official_edges):
        raise ValueError("official workbook has duplicate row locators")
    intermediate = {unit["id"]: unit for unit in legacy["intermediate_units"]}
    current = {unit["id"]: unit for unit in legacy["current_units"]}
    relation_rows: set[int] = set()
    rows_by_old_code: dict[str, list[int]] = defaultdict(list)
    for relation in legacy["relations"]:
        row = _conversion_row(relation)
        if row in relation_rows:
            raise ValueError(f"duplicate legacy conversion row {row}")
        relation_rows.add(row)
        source = intermediate.get(relation["intermediate_id"])
        target = current.get(relation["new_id"])
        official = by_row.get(row)
        if source is None or target is None or official is None or (
            official["intermediate_id"] != relation["intermediate_id"]
            or official["new_id"] != relation["new_id"]
            or official["relation_type"] != relation["relation_type"]
            or normalize_admin_name(official["old_name_claim"])
            != source["name_key"]
            or normalize_admin_name(official["new_name_claim"])
            != target["name_key"]
        ):
            raise ValueError(f"official conversion row {row} differs from legacy")
        rows_by_old_code[source["code"]].append(row)

    quarantined = legacy["quarantined_candidate_edges"]
    quarantine_rows = {entry["source_row"] for entry in quarantined}
    if relation_rows & quarantine_rows or (
        relation_rows | quarantine_rows != set(by_row)
    ):
        raise ValueError("official rows are missing, duplicated or not quarantined")
    conflict_codes: set[str] = set()
    for entry in quarantined:
        official = by_row[entry["source_row"]]
        if (
            official["intermediate_id"].split("-")[-1]
            != entry["claimed_old_code"]
            or official["old_name_claim"] != entry["claimed_old_name"]
        ):
            raise ValueError("quarantined row differs from official workbook")
        conflict_codes.add(entry["claimed_old_code"])
        conflict_codes.update(
            unit["code"]
            for unit in intermediate.values()
            if unit["name_key"] == normalize_admin_name(entry["claimed_old_name"])
        )

    registry = registry_from_hanoi_manifest(legacy_manifest)
    registry["sources"] = [
        source
        for source in registry["sources"]
        if source["source_id"] != "nso_conversion_unavailable"
    ]
    registry["registry_version"] = "hanoi-official-conversion-v1"
    registry["sources"].append(
        {
            "source_id": SOURCE_ID,
            "document_id": attestation["document_id"],
            "title": attestation["title"],
            "issuing_authority": attestation["issuing_authority"],
            "kind": "OFFICIAL",
            "effective_date": attestation["effective_date"],
            "geographic_scope": [attestation["scope"]],
            "affected_levels": ["ward"],
            "url": attestation["url"],
            "local_raw_path": attestation["local_raw_path"],
            "sha256": official_hash,
            "extraction_status": "PARSED",
            "parser_version": "xlsx-official-conversion-v1",
        }
    )
    if not validate_source_registry(registry).ok:
        raise ValueError("official source registry invalid")

    promoted = deepcopy(legacy)
    for unit in promoted["intermediate_units"]:
        if unit["code"] in conflict_codes:
            continue
        unit["code_status"] = "OFFICIAL_VERIFIED"
        unit["source_refs"].append(
            {
                "source_id": SOURCE_ID,
                "locator": (
                    f"{attestation['sheet']}, row {min(rows_by_old_code[unit['code']])}"
                ),
            }
        )
    for relation in promoted["relations"]:
        relation["source_refs"].append(
            {
                "source_id": SOURCE_ID,
                "locator": f"{attestation['sheet']}, row {_conversion_row(relation)}",
            }
        )
    graph = graph_from_hanoi_v0_2(promoted, registry)
    for graph_edge, legacy_edge in zip(
        graph["relations"], promoted["relations"], strict=True
    ):
        source_code = intermediate[legacy_edge["intermediate_id"]]["code"]
        if source_code in conflict_codes:
            graph_edge["evidence"] = (
                "Direct NSO workbook row, but old-code identity conflicts with "
                "another row in the same workbook; kept as candidate"
            )
            continue
        graph_edge["verification_status"] = "OFFICIAL_TEXT_VERIFIED"
        graph_edge["evidence"] = (
            "Direct NSO workbook row with old/new codes and transfer note; "
            "NQ1656 corroborates names, not parcel boundary"
        )
    graph["dataset_version"] = "hanoi-2025-07-01-official-conversion-v1-temporal"
    graph["normalized_input_sha256"] = hashlib.sha256(
        json.dumps(
            {
                "legacy_input_sha256": graph["normalized_input_sha256"],
                "official_source_sha256": official_hash,
                "conflict_codes": sorted(conflict_codes),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    graph["limitations"] = [
        "2024-09 to 2025-01 unit-level relations remain absent",
        "NSO conversion workbook contains a contradictory Đặng Xá/Cổ Bi code row",
        "Partial-area relations cannot locate a building without boundary evidence",
        "No listing address resolver or GEO integration",
    ]
    checked = validate_graph(graph, registry)
    if not checked.ok:
        raise ValueError("official graph invalid: " + "; ".join(checked.errors[:10]))
    audit = {
        "schema_version": "vn-admin-official-conversion-audit-v1",
        "dataset_version": graph["dataset_version"],
        "official_source_url": attestation["url"],
        "official_source_sha256": official_hash,
        "community_mirror_byte_identical": True,
        "hanoi_source_rows": len(official_edges),
        "old_2024_units": len(legacy["old_units"]),
        "old_2024_verified_codes": 0,
        "intermediate_units": len(intermediate),
        "current_units": len(current),
        "officially_verified_intermediate_codes": sum(
            unit["code_status"] == "OFFICIAL_VERIFIED"
            for unit in promoted["intermediate_units"]
        ),
        "conflict_old_codes": sorted(conflict_codes),
        "quarantined_rows": sorted(quarantine_rows),
        "quarantined_source_claims": quarantined,
        "relation_verification": dict(
            sorted(
                Counter(
                    edge["verification_status"] for edge in graph["relations"]
                ).items()
            )
        ),
        "ambiguous_intermediate_units": sum(
            unit["mapping_status"] in {"AMBIGUOUS_SPLIT", "AMBIGUOUS_INCOMPLETE"}
            for unit in promoted["intermediate_units"]
        ),
        "production_ready": False,
    }
    return graph, registry, audit
