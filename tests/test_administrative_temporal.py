"""Generic temporal graph contract plus the pinned Hanoi integration fixture."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from avm.administrative_names import normalize_admin_name
from avm.administrative_reference import (
    partition_graph,
)
from avm.administrative_temporal import (
    REGISTRY_VERSION,
    SCHEMA_VERSION,
    compose_paths,
    coverage_report,
    internal_unit_id,
    validate_graph,
    validate_source_registry,
)
from avm.hanoi_administrative_adapter import (
    graph_from_hanoi_v0_2,
    registry_from_hanoi_manifest,
)
from avm.hanoi_administrative_sources import load_target_name_overrides
from scripts.build_administrative_temporal_reference import artifacts

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference/administrative"


def _registry() -> dict:
    return {
        "schema_version": REGISTRY_VERSION,
        "registry_version": "synthetic-test-v1",
        "sources": [
            {
                "source_id": source_id,
                "document_id": source_id,
                "title": "Synthetic test fixture, not an administrative claim",
                "issuing_authority": "Test fixture",
                "kind": kind,
                "effective_date": None,
                "geographic_scope": ["VN-79"],
                "affected_levels": ["ward"],
                "url": f"https://example.org/{source_id}",
                "local_raw_path": f"tests/fixtures/{source_id}.json",
                "sha256": "0" * 64,
                "extraction_status": "PARSED",
                "parser_version": "synthetic-v1",
            }
            for source_id, kind in (
                ("official", "OFFICIAL"),
                ("candidate", "COMMUNITY_MIRROR"),
            )
        ],
    }


def _unit(
    name: str, epoch: str, *, code: str | None = None, status: str = "UNRESOLVED"
) -> dict:
    return {
        "id": f"{epoch}:{name}",
        "official_code": code,
        "code_claim": None,
        "code_status": "OFFICIAL_VERIFIED" if code else "UNKNOWN",
        "name": name,
        "name_key": normalize_admin_name(name),
        "level": "ward",
        "parent_id": None,
        "province_context": "79",
        "epoch_id": epoch,
        "valid_from": epoch,
        "valid_to": None,
        "source_refs": [{"source_id": "official", "locator": name}],
        "verification_status": "OFFICIAL_VERIFIED" if code else "UNVERIFIED",
        "mapping_status": status,
    }


def _edge(
    source: dict, target: dict, *, partial: bool = False, verified: bool = False
) -> dict:
    return {
        "id": f"{source['id']}->{target['id']}",
        "source_unit_id": source["id"],
        "source_epoch_id": source["epoch_id"],
        "target_unit_id": target["id"],
        "target_epoch_id": target["epoch_id"],
        "relation_type": "SPLIT" if partial else "MERGE",
        "area_transfer": "PARTIAL" if partial else "FULL",
        "effective_date": target["epoch_id"],
        "origin": "DIRECT",
        "verification_status": "OFFICIAL_VERIFIED" if verified else "CANDIDATE",
        "source_refs": [
            {
                "source_id": "official" if verified else "candidate",
                "locator": "synthetic row",
            }
        ],
        "evidence": "synthetic test edge",
    }


def _non_hanoi_graph() -> dict:
    epochs = [
        {"id": item, "valid_from": item, "valid_to": None, "geographic_scope": "VN-79"}
        for item in ("2024-01-01", "2025-01-01", "2025-07-01")
    ]
    a = _unit("Phường A", "2024-01-01", code="79001", status="AMBIGUOUS_SPLIT")
    d = _unit("Phường D", "2024-01-01")
    b1 = _unit("Phường B1", "2025-01-01")
    b2 = _unit("Phường B2", "2025-01-01")
    c1 = _unit("Phường C1", "2025-07-01", code="79011")
    c2 = _unit("Phường C2", "2025-07-01", code="79012")
    a["candidate_target_ids"] = [b1["id"], b2["id"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": "synthetic-non-hanoi-v1",
        "source_registry_version": "synthetic-test-v1",
        "epochs": epochs,
        "units": [a, d, b1, b2, c1, c2],
        "relations": [
            _edge(a, b1, partial=True),
            _edge(a, b2, partial=True),
            _edge(d, b1, verified=True),
            _edge(b1, c1, verified=True),
            _edge(b2, c2, verified=True),
        ],
    }


def test_non_hanoi_graph_composes_without_losing_split_or_provenance() -> None:
    graph = _non_hanoi_graph()
    assert validate_source_registry(_registry()).ok
    assert validate_graph(graph, _registry()).ok
    result = compose_paths(graph, "2024-01-01:Phường A", "2025-07-01")
    assert result["status"] == "AMBIGUOUS"
    assert result["target_unit_ids"] == ["2025-07-01:Phường C1", "2025-07-01:Phường C2"]
    assert all(path["origin"] == "COMPOSED" for path in result["paths"])
    assert all(len(path["edge_ids"]) == 2 for path in result["paths"])
    assert all(len(path["source_refs"]) == 2 for path in result["paths"])
    assert all(
        path["verification_status"] == "CANDIDATE_OR_UNVERIFIED"
        for path in result["paths"]
    )
    assert (
        compose_paths(graph, "2024-01-01:Phường D", "2025-07-01")["status"]
        == "DERIVED_UNIQUE"
    )


def test_code_and_relation_verification_are_independent() -> None:
    graph = _non_hanoi_graph()
    assert graph["units"][0]["code_status"] == "OFFICIAL_VERIFIED"
    assert graph["relations"][0]["verification_status"] == "CANDIDATE"
    assert graph["units"][1]["code_status"] == "UNKNOWN"
    assert graph["relations"][2]["verification_status"] == "OFFICIAL_VERIFIED"
    assert validate_graph(graph, _registry()).ok


def test_unknown_area_transfer_cannot_be_called_unique() -> None:
    graph = _non_hanoi_graph()
    graph["relations"][2]["area_transfer"] = "UNKNOWN"
    result = compose_paths(graph, "2024-01-01:Phường D", "2025-07-01")
    assert result["status"] == "AMBIGUOUS"


def test_validator_rejects_lost_branch_or_false_official_code() -> None:
    graph = _non_hanoi_graph()
    graph["relations"].pop(1)
    assert any(
        "lost or contradictory candidate target" in error
        for error in validate_graph(graph, _registry()).errors
    )
    graph = _non_hanoi_graph()
    graph["units"][2]["official_code"] = "79002"
    assert any(
        "unverified code must be a code_claim" in error
        for error in validate_graph(graph, _registry()).errors
    )


def test_validator_rejects_missing_source_duplicate_and_bad_scope() -> None:
    graph = _non_hanoi_graph()
    graph["relations"][0]["source_refs"] = [
        {"source_id": "missing", "locator": "synthetic row"}
    ]
    assert any(
        "relation provenance" in error
        for error in validate_graph(graph, _registry()).errors
    )
    graph = _non_hanoi_graph()
    graph["relations"].append(deepcopy(graph["relations"][0]))
    assert any(
        "duplicate id" in error for error in validate_graph(graph, _registry()).errors
    )
    graph = _non_hanoi_graph()
    graph["epochs"][0]["geographic_scope"] = "VN-01"
    assert any(
        "province context outside epoch scope" in error
        for error in validate_graph(graph, _registry()).errors
    )


def test_registry_requires_pinned_bytes_for_parsed_source() -> None:
    registry = _registry()
    registry["sources"][0]["sha256"] = None
    assert any(
        "pinned source needs local path and SHA-256" in error
        for error in validate_source_registry(registry).errors
    )


def test_deterministic_id_is_not_official_code_or_name_only() -> None:
    common = dict(
        epoch_id="2025-01-01",
        level="ward",
        province_context="79",
        parent_id=None,
        name="Phường A",
    )
    first = internal_unit_id(**common, source_record_key="row-1")
    assert first == internal_unit_id(**common, source_record_key="row-1")
    assert first != internal_unit_id(**common, source_record_key="row-2")
    assert first.startswith("admin-unit-")
    with pytest.raises(ValueError, match="parent_id or source_record_key"):
        internal_unit_id(**common)


def test_coverage_reports_missing_scope_and_epoch() -> None:
    graph = _non_hanoi_graph()
    report = coverage_report(
        graph,
        [
            {
                "province_context": "79",
                "epoch_id": "2024-01-01",
                "level": "ward",
                "expected_units": 2,
            },
            {
                "province_context": "01",
                "epoch_id": "2024-01-01",
                "level": "ward",
                "expected_units": None,
            },
        ],
    )
    assert report["rows"][0]["ambiguous_units"] == 1
    assert report["rows"][1]["coverage_status"] == "NO_DATA"


def test_generic_generator_accepts_non_hanoi_graph() -> None:
    generated = artifacts(
        _non_hanoi_graph(),
        _registry(),
        [
            {
                "province_context": "79",
                "epoch_id": "2024-01-01",
                "level": "ward",
                "expected_units": 2,
            }
        ],
    )
    assert "units/vn-79_2024_01_01.json" in generated
    assert "relations/vn-79_2024_01_01_to_2025_01_01.json" in generated
    assert all("vn-01" not in path for path in generated)


def test_national_epoch_partitions_units_by_province() -> None:
    graph = _non_hanoi_graph()
    registry = _registry()
    for source in registry["sources"]:
        source["geographic_scope"] = ["VN"]
    graph["epochs"][0]["geographic_scope"] = "VN"
    other = _unit("Phường X", "2024-01-01")
    other["id"] = "2024-01-01:other-province"
    other["province_context"] = "01"
    graph["units"].append(other)
    assert validate_graph(graph, registry).ok
    partitions = partition_graph(graph)
    assert len(partitions["units/vn-79_2024_01_01.json"]["units"]) == 2
    assert len(partitions["units/vn-01_2024_01_01.json"]["units"]) == 1


def test_hanoi_adapter_preserves_old_artifact_and_candidate_status() -> None:
    legacy = json.loads(
        (REFERENCE / "hanoi_2025_crosswalk_v0_2.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (REFERENCE / "hanoi_2025_source_manifest_v0_2.json").read_text(encoding="utf-8")
    )
    registry = registry_from_hanoi_manifest(manifest)
    graph = graph_from_hanoi_v0_2(legacy, registry)
    assert validate_graph(graph, registry).ok
    assert len(graph["units"]) == 579 + 526 + 126
    assert len(graph["relations"]) == 794
    assert all(edge["source_epoch_id"] == "2025-01-01" for edge in graph["relations"])
    old_unit = next(unit for unit in graph["units"] if unit["epoch_id"] == "2024-09-01")
    assert compose_paths(graph, old_unit["id"], "2025-07-01")["status"] == (
        "UNRESOLVED"
    )
    cua_nam = next(
        unit
        for unit in graph["units"]
        if unit["name"] == "Phường Cửa Nam" and unit["epoch_id"] == "2025-01-01"
    )
    result = compose_paths(graph, cua_nam["id"], "2025-07-01")
    assert result["status"] == "AMBIGUOUS"
    assert len(result["target_unit_ids"]) == 4
    assert all(
        path["verification_status"] == "CANDIDATE_OR_UNVERIFIED"
        for path in result["paths"]
    )
    partitions = partition_graph(graph)
    assert len(partitions) == 4
    assert len(partitions["units/vn-01_2024_09_01.json"]["units"]) == 579


def test_manual_override_is_pinned_and_cannot_silently_change_source() -> None:
    path = REFERENCE / "overrides/hanoi_nq1656_target_names_v1.json"
    manifest = json.loads(
        (REFERENCE / "hanoi_2025_source_manifest_v0_2.json").read_text(encoding="utf-8")
    )
    hashes = {key: value["sha256"] for key, value in manifest["sources"].items()}
    assert (
        load_target_name_overrides(path, hashes)[63]["corrected_target_name_key"]
        == "dai xuyen"
    )
    bad_hashes = deepcopy(hashes)
    bad_hashes["nq1656"] = "0" * 64
    with pytest.raises(ValueError, match="source hash mismatch"):
        load_target_name_overrides(path, bad_hashes)


def test_generated_manifest_hashes_match_partition_bytes() -> None:
    root = REFERENCE / "temporal_v1"
    manifest = json.loads(
        (root / "derived/manifest_v1.json").read_text(encoding="utf-8")
    )
    assert len(manifest["artifact_sha256"]) == 7
    for relative, expected_hash in manifest["artifact_sha256"].items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        assert actual == expected_hash
    coverage = json.loads(
        (root / "derived/coverage_v1.json").read_text(encoding="utf-8")
    )
    assert len(coverage["rows"]) == 65
    assert coverage["province_scopes_without_units"] == 62
    assert sum(row["coverage_status"] == "NO_DATA" for row in coverage["rows"]) == 62
    assert all(
        row["province_context"] is None
        for row in coverage["rows"]
        if row["coverage_status"] == "NO_DATA"
    )
