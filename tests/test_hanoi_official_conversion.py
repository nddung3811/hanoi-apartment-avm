"""Official-source attestation must not silently resolve historical addresses."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from avm.administrative_reference import canonical_json
from avm.hanoi_official_conversion import build_official_hanoi_graph
from scripts.build_hanoi_official_conversion_reference import build

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference/administrative"
LEGACY = json.loads(
    (REFERENCE / "hanoi_2025_crosswalk_v0_2.json").read_text(encoding="utf-8")
)
LEGACY_MANIFEST = json.loads(
    (REFERENCE / "hanoi_2025_source_manifest_v0_2.json").read_text(encoding="utf-8")
)
ATTESTATION = json.loads(
    (REFERENCE / "hanoi_2025_official_conversion_source_v1.json").read_text(
        encoding="utf-8"
    )
)
RAW = ROOT / ATTESTATION["local_raw_path"]
OUTPUT = REFERENCE / "temporal_v2"


@pytest.fixture(scope="module")
def official() -> tuple[dict, dict, dict]:
    if not RAW.is_file():
        pytest.skip("locally pinned NSO workbook is not present")
    return build_official_hanoi_graph(LEGACY, LEGACY_MANIFEST, ATTESTATION, RAW)


def test_official_source_upgrades_only_nonconflicting_claims(
    official: tuple[dict, dict, dict],
) -> None:
    graph, registry, audit = official
    assert audit["hanoi_source_rows"] == 795
    assert audit["old_2024_units"] == 579
    assert audit["old_2024_verified_codes"] == 0
    assert audit["intermediate_units"] == 526
    assert audit["current_units"] == 126
    assert audit["officially_verified_intermediate_codes"] == 524
    assert audit["conflict_old_codes"] == ["00553", "00556"]
    assert audit["quarantined_rows"] == [426]
    assert audit["relation_verification"] == {
        "CANDIDATE": 4,
        "OFFICIAL_TEXT_VERIFIED": 790,
    }
    assert audit["ambiguous_intermediate_units"] == 199
    assert audit["production_ready"] is False
    assert any(
        source["source_id"] == "nso_conversion_2025"
        and source["kind"] == "OFFICIAL"
        and source["sha256"] == ATTESTATION["sha256"]
        for source in registry["sources"]
    )
    assert all(
        unit["official_code"] is None
        for unit in graph["units"]
        if unit["epoch_id"] == "2024-09-01"
    )


def test_split_stays_ambiguous_and_all_targets_remain(
    official: tuple[dict, dict, dict],
) -> None:
    graph, _, _ = official
    units = {unit["id"]: unit for unit in graph["units"]}
    cua_nam = next(
        unit
        for unit in units.values()
        if unit["epoch_id"] == "2025-01-01" and unit["name"] == "Phường Cửa Nam"
    )
    assert cua_nam["mapping_status"] == "AMBIGUOUS_SPLIT"
    assert {
        units[target]["official_code"] for target in cua_nam["candidate_target_ids"]
    } == {"00004", "00070", "00082", "00226"}
    edges = [
        edge
        for edge in graph["relations"]
        if edge["source_unit_id"] == cua_nam["id"]
    ]
    assert len(edges) == 4
    assert all(edge["area_transfer"] == "PARTIAL" for edge in edges)
    out_degree = Counter(edge["source_unit_id"] for edge in graph["relations"])
    assert sum(degree > 1 for degree in out_degree.values()) == 198


def test_official_source_hash_and_legacy_rows_are_fail_closed(
    official: tuple[dict, dict, dict],
) -> None:
    _ = official
    altered_attestation = {**ATTESTATION, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256 differs"):
        build_official_hanoi_graph(
            LEGACY, LEGACY_MANIFEST, altered_attestation, RAW
        )
    altered_legacy = deepcopy(LEGACY)
    altered_legacy["relations"][0]["new_id"] = "new-ward-99999"
    with pytest.raises(ValueError, match="differs from legacy"):
        build_official_hanoi_graph(
            altered_legacy, LEGACY_MANIFEST, ATTESTATION, RAW
        )


def test_generated_artifacts_are_deterministic_and_preserve_v0_2(
    official: tuple[dict, dict, dict],
) -> None:
    _ = official
    first = build()
    second = build()
    assert first == second
    for relative, payload in first.items():
        assert (OUTPUT / relative).read_text(encoding="utf-8") == canonical_json(
            payload
        )
    assert LEGACY["sources"]["community_conversion"]["kind"] == "COMMUNITY_MIRROR"
