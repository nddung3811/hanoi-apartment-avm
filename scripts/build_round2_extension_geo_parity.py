"""Build an append-only, target-free heldout GEO parity sidecar."""
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
import math
import mmap
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.build_data_v2_safe_index import GROUP_FILES
from scripts.data_v2_safe_loader import (
    _decoded_string,
    _skip_value,
    _space,
    index_records,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/avm/round2_extension/run_20261012/geo_parity_attempt_001"
CHECKPOINT = (
    ROOT
    / "reports/avm/data_v2/run_20261012/root_resume_review_attempt_001/current_checkpoint.json"
)
PARTITIONS = ROOT / "mentor_submission/avm_research_v1/data/contracts/partitions.json"
DEV = (
    ROOT
    / "reports/avm/data_v2/run_20261012/candidate_attempt_004/development_rows.jsonl"
)
SCAN_MANIFEST = (
    ROOT / "reports/avm/data_v2/run_20261012/source_scan_v1/safe_scan_manifest.json"
)
EXPECTED = {
    "reports/avm/data_v2/run_20261012/candidate_attempt_004/cohort_manifest.json": "a26754e3c46bb6f0c2ff60826ca83890019851a92675e714e2899efd6a380910",
    "reports/avm/data_v2/run_20261012/candidate_attempt_004/development_rows.jsonl": "14a7de02fb5432a4fb4ebd257cbf42bd51216cee66730773980912273465aaff",
    "reports/avm/data_v2/run_20261012/candidate_attempt_004/fold_assignments.jsonl": "3d970b658cf293491cd0da3dfef377ff39601d3f51e95e726899b63c3d274bfc",
    "reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001/fit_manifest.json": "bd7ab347028b9ac197accad4492290b76a66c871561ba4f023791721c14871b6",
    "reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001/oof_predictions.jsonl": "ac898aa2c8bd24cbbea02f4659b0655e266d51528a77ea4dedd5424fcda1be1e",
    "reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001/scored_oof_train_only.jsonl": "bf861a34edf931cf7650544c828962e5a5ea472f7d511120f5f4c4a75547bab5",
}
GEO15 = (
    "distance_primary_center_m",
    "distance_major_road_m",
    "distance_airport_m",
    "distance_coast_m",
    "distance_lake_m",
    "distance_river_m",
    "poi_density_1km",
    "poi_diversity_1km",
    "road_density_1km",
    "parks_1km",
    "schools_1km",
    "hospitals_2km",
    "malls_3km",
    "urban_rail_stations_2km",
    "cultural_pois_3km",
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


HELDOUT_FIELDS = {
    "area_m2",
    "bedrooms",
    "bathrooms",
    "city",
    "district",
    "observation_id",
    "source_listing_id",
    "property_cluster_id",
    "project_id",
    "project_match_method",
    "project_match_confidence",
    "latitude",
    "longitude",
    "listing_latitude",
    "listing_longitude",
    "coordinate_quality",
    "coordinate_resolution_status",
    "geo_coordinate_source",
    "geo_point_id",
    "geo_feature_status",
    "geo_provenance",
    *GEO15,
}


def decode_whitelisted_fields(data: Any, item: Any) -> dict[str, Any]:
    """Decode only top-level allowlisted covariate values from an indexed record."""
    pos = _space(data, item.start + 1)
    result: dict[str, Any] = {}
    if data[pos] == ord("}"):
        return result
    while True:
        key, pos = _decoded_string(data, pos)
        pos = _space(data, pos)
        if data[pos] != ord(":"):
            raise ValueError("heldout_covariate_object_colon_invalid")
        start = _space(data, pos + 1)
        end = _skip_value(data, start)
        if key in HELDOUT_FIELDS:
            result[key] = json.loads(data[start:end])
        pos = _space(data, end)
        if data[pos] == ord("}"):
            return result
        if data[pos] != ord(","):
            raise ValueError("heldout_covariate_object_separator_invalid")
        pos = _space(data, pos + 1)


def build() -> dict[str, Any]:
    if OUT.exists():
        raise FileExistsError("geo_parity_attempt_exists")
    checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if checkpoint.get("status") != "ROOT_REVIEW_COMPLETE_RESEARCH_READY":
        raise ValueError("checkpoint_status_invalid")
    for rel, digest in EXPECTED.items():
        pin = checkpoint["current_control"]
        if rel.endswith("cohort_manifest.json"):
            current = pin["cohort_manifest"]["sha256"]
        elif rel.endswith("development_rows.jsonl"):
            current = pin["development_rows"]["sha256"]
        elif rel.endswith("fold_assignments.jsonl"):
            current = pin["fold_assignments"]["sha256"]
        elif rel.endswith("fit_manifest.json"):
            current = pin["fit_manifest"]["sha256"]
        elif rel.endswith("oof_predictions.jsonl"):
            current = pin["oof_predictions"]["sha256"]
        else:
            current = pin["scored_oof"]["sha256"]
        if current != digest or sha(ROOT / rel) != digest:
            raise ValueError(f"current_control_pin_mismatch:{rel}")

    part_rows = json.loads(PARTITIONS.read_text(encoding="utf-8"))["records"]
    heldout = {
        r["observation_id"]: r
        for r in part_rows
        if r["partition"] in {"validation", "test"}
    }
    if Counter(r["partition"] for r in heldout.values()) != Counter(
        {"validation": 949, "test": 1242}
    ):
        raise ValueError("historical_partition_count_mismatch")

    # Existing historical GEO candidate builders cross-checked adapted and core
    # asking_price_vnd values. Avoid those exports for this heldout read. Index
    # identities first, then decode only explicitly whitelisted GEO covariates.
    scan_manifest = json.loads(SCAN_MANIFEST.read_text(encoding="utf-8"))
    source_indices: dict[str, tuple[Path, list[Any]]] = {}
    for group, rel in GROUP_FILES.items():
        path = ROOT / rel
        expected_sha = scan_manifest["group_summary"][group]["source_sha256"]
        if sha(path) != expected_sha:
            raise ValueError(f"heldout_covariate_source_pin_mismatch:{group}")
        source_indices[group] = (path, index_records(path))

    heldout_source: dict[str, tuple[str, Any]] = {}
    for group, (_path, indexed) in source_indices.items():
        for item in indexed:
            obs = item.identity.get("observation_id")
            listing = item.identity.get("source_listing_id")
            cluster = item.identity.get("property_cluster_id")
            expected = heldout.get(obs)
            if expected is None:
                continue
            if (
                listing != expected["source_listing_id"]
                or cluster != expected["property_cluster_id"]
            ):
                raise ValueError(f"heldout_source_identity_mismatch:{obs}")
            if obs in heldout_source:
                raise ValueError(f"heldout_source_duplicate:{obs}")
            heldout_source[obs] = (group, item)
    if set(heldout_source) != set(heldout):
        raise ValueError("heldout_source_exact_identity_coverage_mismatch")

    OUT.mkdir(parents=True, exist_ok=False)
    records_path = OUT / "heldout_geo_sidecar.jsonl"
    effective_counts: dict[str, Counter[str]] = {
        s: Counter() for s in ("validation", "test")
    }
    strict_counts: dict[str, Counter[str]] = {
        s: Counter() for s in ("validation", "test")
    }
    scope_counts: dict[str, Counter[str]] = {
        s: Counter() for s in ("validation", "test")
    }
    identity_matches = 0
    records = 0
    maps = {group: path.open("rb") for group, (path, _) in source_indices.items()}
    mmaps = {
        group: mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        for group, stream in maps.items()
    }
    with records_path.open("w", encoding="utf-8", newline="\n") as sink:
        for obs, identity in heldout.items():
            group, item = heldout_source[obs]
            cov = decode_whitelisted_fields(mmaps[group], item)
            if (
                cov.get("observation_id") != obs
                or cov.get("source_listing_id") != identity["source_listing_id"]
                or cov.get("property_cluster_id") != identity["property_cluster_id"]
            ):
                raise ValueError(f"heldout_decoded_identity_mismatch:{obs}")
            identity_matches += 1
            scope = str(cov.get("coordinate_resolution_status") or "missing")
            scope_counts[identity["partition"]][scope] += 1
            row: dict[str, Any] = {
                "observation_id": obs,
                "source_listing_id": identity["source_listing_id"],
                "property_cluster_id": identity["property_cluster_id"],
                "partition": identity["partition"],
                "source_group": group,
                "project_id": cov.get("project_id"),
                "project_match_method": cov.get("project_match_method"),
                "project_match_confidence": cov.get("project_match_confidence"),
                "latitude": cov.get("latitude")
                if finite(cov.get("latitude"))
                else None,
                "longitude": cov.get("longitude")
                if finite(cov.get("longitude"))
                else None,
                "coordinate_quality": cov.get("coordinate_quality"),
                "coordinate_resolution_status": cov.get("coordinate_resolution_status"),
                "geo_coordinate_source": cov.get("geo_coordinate_source"),
                "geo_point_id": cov.get("geo_point_id"),
                "geo_provenance": cov.get("geo_provenance"),
                "geo_values": {},
                "geo_lineage": {
                    "source_group": group,
                    "source_path": GROUP_FILES[group].as_posix(),
                    "geo_source": cov.get("geo_coordinate_source"),
                    "mapping": "frozen source covariate row; project_id, project match method, coordinate status, and GEO provenance preserved; no re-geocoding or listing-valid-only rejection applied",
                },
            }
            values: dict[str, Any] = {}
            for field in GEO15:
                value = cov.get(field)
                values[field] = value if finite(value) else None
                effective_counts[identity["partition"]][field] += int(finite(value))
            row["geo_values"] = values
            strict_usable = (
                cov.get("coordinate_quality") == "valid"
                and cov.get("coordinate_resolution_status") == "listing_valid"
                and cov.get("geo_coordinate_source") == "listing_valid"
                and finite(cov.get("latitude"))
                and finite(cov.get("longitude"))
            )
            for field in GEO15:
                strict_counts[identity["partition"]][field] += int(
                    strict_usable and finite(cov.get(field))
                )
            sink.write(
                json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            )
            records += 1
    for mm in mmaps.values():
        mm.close()
    for stream in maps.values():
        stream.close()
    if records != len(heldout) or identity_matches != len(heldout):
        raise ValueError("heldout_exact_identity_coverage_mismatch")

    # DEV is authorized. Only descriptive scalar GEO fields are emitted; targets are never copied.
    dev_counts: Counter[str] = Counter()
    dev_scope: Counter[str] = Counter()
    dev_n = 0
    with DEV.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            dev_n += 1
            dev_scope[str(row.get("coordinate_resolution_status"))] += 1
            for field in GEO15:
                dev_counts[field] += int(finite(row.get(field)))
    if dev_n != 8035:
        raise ValueError("current_dev_row_count_mismatch")
    coverage = {
        "heldout_by_partition": {
            split: {
                "n": sum(1 for r in heldout.values() if r["partition"] == split),
                "before_strict_listing_geo_finite_by_field": dict(
                    sorted(strict_counts[split].items())
                ),
                "after_frozen_project_and_building_mapping_finite_by_field": dict(
                    sorted(effective_counts[split].items())
                ),
                "coordinate_resolution_status_counts": dict(
                    sorted(scope_counts[split].items())
                ),
            }
            for split in ("validation", "test")
        },
        "dev_current_control": {
            "n": dev_n,
            "coordinate_resolution_status_counts": dict(sorted(dev_scope.items())),
            "finite_by_t00_geo_field": dict(sorted(dev_counts.items())),
        },
    }
    manifest = {
        "schema_version": "avm.round2-extension.geo-parity-manifest.v1",
        "status": "TARGET_FREE_GEO_PARITY_AUDIT_COMPLETE",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "checkpoint_path": CHECKPOINT.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha(CHECKPOINT),
        "current_control_pins": EXPECTED,
        "partition_contract_path": PARTITIONS.relative_to(ROOT).as_posix(),
        "partition_contract_sha256": sha(PARTITIONS),
        "heldout_target_or_source_text_decoded": False,
        "heldout_source_scan_manifest": {
            "path": SCAN_MANIFEST.relative_to(ROOT).as_posix(),
            "sha256": sha(SCAN_MANIFEST),
            "heldout_target_or_raw_text_fields_decoded": False,
        },
        "heldout_covariate_source_pins": {
            group: scan_manifest["group_summary"][group]["source_sha256"]
            for group in source_indices
        },
        "join_key": "observation_id; source_listing_id and property_cluster_id also exact-checked",
        "heldout_rows": records,
        "heldout_identity_matches": identity_matches,
        "sidecar_path": records_path.relative_to(ROOT).as_posix(),
        "sidecar_sha256": sha(records_path),
        "coverage": coverage,
        "feature_pipeline_parity": "YES for frozen covariate materialization: same pinned source population and whitelist extraction preserve identical project_match_method, project_id, coordinate status/provenance, and GEO feature fields used by DEV; no new independent re-geocoding was run. This establishes source/materialization parity, not independent validity of legacy project coordinates.",
        "model_fit_or_scoring": False,
        "dev_or_sealed_artifacts_modified": False,
    }
    mp = OUT / "manifest.json"
    mp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
