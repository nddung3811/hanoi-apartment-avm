"""Verify GEO source and identity parity for the append-only review sidecar."""
# ruff: noqa: E501

from __future__ import annotations

import json
import mmap
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from scripts.build_data_v2_safe_index import GROUP_FILES
from scripts.build_round2_extension_geo_parity import (
    CHECKPOINT,
    DEV,
    GEO15,
    OUT,
    PARTITIONS,
    ROOT,
    SCAN_MANIFEST,
    decode_whitelisted_fields,
    sha,
)
from scripts.data_v2_safe_loader import index_records


def verify() -> dict:
    manifest_path = OUT / "manifest.json"
    sidecar_path = OUT / "heldout_geo_sidecar.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("heldout_target_or_source_text_decoded") is not False:
        raise ValueError("heldout_boundary_receipt_invalid")
    if sha(CHECKPOINT) != manifest["checkpoint_sha256"]:
        raise ValueError("checkpoint_changed_after_materialization")
    part_rows = json.loads(PARTITIONS.read_text(encoding="utf-8"))["records"]
    heldout = {
        r["observation_id"]: r
        for r in part_rows
        if r["partition"] in {"validation", "test"}
    }
    side = {}
    for line in sidecar_path.open(encoding="utf-8"):
        row = json.loads(line)
        obs = row["observation_id"]
        if obs in side or obs not in heldout:
            raise ValueError("sidecar_duplicate_or_nonpartition_identity")
        expected = heldout[obs]
        if any(
            row[field] != expected[field]
            for field in ("source_listing_id", "property_cluster_id", "partition")
        ):
            raise ValueError(f"sidecar_partition_identity_mismatch:{obs}")
        side[obs] = row
    if set(side) != set(heldout):
        raise ValueError("sidecar_identity_set_mismatch")

    scan = json.loads(SCAN_MANIFEST.read_text(encoding="utf-8"))
    source_items = {}
    mmaps = {}
    streams = {}
    for group, relative in GROUP_FILES.items():
        path = ROOT / relative
        if sha(path) != scan["group_summary"][group]["source_sha256"]:
            raise ValueError(f"source_pin_changed:{group}")
        items = index_records(path)
        streams[group] = path.open("rb")
        mmaps[group] = mmap.mmap(streams[group].fileno(), 0, access=mmap.ACCESS_READ)
        for item in items:
            obs = item.identity.get("observation_id")
            if obs in side:
                source_items[obs] = (group, item)
    if set(source_items) != set(side):
        raise ValueError("source_and_sidecar_identity_set_mismatch")

    for obs, row in side.items():
        group, item = source_items[obs]
        cov = decode_whitelisted_fields(mmaps[group], item)
        if row["source_group"] != group:
            raise ValueError(f"source_group_lineage_mismatch:{obs}")
        for field in (
            "project_id",
            "project_match_method",
            "project_match_confidence",
            "coordinate_quality",
            "coordinate_resolution_status",
            "geo_coordinate_source",
            "geo_point_id",
            "geo_provenance",
        ):
            if row.get(field) != cov.get(field):
                raise ValueError(f"covariate_lineage_mismatch:{field}:{obs}")
        if row["geo_values"] != {
            field: cov.get(field)
            if isinstance(cov.get(field), (int, float))
            and not isinstance(cov.get(field), bool)
            else None
            for field in GEO15
        }:
            raise ValueError(f"geo_feature_lineage_mismatch:{obs}")

    # Independently verify DEV sidecar provenance against the exact same source rows.
    dev_rows = {}
    for line in DEV.open(encoding="utf-8"):
        row = json.loads(line)
        dev_rows[row["observation_id"]] = row
    dev_source_items = {}
    for group, relative in GROUP_FILES.items():
        for item in index_records(ROOT / relative):
            obs = item.identity.get("observation_id")
            if obs in dev_rows:
                if obs in dev_source_items:
                    raise ValueError(f"dev_source_duplicate:{obs}")
                dev_source_items[obs] = (group, item)
    if set(dev_source_items) != set(dev_rows) or len(dev_rows) != 8035:
        raise ValueError("dev_source_identity_set_mismatch")
    for obs, row in dev_rows.items():
        group, item = dev_source_items[obs]
        cov = decode_whitelisted_fields(mmaps[group], item)
        fields = (
            *GEO15,
            "project_id",
            "project_match_method",
            "project_match_confidence",
            "latitude",
            "longitude",
            "coordinate_quality",
            "coordinate_resolution_status",
            "geo_coordinate_source",
            "geo_point_id",
            "geo_feature_status",
            "geo_provenance",
        )
        for field in fields:
            if row.get(field) != cov.get(field):
                raise ValueError(f"dev_source_covariate_mismatch:{field}:{obs}")

    for mm in mmaps.values():
        mm.close()
    for stream in streams.values():
        stream.close()
    scopes = Counter(
        (r["partition"], r["coordinate_resolution_status"]) for r in side.values()
    )
    proxy_without_identity = [
        obs
        for obs, r in side.items()
        if r["coordinate_resolution_status"] == "project_map_proxy"
        and (not r.get("project_id") or not r.get("project_match_method"))
    ]
    if proxy_without_identity:
        raise ValueError("project_proxy_missing_identity_evidence")
    usable_outside_vn = [
        obs
        for obs, r in side.items()
        if r["coordinate_resolution_status"] in {"listing_valid", "project_map_proxy"}
        and not (
            r.get("latitude") is not None
            and r.get("longitude") is not None
            and 8 <= r["latitude"] <= 24
            and 102 <= r["longitude"] <= 110
        )
    ]
    if usable_outside_vn:
        raise ValueError("usable_coordinate_range_spotcheck_failed")
    heldout_project = sum(
        r["coordinate_resolution_status"] == "project_map_proxy" for r in side.values()
    )
    receipt = {
        "schema_version": "avm.round2-extension.geo-parity-validation-receipt.v1",
        "status": "PASS",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "verifier_path": Path(__file__).relative_to(ROOT).as_posix(),
        "verifier_sha256": sha(Path(__file__).resolve()),
        "manifest_sha256": sha(manifest_path),
        "sidecar_sha256": sha(sidecar_path),
        "checks": {
            "heldout_identity_ids_exactly_match_partition_contract": True,
            "heldout_rows": len(side),
            "heldout_source_and_sidecar_covariates_exact_match": True,
            "heldout_target_or_source_text_decoded": False,
            "dev_identity_ids_exactly_match_current_control": True,
            "dev_rows": len(dev_rows),
            "dev_covariates_exactly_match_same_pinned_source_rows": True,
            "project_map_proxy_rows_have_project_id_and_match_method": True,
            "usable_coordinates_within_vietnam_spotcheck_bounds": True,
            "model_fit_or_scoring": False,
        },
        "heldout_coordinate_resolution_status_counts": {
            f"{split}:{status}": count
            for (split, status), count in sorted(scopes.items())
        },
        "heldout_project_map_proxy_rows": heldout_project,
        "heldout_project_map_proxy_distinct_project_ids": len(
            {
                r["project_id"]
                for r in side.values()
                if r["coordinate_resolution_status"] == "project_map_proxy"
            }
        ),
    }
    out = OUT / "validation_receipt.json"
    out.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
