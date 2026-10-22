"""Append T00 raw feature-row parity using safe heldout field selection."""
# ruff: noqa: E501

from __future__ import annotations

import json
import mmap
from collections import Counter

from scripts.build_data_v2_safe_index import GROUP_FILES
from scripts.build_round2_extension_geo_parity import (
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
from scripts.run_data_v2_t00_baseline import _feature_rows

BASE_FIELDS = {
    "area_m2",
    "bedrooms",
    "bathrooms",
    "city",
    "district",
    "project_id",
}
WHITELIST = (
    BASE_FIELDS
    | set(GEO15)
    | {
        "observation_id",
        "source_listing_id",
        "property_cluster_id",
    }
)


def build() -> dict:
    output = OUT / "baseline_feature_rows.jsonl"
    receipt_path = OUT / "feature_row_validation_receipt.json"
    if output.exists() or receipt_path.exists():
        raise FileExistsError("feature_row_parity_supplement_exists")
    partitions = json.loads(PARTITIONS.read_text(encoding="utf-8"))["records"]
    heldout = {
        r["observation_id"]: r
        for r in partitions
        if r["partition"] in {"validation", "test"}
    }
    scan = json.loads(SCAN_MANIFEST.read_text(encoding="utf-8"))
    sources = {}
    streams = {}
    mmaps = {}
    for group, relative in GROUP_FILES.items():
        path = ROOT / relative
        if sha(path) != scan["group_summary"][group]["source_sha256"]:
            raise ValueError(f"source_pin_mismatch:{group}")
        streams[group] = path.open("rb")
        mmaps[group] = mmap.mmap(streams[group].fileno(), 0, access=mmap.ACCESS_READ)
        for item in index_records(path):
            obs = item.identity.get("observation_id")
            if obs in heldout:
                if obs in sources:
                    raise ValueError(f"heldout_duplicate:{obs}")
                sources[obs] = (group, item)
    if set(sources) != set(heldout):
        raise ValueError("heldout_ids_not_exactly_found_in_sources")

    dev_rows = [json.loads(line) for line in DEV.open(encoding="utf-8")]
    dev_index = {r["observation_id"]: r for r in dev_rows}
    dev_project_clusters: dict[str, set[str]] = {}
    for row in dev_rows:
        project = row.get("project_id")
        if project:
            dev_project_clusters.setdefault(str(project), set()).add(
                str(row["property_cluster_id"])
            )

    field_counts: dict[str, Counter[str]] = {
        s: Counter() for s in ("validation", "test")
    }
    with output.open("w", encoding="utf-8", newline="\n") as sink:
        for obs, identity in heldout.items():
            group, item = sources[obs]
            cov = decode_whitelisted_fields(mmaps[group], item)
            if any(
                cov.get(k) != identity[v]
                for k, v in (
                    ("observation_id", "observation_id"),
                    ("source_listing_id", "source_listing_id"),
                    ("property_cluster_id", "property_cluster_id"),
                )
            ):
                raise ValueError(f"heldout_identity_mismatch:{obs}")
            feature_source = dict(cov)
            feature_rows = _feature_rows([feature_source])
            feature_row = feature_rows[0]
            feature_row["partition"] = identity["partition"]
            if "asking_price_vnd" in feature_row:
                raise ValueError("heldout_target_present_in_feature_row")
            # T00 project support is covariate-only; expose support/category rule for audit.
            project = feature_row.get("project_id")
            support = (
                len(dev_project_clusters.get(str(project), set())) if project else 0
            )
            feature_row["_project_support_clusters_dev"] = support
            feature_row["_project_feature_category_dev_scope"] = (
                str(project)
                if project and support >= 5
                else ("RARE_PROJECT" if project else "UNKNOWN")
            )
            for field in BASE_FIELDS:
                field_counts[identity["partition"]][field] += int(
                    feature_row.get(field) not in (None, "")
                )
            if any(
                feature_row.get(f) is not None
                for f in (
                    "area_basis",
                    "listing_floor",
                    "listing_furniture",
                    "listing_legal_status_claim",
                    "listing_house_orientation",
                    "listing_balcony_orientation",
                    "listing_building_tower",
                )
            ):
                raise ValueError("locked_t00_fields_not_unknown")
            sink.write(
                json.dumps(
                    feature_row,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )

    # Assert frozen DEV implementation still agrees with raw source for all direct fields.
    dev_source = {}
    for group, relative in GROUP_FILES.items():
        for item in index_records(ROOT / relative):
            obs = item.identity.get("observation_id")
            if obs in dev_index:
                if obs in dev_source:
                    raise ValueError(f"dev_duplicate:{obs}")
                dev_source[obs] = (group, item)
    direct_fields = (*BASE_FIELDS, *GEO15)
    if set(dev_source) != set(dev_index) or len(dev_index) != 8035:
        raise ValueError("dev_source_membership_mismatch")
    for obs, frozen in dev_index.items():
        group, item = dev_source[obs]
        cov = decode_whitelisted_fields(mmaps[group], item)
        if any(frozen.get(field) != cov.get(field) for field in direct_fields):
            raise ValueError(f"dev_direct_feature_source_mismatch:{obs}")

    for mm in mmaps.values():
        mm.close()
    for stream in streams.values():
        stream.close()
    receipt = {
        "schema_version": "avm.round2-extension.t00-feature-row-validation.v1",
        "status": "PASS",
        "heldout_ids": len(heldout),
        "heldout_target_or_source_text_decoded": False,
        "feature_builder": "scripts.run_data_v2_t00_baseline._feature_rows",
        "feature_builder_sha256": sha(ROOT / "scripts/run_data_v2_t00_baseline.py"),
        "feature_contract_sha256": sha(ROOT / "src/avm/modeling/features/contracts.py"),
        "source_and_partition_ids_exact": True,
        "dev_direct_feature_rows_match_source": True,
        "t00_seven_locked_fields_unknown_for_dev_and_heldout": True,
        "project_category_rule": "fit-pool unique property_cluster support >=5; support count uses target-free DEV IDs only",
        "heldout_direct_covariate_presence_by_partition": {
            s: dict(sorted(c.items())) for s, c in field_counts.items()
        },
        "supplement_path": output.relative_to(ROOT).as_posix(),
        "supplement_sha256": sha(output),
    }
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
