"""Materialize only rows on the target-free Data v2 safe-ID whitelist."""

from __future__ import annotations

import argparse
import json
import mmap
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.build_data_v2_safe_index import GROUP_FILES, ROOT, _sha256
from scripts.data_v2_safe_loader import index_records, is_protected

SCAN_REL = Path("reports/avm/data_v2/run_20261012/source_scan_v1")
OUTPUT_REL = Path("reports/avm/data_v2/run_20261012/materialization_v1")
PARTITIONS_REL = Path(
    "mentor_submission/avm_research_v1/data/contracts/partitions.json"
)


def _partition_ids(path: Path) -> tuple[set[str], set[str], set[str]]:
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    obs, listing, cluster = set(), set(), set()
    for row in records:
        if row["partition"] in {"validation", "test"}:
            obs.add(str(row["observation_id"]))
            listing.add(str(row["source_listing_id"]))
            cluster.add(str(row["property_cluster_id"]))
    return obs, listing, cluster


def _load_whitelist(path: Path) -> dict[str, dict[str, str]]:
    allowed: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            obs = row.get("observation_id")
            if not isinstance(obs, str) or obs in allowed:
                raise ValueError("safe_id_whitelist_invalid_or_duplicate")
            allowed[obs] = row
    return allowed


def _materialize(root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError("data_v2_materialization_attempt_exists")
    scan = root / SCAN_REL
    scan_manifest_path = scan / "safe_scan_manifest.json"
    safe_ids_path = scan / "candidate_safe_ids.jsonl"
    scan_manifest = json.loads(scan_manifest_path.read_text(encoding="utf-8"))
    if _sha256(safe_ids_path) != scan_manifest["safe_ids_sha256"]:
        raise ValueError("safe_id_whitelist_sha256_mismatch")
    if scan_manifest["heldout_target_or_raw_text_fields_decoded"] is not False:
        raise ValueError("scan_manifest_heldout_boundary_invalid")
    allowed = _load_whitelist(safe_ids_path)
    heldout_obs, heldout_listing, heldout_cluster = _partition_ids(
        root / PARTITIONS_REL
    )
    output.mkdir(parents=True, exist_ok=False)
    data_path = output / "eligible_development_records.jsonl"
    seen: set[str] = set()
    group_counts: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()
    with data_path.open("w", encoding="utf-8", newline="\n") as sink:
        for group, relative in GROUP_FILES.items():
            source = root / relative
            expected_pin = scan_manifest["group_summary"][group]["source_sha256"]
            if _sha256(source) != expected_pin:
                raise ValueError(f"source_sha256_mismatch:{group}")
            indexed = index_records(source)
            materialized_group = 0
            with source.open("rb") as source_stream:
                with mmap.mmap(
                    source_stream.fileno(), 0, access=mmap.ACCESS_READ
                ) as source_map:
                    for item in indexed:
                        obs = item.identity.get("observation_id")
                        if obs not in allowed:
                            continue
                        expected = allowed[obs]
                        actual = {
                            "source_group": group,
                            "observation_id": obs,
                            "source_listing_id": item.identity.get("source_listing_id"),
                            "property_cluster_id": item.identity.get(
                                "property_cluster_id"
                            ),
                        }
                        if actual != expected:
                            raise ValueError(f"safe_id_identity_mismatch:{obs}")
                        if is_protected(
                            item.identity,
                            observation_ids=heldout_obs,
                            listing_ids=heldout_listing,
                            cluster_ids=heldout_cluster,
                        ):
                            raise ValueError(f"protected_id_in_safe_whitelist:{obs}")
                        row = json.loads(source_map[item.start : item.end])
                        for key in row:
                            field_counts[key] += 1
                        sink.write(
                            json.dumps(
                                row,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                        seen.add(obs)
                        materialized_group += 1
            if _sha256(source) != expected_pin:
                raise ValueError(f"source_changed_during_materialization:{group}")
            group_counts[group] = materialized_group
    if seen != set(allowed):
        raise ValueError("safe_id_materialization_count_or_membership_mismatch")
    manifest = {
        "schema_version": "avm.data-v2.safe-materialization.v1",
        "status": "SAFE_DEVELOPMENT_ROWS_MATERIALIZED",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "safe_scan_manifest_path": (SCAN_REL / "safe_scan_manifest.json").as_posix(),
        "safe_scan_manifest_sha256": _sha256(scan_manifest_path),
        "safe_ids_path": (SCAN_REL / "candidate_safe_ids.jsonl").as_posix(),
        "safe_ids_sha256": _sha256(safe_ids_path),
        "source_group_sha256": {
            group: scan_manifest["group_summary"][group]["source_sha256"]
            for group in GROUP_FILES
        },
        "protected_partition_sha256": scan_manifest["partition_boundary_sha256"],
        "protected_ids_rechecked_before_full_record_decode": True,
        "materialized_observation_ids_exactly_match_safe_whitelist": True,
        "protected_records_fully_decoded": False,
        "protected_targets_or_raw_text_decoded": False,
        "record_count_by_source_group": dict(group_counts),
        "record_count": len(seen),
        "data_path": data_path.relative_to(root).as_posix(),
        "data_sha256": _sha256(data_path),
        "observed_field_names": sorted(field_counts),
        "field_presence_counts": dict(sorted(field_counts.items())),
    }
    manifest_path = output / "materialization_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT_REL)
    args = parser.parse_args()
    print(
        json.dumps(
            _materialize(args.root.resolve(), args.output.resolve()), indent=2
        )
    )


if __name__ == "__main__":
    main()
