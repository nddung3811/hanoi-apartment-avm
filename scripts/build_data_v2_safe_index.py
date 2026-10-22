"""Create a target-free Data v2 population index with heldout identity guards."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.data_v2_safe_loader import index_records

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_REL = Path(
    "data/processed/national_avm_v0434_candidate/"
    "batdongsan-national-avm-v1.14-32bad1199895"
)
GROUP_FILES = {
    "clean": CANDIDATE_REL / "clean.json",
    "proxy": CANDIDATE_REL / "proxy.json",
    "quarantine": CANDIDATE_REL / "quarantine.json",
}
PARTITIONS_REL = Path(
    "mentor_submission/avm_research_v1/data/contracts/partitions.json"
)
ANCHOR_REL = Path("configs/anchors/corrected_t00_20261010.toml")
MANIFEST_REL = CANDIDATE_REL / "manifest.json"
BUILD_MANIFEST_REL = Path(
    "data/quality/candidate_builds/v0434/20261005T035332Z/"
    "candidate_build_manifest.json"
)
OUTPUT_REL = Path("reports/avm/data_v2/run_20261012/source_scan_v1")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_ids_sha256(values: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def _load_partition_boundary(path: Path) -> tuple[dict[str, set[str]], dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if set(payload) != {"records"}:
        raise ValueError("partition_manifest_schema_unexpected")
    records = payload["records"]
    required = {
        "observation_id",
        "partition",
        "property_cluster_id",
        "source_listing_id",
    }
    if any(set(row) != required for row in records):
        raise ValueError("partition_manifest_contains_unexpected_fields")
    values: dict[str, set[str]] = {
        "train_observation_ids": set(),
        "train_listing_ids": set(),
        "train_cluster_ids": set(),
        "heldout_observation_ids": set(),
        "heldout_listing_ids": set(),
        "heldout_cluster_ids": set(),
    }
    counts = Counter(row["partition"] for row in records)
    if counts != Counter({"train": 4072, "validation": 949, "test": 1242}):
        raise ValueError("partition_counts_mismatch")
    for row in records:
        role = (
            "train"
            if row["partition"] == "train"
            else "heldout"
        )
        values[f"{role}_observation_ids"].add(str(row["observation_id"]))
        values[f"{role}_listing_ids"].add(str(row["source_listing_id"]))
        values[f"{role}_cluster_ids"].add(str(row["property_cluster_id"]))
    for key in (
        "observation_ids",
        "listing_ids",
        "cluster_ids",
    ):
        if values[f"train_{key}"] & values[f"heldout_{key}"]:
            raise ValueError(f"partition_identity_overlap:{key}")
    return values, dict(counts)


def _blocked_reason(
    identity: dict[str, str | None],
    boundary: dict[str, set[str]],
) -> str | None:
    if identity.get("observation_id") in boundary["heldout_observation_ids"]:
        return "heldout_observation_id"
    if identity.get("source_listing_id") in boundary["heldout_listing_ids"]:
        return "heldout_source_listing_id"
    if identity.get("property_cluster_id") in boundary["heldout_cluster_ids"]:
        return "heldout_property_cluster_id"
    return None


def build_safe_index(root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError("data_v2_source_scan_attempt_exists")
    partition_path = root / PARTITIONS_REL
    boundary, partition_counts = _load_partition_boundary(partition_path)
    output.mkdir(parents=True, exist_ok=False)
    safe_ids_path = output / "candidate_safe_ids.jsonl"
    group_summary: dict[str, Any] = {}
    safe_seen: set[str] = set()
    source_pins: dict[str, str] = {
        PARTITIONS_REL.as_posix(): _sha256(partition_path),
        ANCHOR_REL.as_posix(): _sha256(root / ANCHOR_REL),
        MANIFEST_REL.as_posix(): _sha256(root / MANIFEST_REL),
        BUILD_MANIFEST_REL.as_posix(): _sha256(root / BUILD_MANIFEST_REL),
    }
    with safe_ids_path.open("w", encoding="utf-8", newline="\n") as sink:
        for group, relative in GROUP_FILES.items():
            source = root / relative
            indices = index_records(source)
            blocked = Counter()
            eligible = 0
            train_overlap = Counter()
            group_seen: set[str] = set()
            for item in indices:
                identity = item.identity
                observation_id = identity.get("observation_id")
                listing_id = identity.get("source_listing_id")
                cluster_id = identity.get("property_cluster_id")
                if not observation_id or not listing_id or not cluster_id:
                    blocked["missing_identity"] += 1
                    continue
                reason = _blocked_reason(identity, boundary)
                if reason is not None:
                    blocked[reason] += 1
                    continue
                if observation_id in group_seen or observation_id in safe_seen:
                    raise ValueError(
                        f"candidate_observation_duplicate:{observation_id}"
                    )
                group_seen.add(observation_id)
                safe_seen.add(observation_id)
                if observation_id in boundary["train_observation_ids"]:
                    train_overlap["observation_id"] += 1
                if listing_id in boundary["train_listing_ids"]:
                    train_overlap["source_listing_id"] += 1
                if cluster_id in boundary["train_cluster_ids"]:
                    train_overlap["property_cluster_id"] += 1
                record = {
                    "source_group": group,
                    "observation_id": observation_id,
                    "source_listing_id": listing_id,
                    "property_cluster_id": cluster_id,
                }
                sink.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                eligible += 1
            group_summary[group] = {
                "source_path": relative.as_posix(),
                "source_sha256": _sha256(source),
                "source_record_count": len(indices),
                "development_eligible_id_count": eligible,
                "heldout_or_invalid_blocked_counts": dict(sorted(blocked.items())),
                "exact_old_train_identity_overlap_counts": dict(train_overlap),
                "source_listing_ids_sha256": _canonical_ids_sha256(
                    {
                        item.identity["source_listing_id"]
                        for item in indices
                        if item.identity.get("source_listing_id")
                    }
                ),
            }
    manifest = {
        "schema_version": "avm.data-v2.safe-population-index.v1",
        "status": "TARGET_FREE_IDENTITY_SCAN_COMPLETE",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "population_candidate": CANDIDATE_REL.as_posix(),
        "partition_boundary_path": PARTITIONS_REL.as_posix(),
        "partition_boundary_sha256": source_pins[PARTITIONS_REL.as_posix()],
        "partition_counts": partition_counts,
        "heldout_boundary": {
            "validation_and_test_observation_ids": len(
                boundary["heldout_observation_ids"]
            ),
            "validation_and_test_source_listing_ids": len(
                boundary["heldout_listing_ids"]
            ),
            "validation_and_test_property_cluster_ids": len(
                boundary["heldout_cluster_ids"]
            ),
            "filter_order": [
                "observation_id",
                "source_listing_id",
                "property_cluster_id",
                "decode any other record fields",
            ],
            "matching_policy": "exact IDs only; no fuzzy/prefix alias guesses",
        },
        "source_file_pins": source_pins,
        "group_summary": group_summary,
        "development_eligible_total": sum(
            entry["development_eligible_id_count"]
            for entry in group_summary.values()
        ),
        "safe_ids_path": safe_ids_path.relative_to(root).as_posix(),
        "safe_ids_sha256": _sha256(safe_ids_path),
        "safe_ids_target_or_source_text_fields_decoded": False,
        "heldout_target_or_raw_text_fields_decoded": False,
        "heldout_rows_counted_as_quality_rejects": False,
    }
    manifest_path = output / "safe_scan_manifest.json"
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
    result = build_safe_index(args.root.resolve(), args.output.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
