"""Verify a frozen Batdongsan cohort and summarize its joined data coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_FIELDS = (
    "project_address",
    "project_status",
    "project_num_towers",
    "project_num_floors",
    "project_total_units",
    "project_land_area",
    "project_construction_start_year",
    "project_completion_year",
    "project_handover_year",
)
LISTING_FIELDS = (
    "listing_full_location",
    "listing_building_tower",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status",
    "listing_balcony_orientation",
    "listing_house_orientation",
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _has(row: dict, key: str) -> bool:
    return row.get(key) not in (None, "")


def _classification_reason(row: dict) -> str:
    if row.get("avm_eligibility") == "proxy":
        identity_status = row.get("identity_status")
        if identity_status == "review_pending":
            return "identity_review_pending"
        if identity_status == "review_possible":
            return "identity_review_possible"
    return str(row.get("quality_reason") or "quality_clean")


def audit(dataset_dir: Path) -> dict:
    """Verify every source input, then validate artifact structure."""
    manifest = _load(dataset_dir / "manifest.json")
    for name, source in manifest["input_paths"].items():
        path = Path(source)
        if not path.is_absolute():
            path = ROOT / path
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != manifest["input_sha256"][name]:
            raise ValueError(f"Frozen input changed: {name}: {path}")
    result = audit_structure(dataset_dir)
    result["audit_scope"] = "source_inputs_and_artifact_structure"
    result["source_input_hashes_verified"] = True
    return result


def audit_structure(dataset_dir: Path) -> dict:
    """Check output invariants without claiming source-input verification."""
    manifest = _load(dataset_dir / "manifest.json")
    report = _load(dataset_dir / "report.json")
    source_hashes = manifest["input_sha256"]
    dataset_path = dataset_dir / "modeling_dataset.json"
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    rows = _load(dataset_path)["records"]
    observation_ids = [str(row["observation_id"]) for row in rows]
    listing_ids = {str(row["source_listing_id"]) for row in rows}
    classifications = Counter(row["avm_eligibility"] for row in rows)
    if len(observation_ids) != len(set(observation_ids)):
        raise ValueError("Duplicate observation_id in unified dataset")
    if len(rows) != manifest["rows"] or len(listing_ids) != manifest["unique_listings"]:
        raise ValueError("Unified dataset denominator disagrees with manifest")
    if dict(classifications) != report["eligibility"]:
        raise ValueError("Classification counts disagree with frozen report")
    if report["geo_cache_hits"] != report["geo_points_eligible"]:
        raise ValueError("GEO cache does not cover every eligible point")
    if any(
        row.get("project_metadata") is not None and row.get("project_id") is None
        for row in rows
    ):
        raise ValueError("Project metadata joined without explicit project ID")
    if any(
        row.get("geo_status") == "coordinate_quarantined"
        and row.get("geo_point_id") is not None
        for row in rows
    ):
        raise ValueError("Quarantined coordinate received a GEO point ID")
    if any(
        row.get("geo_coordinate_source") == "project_html_map_proxy"
        and (
            row.get("coordinate_resolution_status") != "project_map_proxy"
            or row.get("project_coordinate_evidence") is None
            or row.get("project_id") is None
            or row.get("coordinate_quality") == "valid"
        )
        for row in rows
    ):
        raise ValueError("Project GEO proxy lacks coordinate provenance")

    by_class = {}
    for classification in ("clean", "proxy", "quarantine"):
        selected = [row for row in rows if row["avm_eligibility"] == classification]
        by_class[classification] = {
            "rows": len(selected),
            "with_price": sum(_has(row, "asking_price_vnd") for row in selected),
            "with_project_id": sum(_has(row, "project_id") for row in selected),
            "with_project_metadata": sum(
                row.get("project_metadata") is not None for row in selected
            ),
            "with_geo": sum(_has(row, "geo_point_id") for row in selected),
            "with_project_and_geo": sum(
                row.get("project_metadata") is not None and _has(row, "geo_point_id")
                for row in selected
            ),
            "classification_reasons": dict(
                Counter(_classification_reason(row) for row in selected)
            ),
            "underlying_quality_reasons": dict(
                Counter(str(row.get("quality_reason")) for row in selected)
            ),
        }

    return {
        "schema_version": "batdongsan-unified-freeze-audit-v1",
        "audit_scope": "artifact_structure_only",
        "source_input_hashes_verified": False,
        "release_approved": False,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_dir": str(dataset_dir.resolve()),
        "dataset_sha256": dataset_sha256,
        "frozen_version": manifest["frozen_version"],
        "rows": len(rows),
        "unique_listings": len(listing_ids),
        "classifications": dict(classifications),
        "by_class": by_class,
        "project_field_coverage": {
            field: sum(_has(row, field) for row in rows) for field in PROJECT_FIELDS
        },
        "listing_field_coverage": {
            field: sum(_has(row, field) for row in rows) for field in LISTING_FIELDS
        },
        "coordinate_quarantine_reasons": dict(
            Counter(
                str(row["coordinate_quarantine_reason"])
                for row in rows
                if row.get("coordinate_quarantine_reason")
            )
        ),
        "geo_coordinate_sources": dict(
            Counter(str(row.get("geo_coordinate_source")) for row in rows)
        ),
        "coordinate_resolution_statuses": dict(
            Counter(str(row.get("coordinate_resolution_status")) for row in rows)
        ),
        "project_map_proxy_rows": report.get("project_map_proxy_rows", 0),
        "project_map_proxy_avm_rows": report.get("project_map_proxy_avm_rows", 0),
        "project_location_conflicts": report["project_location_conflicts"],
        "identity_review_pending_listing_ids": report["identity_review_pending"],
        "provisional_timestamp_rows": manifest["observed_at_provenance_counts"].get(
            "snapshot_file_mtime_provisional", 0
        ),
        "source_input_sha256": source_hashes,
        "network_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--structure-only",
        action="store_true",
        help="Check output invariants only; source hashes remain unverified.",
    )
    args = parser.parse_args()
    result = (
        audit_structure(args.dataset_dir)
        if args.structure_only
        else audit(args.dataset_dir)
    )
    output = args.output or args.dataset_dir / "integration_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "rows": result["rows"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
