"""Audit per-listing timestamp evidence against a frozen Batdongsan cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from avm.timestamp_evidence import (
    EVIDENCE_SCHEMA_VERSION,
    evaluate_timestamp_evidence,
    parse_timestamp_evidence,
    stable_read,
)

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCHEMA_VERSION = "batdongsan-timestamp-review-audit-v2"
_UNRESOLVED_ACTION = "EXCLUDE_FROM_TEMPORAL_TRAINING_UNTIL_VERIFIED"


def _records(dataset_dir: Path, name: str) -> list[dict[str, Any]]:
    payload = json.loads((dataset_dir / name).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"Invalid records artifact: {dataset_dir / name}")
    return payload["records"]


def _write_once(path: Path, payload: dict[str, Any]) -> None:
    content = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise RuntimeError(f"Timestamp audit output collision: {path}")
        return
    path.write_text(content, encoding="utf-8")


def build_timestamp_audit(
    dataset_dir: Path,
    output_dir: Path,
    *,
    timestamp_evidence_path: Path | None = None,
) -> dict[str, Any]:
    """Create an immutable, versioned review artifact for provisional rows."""

    dataset_dir = dataset_dir.resolve()
    output_dir = output_dir.resolve()
    manifest_bytes, manifest_sha = stable_read(dataset_dir / "manifest.json")
    source_manifest = json.loads(manifest_bytes)
    frozen_raw = _records(dataset_dir, "frozen_raw.json")
    rows = _records(dataset_dir, "modeling_dataset.json")
    source_report = json.loads(
        (dataset_dir / "report.json").read_text(encoding="utf-8")
    )
    if len(rows) != source_report.get("rows"):
        raise ValueError("Dataset row count disagrees with frozen report")
    provisional = [
        row
        for row in rows
        if row.get("observed_at_provenance") == "snapshot_file_mtime_provisional"
    ]
    provisional_listing_ids = {str(row["source_listing_id"]) for row in provisional}
    raw_by_id = {str(row["listing_id"]): row for row in frozen_raw}
    missing_raw = provisional_listing_ids - set(raw_by_id)
    if missing_raw:
        raise ValueError(
            "Provisional timestamp listing IDs missing frozen raw: "
            f"{sorted(missing_raw)[:5]}"
        )

    evidence_sha: str | None = None
    evidence_by_listing: dict[str, dict[str, Any]] = {}
    evidence_results: dict[str, dict[str, Any]] = {}
    out_of_scope_evidence: list[dict[str, Any]] = []
    if timestamp_evidence_path is not None:
        evidence_bytes, evidence_sha = stable_read(timestamp_evidence_path)
        evidence_by_listing = parse_timestamp_evidence(evidence_bytes)
        in_scope_evidence = {
            listing_id: record
            for listing_id, record in evidence_by_listing.items()
            if listing_id in provisional_listing_ids
        }
        out_of_scope_evidence = [
            {
                "listing_id": listing_id,
                "status": (
                    "listing_id_not_in_raw"
                    if listing_id not in raw_by_id
                    else "outside_provisional_timestamp_cohort"
                ),
                "evidence_source": record["evidence_source"],
                "source_record_path": record["source_record_path"],
                "source_record_id": record["source_record_id"],
            }
            for listing_id, record in evidence_by_listing.items()
            if listing_id not in provisional_listing_ids
        ]
        evidence_results = evaluate_timestamp_evidence(
            raw_by_id,
            in_scope_evidence,
            workspace_root=ROOT,
            strict_unknown_ids=False,
        )

    review_records: list[dict[str, Any]] = []
    for row in provisional:
        listing_id = str(row["source_listing_id"])
        result = evidence_results.get(listing_id)
        verified = result is not None and result["status"] == "verified"
        review_records.append(
            {
                "observation_id": row["observation_id"],
                "source_listing_id": listing_id,
                "city": row.get("city"),
                "observed_at_provisional": row.get("observed_at"),
                "raw_snapshot_path": raw_by_id[listing_id].get("_snapshot_path"),
                "timestamp_evidence_status": (
                    result["status"] if result is not None else "not_provided"
                ),
                "timestamp_evidence_source": (
                    result.get("evidence_source") if result is not None else None
                ),
                "candidate_acquired_at_untrusted": (
                    result.get("acquired_at")
                    if result is not None and not verified
                    else None
                ),
                "verified_acquired_at": (
                    result.get("acquired_at_utc") if verified else None
                ),
                "action": (
                    "USE_VERIFIED_ACQUISITION_TIME"
                    if verified
                    else _UNRESOLVED_ACTION
                ),
            }
        )

    resolved = [
        row for row in review_records if row["timestamp_evidence_status"] == "verified"
    ]
    unresolved = [row for row in review_records if row not in resolved]
    evidence_target_status_counts = Counter(
        row["timestamp_evidence_status"] for row in review_records
    )
    audit_hash = hashlib.sha256(
        (
            AUDIT_SCHEMA_VERSION
            + manifest_sha
            + (evidence_sha or "NO_EVIDENCE")
        ).encode("ascii")
    ).hexdigest()[:12]
    version_dir = output_dir / f"batdongsan-timestamp-review-v2-{audit_hash}"
    result = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "dataset": str(dataset_dir),
        "frozen_version": source_manifest.get("frozen_version"),
        "source_dataset_manifest_sha256": manifest_sha,
        "timestamp_evidence_provided": timestamp_evidence_path is not None,
        "timestamp_evidence_sha256": evidence_sha,
        "timestamp_evidence_schema_version": (
            EVIDENCE_SCHEMA_VERSION if timestamp_evidence_path is not None else None
        ),
        "provisional_observation_rows": len(provisional),
        "provisional_listing_ids": len(provisional_listing_ids),
        "resolved_observation_rows": len(resolved),
        "resolved_listing_ids": len(
            {row["source_listing_id"] for row in resolved}
        ),
        "unresolved_observation_rows": len(unresolved),
        "unresolved_listing_ids": len(
            {row["source_listing_id"] for row in unresolved}
        ),
        "evidence_status_counts": dict(sorted(evidence_target_status_counts.items())),
        "out_of_scope_evidence_records": out_of_scope_evidence,
        "out_of_scope_evidence_status_counts": dict(
            Counter(row["status"] for row in out_of_scope_evidence)
        ),
        "no_timestamp_manufactured": True,
        "output_dir": str(version_dir),
    }
    artifact_manifest = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "artifact_version": audit_hash,
        "source_dataset_manifest_sha256": manifest_sha,
        "timestamp_evidence_sha256": evidence_sha,
        "input_paths": {
            "dataset_dir": str(dataset_dir),
            "timestamp_evidence": (
                str(timestamp_evidence_path.resolve())
                if timestamp_evidence_path is not None
                else None
            ),
        },
        "provisional_observation_rows": len(provisional),
        "provisional_listing_ids": len(provisional_listing_ids),
        "resolved_observation_rows": len(resolved),
        "unresolved_observation_rows": len(unresolved),
        "network_used": False,
    }
    version_dir.mkdir(parents=True, exist_ok=True)
    _write_once(version_dir / "manifest.json", artifact_manifest)
    _write_once(version_dir / "report.json", result)
    _write_once(version_dir / "timestamp_review.json", {"records": review_records})
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT
        / "data/processed/national_avm/batdongsan-national-avm-v1.6-c51cff8f7c82",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/quality/timestamp_audit"
    )
    parser.add_argument("--timestamp-evidence", type=Path)
    args = parser.parse_args()
    result = build_timestamp_audit(
        args.dataset_dir,
        args.output_dir,
        timestamp_evidence_path=args.timestamp_evidence,
    )
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
