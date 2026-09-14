"""Replay stored Mogi details and build canonical v0.3 detail features."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from avm.acquisition.raw_store import RawPayloadStore
from avm.enrichment import load_canonical_rows, load_latest_detail_parses
from avm.parsing.detail_features import (
    DETAIL_FEATURE_PARSER_VERSION,
    audit_detail_features,
    build_v03_rows,
    extract_mogi_detail_features,
    select_manual_review_sample,
    write_feature_parquet,
    write_v03_parquet,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-v02",
        type=Path,
        default=Path("data/processed/canonical_v0_2.parquet"),
    )
    parser.add_argument(
        "--database", type=Path, default=Path("data/metadata/acquisition.duckdb")
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--manual-sample-size", type=int, default=40)
    args = parser.parse_args()
    if args.manual_sample_size < 1:
        raise SystemExit("--manual-sample-size must be positive")

    details = load_latest_detail_parses(
        args.database,
        raw_store=RawPayloadStore(args.raw_root),
    )
    feature_rows = [extract_mogi_detail_features(detail) for detail in details.values()]
    feature_rows.sort(key=lambda row: row["source_listing_id"])
    audit = audit_detail_features(feature_rows)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    feature_path = args.interim_dir / f"mogi_detail_features_{stamp}.parquet"
    write_feature_parquet(feature_rows, feature_path)

    canonical_rows = load_canonical_rows(args.canonical_v02)
    canonical_v03_rows = build_v03_rows(canonical_rows, feature_rows)
    canonical_path = args.processed_dir / "canonical_v0_3.parquet"
    write_v03_parquet(args.canonical_v02, feature_path, canonical_path)

    sample = select_manual_review_sample(feature_rows, size=args.manual_sample_size)
    manual_path = args.reports_dir / f"mogi_detail_features_manual_{stamp}.csv"
    _write_manual_csv(sample, manual_path)

    report_path = args.reports_dir / f"mogi_detail_features_{stamp}.json"
    report = {
        **audit,
        "generated_at": datetime.now(UTC).isoformat(),
        "canonical_v02_rows": len(canonical_rows),
        "canonical_v03_rows": len(canonical_v03_rows),
        "canonical_rows_with_detail_features": sum(
            row["detail_feature_available"] for row in canonical_v03_rows
        ),
        "outputs": {
            "feature_parquet": str(feature_path),
            "canonical_v03": str(canonical_path),
            "manual_review_csv": str(manual_path),
            "report": str(report_path),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    metadata_path = args.processed_dir / "canonical_v0_3_metadata.json"
    metadata = {
        "dataset_version": "0.3",
        "generated_at": datetime.now(UTC).isoformat(),
        "source_dataset": str(args.canonical_v02),
        "detail_feature_parser_version": DETAIL_FEATURE_PARSER_VERSION,
        "feature_provenance": {
            "priority": [
                "structured_attribute",
                "title_explicit",
                "description_explicit",
            ],
            "target_fields_not_used": True,
            "external_apis_used": False,
        },
        "coverage": audit["coverage"],
        "missingness": (
            "Categorical values use UNKNOWN; nullable booleans remain null when "
            "the text does not explicitly assert true."
        ),
        "limitations": audit["limitations"]
        + [
            "Coverage is limited to existing replayable Mogi detail snapshots.",
            "Tower candidates are not merged across projects.",
            (
                "Direction/view extraction is explicit phrase matching, not "
                "geocoding or NLP."
            ),
        ],
        "feature_list": [
            "floor_number",
            "floor_band",
            "tower_canonical_candidate",
            "legal_status",
            "furniture",
            "condition",
            "door_direction",
            "balcony_direction",
            "view_category",
            "corner_unit",
            "multiple_exposure",
        ],
        "outputs": report["outputs"],
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"detail_snapshots={len(details)}")
    print(f"canonical_overlap={report['canonical_rows_with_detail_features']}")
    print(f"canonical_v03={canonical_path}")
    print(f"feature_parquet={feature_path}")
    print(f"report={report_path}")
    print(f"manual_review={manual_path}")
    return 0


def _write_manual_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = [
        "source_listing_id",
        "listing_url",
        "title_raw",
        "floor_number",
        "floor_band",
        "tower_canonical_candidate",
        "legal_status_raw",
        "legal_status",
        "furniture_raw",
        "furniture",
        "condition_raw",
        "condition",
        "door_direction",
        "balcony_direction",
        "view_raw",
        "view_category",
        "corner_unit",
        "multiple_exposure",
        "feature_ambiguous_flags",
        "relevant_source_snippets",
        "manual_floor_valid",
        "manual_legal_valid",
        "manual_feature_notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = {field: row.get(field) for field in fields}
            output["relevant_source_snippets"] = row["feature_evidence_json"]
            output["manual_floor_valid"] = ""
            output["manual_legal_valid"] = ""
            output["manual_feature_notes"] = ""
            writer.writerow(output)


if __name__ == "__main__":
    raise SystemExit(main())
