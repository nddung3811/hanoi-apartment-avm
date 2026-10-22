"""Build a frozen, quality gated national AVM dataset from local artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from avm.national_dataset import build_dataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT_RECORDS = ROOT / (
    "data/processed/"
    "batdongsan_project_source_records_batdongsan-project-v0.4.0"
    "__20260930_dc9217d1dd96.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "data/raw/batdongsan_full_current_snapshot.json",
    )
    parser.add_argument(
        "--quality-listing",
        type=Path,
        default=ROOT / "data/processed/batdongsan_quality_listing_layer_2967.json",
    )
    parser.add_argument(
        "--quality-observation",
        type=Path,
        default=ROOT / "data/processed/batdongsan_quality_observations_2967.json",
    )
    parser.add_argument(
        "--project-candidates",
        type=Path,
        default=ROOT / "data/processed/batdongsan_project_candidates.json",
    )
    parser.add_argument(
        "--project-records",
        type=Path,
        default=DEFAULT_PROJECT_RECORDS,
    )
    parser.add_argument(
        "--project-coordinates",
        type=Path,
        help="Frozen project HTML map points for project-level GEO fallback.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/processed/national_avm"
    )
    parser.add_argument(
        "--geo-cache",
        type=Path,
        default=ROOT / "data/processed/geo_cache/geo_point_cache.sqlite",
    )
    parser.add_argument(
        "--identity-review",
        type=Path,
        default=ROOT / "data/quality/batdongsan_identity_manual_review_v1.json",
    )
    parser.add_argument(
        "--observed-at",
        help=(
            "Deprecated and rejected for national datasets. Use per-listing "
            "--timestamp-evidence with an independent source record."
        ),
    )
    parser.add_argument(
        "--timestamp-evidence",
        type=Path,
        help=(
            "Per-listing acquisition evidence JSON; every record must match the "
            "listing ID, exact snapshot path, HTML SHA256, and timezone-aware time. "
            "It must cite a separately hashed source record under data/metadata "
            "or data/quality."
        ),
    )
    args = parser.parse_args()
    if not args.project_records.is_file():
        parser.error(
            "project source records artifact not found: "
            f"{args.project_records}. Replay with the v0.4.0 parser and write "
            "the artifact to this path, or pass an existing file with "
            "--project-records."
        )
    result = build_dataset(
        raw_path=args.raw,
        quality_listing_path=args.quality_listing,
        quality_observation_path=args.quality_observation,
        candidates_path=args.project_candidates,
        project_records_path=args.project_records,
        project_coordinates_path=args.project_coordinates,
        output_dir=args.output_dir,
        observed_at=args.observed_at,
        geo_cache_path=args.geo_cache,
        identity_review_path=args.identity_review,
        timestamp_evidence_path=args.timestamp_evidence,
    )
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
