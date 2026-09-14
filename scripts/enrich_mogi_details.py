"""Bounded Mogi detail enrichment for project and embedded coordinates."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from avm.acquisition.fetcher import FetcherConfig, HttpFetcher
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.raw_store import RawPayloadStore
from avm.enrichment import (
    MAX_NEW_DETAIL_REQUESTS,
    build_v02_report,
    build_v02_rows,
    fetch_detail_enrichment,
    load_canonical_rows,
    load_latest_detail_parses,
    select_detail_enrichment_ids,
    start_detail_enrichment_run,
    write_v02_parquet,
)
from avm.sources.mogi import MogiAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Required for network access; omit to inspect the offline selection.",
    )
    parser.add_argument(
        "--canonical",
        type=Path,
        default=Path("data/processed/canonical_v0_1.parquet"),
    )
    parser.add_argument(
        "--database", type=Path, default=Path("data/metadata/acquisition.duckdb")
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--max-details", type=int, default=80)
    parser.add_argument("--delay-seconds", type=float, default=5.0)
    args = parser.parse_args()

    if not 0 <= args.max_details <= MAX_NEW_DETAIL_REQUESTS:
        raise SystemExit(
            f"--max-details must be between 0 and {MAX_NEW_DETAIL_REQUESTS}"
        )
    if args.delay_seconds < 3:
        raise SystemExit("--delay-seconds must be at least 3")

    canonical_rows = load_canonical_rows(args.canonical)
    raw_store = RawPayloadStore(args.raw_root)
    existing_details = load_latest_detail_parses(
        args.database,
        raw_store=raw_store,
        source_listing_ids={str(row["source_listing_id"]) for row in canonical_rows},
    )
    selected_ids = select_detail_enrichment_ids(
        canonical_rows,
        existing_detail_ids=set(existing_details),
        max_requests=args.max_details,
    )
    print(f"existing_detail_ids={len(existing_details)}")
    print(f"selected_new_details={len(selected_ids)}")
    result = None
    run_id = None
    if args.live:
        fetcher_config = FetcherConfig.from_env()
        fetcher = HttpFetcher(
            FetcherConfig(
                user_agent=fetcher_config.user_agent,
                timeout_seconds=fetcher_config.timeout_seconds,
                rate_delay_seconds=args.delay_seconds,
                max_retries=0,
                retry_backoff_seconds=fetcher_config.retry_backoff_seconds,
                crawler_version=fetcher_config.crawler_version,
            )
        )
        metadata_store = MetadataStore(args.database)
        run_id = start_detail_enrichment_run(
            metadata_store,
            max_requests=len(selected_ids),
            request_delay_seconds=args.delay_seconds,
            configuration={
                "source": "mogi",
                "acquisition_mode": "live_manual_detail_enrichment",
                "max_new_detail_requests": args.max_details,
                "request_delay_seconds": args.delay_seconds,
                "no_concurrency": True,
                "max_retries": 0,
                "no_proxy_rotation": True,
                "no_captcha_handling": True,
            },
        )
        result = fetch_detail_enrichment(
            database_path=args.database,
            metadata_store=metadata_store,
            raw_store=raw_store,
            adapter=MogiAdapter(),
            fetcher=fetcher,
            canonical_rows=canonical_rows,
            selected_ids=selected_ids,
            run_id=run_id,
            crawler_version=fetcher_config.crawler_version,
        )
    else:
        print("live=false; no network request made")
    details = load_latest_detail_parses(
        args.database,
        raw_store=raw_store,
        source_listing_ids={str(row["source_listing_id"]) for row in canonical_rows},
    )
    before_rows = (
        build_v02_rows(canonical_rows, existing_details) if args.live else None
    )
    after_rows = build_v02_rows(canonical_rows, details)
    write_v02_parquet(after_rows, args.output_dir / "canonical_v0_2.parquet")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.reports_dir / f"mogi_project_spatial_enrichment_{stamp}.json"
    report = build_v02_report(
        after_rows,
        before_rows=before_rows,
        enrichment=result,
    )
    report["selected_ids"] = list(selected_ids)
    report["outputs"] = {
        "canonical": str(args.output_dir / "canonical_v0_2.parquet"),
        "metadata": str(args.output_dir / "canonical_v0_2_metadata.json"),
        "report": str(report_path),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    metadata_path = args.output_dir / "canonical_v0_2_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(
            {
                "dataset_version": "0.2",
                "generated_at": datetime.now(UTC).isoformat(),
                "source_dataset": str(args.canonical),
                "project_dictionary_version": "mogi-project-v0.1",
                "feature_list": [
                    "area_m2",
                    "bedrooms",
                    "bathrooms",
                    "district",
                    "project_canonical",
                    "latitude",
                    "longitude",
                    "distance_to_hanoi_center_km",
                ],
                "target_definition": (
                    "Hanoi apartment asking price; not transaction price or fair "
                    "market value"
                ),
                "coordinate_reference": {
                    "latitude": 21.028511,
                    "longitude": 105.804817,
                    "meaning": "fixed engineering reference point, not an official CBD",
                },
                "missingness": {
                    "project": "explicit UNKNOWN/missing flag; no inferred labels",
                    "coordinates": (
                        "median-imputed only inside spatial model pipeline; no "
                        "district-centroid substitution"
                    ),
                },
                "limitations": report["limitations"],
                "outputs": report["outputs"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    if result is not None:
        print(f"run_id={run_id}")
        print(f"status={result.status}")
        print(f"attempted={result.attempted}")
        print(f"valid={result.valid}")
    print(f"canonical={args.output_dir / 'canonical_v0_2.parquet'}")
    print(f"report={report_path}")
    return 0 if result is None or result.status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
