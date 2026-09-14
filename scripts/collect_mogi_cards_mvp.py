"""Collect one bounded Mogi category/card-first MVP dataset."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from avm.acquisition.fetcher import FetcherConfig, HttpFetcher
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.mvp import (
    DetailValidationResult,
    MvpCollectionConfig,
    collect_mogi_card_pages,
    validate_mogi_card_sample,
)
from avm.acquisition.raw_store import RawPayloadStore
from avm.parsing.card_batch import (
    build_card_quality_report,
    load_mogi_card_records,
    write_card_parquet,
)
from avm.sources.mogi import MogiAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["mogi"], required=True)
    parser.add_argument("--max-pages", type=int, default=20)
    parser.add_argument("--max-unique-listings", type=int, default=300)
    parser.add_argument("--max-new-detail-requests", type=int, default=10)
    parser.add_argument("--validation-sample-size", type=int, default=30)
    parser.add_argument("--delay-seconds", type=float, default=5.0)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/metadata/acquisition.duckdb"),
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    base_fetcher_config = FetcherConfig.from_env()
    config = MvpCollectionConfig(
        max_pages=args.max_pages,
        max_unique_listings=args.max_unique_listings,
        max_new_detail_requests=args.max_new_detail_requests,
        request_delay_seconds=args.delay_seconds,
        user_agent=base_fetcher_config.user_agent,
        timeout_seconds=base_fetcher_config.timeout_seconds,
        crawler_version=base_fetcher_config.crawler_version,
    )
    config.validate()
    fetcher = HttpFetcher(
        replace(
            base_fetcher_config,
            rate_delay_seconds=config.request_delay_seconds,
            max_retries=0,
        )
    )
    adapter = MogiAdapter()
    raw_store = RawPayloadStore(args.raw_root)
    metadata_store = MetadataStore(args.database)
    collection = collect_mogi_card_pages(
        adapter=adapter,
        fetcher=fetcher,
        raw_store=raw_store,
        metadata_store=metadata_store,
        config=config,
    )
    records, parse_errors = load_mogi_card_records(
        args.database,
        raw_store=raw_store,
        run_id=collection.run_id,
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    interim_dir = args.interim_dir
    reports_dir = args.reports_dir
    card_path = interim_dir / f"mogi_cards_mvp_{stamp}.parquet"
    quality_path = interim_dir / f"mogi_cards_mvp_quality_{stamp}.parquet"
    report_path = reports_dir / f"mogi_mvp_collection_{stamp}.json"
    validation_path = reports_dir / f"mogi_mvp_validation_sample_{stamp}.csv"
    write_card_parquet(records, card_path, quality=False)
    write_card_parquet(records, quality_path, quality=True)
    report = build_card_quality_report(
        records,
        collection={
            "run_id": collection.run_id,
            "status": collection.status,
            "pages_requested": collection.pages_requested,
            "pages_succeeded": collection.pages_succeeded,
            "page_reports": list(collection.page_reports),
            "classification_counts": dict(collection.classification_counts),
        },
        parse_errors=parse_errors,
    )

    validation = _empty_validation()
    if collection.status.startswith("completed"):
        validation = validate_mogi_card_sample(
            records=records,
            database_path=str(args.database),
            raw_store=raw_store,
            metadata_store=metadata_store,
            adapter=adapter,
            fetcher=fetcher,
            run_id=collection.run_id,
            crawler_version=config.crawler_version,
            sample_size=args.validation_sample_size,
            max_new_detail_requests=config.max_new_detail_requests,
        )
        combined_counts = Counter(collection.classification_counts)
        combined_counts.update(validation.classification_counts)
        metadata_store.update_run_detail_validation(
            collection.run_id,
            details_attempted=validation.new_details_attempted,
            classification_counts=dict(sorted(combined_counts.items())),
            status=(
                validation.status
                if validation.status != "completed"
                else collection.status
            ),
        )
    _write_validation_csv(validation, validation_path)
    report["validation"] = {
        "sample_size": validation.sample_size,
        "parsed_count": validation.parsed_count,
        "existing_details_reused": validation.existing_details_reused,
        "new_details_attempted": validation.new_details_attempted,
        "status": validation.status,
        "classification_counts": dict(validation.classification_counts),
        "card_vs_detail": validation.card_vs_detail,
        "semantic_class_counts": dict(validation.semantic_class_counts),
        "semantic_class_rates": {
            key: value / validation.parsed_count
            for key, value in validation.semantic_class_counts.items()
        },
        "estimated_usable_rate": validation.estimated_usable_rate,
    }
    report["outputs"] = {
        "cards_parquet": card_path.as_posix(),
        "quality_parquet": quality_path.as_posix(),
        "collection_report": report_path.as_posix(),
        "validation_sample_csv": validation_path.as_posix(),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"run_id={collection.run_id}")
    print(f"status={collection.status}")
    print(f"pages_succeeded={collection.pages_succeeded}")
    print(f"card_observations={report['card_observations']}")
    print(f"unique_listing_ids={report['unique_listing_ids']}")
    print(f"validation_sample={validation.sample_size}")
    print(f"new_detail_requests={validation.new_details_attempted}")
    print(f"cards_parquet={card_path}")
    print(f"quality_parquet={quality_path}")
    print(f"report={report_path}")
    print(f"validation_csv={validation_path}")
    return 0 if collection.status.startswith("completed") else 2


def _empty_validation() -> DetailValidationResult:
    return DetailValidationResult(
        sample_size=0,
        parsed_count=0,
        existing_details_reused=0,
        new_details_attempted=0,
        status="skipped_collection_not_completed",
        classification_counts={},
        card_vs_detail={},
        semantic_class_counts={},
        estimated_usable_rate=0.0,
        rows=(),
    )


def _write_validation_csv(result: DetailValidationResult, path: Path) -> None:
    fields = (
        "source_listing_id",
        "validation_source",
        "response_classification",
        "card_price_vnd",
        "detail_price_vnd",
        "card_area_m2",
        "detail_area_m2",
        "card_bedrooms",
        "detail_bedrooms",
        "card_bathrooms",
        "detail_bathrooms",
        "detail_listing_class",
        "detail_out_of_scope",
        "detail_usable",
        "comparison_price",
        "comparison_area",
        "comparison_bedrooms",
        "comparison_bathrooms",
        "comparison_title",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result.rows)


if __name__ == "__main__":
    raise SystemExit(main())
