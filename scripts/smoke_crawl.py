"""Run the offline acquisition foundation smoke pipeline."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from avm.acquisition.fetcher import FetcherConfig, FetchResult
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import FetchOutcome, ResponseClassification
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.batdongsan import BatdongsanAdapter
from avm.sources.fixture import FixtureSourceAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["fixture", "batdongsan"], required=True)
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument("--max-details", type=int, default=5)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Request live pages (disabled until source access is approved).",
    )
    args = parser.parse_args()

    if args.source == "batdongsan":
        return run_batdongsan_smoke(args.max_pages, args.max_details, args.live)
    return run_fixture_smoke()


def run_fixture_smoke() -> int:
    """Run the original generic offline fixture pipeline."""

    project_root = Path(__file__).resolve().parents[1]
    fixture_path = project_root / "tests" / "fixtures" / "fixture_listing.html"
    raw_store = RawPayloadStore(project_root / "data" / "raw")
    metadata_store = MetadataStore(
        project_root / "data" / "metadata" / "acquisition.duckdb"
    )
    metadata_store.initialize_schema()
    adapter = FixtureSourceAdapter(fixture_path)
    config = FetcherConfig.from_env()

    observations = list(adapter.discover())
    if not observations:
        raise RuntimeError("Fixture adapter produced no discovery observations")

    observation = observations[0]
    metadata_store.insert_discovery(observation)
    result = adapter.fetch_detail(observation)
    snapshot = capture_snapshot(
        adapter,
        observation,
        result,
        raw_store=raw_store,
        metadata_store=metadata_store,
        crawler_version=config.crawler_version,
    )
    if snapshot.body_storage_path is None:
        raise RuntimeError("Fixture snapshot did not produce a stored payload")
    replayed = raw_store.read(snapshot.body_storage_path)
    if replayed != result.body:
        raise RuntimeError("Replayed fixture body differs from the captured body")

    print(f"source={snapshot.source}")
    print(f"snapshot_id={snapshot.snapshot_id}")
    print(f"payload_sha256={snapshot.payload_sha256}")
    print(f"body_storage_path={snapshot.body_storage_path}")
    print("replay=ok")
    return 0


def run_batdongsan_smoke(max_pages: int, max_details: int, live: bool) -> int:
    """Run Batdongsan adapter fixtures, or refuse unapproved live access."""

    if live:
        print(
            "Live Batdongsan acquisition is disabled: Terms/robots review "
            "returned access-blocking responses. Use fixtures until approval."
        )
        return 2

    project_root = Path(__file__).resolve().parents[1]
    category_path = project_root / "tests" / "fixtures" / "batdongsan_category.html"
    listing_path = project_root / "tests" / "fixtures" / "batdongsan_listing.html"
    raw_store = RawPayloadStore(project_root / "data" / "raw")
    metadata_store = MetadataStore(
        project_root / "data" / "metadata" / "acquisition.duckdb"
    )
    metadata_store.initialize_schema()
    adapter = BatdongsanAdapter()
    category_body = category_path.read_bytes()
    observations: list = []
    for page in range(1, max_pages + 1):
        discovery_url = adapter.discovery_url_for_page(page)
        category_result = FetchResult(
            request_url=discovery_url,
            final_url=discovery_url,
            fetched_at_utc=datetime.now(UTC),
            http_status=200,
            content_type="text/html",
            fetch_outcome=FetchOutcome.SUCCESS,
            error_type=None,
            body=category_body,
        )
        if (
            adapter.classify_discovery_response(category_result)
            is not ResponseClassification.VALID_DISCOVERY_PAGE
        ):
            raise RuntimeError("Batdongsan category fixture failed validation")
        observations.extend(
            adapter.discover_from_html(
                category_body,
                discovery_url=discovery_url,
                page=page,
                discovered_at=category_result.fetched_at_utc,
            )
        )
    observations = list(adapter.limit_detail_observations(observations, max_details))
    if not observations:
        raise RuntimeError("Batdongsan fixture produced no listing observations")

    for observation in observations:
        metadata_store.insert_discovery(observation)
        result = FetchResult(
            request_url=observation.listing_url,
            final_url=observation.listing_url,
            fetched_at_utc=datetime.now(UTC),
            http_status=200,
            content_type="text/html",
            fetch_outcome=FetchOutcome.SUCCESS,
            error_type=None,
            body=listing_path.read_bytes(),
        )
        snapshot = capture_snapshot(
            adapter,
            observation,
            result,
            raw_store=raw_store,
            metadata_store=metadata_store,
            crawler_version=FetcherConfig.from_env().crawler_version,
        )
        if snapshot.body_storage_path is None:
            raise RuntimeError("Batdongsan fixture snapshot has no payload")
        if raw_store.read(snapshot.body_storage_path) != result.body:
            raise RuntimeError("Batdongsan fixture replay differs from capture")

    print("source=batdongsan")
    print("mode=offline_fixture")
    print(f"max_pages={max_pages}")
    print(f"details_captured={len(observations)}")
    print("replay=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
