"""Run the offline acquisition foundation smoke pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from avm.acquisition.fetcher import FetcherConfig, FetchResult, HttpFetcher
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import FetchOutcome, ResponseClassification
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.batdongsan import BatdongsanAdapter
from avm.sources.fixture import FixtureSourceAdapter
from avm.sources.mogi import MogiAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", choices=["fixture", "batdongsan", "mogi"], required=True
    )
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument("--max-details", type=int, default=5)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicitly request live pages where the source gate permits it.",
    )
    parser.add_argument("--delay-seconds", type=float, default=5.0)
    args = parser.parse_args()

    if args.source == "batdongsan":
        return run_batdongsan_smoke(args.max_pages, args.max_details, args.live)
    if args.source == "mogi":
        return run_mogi_smoke(
            args.max_pages,
            args.max_details,
            args.live,
            args.delay_seconds,
        )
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


def run_mogi_smoke(
    max_pages: int,
    max_details: int,
    live: bool,
    delay_seconds: float,
) -> int:
    """Run sanitized Mogi fixtures or an explicitly requested tiny live smoke."""

    project_root = Path(__file__).resolve().parents[1]
    if max_pages != 1:
        raise ValueError("Mogi smoke mode is limited to exactly one discovery page")
    if not 1 <= max_details <= 5:
        raise ValueError("Mogi smoke mode is limited to at most five details")
    adapter = MogiAdapter()
    adapter.discovery_url_for_page(max_pages)
    adapter.limit_detail_observations((), max_details)
    if live and delay_seconds < 3:
        raise ValueError("Live Mogi smoke delay must be at least 3 seconds")

    raw_store = RawPayloadStore(project_root / "data" / "raw")
    metadata_store = MetadataStore(
        project_root / "data" / "metadata" / "acquisition.duckdb"
    )
    metadata_store.initialize_schema()
    config = replace(
        FetcherConfig.from_env(),
        rate_delay_seconds=delay_seconds,
        max_retries=0,
    )

    if live:
        fetcher = HttpFetcher(config)
        category_result = fetcher.fetch(adapter.DEFAULT_SEARCH_URL)
        mode = "live"
    else:
        category_body = (
            project_root / "tests" / "fixtures" / "mogi_category.html"
        ).read_bytes()
        category_result = FetchResult(
            request_url=adapter.DEFAULT_SEARCH_URL,
            final_url=adapter.DEFAULT_SEARCH_URL,
            fetched_at_utc=datetime.now(UTC),
            http_status=200,
            content_type="text/html",
            fetch_outcome=FetchOutcome.SUCCESS,
            error_type=None,
            body=category_body,
        )
        fetcher = None
        mode = "offline_fixture"

    category_classification = adapter.classify_discovery_response(category_result)
    print(
        "request="
        f"{category_result.request_url} status={category_result.http_status} "
        f"classification={_classification_text(category_classification)}"
    )
    if category_classification is not ResponseClassification.VALID_DISCOVERY_PAGE:
        print("stopped=invalid_or_blocked_discovery")
        return 3

    observations = adapter.discover_from_html(
        category_result.body or b"",
        discovery_url=category_result.final_url or category_result.request_url,
        discovered_at=category_result.fetched_at_utc,
    )
    observations = adapter.limit_detail_observations(observations, max_details)
    if not observations:
        print("stopped=no_listing_references")
        return 3

    listing_fixture = project_root / "tests" / "fixtures" / "mogi_listing.html"
    details_captured = 0
    replayed = 0
    access_blocked = False
    for observation in observations:
        metadata_store.insert_discovery(observation)
        if live:
            if fetcher is None:
                raise RuntimeError("Live Mogi smoke has no HTTP fetcher")
            result = adapter.fetch_detail(observation, fetcher)
        else:
            fixture_body = listing_fixture.read_bytes()
            if observation.source_listing_id_raw is not None:
                fixture_body = fixture_body.replace(
                    b"22752905",
                    observation.source_listing_id_raw.encode("ascii"),
                )
            result = FetchResult(
                request_url=observation.listing_url,
                final_url=observation.listing_url,
                fetched_at_utc=datetime.now(UTC),
                http_status=200,
                content_type="text/html",
                fetch_outcome=FetchOutcome.SUCCESS,
                error_type=None,
                body=fixture_body,
            )
        classification = adapter.classify_response(result)
        snapshot = capture_snapshot(
            adapter,
            observation,
            result,
            raw_store=raw_store,
            metadata_store=metadata_store,
            crawler_version=config.crawler_version,
        )
        details_captured += 1
        print(
            f"request={result.request_url} status={result.http_status} "
            f"classification={_classification_text(classification)}"
        )
        if snapshot.body_storage_path is not None and result.body is not None:
            if raw_store.read(snapshot.body_storage_path) != result.body:
                raise RuntimeError("Mogi replay differs from capture")
            replayed += 1
        if (
            classification is ResponseClassification.BLOCK_OR_INTERSTITIAL
            or result.http_status in {403, 429}
        ):
            print("stopped=block_or_interstitial")
            access_blocked = True
            break

    print("source=mogi")
    print(f"mode={mode}")
    print(f"max_pages={max_pages}")
    print(f"details_captured={details_captured}")
    print(f"payloads_replayed={replayed}")
    print("replay=ok")
    return 3 if access_blocked else 0


def _classification_text(
    classification: ResponseClassification | None,
) -> str:
    if classification is None:
        return "http_or_network_failure"
    return classification.value


if __name__ == "__main__":
    raise SystemExit(main())
