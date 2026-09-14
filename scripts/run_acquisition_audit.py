"""Run one explicitly invoked, hard-bounded acquisition audit."""

from __future__ import annotations

import argparse
import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from avm.acquisition.audit import AuditConfig, run_mogi_acquisition_audit
from avm.acquisition.fetcher import FetcherConfig, FetchResult, HttpFetcher
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import FetchOutcome
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.mogi import MogiAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["mogi"], required=True)
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument(
        "--max-details",
        type=int,
        default=20,
        help="Maximum detail requests; use 0 for category-only smoke.",
    )
    parser.add_argument("--delay-seconds", type=float, default=5.0)
    parser.add_argument(
        "--offline-fixture",
        action="store_true",
        help="Use sanitized fixtures and make no network requests.",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/metadata/acquisition.duckdb"),
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    mode = "offline_fixture" if args.offline_fixture else "live_manual"
    base_fetcher_config = FetcherConfig.from_env()
    config = AuditConfig(
        max_pages=args.max_pages,
        max_details=args.max_details,
        request_delay_seconds=args.delay_seconds,
        user_agent=base_fetcher_config.user_agent,
        timeout_seconds=base_fetcher_config.timeout_seconds,
        crawler_version=base_fetcher_config.crawler_version,
        acquisition_mode=mode,
    )
    config.validate()
    adapter = MogiAdapter()
    fetcher_config = replace(
        base_fetcher_config,
        rate_delay_seconds=config.request_delay_seconds,
        max_retries=0,
    )
    if args.offline_fixture:
        fixture_root = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
        fetcher = FixtureAuditFetcher(fixture_root)
    else:
        fetcher = HttpFetcher(fetcher_config)

    result = run_mogi_acquisition_audit(
        adapter=adapter,
        fetcher=fetcher,
        raw_store=RawPayloadStore(args.raw_root),
        metadata_store=MetadataStore(args.database),
        config=config,
        crawler_version=fetcher_config.crawler_version,
    )
    print(f"run_id={result.run_id}")
    print(f"source={args.source}")
    print(f"mode={mode}")
    print(f"status={result.status}")
    print(f"listings_discovered={result.listings_discovered}")
    print(f"details_attempted={result.details_attempted}")
    for key, count in sorted(result.classification_counts.items()):
        print(f"classification_{key}={count}")
    return 0 if result.status == "completed" else 2


class FixtureAuditFetcher:
    """Offline-only fetch client used for smoke demonstration."""

    _ID_PATTERN = re.compile(r"-id(\d+)/?$", re.IGNORECASE)

    def __init__(self, fixture_root: Path) -> None:
        self.category_body = (fixture_root / "mogi_category.html").read_bytes()
        self.listing_body = (fixture_root / "mogi_listing.html").read_bytes()

    def fetch(self, request_url: str) -> FetchResult:
        """Return a sanitized category or detail response without networking."""

        match = self._ID_PATTERN.search(request_url)
        if match:
            body = self.listing_body.replace(b"22752905", match.group(1).encode())
        else:
            body = self.category_body
        return FetchResult(
            request_url=request_url,
            final_url=request_url,
            fetched_at_utc=datetime.now(UTC),
            http_status=200,
            content_type="text/html",
            fetch_outcome=FetchOutcome.SUCCESS,
            error_type=None,
            body=body,
        )


if __name__ == "__main__":
    raise SystemExit(main())
