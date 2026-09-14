from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest

from avm.acquisition.fetcher import FetchResult
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import FetchOutcome
from avm.acquisition.mvp import (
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

FIXTURES = Path(__file__).parent / "fixtures"
FIXED_TIME = datetime(2026, 9, 14, 3, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "config",
    [
        MvpCollectionConfig(max_pages=21),
        MvpCollectionConfig(max_unique_listings=301),
        MvpCollectionConfig(max_new_detail_requests=11),
        MvpCollectionConfig(request_delay_seconds=2.9),
    ],
)
def test_mvp_hard_limits(config: MvpCollectionConfig) -> None:
    with pytest.raises(ValueError):
        config.validate()


class OfflineMvpFetcher:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def fetch(self, request_url: str) -> FetchResult:
        self.urls.append(request_url)
        body = (FIXTURES / "mogi_category_real_shape.html").read_bytes()
        return FetchResult(
            request_url=request_url,
            final_url=request_url,
            fetched_at_utc=FIXED_TIME,
            http_status=200,
            content_type="text/html",
            fetch_outcome=FetchOutcome.SUCCESS,
            error_type=None,
            body=body,
        )


def test_mvp_collection_is_hard_bounded_and_persists_category(tmp_path: Path) -> None:
    fetcher = OfflineMvpFetcher()
    metadata = MetadataStore(tmp_path / "metadata.duckdb")
    result = collect_mogi_card_pages(
        adapter=MogiAdapter(),
        fetcher=fetcher,
        raw_store=RawPayloadStore(tmp_path / "raw"),
        metadata_store=metadata,
        config=MvpCollectionConfig(max_pages=2, max_unique_listings=2),
        run_id="mvp-test",
        clock=lambda: FIXED_TIME,
    )

    assert result.status == "completed_target_reached"
    assert fetcher.urls == [MogiAdapter.DEFAULT_SEARCH_URL]
    assert result.pages_succeeded == 1
    assert result.unique_listing_ids == 2
    with duckdb.connect(str(metadata.database_path), read_only=True) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*), MIN(snapshot_kind), MIN(page_or_cursor),
                   COUNT(DISTINCT payload_sha256)
            FROM snapshots WHERE run_id = 'mvp-test'
            """
        ).fetchone()
    assert row == (1, "CATEGORY", "1", 1)


def test_card_quality_artifact_and_offline_detail_validation(tmp_path: Path) -> None:
    fetcher = OfflineMvpFetcher()
    raw_store = RawPayloadStore(tmp_path / "raw")
    metadata = MetadataStore(tmp_path / "metadata.duckdb")
    collection = collect_mogi_card_pages(
        adapter=MogiAdapter(),
        fetcher=fetcher,
        raw_store=raw_store,
        metadata_store=metadata,
        config=MvpCollectionConfig(max_pages=2, max_unique_listings=300),
        run_id="mvp-quality",
        clock=lambda: FIXED_TIME,
    )
    records, errors = load_mogi_card_records(
        metadata.database_path,
        raw_store=raw_store,
        run_id=collection.run_id,
    )
    report = build_card_quality_report(
        records,
        collection={"status": collection.status},
        parse_errors=errors,
    )
    assert report["card_observations"] == 4
    assert report["unique_listing_ids"] == 2
    assert report["duplicate_card_observations"] == 2
    assert report["field_coverage"]["asking_price_vnd"]["count"] == 1

    card_path = tmp_path / "cards.parquet"
    quality_path = tmp_path / "quality.parquet"
    write_card_parquet(records, card_path, quality=False)
    write_card_parquet(records, quality_path, quality=True)
    with duckdb.connect() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM read_parquet(?)", [str(card_path)]
        ).fetchone() == (2,)
        assert connection.execute(
            "SELECT COUNT(*) FROM read_parquet(?) WHERE duplicated_source_listing",
            [str(quality_path)],
        ).fetchone() == (2,)

    validation = validate_mogi_card_sample(
        records=records,
        database_path=str(metadata.database_path),
        raw_store=raw_store,
        metadata_store=metadata,
        adapter=MogiAdapter(),
        fetcher=fetcher,
        run_id=collection.run_id,
        crawler_version="test",
        sample_size=2,
        max_new_detail_requests=1,
    )
    assert validation.sample_size == 2
    assert validation.new_details_attempted == 1
    assert len(fetcher.urls) == 3
