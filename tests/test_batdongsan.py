from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest

from avm.acquisition.fetcher import FetchResult
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import FetchOutcome, ResponseClassification
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.batdongsan import BatdongsanAdapter

FIXED_TIME = datetime(2026, 9, 12, 9, 0, tzinfo=UTC)
FIXTURES = Path(__file__).parent / "fixtures"


def make_result(
    body: bytes, *, url: str = "https://fixture.invalid/page"
) -> FetchResult:
    return FetchResult(
        request_url=url,
        final_url=url,
        fetched_at_utc=FIXED_TIME,
        http_status=200,
        content_type="text/html",
        fetch_outcome=FetchOutcome.SUCCESS,
        error_type=None,
        body=body,
    )


def test_discovery_extraction_from_fixture() -> None:
    adapter = BatdongsanAdapter(clock=lambda: FIXED_TIME)
    body = (FIXTURES / "batdongsan_category.html").read_bytes()

    observations = adapter.discover_from_html(
        body,
        discovery_url=adapter.DEFAULT_SEARCH_URL,
        page=1,
    )

    assert len(observations) == 2
    assert [observation.source_listing_id_raw for observation in observations] == [
        "100001",
        "100002",
    ]
    assert [observation.rank_on_page for observation in observations] == [1, 2]
    assert all("#" not in observation.listing_url for observation in observations)
    assert all(
        observation.search_filter_params["acquisition_frame"]
        == "hanoi_apartment_sale"
        for observation in observations
    )


@pytest.mark.parametrize(
    ("listing_url", "expected"),
    [
        (
            "https://batdongsan.com.vn/duong-a/sanitized-pr12345678",
            "12345678",
        ),
        ("https://batdongsan.com.vn/listing-without-id", None),
    ],
)
def test_raw_source_listing_id_extraction(
    listing_url: str, expected: str | None
) -> None:
    assert BatdongsanAdapter().extract_raw_listing_id(listing_url) == expected


def test_valid_listing_validation() -> None:
    adapter = BatdongsanAdapter()
    result = make_result((FIXTURES / "batdongsan_listing.html").read_bytes())

    assert adapter.classify_response(result) is ResponseClassification.VALID_LISTING
    assert adapter.validate_response(result) is True


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            b"<html><title>Property not found</title></html>",
            ResponseClassification.SOFT_404,
        ),
        (
            b"<html><title>Access Denied</title>captcha</html>",
            ResponseClassification.BLOCK_OR_INTERSTITIAL,
        ),
        (
            b"<html><body>unrelated page</body></html>",
            ResponseClassification.UNEXPECTED_CONTENT,
        ),
    ],
)
def test_invalid_response_classification(
    body: bytes, expected: ResponseClassification
) -> None:
    assert BatdongsanAdapter().classify_response(make_result(body)) is expected


class RecordingFetcher:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.urls: list[str] = []

    def fetch(self, url: str) -> FetchResult:
        self.urls.append(url)
        return make_result(self.body, url=url)


def test_max_page_and_detail_limits_without_network() -> None:
    adapter = BatdongsanAdapter()
    category_body = (FIXTURES / "batdongsan_category.html").read_bytes()
    fetcher = RecordingFetcher(category_body)

    observations = tuple(adapter.discover(max_pages=2, fetcher=fetcher))

    assert len(fetcher.urls) == 2
    assert len(observations) == 4
    assert len(adapter.limit_detail_observations(observations * 4, 5)) == 5
    with pytest.raises(ValueError):
        tuple(adapter.discover(max_pages=3, fetcher=fetcher))
    with pytest.raises(ValueError):
        adapter.limit_detail_observations(observations, 11)


def test_detail_fetch_uses_existing_fetcher() -> None:
    adapter = BatdongsanAdapter()
    fetcher = RecordingFetcher(b"<html>detail response</html>")
    observation = next(
        iter(
            adapter.discover_from_html(
                (FIXTURES / "batdongsan_category.html").read_bytes(),
                discovery_url=adapter.DEFAULT_SEARCH_URL,
            )
        )
    )

    result = adapter.fetch_detail(observation, fetcher)

    assert fetcher.urls == [observation.listing_url]
    assert result.body == b"<html>detail response</html>"


def test_batdongsan_metadata_and_response_classification_persistence(
    tmp_path: Path,
) -> None:
    adapter = BatdongsanAdapter()
    observation = next(
        iter(
            adapter.discover_from_html(
                (FIXTURES / "batdongsan_category.html").read_bytes(),
                discovery_url=adapter.DEFAULT_SEARCH_URL,
            )
        )
    )
    result = make_result(
        (FIXTURES / "batdongsan_listing.html").read_bytes(),
        url=observation.listing_url,
    )
    result = FetchResult(
        request_url=result.request_url,
        final_url=result.final_url,
        fetched_at_utc=result.fetched_at_utc,
        http_status=result.http_status,
        content_type=result.content_type,
        fetch_outcome=result.fetch_outcome,
        error_type=result.error_type,
        body=result.body,
        response_metadata={
            "ETag": '"fixture-etag"',
            "Last-Modified": "Sat, 12 Sep 2026 09:00:00 GMT",
            "Content-Length": str(len(result.body or b"")),
            "Retry-After": "5",
        },
    )
    metadata_store = MetadataStore(tmp_path / "metadata.duckdb")
    metadata_store.insert_discovery(observation)
    snapshot = capture_snapshot(
        adapter,
        observation,
        result,
        raw_store=RawPayloadStore(tmp_path / "raw"),
        metadata_store=metadata_store,
        crawler_version="test",
    )

    with duckdb.connect(
        str(metadata_store.database_path), read_only=True
    ) as connection:
        row = connection.execute(
            """
            SELECT fetch_outcome, response_classification, response_metadata_json
            FROM snapshots
            """
        ).fetchone()
    assert snapshot.response_classification is ResponseClassification.VALID_LISTING
    assert row == (
        "success",
        "valid_listing",
        '{"Content-Length": "' + str(len(result.body or b"")) +
        '", "ETag": "\\\"fixture-etag\\\"", '
        '"Last-Modified": "Sat, 12 Sep 2026 09:00:00 GMT", '
        '"Retry-After": "5"}',
    )


def test_response_metadata_schema_migration(tmp_path: Path) -> None:
    database_path = tmp_path / "metadata.duckdb"
    with duckdb.connect(str(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE discoveries (
                discovery_id VARCHAR PRIMARY KEY,
                source VARCHAR NOT NULL,
                discovered_at TIMESTAMP WITH TIME ZONE NOT NULL,
                listing_url VARCHAR NOT NULL,
                source_listing_id_raw VARCHAR,
                discovery_url VARCHAR NOT NULL,
                search_filter_params_json VARCHAR NOT NULL,
                sort_order VARCHAR,
                page_or_cursor VARCHAR,
                rank_on_page INTEGER,
                promoted_flag_raw_json VARCHAR
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE snapshots (
                snapshot_id VARCHAR PRIMARY KEY,
                source VARCHAR NOT NULL,
                fetched_at_utc TIMESTAMP WITH TIME ZONE NOT NULL,
                request_url VARCHAR NOT NULL,
                final_url VARCHAR,
                source_listing_id_raw VARCHAR,
                http_status INTEGER,
                content_type VARCHAR,
                fetch_outcome VARCHAR NOT NULL,
                error_type VARCHAR,
                payload_sha256 VARCHAR,
                body_storage_path VARCHAR,
                crawler_version VARCHAR NOT NULL
            )
            """
        )

    MetadataStore(database_path).initialize_schema()
    with duckdb.connect(str(database_path), read_only=True) as connection:
        columns = [
            row[0] for row in connection.execute("DESCRIBE snapshots").fetchall()
        ]
        discovery_columns = [
            row[0]
            for row in connection.execute("DESCRIBE discoveries").fetchall()
        ]
        run_table = connection.execute(
            """
            SELECT COUNT(*)
            FROM information_schema.tables
            WHERE table_name = 'acquisition_runs'
            """
        ).fetchone()
    assert "response_classification" in columns
    assert "response_metadata_json" in columns
    assert "run_id" in columns
    assert "snapshot_kind" in columns
    assert "page_or_cursor" in columns
    assert "run_id" in discovery_columns
    assert run_table == (1,)
