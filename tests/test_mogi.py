from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest

from avm.acquisition.fetcher import FetchResult
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import FetchOutcome, ResponseClassification
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.mogi import MogiAdapter

FIXED_TIME = datetime(2026, 9, 12, 7, 30, tzinfo=UTC)
FIXTURES = Path(__file__).parent / "fixtures"


def make_result(body: bytes, *, url: str) -> FetchResult:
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


def test_fixture_discovery_and_source_ids() -> None:
    adapter = MogiAdapter(clock=lambda: FIXED_TIME)
    observations = adapter.discover_from_html(
        (FIXTURES / "mogi_category.html").read_bytes(),
        discovery_url=adapter.DEFAULT_SEARCH_URL,
    )

    assert len(observations) == 2
    assert [item.source_listing_id_raw for item in observations] == [
        "22752905",
        "22750972",
    ]
    assert [item.rank_on_page for item in observations] == [1, 2]
    assert all(
        item.discovery_url == adapter.DEFAULT_SEARCH_URL for item in observations
    )


def test_next_page_requires_explicit_link() -> None:
    adapter = MogiAdapter()
    body = (FIXTURES / "mogi_category.html").read_bytes()
    assert adapter.has_next_discovery_page(body, current_page=1)
    assert not adapter.has_next_discovery_page(body, current_page=2)
    assert not adapter.has_next_discovery_page(
        b"<html><body><a href='/foo'>not pagination</a></body></html>",
        current_page=1,
    )


@pytest.mark.parametrize(
    ("fixture_name", "expected"),
    [
        ("mogi_listing.html", ResponseClassification.VALID_LISTING),
        ("mogi_soft_404.html", ResponseClassification.SOFT_404),
        ("mogi_blocked.html", ResponseClassification.BLOCK_OR_INTERSTITIAL),
    ],
)
def test_detail_response_validation(
    fixture_name: str, expected: ResponseClassification
) -> None:
    adapter = MogiAdapter()
    result = make_result(
        (FIXTURES / fixture_name).read_bytes(),
        url="https://mogi.vn/quan-cau-giay/mua-can-ho-chung-cu/listing-a-id22752905",
    )

    assert adapter.classify_response(result) is expected
    assert adapter.validate_response(result) is (
        expected is ResponseClassification.VALID_LISTING
    )


def test_discovery_response_validation() -> None:
    adapter = MogiAdapter()
    result = make_result(
        (FIXTURES / "mogi_category.html").read_bytes(),
        url=adapter.DEFAULT_SEARCH_URL,
    )
    assert (
        adapter.classify_discovery_response(result)
        is ResponseClassification.VALID_DISCOVERY_PAGE
    )


def test_unexpected_and_http_failure_classification() -> None:
    adapter = MogiAdapter()
    unexpected = FetchResult(
        request_url=adapter.DEFAULT_SEARCH_URL,
        final_url=adapter.DEFAULT_SEARCH_URL,
        fetched_at_utc=FIXED_TIME,
        http_status=200,
        content_type="application/json",
        fetch_outcome=FetchOutcome.SUCCESS,
        error_type=None,
        body=b"{}",
    )
    failure = FetchResult(
        request_url=adapter.DEFAULT_SEARCH_URL,
        final_url=adapter.DEFAULT_SEARCH_URL,
        fetched_at_utc=FIXED_TIME,
        http_status=503,
        content_type="text/html",
        fetch_outcome=FetchOutcome.HTTP_ERROR,
        error_type="http_503",
        body=b"<html><title>Service unavailable</title></html>",
    )

    assert (
        adapter.classify_discovery_response(unexpected)
        is ResponseClassification.UNEXPECTED_CONTENT
    )
    assert adapter.classify_discovery_response(failure) is None


class RecordingFetcher:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.urls: list[str] = []

    def fetch(self, url: str) -> FetchResult:
        self.urls.append(url)
        return make_result(self.body, url=url)


def test_limits_and_fetcher_injection_without_network() -> None:
    adapter = MogiAdapter()
    fetcher = RecordingFetcher((FIXTURES / "mogi_category.html").read_bytes())
    observations = tuple(adapter.discover(max_pages=2, fetcher=fetcher))

    assert fetcher.urls == [
        adapter.DEFAULT_SEARCH_URL,
        adapter.DEFAULT_SEARCH_URL + "?cp=2",
    ]
    assert len(adapter.limit_detail_observations(observations * 5, 5)) == 5
    with pytest.raises(ValueError):
        tuple(adapter.discover(max_pages=3, fetcher=fetcher))
    with pytest.raises(ValueError):
        adapter.limit_detail_observations(observations, 31)


def test_structural_completeness_flags() -> None:
    flags = MogiAdapter().inspect_structure(
        (FIXTURES / "mogi_listing.html").read_bytes(),
        expected_listing_id="22752905",
    )

    assert flags.has_detail_container is True
    assert flags.has_title_section is True
    assert flags.has_attribute_section is True
    assert flags.has_description_region is True
    assert flags.listing_id_consistent is True
    assert flags.sufficient_for_future_parser is True


def test_live_shape_info_attrs_counts_as_attribute_section() -> None:
    flags = MogiAdapter().inspect_structure(
        (FIXTURES / "mogi_semantic_single.html").read_bytes(),
        expected_listing_id="9001",
    )

    assert flags.has_attribute_section is True


def test_snapshot_metadata_and_replay(tmp_path: Path) -> None:
    adapter = MogiAdapter(clock=lambda: FIXED_TIME)
    observation = adapter.discover_from_html(
        (FIXTURES / "mogi_category.html").read_bytes(),
        discovery_url=adapter.DEFAULT_SEARCH_URL,
    )[0]
    body = (FIXTURES / "mogi_listing.html").read_bytes()
    original = make_result(body, url=observation.listing_url)
    result = FetchResult(
        request_url=original.request_url,
        final_url=original.final_url,
        fetched_at_utc=original.fetched_at_utc,
        http_status=original.http_status,
        content_type=original.content_type,
        fetch_outcome=original.fetch_outcome,
        error_type=original.error_type,
        body=original.body,
        response_metadata={"ETag": '"fixture"', "Content-Length": str(len(body))},
    )
    raw_store = RawPayloadStore(tmp_path / "raw")
    metadata_store = MetadataStore(tmp_path / "metadata.duckdb")
    metadata_store.insert_discovery(observation)
    snapshot = capture_snapshot(
        adapter,
        observation,
        result,
        raw_store=raw_store,
        metadata_store=metadata_store,
        crawler_version="test",
    )

    assert snapshot.body_storage_path is not None
    assert raw_store.read(snapshot.body_storage_path) == body
    with duckdb.connect(
        str(metadata_store.database_path), read_only=True
    ) as connection:
        row = connection.execute(
            """
            SELECT response_classification, response_metadata_json
            FROM snapshots
            """
        ).fetchone()
    assert row == (
        "valid_listing",
        '{"Content-Length": "' + str(len(body)) + '", "ETag": "\\"fixture\\""}',
    )
