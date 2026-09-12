from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import duckdb

from avm.acquisition.fetcher import FetcherConfig, FetchResult, HttpFetcher
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import DiscoveryObservation, FetchOutcome, Snapshot
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.fixture import FixtureSourceAdapter

FIXED_TIME = datetime(2026, 9, 12, 8, 30, tzinfo=UTC)


def make_observation() -> DiscoveryObservation:
    return DiscoveryObservation(
        source="fixture",
        discovered_at=FIXED_TIME,
        listing_url="https://fixture.invalid/listing/fixture-001",
        source_listing_id_raw="fixture-001",
        discovery_url="https://fixture.invalid/search?page=1",
        search_filter_params={"page": "1", "query": "hanoi apartment"},
        sort_order="relevance",
        page_or_cursor="1",
        rank_on_page=1,
        promoted_flag_raw="false",
    )


def query(database_path: Path, sql: str) -> list[tuple[object, ...]]:
    with duckdb.connect(str(database_path), read_only=True) as connection:
        return connection.execute(sql).fetchall()


def test_deterministic_sha256() -> None:
    body = b"<html>deterministic fixture</html>"
    assert sha256(body).hexdigest() == (
        "a009bbd5a32c6c2ec8d3e7d55246c3d4f36873ed28558e700788c885fce1cc46"
    )


def test_gzip_round_trip(tmp_path: Path) -> None:
    body = b"<html><body>gzip round trip</body></html>"
    stored = RawPayloadStore(tmp_path / "raw").store(
        body, source="fixture", fetched_at_utc=FIXED_TIME
    )

    assert stored.path.suffixes == [".html", ".gz"]
    assert RawPayloadStore(tmp_path / "raw").read(stored.storage_path) == body


def test_immutable_payload_writing(tmp_path: Path) -> None:
    store = RawPayloadStore(tmp_path / "raw")
    body = b"<html>immutable</html>"
    first = store.store(body, source="fixture", fetched_at_utc=FIXED_TIME)
    before = first.path.read_bytes()

    second = store.store(body, source="fixture", fetched_at_utc=FIXED_TIME)

    assert first.created is True
    assert second.created is False
    assert second.path == first.path
    assert first.path.read_bytes() == before


def test_identical_body_storage_deduplication_across_dates(tmp_path: Path) -> None:
    store = RawPayloadStore(tmp_path / "raw")
    body = b"<html>same body</html>"
    first = store.store(body, source="fixture", fetched_at_utc=FIXED_TIME)
    second = store.store(
        body,
        source="fixture",
        fetched_at_utc=FIXED_TIME.replace(day=13),
    )

    assert second.created is False
    assert second.path == first.path
    assert first.storage_path.startswith("fixture/")
    assert first.storage_path.split("/")[1] == first.sha256[:2]
    assert "/2026/" not in first.storage_path
    assert len(list((tmp_path / "raw").rglob("*.html.gz"))) == 1


def test_two_snapshots_reference_one_identical_payload(tmp_path: Path) -> None:
    raw_store = RawPayloadStore(tmp_path / "raw")
    metadata_store = MetadataStore(tmp_path / "metadata.duckdb")
    adapter = FixtureSourceAdapter(
        tmp_path / "fixture.html", clock=lambda: FIXED_TIME
    )
    (tmp_path / "fixture.html").write_bytes(b"<html>fixture listing</html>")
    observation = make_observation()
    body = b"<html>fixture listing</html>"
    results = [
        FetchResult(
            request_url=observation.listing_url,
            final_url=observation.listing_url,
            fetched_at_utc=FIXED_TIME.replace(day=12 + offset),
            http_status=200,
            content_type="text/html",
            fetch_outcome=FetchOutcome.SUCCESS,
            error_type=None,
            body=body,
        )
        for offset in range(2)
    ]

    snapshots = [
        capture_snapshot(
            adapter,
            observation,
            result,
            raw_store=raw_store,
            metadata_store=metadata_store,
            crawler_version="test",
        )
        for result in results
    ]

    assert snapshots[0].payload_sha256 == snapshots[1].payload_sha256
    assert snapshots[0].body_storage_path == snapshots[1].body_storage_path
    assert all(
        raw_store.read(snapshot.body_storage_path or "") == body
        for snapshot in snapshots
    )
    assert len(list((tmp_path / "raw").rglob("*.html.gz"))) == 1
    assert query(
        metadata_store.database_path,
        "SELECT COUNT(*) FROM snapshots",
    ) == [(2,)]


def test_discovery_persistence(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "metadata.duckdb")
    store.initialize_schema()
    record_id = store.insert_discovery(make_observation())

    row = query(
        store.database_path,
        """
        SELECT discovery_id, source, listing_url, search_filter_params_json,
               promoted_flag_raw_json
        FROM discoveries
        """,
    )[0]
    assert row[0] == record_id
    assert row[1:] == (
        "fixture",
        "https://fixture.invalid/listing/fixture-001",
        '{"page": "1", "query": "hanoi apartment"}',
        '"false"',
    )


def test_snapshot_persistence(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "metadata.duckdb")
    snapshot = Snapshot(
        snapshot_id="snapshot-001",
        source="fixture",
        fetched_at_utc=FIXED_TIME,
        request_url="https://fixture.invalid/listing/fixture-001",
        final_url="https://fixture.invalid/listing/fixture-001",
        source_listing_id_raw="fixture-001",
        http_status=200,
        content_type="text/html",
        fetch_outcome=FetchOutcome.SUCCESS,
        error_type=None,
        payload_sha256="a" * 64,
        body_storage_path="fixture/aa/" + "a" * 64 + ".html.gz",
        crawler_version="test",
    )
    store.insert_snapshot(snapshot)

    assert query(
        store.database_path,
        "SELECT snapshot_id, fetch_outcome, payload_sha256 FROM snapshots",
    ) == [("snapshot-001", "success", "a" * 64)]


def test_failed_fetch_metadata(tmp_path: Path) -> None:
    raw_store = RawPayloadStore(tmp_path / "raw")
    metadata_store = MetadataStore(tmp_path / "metadata.duckdb")
    fixture = tmp_path / "missing.html"
    adapter = FixtureSourceAdapter(fixture, clock=lambda: FIXED_TIME)
    result = adapter.fetch_detail(make_observation())

    snapshot = capture_snapshot(
        adapter,
        make_observation(),
        result,
        raw_store=raw_store,
        metadata_store=metadata_store,
        crawler_version="test",
    )

    assert snapshot.fetch_outcome is FetchOutcome.CONNECTION_ERROR
    assert query(
        metadata_store.database_path,
        "SELECT fetch_outcome, error_type, payload_sha256 FROM snapshots",
    ) == [("connection_error", "fixture_read_error", None)]


def test_fixture_adapter(tmp_path: Path) -> None:
    fixture_path = tmp_path / "fixture.html"
    fixture_path.write_bytes(b"<html><h1>Fixture Listing</h1></html>")
    adapter = FixtureSourceAdapter(fixture_path, clock=lambda: FIXED_TIME)

    observation = next(iter(adapter.discover()))
    result = adapter.fetch_detail(observation)

    assert observation.source == "fixture"
    assert observation.source_listing_id_raw == "fixture-001"
    assert result.body == fixture_path.read_bytes()
    assert adapter.validate_response(result) is True


def test_replay_of_stored_raw_response(tmp_path: Path) -> None:
    body = b"<html><h1>Replay me</h1></html>"
    store = RawPayloadStore(tmp_path / "raw")
    stored = store.store(body, source="fixture", fetched_at_utc=FIXED_TIME)

    replayed = store.read(stored.storage_path)

    assert replayed == body


def test_idempotent_metadata_schema_initialization(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "metadata.duckdb")
    store.initialize_schema()
    store.initialize_schema()

    tables = query(
        store.database_path,
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'main'
          AND table_name IN ('acquisition_runs', 'discoveries', 'snapshots')
        ORDER BY table_name
        """,
    )
    assert tables == [
        ("acquisition_runs",),
        ("discoveries",),
        ("snapshots",),
    ]


def test_http_fetcher_classifies_timeout() -> None:
    def timeout_opener(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TimeoutError

    fetcher = HttpFetcher(
        FetcherConfig(
            timeout_seconds=1,
            rate_delay_seconds=0,
            max_retries=0,
            retry_backoff_seconds=0,
        ),
        opener=timeout_opener,
        sleep=lambda _: None,
        clock=lambda: FIXED_TIME,
    )

    result = fetcher.fetch("https://fixture.invalid/listing/fixture-001")

    assert result.fetch_outcome is FetchOutcome.TIMEOUT
    assert result.error_type == "timeout"
    assert result.body is None
