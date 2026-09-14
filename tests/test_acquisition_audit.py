import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pytest

from avm.acquisition.audit import AuditConfig, run_mogi_acquisition_audit
from avm.acquisition.audit_report import (
    PayloadHistoryState,
    build_audit_metrics,
    classify_payload_history,
    format_audit_report,
)
from avm.acquisition.fetcher import FetchResult
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.models import (
    AcquisitionRun,
    DiscoveryObservation,
    FetchOutcome,
)
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.mogi import MogiAdapter

FIXED_TIME = datetime(2026, 9, 13, 1, 0, tzinfo=UTC)
FIXTURES = Path(__file__).parent / "fixtures"


class RecordingFetcher:
    def __init__(self, category_body: bytes, detail_body: bytes) -> None:
        self.category_body = category_body
        self.detail_body = detail_body
        self.urls: list[str] = []

    def fetch(self, request_url: str) -> FetchResult:
        self.urls.append(request_url)
        listing_id = MogiAdapter().extract_raw_listing_id(request_url)
        body = self.category_body
        if listing_id is not None:
            body = self.detail_body.replace(b"22752905", listing_id.encode())
        return make_result(body, request_url=request_url)


def make_result(
    body: bytes | None,
    *,
    request_url: str,
    outcome: FetchOutcome = FetchOutcome.SUCCESS,
    status: int | None = 200,
) -> FetchResult:
    return FetchResult(
        request_url=request_url,
        final_url=request_url,
        fetched_at_utc=FIXED_TIME,
        http_status=status,
        content_type="text/html" if body is not None else None,
        fetch_outcome=outcome,
        error_type=None if outcome is FetchOutcome.SUCCESS else "fixture_failure",
        body=body,
    )


@pytest.mark.parametrize(
    "config",
    [
        AuditConfig(max_pages=3),
        AuditConfig(max_details=31),
        AuditConfig(request_delay_seconds=2.9),
    ],
)
def test_hard_audit_limits(config: AuditConfig) -> None:
    with pytest.raises(ValueError):
        config.validate()


def test_run_manifest_linkage_and_request_limit(tmp_path: Path) -> None:
    adapter = MogiAdapter(clock=lambda: FIXED_TIME)
    fetcher = RecordingFetcher(
        (FIXTURES / "mogi_category.html").read_bytes(),
        (FIXTURES / "mogi_listing.html").read_bytes(),
    )
    metadata = MetadataStore(tmp_path / "audit.duckdb")
    result = run_mogi_acquisition_audit(
        adapter=adapter,
        fetcher=fetcher,
        raw_store=RawPayloadStore(tmp_path / "raw"),
        metadata_store=metadata,
        config=AuditConfig(max_pages=2, max_details=1),
        crawler_version="test",
        run_id="run-manifest",
        clock=lambda: FIXED_TIME,
    )

    assert len(fetcher.urls) == 3
    assert result.details_attempted == 1
    with duckdb.connect(str(metadata.database_path), read_only=True) as connection:
        manifest = connection.execute(
            """
            SELECT status, discovery_pages_requested, detail_limit,
                   request_delay_seconds, listings_discovered,
                   details_attempted, ended_at_utc IS NOT NULL,
                   configuration_json, discovery_urls_json,
                   classification_counts_json
            FROM acquisition_runs WHERE run_id = 'run-manifest'
            """
        ).fetchone()
        discovery_links = connection.execute(
            "SELECT DISTINCT run_id FROM discoveries"
        ).fetchall()
        snapshot_links = connection.execute(
            "SELECT DISTINCT run_id FROM snapshots"
        ).fetchall()
        snapshot_kinds = connection.execute(
            """
            SELECT snapshot_kind, page_or_cursor, response_classification,
                   source_listing_id_raw
            FROM snapshots ORDER BY snapshot_kind, page_or_cursor NULLS LAST
            """
        ).fetchall()
    assert manifest is not None
    assert manifest[:7] == ("completed", 2, 1, 5.0, 2, 1, True)
    assert json.loads(manifest[7])["concurrency"] == 1
    assert json.loads(manifest[7])["retries"] == 0
    assert json.loads(manifest[7])["acquisition_mode"] == "live_manual"
    assert json.loads(manifest[8]) == [
        adapter.DEFAULT_SEARCH_URL,
        adapter.DEFAULT_SEARCH_URL + "?cp=2",
    ]
    assert json.loads(manifest[9]) == {
        "valid_discovery_page": 2,
        "valid_listing": 1,
    }
    assert discovery_links == [("run-manifest",)]
    assert snapshot_links == [("run-manifest",)]
    assert snapshot_kinds[:2] == [
        ("CATEGORY", "1", "valid_discovery_page", None),
        ("CATEGORY", "2", "valid_discovery_page", None),
    ]
    assert snapshot_kinds[2][0] == "DETAIL"
    assert snapshot_kinds[2][2] == "valid_listing"


def test_category_only_audit_persists_raw_category_snapshots(tmp_path: Path) -> None:
    fetcher = RecordingFetcher(
        (FIXTURES / "mogi_category.html").read_bytes(),
        (FIXTURES / "mogi_listing.html").read_bytes(),
    )
    metadata = MetadataStore(tmp_path / "audit.duckdb")
    result = run_mogi_acquisition_audit(
        adapter=MogiAdapter(),
        fetcher=fetcher,
        raw_store=RawPayloadStore(tmp_path / "raw"),
        metadata_store=metadata,
        config=AuditConfig(max_pages=2, max_details=0),
        crawler_version="test",
        run_id="category-only",
        clock=lambda: FIXED_TIME,
    )

    assert fetcher.urls == [
        MogiAdapter.DEFAULT_SEARCH_URL,
        MogiAdapter.DEFAULT_SEARCH_URL + "?cp=2",
    ]
    assert result.details_attempted == 0
    with duckdb.connect(str(metadata.database_path), read_only=True) as connection:
        rows = connection.execute(
            """
            SELECT snapshot_kind, page_or_cursor, body_storage_path,
                   source_listing_id_raw
            FROM snapshots ORDER BY page_or_cursor
            """
        ).fetchall()
    assert len(rows) == 2
    assert all(row[0] == "CATEGORY" for row in rows)
    assert all(row[1] in {"1", "2"} for row in rows)
    assert all(row[2] for row in rows)
    assert all(row[3] is None for row in rows)
    metrics = build_audit_metrics(
        metadata.database_path,
        source="mogi",
        raw_store=RawPayloadStore(tmp_path / "raw"),
        adapter=MogiAdapter(),
    )
    assert metrics.snapshot_count == 0
    assert all(value == 0 for value in metrics.response_counts.values())


def test_block_response_stops_remaining_details(tmp_path: Path) -> None:
    fetcher = RecordingFetcher(
        (FIXTURES / "mogi_category.html").read_bytes(),
        (FIXTURES / "mogi_blocked.html").read_bytes(),
    )
    result = run_mogi_acquisition_audit(
        adapter=MogiAdapter(),
        fetcher=fetcher,
        raw_store=RawPayloadStore(tmp_path / "raw"),
        metadata_store=MetadataStore(tmp_path / "audit.duckdb"),
        config=AuditConfig(max_pages=1, max_details=2),
        crawler_version="test",
        run_id="run-blocked",
        clock=lambda: FIXED_TIME,
    )

    assert len(fetcher.urls) == 2
    assert result.details_attempted == 1
    assert result.status == "stopped_block_or_rate_control"
    assert result.classification_counts["block_or_interstitial"] == 1


def test_payload_history_classification() -> None:
    assert classify_payload_history(["a"]) is PayloadHistoryState.INSUFFICIENT_HISTORY
    assert classify_payload_history(["a", "a"]) is PayloadHistoryState.UNCHANGED
    assert classify_payload_history(["a", "b"]) is PayloadHistoryState.CHANGED


def test_turnover_dedup_response_and_structure_metrics(tmp_path: Path) -> None:
    metadata = MetadataStore(tmp_path / "audit.duckdb")
    raw_store = RawPayloadStore(tmp_path / "raw")
    adapter = MogiAdapter()
    runs = {
        "run-1": ("1", "2"),
        "run-2": ("1", "3"),
        "run-3": ("1", "2", "3"),
    }
    details_by_run = {"run-1": 2, "run-2": 2, "run-3": 5}
    observations: dict[tuple[str, str], DiscoveryObservation] = {}
    for offset, (run_id, listing_ids) in enumerate(runs.items()):
        started = FIXED_TIME + timedelta(days=offset)
        metadata.insert_acquisition_run(
            AcquisitionRun(
                run_id=run_id,
                source="mogi",
                started_at_utc=started,
                configuration={"fixture": True},
                discovery_urls=(adapter.DEFAULT_SEARCH_URL,),
                discovery_pages_requested=1,
                detail_limit=9,
                request_delay_seconds=5,
            )
        )
        for rank, listing_id in enumerate(listing_ids, start=1):
            url_suffix = (
                "changed-url"
                if run_id == "run-2" and listing_id == "1"
                else "listing"
            )
            url = f"https://mogi.vn/test/{url_suffix}-id{listing_id}"
            observation = adapter.discover_from_html(
                f'<html><a href="{url}">fixture</a></html>'.encode(),
                discovery_url=adapter.DEFAULT_SEARCH_URL,
                discovered_at=started,
            )[0]
            observation = replace(
                observation,
                source_listing_id_raw=listing_id,
                rank_on_page=rank,
                run_id=run_id,
            )
            metadata.insert_discovery(observation)
            observations[(run_id, listing_id)] = observation
        metadata.finish_acquisition_run(
            run_id,
            ended_at_utc=started + timedelta(minutes=1),
            status="completed",
            listings_discovered=len(listing_ids),
            details_attempted=details_by_run[run_id],
            classification_counts={},
        )

    listing_fixture = (FIXTURES / "mogi_listing.html").read_bytes()

    def capture(
        run_id: str,
        listing_id: str,
        body: bytes | None,
        *,
        outcome: FetchOutcome = FetchOutcome.SUCCESS,
        status: int | None = 200,
    ) -> None:
        observation = observations[(run_id, listing_id)]
        result = make_result(
            body,
            request_url=observation.listing_url,
            outcome=outcome,
            status=status,
        )
        capture_snapshot(
            adapter,
            observation,
            result,
            raw_store=raw_store,
            metadata_store=metadata,
            crawler_version="test",
        )

    body_a = listing_fixture.replace(b"22752905", b"1")
    body_b = listing_fixture.replace(b"22752905", b"2")
    capture("run-1", "1", body_a)
    capture("run-1", "2", body_b)
    capture("run-2", "1", body_a)
    capture(
        "run-2",
        "3",
        None,
        outcome=FetchOutcome.CONNECTION_ERROR,
        status=None,
    )
    capture("run-3", "1", body_a + b"<!-- changed -->")
    capture("run-3", "2", body_b)
    capture("run-3", "3", (FIXTURES / "mogi_soft_404.html").read_bytes())

    extra_observation = replace(
        observations[("run-3", "1")],
        source_listing_id_raw="4",
        listing_url="https://mogi.vn/test/listing-id4",
    )
    capture_snapshot(
        adapter,
        extra_observation,
        make_result(
            (FIXTURES / "mogi_blocked.html").read_bytes(),
            request_url=extra_observation.listing_url,
        ),
        raw_store=raw_store,
        metadata_store=metadata,
        crawler_version="test",
    )
    unexpected_observation = replace(
        extra_observation,
        source_listing_id_raw="5",
        listing_url="https://mogi.vn/test/listing-id5",
    )
    capture_snapshot(
        adapter,
        unexpected_observation,
        make_result(
            b"<html><body>unexpected fixture</body></html>",
            request_url=unexpected_observation.listing_url,
        ),
        raw_store=raw_store,
        metadata_store=metadata,
        crawler_version="test",
    )

    metrics = build_audit_metrics(
        metadata.database_path,
        source="mogi",
        raw_store=raw_store,
        adapter=adapter,
    )

    assert metrics.total_runs == 3
    assert metrics.unique_listing_ids == 3
    assert metrics.repeated_listing_ids == 3
    assert metrics.transitions[1].new_ids == ("3",)
    assert metrics.transitions[1].disappeared_ids == ("2",)
    assert metrics.transitions[2].reappeared_ids == ("2",)
    assert metrics.listing_ids_with_url_changes == 1
    assert metrics.manifest_details_attempted == 9
    assert metrics.snapshot_count == 9
    assert metrics.snapshot_persistence_rate == pytest.approx(1.0)
    assert metrics.payload_observation_count == 8
    assert metrics.unique_payload_count == 6
    assert metrics.referenced_physical_payload_count == 6
    assert metrics.payload_dedup_ratio == pytest.approx(0.25)
    assert metrics.physical_payload_dedup_ratio == pytest.approx(0.25)
    assert metrics.listings_with_changed_payload == 1
    assert metrics.listings_with_unchanged_payload == 1
    assert metrics.payload_change_rate == pytest.approx(0.5)
    assert metrics.response_counts == {
        "valid_listing": 5,
        "soft_404": 1,
        "block_or_interstitial": 1,
        "unexpected_content": 1,
        "http_or_network_failure": 1,
    }
    assert all(rate == pytest.approx(count / 9) for rate, count in zip(
        metrics.response_rates.values(), metrics.response_counts.values(), strict=True
    ))
    assert metrics.structural.checked_snapshots == 5
    assert metrics.structural.sufficient_count == 5
    report = format_audit_report(metrics)
    assert "disappeared_ids=1" in report
    assert "payload_dedup_ratio=0.250" in report
