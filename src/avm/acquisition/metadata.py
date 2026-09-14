"""DuckDB persistence for acquisition provenance metadata."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import duckdb

from avm.acquisition.models import AcquisitionRun, DiscoveryObservation, Snapshot


class MetadataStore:
    """Persist discovery and snapshot rows separately from raw payloads."""

    def __init__(
        self,
        database_path: Path | str = Path("data/metadata/acquisition.duckdb"),
    ) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    def initialize_schema(self) -> None:
        """Create the metadata schema repeatedly without changing existing rows."""

        with duckdb.connect(str(self.database_path)) as connection:
            _ensure_schema(connection)

    def insert_discovery(self, observation: DiscoveryObservation) -> str:
        """Append one discovery observation and return its generated record ID."""

        discovery_id = uuid.uuid4().hex
        with duckdb.connect(str(self.database_path)) as connection:
            _ensure_schema(connection)
            connection.execute(
                """
                INSERT INTO discoveries (
                    discovery_id, source, discovered_at, listing_url,
                    source_listing_id_raw, discovery_url,
                    search_filter_params_json, sort_order, page_or_cursor,
                    rank_on_page, promoted_flag_raw_json, run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    discovery_id,
                    observation.source,
                    observation.discovered_at,
                    observation.listing_url,
                    observation.source_listing_id_raw,
                    observation.discovery_url,
                    _json_text(observation.search_filter_params),
                    observation.sort_order,
                    observation.page_or_cursor,
                    observation.rank_on_page,
                    _json_text(observation.promoted_flag_raw),
                    observation.run_id,
                ],
            )
        return discovery_id

    def insert_snapshot(self, snapshot: Snapshot) -> None:
        """Append one snapshot metadata row."""

        with duckdb.connect(str(self.database_path)) as connection:
            _ensure_schema(connection)
            connection.execute(
                """
                INSERT INTO snapshots (
                    snapshot_id, source, fetched_at_utc, request_url, final_url,
                    source_listing_id_raw, http_status, content_type,
                    fetch_outcome, response_classification, error_type,
                    payload_sha256, body_storage_path, response_metadata_json,
                    crawler_version, run_id, snapshot_kind, page_or_cursor
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    snapshot.snapshot_id,
                    snapshot.source,
                    snapshot.fetched_at_utc,
                    snapshot.request_url,
                    snapshot.final_url,
                    snapshot.source_listing_id_raw,
                    snapshot.http_status,
                    snapshot.content_type,
                    snapshot.fetch_outcome.value,
                    (
                        snapshot.response_classification.value
                        if snapshot.response_classification is not None
                        else None
                    ),
                    snapshot.error_type,
                    snapshot.payload_sha256,
                    snapshot.body_storage_path,
                    _optional_json_text(snapshot.response_metadata),
                    snapshot.crawler_version,
                    snapshot.run_id,
                    snapshot.snapshot_kind,
                    snapshot.page_or_cursor,
                ],
            )

    def insert_acquisition_run(self, run: AcquisitionRun) -> None:
        """Create the immutable starting manifest for one audit run."""

        with duckdb.connect(str(self.database_path)) as connection:
            _ensure_schema(connection)
            connection.execute(
                """
                INSERT INTO acquisition_runs (
                    run_id, source, started_at_utc, ended_at_utc, status,
                    configuration_json, discovery_urls_json,
                    discovery_pages_requested, detail_limit,
                    request_delay_seconds, listings_discovered,
                    details_attempted, classification_counts_json
                ) VALUES (?, ?, ?, NULL, 'running', ?, ?, ?, ?, ?, 0, 0, '{}')
                """,
                [
                    run.run_id,
                    run.source,
                    run.started_at_utc,
                    _json_text(run.configuration),
                    _json_text(run.discovery_urls),
                    run.discovery_pages_requested,
                    run.detail_limit,
                    run.request_delay_seconds,
                ],
            )

    def finish_acquisition_run(
        self,
        run_id: str,
        *,
        ended_at_utc: datetime,
        status: str,
        listings_discovered: int,
        details_attempted: int,
        classification_counts: Mapping[str, int],
    ) -> None:
        """Finalize counters while retaining the original run configuration."""

        with duckdb.connect(str(self.database_path)) as connection:
            _ensure_schema(connection)
            updated = connection.execute(
                """
                UPDATE acquisition_runs
                SET ended_at_utc = ?, status = ?, listings_discovered = ?,
                    details_attempted = ?, classification_counts_json = ?
                WHERE run_id = ?
                RETURNING run_id
                """,
                [
                    ended_at_utc,
                    status,
                    listings_discovered,
                    details_attempted,
                    _json_text(classification_counts),
                    run_id,
                ],
            ).fetchone()
        if updated is None:
            raise ValueError(f"Unknown acquisition run: {run_id}")

    def update_run_detail_validation(
        self,
        run_id: str,
        *,
        details_attempted: int,
        classification_counts: Mapping[str, int],
        status: str | None = None,
    ) -> None:
        """Append post-collection detail-validation counters to a run."""

        with duckdb.connect(str(self.database_path)) as connection:
            _ensure_schema(connection)
            if status is None:
                updated = connection.execute(
                    """
                    UPDATE acquisition_runs
                    SET details_attempted = ?, classification_counts_json = ?
                    WHERE run_id = ?
                    RETURNING run_id
                    """,
                    [
                        details_attempted,
                        _json_text(classification_counts),
                        run_id,
                    ],
                ).fetchone()
            else:
                updated = connection.execute(
                    """
                    UPDATE acquisition_runs
                    SET status = ?, details_attempted = ?,
                        classification_counts_json = ?
                    WHERE run_id = ?
                    RETURNING run_id
                    """,
                    [
                        status,
                        details_attempted,
                        _json_text(classification_counts),
                        run_id,
                    ],
                ).fetchone()
        if updated is None:
            raise ValueError(f"Unknown acquisition run: {run_id}")


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _optional_json_text(value: object | None) -> str | None:
    return None if value is None else _json_text(value)


def _ensure_schema(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS acquisition_runs (
            run_id VARCHAR PRIMARY KEY,
            source VARCHAR NOT NULL,
            started_at_utc TIMESTAMP WITH TIME ZONE NOT NULL,
            ended_at_utc TIMESTAMP WITH TIME ZONE,
            status VARCHAR NOT NULL,
            configuration_json VARCHAR NOT NULL,
            discovery_urls_json VARCHAR NOT NULL,
            discovery_pages_requested INTEGER NOT NULL,
            detail_limit INTEGER NOT NULL,
            request_delay_seconds DOUBLE NOT NULL,
            listings_discovered INTEGER NOT NULL,
            details_attempted INTEGER NOT NULL,
            classification_counts_json VARCHAR NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS discoveries (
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
            promoted_flag_raw_json VARCHAR,
            run_id VARCHAR
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS snapshots (
            snapshot_id VARCHAR PRIMARY KEY,
            source VARCHAR NOT NULL,
            fetched_at_utc TIMESTAMP WITH TIME ZONE NOT NULL,
            request_url VARCHAR NOT NULL,
            final_url VARCHAR,
            source_listing_id_raw VARCHAR,
            http_status INTEGER,
            content_type VARCHAR,
            fetch_outcome VARCHAR NOT NULL,
            response_classification VARCHAR,
            error_type VARCHAR,
            payload_sha256 VARCHAR,
            body_storage_path VARCHAR,
            response_metadata_json VARCHAR,
            crawler_version VARCHAR NOT NULL,
            run_id VARCHAR,
            snapshot_kind VARCHAR NOT NULL DEFAULT 'DETAIL',
            page_or_cursor VARCHAR
        )
        """
    )
    connection.execute(
        "ALTER TABLE snapshots ADD COLUMN IF NOT EXISTS "
        "response_classification VARCHAR"
    )
    connection.execute(
        "ALTER TABLE snapshots ADD COLUMN IF NOT EXISTS "
        "response_metadata_json VARCHAR"
    )
    connection.execute(
        "ALTER TABLE discoveries ADD COLUMN IF NOT EXISTS run_id VARCHAR"
    )
    connection.execute(
        "ALTER TABLE snapshots ADD COLUMN IF NOT EXISTS run_id VARCHAR"
    )
    connection.execute(
        "ALTER TABLE snapshots ADD COLUMN IF NOT EXISTS "
        "snapshot_kind VARCHAR"
    )
    connection.execute(
        "ALTER TABLE snapshots ADD COLUMN IF NOT EXISTS "
        "page_or_cursor VARCHAR"
    )
    connection.execute(
        "UPDATE snapshots SET snapshot_kind = 'DETAIL' "
        "WHERE snapshot_kind IS NULL"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS discoveries_source_time "
        "ON discoveries (source, discovered_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS snapshots_source_time "
        "ON snapshots (source, fetched_at_utc)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS acquisition_runs_source_time "
        "ON acquisition_runs (source, started_at_utc)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS discoveries_run_id ON discoveries (run_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS snapshots_run_id ON snapshots (run_id)"
    )
