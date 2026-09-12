"""DuckDB persistence for acquisition provenance metadata."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import duckdb

from avm.acquisition.models import DiscoveryObservation, Snapshot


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
                    rank_on_page, promoted_flag_raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    crawler_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                ],
            )


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _optional_json_text(value: object | None) -> str | None:
    return None if value is None else _json_text(value)


def _ensure_schema(connection: duckdb.DuckDBPyConnection) -> None:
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
            promoted_flag_raw_json VARCHAR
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
            crawler_version VARCHAR NOT NULL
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
        "CREATE INDEX IF NOT EXISTS discoveries_source_time "
        "ON discoveries (source, discovered_at)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS snapshots_source_time "
        "ON snapshots (source, fetched_at_utc)"
    )
