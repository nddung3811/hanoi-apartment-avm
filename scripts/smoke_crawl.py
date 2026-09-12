"""Run the offline acquisition foundation smoke pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from avm.acquisition.fetcher import FetcherConfig
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.pipeline import capture_snapshot
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.fixture import FixtureSourceAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["fixture"], required=True)
    parser.parse_args()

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


if __name__ == "__main__":
    raise SystemExit(main())
