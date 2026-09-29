"""Replay the frozen Batdongsan listings offline into a versioned revision."""

from __future__ import annotations

import argparse
from pathlib import Path

from avm.parsing.listing_replay import (
    DEFAULT_SNAPSHOT_DIR,
    replay_listing_snapshot,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    artifact = replay_listing_snapshot(
        args.snapshot_dir,
        project_root=args.project_root,
        output_path=args.output,
    )
    coverage = artifact["coverage"]
    print(f"revision_id={artifact['revision_id']}")
    print(f"requested_listings={coverage['requested_listings']}")
    print(f"parsed={coverage['parsed']}")
    print(f"parse_failed={coverage['parse_failed']}")
    output = args.output or (
        args.project_root
        / "data/processed/batdongsan_listing_revisions"
        / f"{artifact['schema_version']}__{artifact['revision_id']}.json"
    )
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
