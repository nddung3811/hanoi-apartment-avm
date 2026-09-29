"""Discover Batdongsan project candidates from saved listing HTML only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.acquisition.project_candidates import (  # noqa: E402
    discover_project_candidates,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay saved Batdongsan listing HTML and write project candidates; "
            "no network requests are made."
        )
    )
    parser.add_argument(
        "--snapshot-dir",
        required=True,
        type=Path,
        help="Directory containing saved *.html listing snapshots.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="JSON artifact path for the offline candidate report.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of sorted snapshot files to inspect (default: all).",
    )
    parser.add_argument(
        "--raw-records",
        type=Path,
        help="Frozen raw.json; scan only snapshots referenced by its records.",
    )
    args = parser.parse_args()
    snapshot_paths = None
    if args.raw_records:
        payload = json.loads(args.raw_records.read_text(encoding="utf-8"))
        snapshot_paths = [
            ROOT / str(row["_snapshot_path"]).replace("\\", "/")
            for row in payload["records"]
        ]
    try:
        report = discover_project_candidates(
            args.snapshot_dir,
            args.output,
            limit=args.limit,
            snapshot_paths=snapshot_paths,
        )
    except ValueError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "output": str(args.output),
                "counts": report["counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
