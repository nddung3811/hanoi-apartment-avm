"""Build project source records from previously stored HTML, without network use."""

from __future__ import annotations

import argparse
from pathlib import Path

from avm.acquisition.project_replay import replay_project_snapshots
from avm.parsing.batdongsan_project import PARSER_VERSION

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--snapshot-root", required=True, type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / f"data/processed/batdongsan_project_source_records_{PARSER_VERSION}.json",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT
        / f"data/quality/batdongsan_project_replay_report_{PARSER_VERSION}.json",
    )
    args = parser.parse_args()
    report = replay_project_snapshots(
        args.manifest, args.snapshot_root, args.output, args.report
    )
    print(f"directory_records={report['directory_records']}")
    print(f"detail_records={report['detail_records']}")
    print(f"output={args.output}")
    print(f"report={args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
