"""Replay stored Mogi snapshots into a versioned semantic audit batch."""

from __future__ import annotations

import argparse
from pathlib import Path

from avm.acquisition.raw_store import RawPayloadStore
from avm.parsing.batch import build_mogi_semantic_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["mogi"], required=True)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/metadata/acquisition.duckdb"),
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--max-listings", type=int, default=200)
    parser.add_argument("--audit-sample-size", type=int, default=75)
    parser.add_argument(
        "--baseline-report",
        type=Path,
        help="Optional prior report used to produce before/after metrics.",
    )
    args = parser.parse_args()

    result = build_mogi_semantic_batch(
        database_path=args.database,
        raw_store=RawPayloadStore(args.raw_root),
        interim_dir=args.interim_dir,
        reports_dir=args.reports_dir,
        max_listings=args.max_listings,
        audit_sample_size=args.audit_sample_size,
        baseline_report_path=args.baseline_report,
    )
    print(f"batch_id={result.batch_id}")
    print(f"raw_listings={result.raw_listings}")
    print(f"parsed_listings={result.parsed_listings}")
    print(f"parse_errors={result.parse_errors}")
    print(f"parquet={result.parquet_path}")
    print(f"report={result.report_path}")
    print(f"manual_audit={result.audit_sample_path}")
    return 0 if result.parse_errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
