"""Report metrics from bounded acquisition audit runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from avm.acquisition.audit_report import build_audit_metrics, format_audit_report
from avm.acquisition.metadata import MetadataStore
from avm.acquisition.raw_store import RawPayloadStore
from avm.sources.mogi import MogiAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["mogi"], required=True)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/metadata/acquisition.duckdb"),
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    MetadataStore(args.database).initialize_schema()
    metrics = build_audit_metrics(
        args.database,
        source=args.source,
        raw_store=RawPayloadStore(args.raw_root),
        adapter=MogiAdapter(),
    )
    print(format_audit_report(metrics))
    print("note_disappearance_is_observation_signal_not_transaction=true")
    print("note_payload_change_does_not_identify_changed_fields=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
