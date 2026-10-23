"""Run EDA and a gated temporal/cluster-disjoint AVM experiment offline."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from avm.modeling.offline_experiment import (
    MODEL_NAMES,
    eda_report,
    freeze_split_manifest,
    load_experiment_rows,
    run_offline_experiment,
    sha256_file,
)
from avm.timestamp_evidence import VERIFIED_TIMESTAMP_PROVENANCE

TRUSTED_TIME_PROVENANCE = {
    "crawler_acquisition_time",
    "operator_supplied",
    VERIFIED_TIMESTAMP_PROVENANCE,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/avm"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-share", type=float, default=0.15)
    parser.add_argument("--test-share", type=float, default=0.15)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument(
        "--freeze-only", action="store_true",
        help="Freeze a split without fitting models; requires --split-manifest.",
    )
    parser.add_argument(
        "--city", help="Required for real multi-city training inputs; select one city."
    )
    parser.add_argument(
        "--trusted-time-only",
        action="store_true",
        help="Exclude provisional timestamp rows before temporal validation.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        help="Model names to compare; default is all installed models plus baselines.",
    )
    parser.add_argument(
        "--eda-only",
        action="store_true",
        help="Validate the input contract and write only an EDA report.",
    )
    args = parser.parse_args()
    if args.freeze_only and (args.split_manifest is None or args.eda_only):
        parser.error("--freeze-only requires --split-manifest and a training cohort")

    all_rows = load_experiment_rows(args.input)
    rows = tuple(row for row in all_rows if args.city is None or row.city == args.city)
    if args.trusted_time_only:
        rows = tuple(
            row
            for row in rows
            if row.observed_at_provenance in TRUSTED_TIME_PROVENANCE
        )
    if not rows:
        parser.error("No observations remain after city/timestamp filters")
    if args.freeze_only:
        manifest = freeze_split_manifest(
            rows, validation_share=args.validation_share, test_share=args.test_share
        )
        args.split_manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.split_manifest.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        print(args.split_manifest)
        return 0
    manifest = None
    if args.split_manifest is not None and not args.eda_only:
        manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = args.reports_dir / f"offline_avm_{stamp}"
    metadata = {
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "city_filter": args.city,
        "trusted_time_only": args.trusted_time_only,
        "input_rows": len(all_rows),
        "filtered_rows": len(rows),
        "evaluation_scope": "diagnostic_current_crawl_not_deployment_validation",
    }
    eda = {**metadata, **eda_report(rows)}
    outputs = [(Path(f"{prefix}_eda.json"), eda)]
    if not args.eda_only:
        experiment, split = run_offline_experiment(
            rows, seed=args.seed, models=tuple(args.models) if args.models else None,
            validation_share=args.validation_share, test_share=args.test_share,
            split_manifest=manifest,
        )
        outputs.extend(
            [
                (Path(f"{prefix}_experiment.json"), {**metadata, **experiment}),
                (Path(f"{prefix}_split.json"), {**metadata, **split}),
            ]
        )
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    for path, payload in outputs:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
