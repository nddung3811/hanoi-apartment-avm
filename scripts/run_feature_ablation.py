"""Run project/spatial feature ablations on the frozen v0.1 split."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from avm.modeling.ablation import (
    load_feature_rows,
    load_split_artifact,
    run_feature_ablation,
    write_split_artifact,
)
from avm.modeling.baselines import load_model_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-v01",
        type=Path,
        default=Path("data/processed/canonical_v0_1.parquet"),
    )
    parser.add_argument(
        "--canonical-v03",
        type=Path,
        default=Path("data/processed/canonical_v0_3.parquet"),
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=Path("data/processed/baseline_v0_1_split.json"),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    v01_rows = load_model_rows(args.canonical_v01)
    if args.split.exists():
        split = json.loads(args.split.read_text(encoding="utf-8"))
        train_ids = split["train_ids"]
        test_ids = split["test_ids"]
        load_split_artifact(v01_rows, args.split)
    else:
        split = write_split_artifact(v01_rows, args.split, seed=args.seed)
        train_ids = split["train_ids"]
        test_ids = split["test_ids"]
    v03_rows = load_feature_rows(args.canonical_v03)
    if {row.source_listing_id for row in v01_rows} != {
        row.source_listing_id for row in v03_rows
    }:
        raise SystemExit("canonical v0.1 and v0.3 IDs do not match")
    report = run_feature_ablation(
        v03_rows,
        train_ids=train_ids,
        test_ids=test_ids,
        seed=args.seed,
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.reports_dir / f"feature_ablation_v0_3_{stamp}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report["canonical_v01"] = str(args.canonical_v01)
    report["canonical_v03"] = str(args.canonical_v03)
    report["split_artifact"] = str(args.split)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"train={report['train_size']}")
    print(f"test={report['test_size']}")
    print(f"best_model={report['best_model']}")
    print(f"best_enriched_model={report['best_enriched_model']}")
    print(f"report={report_path}")
    print(f"split={args.split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
