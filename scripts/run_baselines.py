"""Run canonical-dataset baselines and write a reproducible JSON report."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from avm.modeling.baselines import load_model_rows, run_baseline_suite


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical",
        type=Path,
        default=Path("data/processed/canonical_v0_1.parquet"),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    rows = load_model_rows(args.canonical)
    report = run_baseline_suite(rows, seed=args.seed, test_size=args.test_size)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = args.reports_dir / f"baseline_v0_1_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"rows={len(rows)}")
    print(f"train={report['train_size']}")
    print(f"test={report['test_size_rows']}")
    print(f"best_model={report['best_model']}")
    print(f"report={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
