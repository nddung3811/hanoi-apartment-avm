"""Run TASK 09c feature, label, and scope correction lanes independently."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.luna_09c_correction_evaluation import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        help="Unique run label; defaults to the current UTC timestamp and is never used to infer the latest run.",
    )
    args = parser.parse_args()
    run_id = args.run_id or "run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result = run(run_id, "python scripts/run_luna_09c_correction_evaluation.py" + (f" --run-id {args.run_id}" if args.run_id else ""))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
