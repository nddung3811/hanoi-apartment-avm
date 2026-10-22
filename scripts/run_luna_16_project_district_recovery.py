"""Run TASK16 project-to-legacy-district recovery as a private candidate lane."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.luna_16_project_district_recovery import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        help="Unique run label; a new output directory is required and existing runs are never overwritten.",
    )
    args = parser.parse_args()
    run_id = args.run_id or "run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    command = "python scripts/run_luna_16_project_district_recovery.py" + (f" --run-id {args.run_id}" if args.run_id else "")
    print(json.dumps(run(run_id, command), ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
