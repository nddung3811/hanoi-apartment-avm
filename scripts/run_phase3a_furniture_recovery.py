from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.experiments.phase3a_furniture import (  # noqa: E402
    run_candidate_fits,
    run_preflight,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3A furniture recovery train-only OOF"
    )
    parser.add_argument("command", choices=("preflight", "fit"))
    parser.add_argument("--reviewer-gate", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            result = run_preflight(ROOT)
        else:
            if args.reviewer_gate is None:
                parser.error("fit requires --reviewer-gate")
            result = run_candidate_fits(ROOT, reviewer_gate_path=args.reviewer_gate)
    except Exception as exc:
        failure = {
            "schema_version": "avm.phase3a-runner-failure.v1",
            "command": args.command,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
        destination = (
            ROOT / "reports/avm/phase3a_furniture_recovery/run_20261011/failures"
        )
        destination.mkdir(parents=True, exist_ok=True)
        failure_path = destination / f"{args.command}_failure_{time.time_ns()}.json"
        failure["traceback"] = traceback.format_exc()
        failure_path.write_text(
            json.dumps(failure, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
