"""Validate the offline, curated Hanoi 2025 administrative crosswalk."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.administrative_crosswalk import (  # noqa: E402
    summarize_crosswalk,
    validate_crosswalk,
)

DEFAULT_INPUT = (
    ROOT / "reference/administrative/hanoi_2025_crosswalk_v0_1.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    validation = validate_crosswalk(payload)
    output = {
        "input": str(args.input),
        "valid": validation.ok,
        "errors": list(validation.errors),
        "warnings": list(validation.warnings),
    }
    if validation.ok:
        output["summary"] = summarize_crosswalk(payload)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if validation.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
