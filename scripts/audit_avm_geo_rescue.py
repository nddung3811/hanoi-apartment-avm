"""Audit rescued project coordinates without changing AVM row status."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from avm.modeling.geo_rescue_audit import audit_geo_rescue


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    payload = json.loads(raw)
    rows = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        parser.error("Input JSON must contain a records list")
    result = audit_geo_rescue(rows)
    result["input"] = str(args.input)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
