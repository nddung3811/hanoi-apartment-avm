"""Build evidence-only review buckets for uncertain AVM listings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from avm.modeling.uncertain_semantics_audit import audit_uncertain_semantics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modeling", required=True, type=Path)
    parser.add_argument("--frozen-raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    modeling_raw = args.modeling.read_bytes()
    frozen_raw = args.frozen_raw.read_bytes()
    modeling = json.loads(modeling_raw)
    raw = json.loads(frozen_raw)
    result = audit_uncertain_semantics(modeling["records"], raw["records"])
    result["modeling_sha256"] = hashlib.sha256(modeling_raw).hexdigest()
    result["frozen_raw_sha256"] = hashlib.sha256(frozen_raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
