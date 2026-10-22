"""Target-free prediction with a frozen full-DEV T00 deployment bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from avm.modeling.deployment_t00 import predict_targetless_rows


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"query_jsonl_row_not_object:{line_number}")
                rows.append(value)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--query-jsonl", required=True, type=Path)
    parser.add_argument("--predictions-jsonl", required=True, type=Path)
    args = parser.parse_args()
    results = predict_targetless_rows(args.bundle, _read_jsonl(args.query_jsonl))
    args.predictions_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions_jsonl.open("x", encoding="utf-8", newline="\n") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
