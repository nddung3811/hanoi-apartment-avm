"""Target-free CLI for the frozen 7023 DEV T00 deployment bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from avm.modeling.deployment_t00 import predict_targetless_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    args = parser.parse_args()
    with args.input_jsonl.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    predictions = predict_targetless_rows(args.bundle, rows)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in predictions),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
