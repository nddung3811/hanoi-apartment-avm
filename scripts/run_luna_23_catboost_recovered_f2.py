"""Run TASK23 CatBoost recovered F2 with fixed pins and no test partition."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.luna_23_catboost_recovered_f2 import run_experiment  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    output = run_experiment(args.run_id)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
