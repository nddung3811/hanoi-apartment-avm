"""Prepare TASK25 final validation/test evaluation with fail-closed label access."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.luna_25_final_evaluation import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
