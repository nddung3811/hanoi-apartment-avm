"""Run TASK21 recovered F2 evaluation with explicit dataset version20 pin."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.luna_21_recovered_f2 import main  # noqa: E402, I001


if __name__ == "__main__":
    raise SystemExit(main())
