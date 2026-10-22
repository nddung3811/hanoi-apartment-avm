"""CLI for TASK10 full-F2 reference diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.luna_10_reference_diagnostics import main


if __name__ == "__main__":
    raise SystemExit(main())
