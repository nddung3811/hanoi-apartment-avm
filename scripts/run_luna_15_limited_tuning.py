"""Run TASK15 full-F2 limited tuning in an isolated delivery directory."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.luna_15_limited_tuning import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
