"""Export TASK21 reference planes without fitting a model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from avm.modeling.luna_21_reference_plane import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
