"""CLI for TASK11 fixed-U0 residual LightGBM research."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _main() -> int:
    from avm.modeling.luna_11_residual_lightgbm import main

    return main()


if __name__ == "__main__":
    raise SystemExit(_main())
