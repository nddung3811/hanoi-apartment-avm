"""CLI runner cho TASK20 recovered dataset version."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.data.luna_20_dataset_version import cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(cli())
