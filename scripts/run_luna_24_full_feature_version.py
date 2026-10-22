"""CLI runner for the isolated TASK24 full feature candidate."""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.data.luna_24_full_feature_version import cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(cli())
