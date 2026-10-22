"""Seal the mentor submission only after reviewing its source/data/tests."""

import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    tool = root / "mentor_submission/avm_research_v1/tools/freeze_submission.py"
    return subprocess.call([sys.executable, str(tool)], cwd=tool.parent.parent)


if __name__ == "__main__":
    raise SystemExit(main())
