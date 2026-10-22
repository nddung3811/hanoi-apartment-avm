# ruff: noqa: E402, I001
"""Run TASK17 project identity recovery on explicitly pinned inputs."""

from __future__ import annotations

import os
import sys


os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from avm.modeling.luna_17_project_identity_recovery import run


if __name__ == "__main__":
    print(run())
