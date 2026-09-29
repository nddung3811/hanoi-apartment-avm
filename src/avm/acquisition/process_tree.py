"""Small cross-platform process-tree termination abstraction."""

from __future__ import annotations

import os
import signal
import subprocess
import sys


def terminate_process_tree(pid: int) -> None:
    """Terminate a validated controller worker PID and its descendants."""

    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise ValueError("pid must be a positive integer")
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            check=False,
            capture_output=True,
            text=True,
        )
        return
    os.killpg(os.getpgid(pid), signal.SIGTERM)
