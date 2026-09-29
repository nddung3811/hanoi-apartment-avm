"""Small filesystem lock for manual acquisition runners."""

from __future__ import annotations

import json
import os
import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path


class InstanceAlreadyRunningError(RuntimeError):
    """Raised before acquisition when another controller owns the lock."""


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            process_query_limited_information,
            False,
            pid,
        )
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@dataclass
class SingleInstanceLock:
    """Own an atomic lock file and recover it when its process is gone."""

    path: Path
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    acquired: bool = field(default=False, init=False)

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "token": self.token,
                "created_at_utc": datetime.now(UTC).isoformat(),
            }
        ).encode("utf-8")
        for _ in range(3):
            try:
                descriptor = os.open(
                    self.path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
            except FileExistsError:
                owner = self._read_owner()
                if owner and _pid_is_running(owner.get("pid", -1)):
                    raise InstanceAlreadyRunningError(
                        f"acquisition runner already active with PID {owner['pid']}"
                    ) from None
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                continue
            try:
                os.write(descriptor, payload)
            finally:
                os.close(descriptor)
            self.acquired = True
            return
        raise InstanceAlreadyRunningError("could not acquire acquisition runner lock")

    def release(self) -> None:
        if not self.acquired:
            return
        owner = self._read_owner()
        if owner and owner.get("token") == self.token:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        self.acquired = False

    def _read_owner(self) -> dict | None:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None
        return value if isinstance(value, dict) else None

    def __enter__(self) -> SingleInstanceLock:
        self.acquire()
        return self

    def __exit__(self, *args: object) -> None:
        self.release()
