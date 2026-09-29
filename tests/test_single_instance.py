import json
import os
from pathlib import Path

import pytest

from avm.acquisition.single_instance import (
    InstanceAlreadyRunningError,
    SingleInstanceLock,
    _pid_is_running,
)


def test_single_instance_acquisition_and_release(tmp_path: Path) -> None:
    path = tmp_path / "pilot.lock"

    with SingleInstanceLock(path):
        assert path.exists()

    assert not path.exists()


def test_current_pid_is_running() -> None:
    assert _pid_is_running(os.getpid()) is True


def test_second_instance_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "pilot.lock"
    first = SingleInstanceLock(path)
    first.acquire()

    with pytest.raises(InstanceAlreadyRunningError, match=str(os.getpid())):
        SingleInstanceLock(path).acquire()

    first.release()


def test_stale_lock_is_recovered(tmp_path: Path) -> None:
    path = tmp_path / "pilot.lock"
    path.write_text(
        json.dumps({"pid": 2_147_483_647, "token": "stale"}),
        encoding="utf-8",
    )

    lock = SingleInstanceLock(path)
    lock.acquire()

    owner = json.loads(path.read_text(encoding="utf-8"))
    assert owner["pid"] == os.getpid()
    assert owner["token"] == lock.token
    lock.release()
    assert not path.exists()


def test_exception_cleanup_releases_lock(tmp_path: Path) -> None:
    path = tmp_path / "pilot.lock"

    with pytest.raises(RuntimeError, match="boom"):
        with SingleInstanceLock(path):
            raise RuntimeError("boom")

    assert not path.exists()
