"""Cross-process lock behaviour on Windows (msvcrt) and Linux (fcntl)."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from xai_resilient import LockTimeout
from xai_resilient._lock import PlatformLock, lock_path_for, pid_alive, read_owner


def test_lock_is_exclusive_in_process(tmp_path):
    path = lock_path_for(str(tmp_path / "state.json"))
    outer = PlatformLock(path, timeout=1.0)
    outer.acquire()
    try:
        inner = PlatformLock(path, timeout=0.2, poll=0.01)
        with pytest.raises(LockTimeout):
            inner.acquire()
    finally:
        outer.release()

    # After release the same file can be locked again, and the owner record is
    # readable once the byte range is no longer held.
    again = PlatformLock(path, timeout=1.0)
    again.acquire()
    again.release()
    pid, ns = read_owner(path)
    assert pid == os.getpid()
    assert ns > 0


def test_pid_alive_does_not_signal(tmp_path):
    assert pid_alive(os.getpid()) is True
    # A very high pid is virtually never in use, and probing must not kill anything
    assert pid_alive(2_147_483_600) is False
    assert pid_alive(0) is False
    assert pid_alive(-1) is False


_HOLD_SCRIPT = """
import sys, time
sys.path.insert(0, sys.argv[1])
from xai_resilient._lock import PlatformLock
with PlatformLock(sys.argv[2], timeout=30):
    print("locked", flush=True)
    time.sleep(float(sys.argv[3]))
"""


def test_lock_blocks_other_processes(tmp_path):
    path = lock_path_for(str(tmp_path / "shared.json"))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD_SCRIPT, str(ROOT / "src"), path, "0.35"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "locked"

    started = time.monotonic()
    contender = PlatformLock(path, timeout=5.0, poll=0.02)
    contender.acquire()
    waited = time.monotonic() - started
    contender.release()
    proc.communicate(timeout=30)
    assert proc.returncode == 0
    assert waited >= 0.2, f"lock was not held across processes (waited {waited:.3f}s)"
