"""Cross-process advisory file lock that behaves the same on Windows and Linux.

Design notes (the traps that usually bite):
  * ``msvcrt.locking`` locks bytes of a *handle*, not a process, so a
    ``threading.Lock`` is layered on top for intra-process mutual exclusion.
  * The lock lives in its own ``.lock`` file. The data file is never held open,
    so ``os.replace`` cannot hit ``PermissionError`` on Windows.
  * ``os.kill(pid, 0)`` is **not** a liveness probe on Windows (it maps to
    ``TerminateProcess``), so ``OpenProcess(SYNCHRONIZE)`` is used instead.
  * Lock bytes are written with ``O_BINARY`` to keep CRLF translation out.
"""
from __future__ import annotations

import os
import threading
import time

from ._compat import IS_WINDOWS, O_BINARY
from ._exc import LockTimeout

if IS_WINDOWS:  # pragma: no cover - exercised on the Windows CI leg
    import msvcrt
else:  # pragma: no cover - exercised on the Linux CI leg
    import fcntl


def pid_alive(pid: int) -> bool:
    """True if a process with ``pid`` exists. Never sends a signal."""
    if pid <= 0:
        return False
    if IS_WINDOWS:
        import ctypes

        SYNCHRONIZE = 0x00100000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_owner(lock_path: str) -> tuple[int, int]:
    """Return ``(pid, monotonic_ns)`` recorded by the current holder, or ``(0, 0)``."""
    try:
        with open(lock_path, "rb") as fh:
            raw = fh.read(128)
    except OSError:
        return (0, 0)
    parts = raw.decode("ascii", errors="replace").split()
    if len(parts) < 2:
        return (0, 0)
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return (0, 0)


class PlatformLock:
    """Re-entrant-free advisory lock: ``with PlatformLock(path): ...``.

    With ``reuse_fd=True`` the lock file handle stays open between acquisitions.
    That removes one open/close cycle per transaction, which measurably matters
    on Windows where every new handle is inspected by the AV filter driver.
    The file is never replaced, so a long-lived handle is safe.
    """

    def __init__(
        self, path: str, timeout: float = 10.0, poll: float = 0.02, reuse_fd: bool = True
    ) -> None:
        self.path = str(path)
        self.timeout = float(timeout)
        self.poll = float(poll)
        self.reuse_fd = bool(reuse_fd)
        self._thread_lock = threading.Lock()
        self._fd: int | None = None
        self._held = False

    # -- internals ---------------------------------------------------------
    def _open_fd(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_CREAT | os.O_RDWR | O_BINARY, 0o644)
        return self._fd

    def _try_os_lock(self, fd: int) -> None:
        if IS_WINDOWS:
            os.lseek(fd, 0, os.SEEK_SET)
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # raises OSError when held
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_fd(self, fd: int) -> None:
        if IS_WINDOWS:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)

    def _write_owner(self, fd: int) -> None:
        payload = f"{os.getpid()}\n{time.monotonic_ns()}\n".encode("ascii")
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload)
        try:
            os.ftruncate(fd, len(payload))
        except OSError:  # pragma: no cover - exotic filesystems
            pass

    # -- public ------------------------------------------------------------
    def acquire(self) -> "PlatformLock":
        if not self._thread_lock.acquire(timeout=self.timeout):
            raise LockTimeout(f"thread lock timeout after {self.timeout}s: {self.path}")
        try:
            deadline = time.monotonic() + self.timeout
            while True:
                fd = self._open_fd()
                try:
                    self._try_os_lock(fd)
                except OSError:
                    if not self.reuse_fd:
                        self.close()
                    if time.monotonic() >= deadline:
                        holder_pid, _ = read_owner(self.path)
                        raise LockTimeout(
                            f"lock busy after {self.timeout}s: {self.path} "
                            f"(holder pid={holder_pid}, alive={pid_alive(holder_pid)})"
                        )
                    time.sleep(self.poll)
                    continue
                self._held = True
                self._write_owner(fd)
                return self
        except BaseException:
            self._thread_lock.release()
            raise

    def release(self) -> None:
        if not self._held:
            return
        fd = self._fd
        self._held = False
        try:
            if fd is not None:
                self._unlock_fd(fd)
        finally:
            if not self.reuse_fd:
                self.close()
            self._thread_lock.release()

    def close(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:  # pragma: no cover
                pass

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "PlatformLock":
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


def lock_path_for(data_path: str) -> str:
    """Lock file sits next to the data file but is never the data file itself."""
    return f"{data_path}.lock"
