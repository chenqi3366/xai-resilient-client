"""Platform guards and UTC helpers shared by every module."""
from __future__ import annotations

from datetime import datetime, timezone
import os
import sys

IS_WINDOWS = sys.platform == "win32"
IS_POSIX = not IS_WINDOWS

#: Windows 上 os.O_BINARY 存在，POSIX 上没有；统一取 0 便于 os.open 调用。
O_BINARY = getattr(os, "O_BINARY", 0)


def utc_now() -> datetime:
    """Timezone-aware UTC now. Never use `datetime.utcnow()` (naive, deprecated)."""
    return datetime.now(timezone.utc)


def utc_day(now: datetime | None = None) -> str:
    return (now or utc_now()).strftime("%Y-%m-%d")


def utc_month(now: datetime | None = None) -> str:
    return (now or utc_now()).strftime("%Y-%m")


def default_state_dir() -> str:
    """Cross-platform per-user state directory, created on demand."""
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    path = os.path.join(base, "xai_resilient")
    os.makedirs(path, exist_ok=True)
    return path
