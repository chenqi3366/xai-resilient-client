"""Thread-safe session circuit breaker with cooldown recovery."""
from __future__ import annotations

import threading
import time
from typing import Callable


class CircuitOpenError(RuntimeError):
    """Raised when the circuit breaker is open due to repeated upstream failures."""


class CircuitBreaker:
    """Trips open after `fail_threshold` consecutive errors and allows a probe after `cooldown_seconds`."""

    def __init__(
        self,
        *,
        fail_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if fail_threshold < 1:
            raise ValueError("fail_threshold must be >= 1")
        self.fail_threshold = int(fail_threshold)
        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._consec_fails = 0
        self._opened_at: float | None = None

    def before_call(self) -> None:
        with self._lock:
            if self._opened_at is None:
                return
            elapsed = self._clock() - self._opened_at
            if elapsed < self.cooldown_seconds:
                remaining = max(0.0, self.cooldown_seconds - elapsed)
                raise CircuitOpenError(f"Circuit open after {self._consec_fails} failures; retry in {remaining:.1f}s")
            # Cooldown elapsed: allow half-open probe
            self._opened_at = None

    def record_success(self) -> None:
        with self._lock:
            self._consec_fails = 0
            self._opened_at = None

    def record_failure(self) -> bool:
        with self._lock:
            self._consec_fails += 1
            if self._consec_fails >= self.fail_threshold:
                self._opened_at = self._clock()
                return True
            return False

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return False
            return (self._clock() - self._opened_at) < self.cooldown_seconds
