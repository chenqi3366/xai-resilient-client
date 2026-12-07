"""Thread-safe hard token and USD budget guard for unattended agent loops."""
from __future__ import annotations

from dataclasses import dataclass
import threading


class BudgetExceededError(RuntimeError):
    """Raised before dispatch when cumulative token or USD limits are reached."""


@dataclass(frozen=True)
class UsageTotals:
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_usd: float


class BudgetGuard:
    """Enforces strict cumulative token and USD ceilings across a run."""

    def __init__(
        self,
        *,
        max_total_tokens: int | None = None,
        max_usd: float | None = None,
        input_usd_per_1m: float = 3.0,
        output_usd_per_1m: float = 15.0,
    ) -> None:
        self.max_total_tokens = max_total_tokens
        self.max_usd = max_usd
        self.input_usd_per_1m = float(input_usd_per_1m)
        self.output_usd_per_1m = float(output_usd_per_1m)
        self._lock = threading.Lock()
        self._calls = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._estimated_usd = 0.0

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            max(0, prompt_tokens) * self.input_usd_per_1m / 1_000_000.0
            + max(0, completion_tokens) * self.output_usd_per_1m / 1_000_000.0
        )

    def check_before_call(self) -> None:
        with self._lock:
            total = self._prompt_tokens + self._completion_tokens
            if self.max_total_tokens is not None and total >= self.max_total_tokens:
                raise BudgetExceededError(f"Token budget exhausted ({total} >= {self.max_total_tokens})")
            if self.max_usd is not None and self._estimated_usd >= self.max_usd - 1e-12:
                raise BudgetExceededError(f"USD budget exhausted (${self._estimated_usd:.4f} >= ${self.max_usd:.4f})")

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> float:
        cost = self.estimate_cost(prompt_tokens, completion_tokens)
        with self._lock:
            self._calls += 1
            self._prompt_tokens += max(0, int(prompt_tokens))
            self._completion_tokens += max(0, int(completion_tokens))
            self._estimated_usd += cost
        return cost

    def snapshot(self) -> UsageTotals:
        with self._lock:
            return UsageTotals(
                calls=self._calls,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                total_tokens=self._prompt_tokens + self._completion_tokens,
                estimated_usd=self._estimated_usd,
            )
