"""Zero-dependency stdlib resilient client for the xAI Grok API."""
from __future__ import annotations

from .breaker import CircuitBreaker, CircuitOpenError
from .budget import BudgetExceededError, BudgetGuard, UsageTotals
from .client import ChatResponse, XaiClient, XaiHttpError
from .redact import PromptLeakError, PromptRedactor

__all__ = [
    "BudgetExceededError",
    "BudgetGuard",
    "ChatResponse",
    "CircuitBreaker",
    "CircuitOpenError",
    "PromptLeakError",
    "PromptRedactor",
    "UsageTotals",
    "XaiClient",
    "XaiHttpError",
]
__version__ = "0.1.0"
