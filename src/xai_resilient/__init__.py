"""Zero-dependency stdlib resilient client for the xAI Grok API."""
from __future__ import annotations

from ._cassette import Cassette, CassetteEntry, CassetteRecorder, CassetteTransport
from ._exc import (
    BudgetExceededError,
    CassetteCorrupt,
    CassetteExhausted,
    LedgerError,
    LockTimeout,
    MissingOutputCap,
    StreamBudgetExceeded,
    XaiResilientError,
)
from ._ledger import BudgetLedger, BudgetPolicy, LedgerSnapshot, Reservation
from ._streaming import SSEEvent, SSEDecoder, estimate_tokens, parse_stream_frame
from .breaker import CircuitBreaker, CircuitOpenError
from .budget import BudgetGuard, UsageTotals
from .client import ChatResponse, StreamResult, XaiClient, XaiHttpError
from .redact import PromptLeakError, PromptRedactor

__all__ = [
    "BudgetExceededError",
    "BudgetGuard",
    "BudgetLedger",
    "BudgetPolicy",
    "Cassette",
    "CassetteCorrupt",
    "CassetteEntry",
    "CassetteExhausted",
    "CassetteRecorder",
    "CassetteTransport",
    "ChatResponse",
    "CircuitBreaker",
    "CircuitOpenError",
    "LedgerError",
    "LedgerSnapshot",
    "LockTimeout",
    "MissingOutputCap",
    "PromptLeakError",
    "PromptRedactor",
    "Reservation",
    "SSEDecoder",
    "SSEEvent",
    "StreamBudgetExceeded",
    "StreamResult",
    "UsageTotals",
    "XaiClient",
    "XaiHttpError",
    "XaiResilientError",
    "estimate_tokens",
    "parse_stream_frame",
]
__version__ = "0.2.0"
