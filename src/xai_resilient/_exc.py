"""Public exception types. Kept in one module so callers can catch a single root."""
from __future__ import annotations


class XaiResilientError(RuntimeError):
    """Root of every error raised by this package."""


class BudgetExceededError(XaiResilientError):
    """Raised before dispatch when a hard budget limit would be crossed."""


class MissingOutputCap(BudgetExceededError):
    """A USD cap is configured but neither max_tokens nor max_output_tokens was set.

    Guessing an output cap would make the worst-case cost unbounded, so the
    client refuses to dispatch instead.
    """


class StreamBudgetExceeded(BudgetExceededError):
    """A streaming response ran past its reserved output budget and was cut off."""


class LedgerError(XaiResilientError):
    """The on-disk budget ledger is unreadable, corrupt, or from a newer schema."""


class ReservationNotFound(LedgerError):
    """A settlement referenced a reservation id the ledger does not know about."""


class CassetteExhausted(XaiResilientError):
    """Replay asked for more HTTP interactions than the cassette recorded."""


class CassetteCorrupt(CassetteExhausted):
    """The cassette file is not valid JSONL or is missing required fields."""


class LockTimeout(XaiResilientError):
    """The cross-process lock could not be acquired before the deadline."""


class DoctorFailure(XaiResilientError):
    """A doctor check failed hard enough to abort the run."""
