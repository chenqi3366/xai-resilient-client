"""Cross-process budget ledger with reserve/settle semantics.

The ledger is a single JSON document guarded by an advisory file lock and
written with `os.replace` (atomic on both Windows and Linux). A separate
`.lock` file is used so the JSON file is never held open, which is what makes
`os.replace` safe on Windows.

Two-phase flow:

    reservation = ledger.check_and_reserve(est_usd=0.02, est_tokens=4000)
    try:
        ...actually call the API...
        ledger.settle(reservation.id, usd=0.018, tokens=3800)
    except Exception:
        ledger.release(reservation.id)   # idempotent rollback
        raise

Both `settle` and `release` are idempotent: calling them twice on the same id
is a no-op, so retries cannot double-charge the ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
import tempfile
import time
from typing import Any, Callable
import uuid

from ._compat import default_state_dir, utc_day, utc_month, utc_now
from ._exc import BudgetExceededError, LedgerError
from ._lock import PlatformLock, lock_path_for

SCHEMA_VERSION = 1
_EPS = 1e-9


@dataclass(frozen=True)
class BudgetPolicy:
    """Hard ceilings. `None` means "not limited on this axis"."""

    day_usd: float | None = None
    month_usd: float | None = None
    day_tokens: int | None = None
    month_tokens: int | None = None
    reservation_ttl_s: float = 900.0
    require_output_cap: bool = True


@dataclass(frozen=True)
class Reservation:
    id: str
    usd: float
    tokens: int
    reasoning_tokens: int = 0
    day: str = ""


@dataclass(frozen=True)
class LedgerSnapshot:
    utc_day: str
    utc_month: str
    day_usd: float
    day_tokens: int
    day_reasoning_tokens: int
    month_usd: float
    month_tokens: int
    month_reasoning_tokens: int
    day_calls: int
    month_calls: int
    open_reservations: int
    reserved_usd: float
    reserved_tokens: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "utc_day": self.utc_day,
            "utc_month": self.utc_month,
            "day_usd": round(self.day_usd, 6),
            "day_tokens": self.day_tokens,
            "day_reasoning_tokens": self.day_reasoning_tokens,
            "month_usd": round(self.month_usd, 6),
            "month_tokens": self.month_tokens,
            "month_reasoning_tokens": self.month_reasoning_tokens,
            "day_calls": self.day_calls,
            "month_calls": self.month_calls,
            "open_reservations": self.open_reservations,
            "reserved_usd": round(self.reserved_usd, 6),
            "reserved_tokens": self.reserved_tokens,
        }


def _zero_bucket() -> dict[str, float]:
    return {"usd": 0.0, "tokens": 0, "reasoning_tokens": 0, "calls": 0}


def _fresh(day: str, month: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "utc_day": day,
        "utc_month": month,
        "day": _zero_bucket(),
        "month": _zero_bucket(),
        "reservations": {},
    }


class BudgetLedger:
    """USD / token ledger shared by every process that points at the same file."""

    def __init__(
        self,
        path: str | None = None,
        policy: BudgetPolicy | None = None,
        *,
        lock_timeout: float = 10.0,
        now: Callable[[], datetime] = utc_now,
        wall_clock: Callable[[], float] = time.time,
        durable: bool = False,
    ) -> None:
        self.path = str(path) if path else os.path.join(default_state_dir(), "ledger.json")
        self.policy = policy or BudgetPolicy()
        self.durable = bool(durable)
        self.lock_timeout = float(lock_timeout)
        self._now = now
        self._wall = wall_clock
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        # One long-lived lock object: the OS handle is opened once and reused,
        # which avoids one file open/close per transaction.
        self._lock = PlatformLock(lock_path_for(self.path), timeout=self.lock_timeout)

    # -- persistence -------------------------------------------------------
    def _load(self) -> dict[str, Any]:
        if not os.path.exists(self.path):
            return _fresh(utc_day(self._now()), utc_month(self._now()))
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            raise LedgerError(f"cannot read ledger {self.path}: {exc}") from exc
        if not isinstance(data, dict):
            raise LedgerError(f"ledger {self.path} is not a JSON object")
        schema = data.get("schema")
        if schema is not None and int(schema) > SCHEMA_VERSION:
            raise LedgerError(f"ledger schema {schema} is newer than supported {SCHEMA_VERSION}")
        data.setdefault("schema", SCHEMA_VERSION)
        data.setdefault("day", _zero_bucket())
        data.setdefault("month", _zero_bucket())
        data.setdefault("reservations", {})
        data.setdefault("utc_day", utc_day(self._now()))
        data.setdefault("utc_month", utc_month(self._now()))
        return data

    def _save(self, data: dict[str, Any]) -> None:
        # A fixed temp name lets the OS/AV cache the file metadata instead of
        # scanning a fresh random name on every write. Single writer is
        # guaranteed by the advisory lock, so there is no collision risk.
        tmp = self.path + ".tmp"
        fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(data, fh, ensure_ascii=False, sort_keys=True, indent=2)
                fh.flush()
                if self.durable:
                    # Durability is opt-in: `os.replace` already prevents torn
                    # files, and fsync costs ~10 ms per write on Windows AV
                    # filter drivers. Stale reservations are reclaimed by TTL.
                    os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _transact(self, mutate: Callable[[dict[str, Any]], Any]) -> Any:
        with self._lock:
            data = self._load()
            self._roll(data)
            self._expire(data)
            before = json.dumps(data, sort_keys=True)
            result = mutate(data)
            if json.dumps(data, sort_keys=True) != before:
                self._save(data)
            return result

    # -- rollover / expiry -------------------------------------------------
    def _roll(self, data: dict[str, Any]) -> None:
        day = utc_day(self._now())
        month = utc_month(self._now())
        if data.get("utc_month") != month:
            data["utc_month"] = month
            data["month"] = _zero_bucket()
            data["reservations"] = {}
        if data.get("utc_day") != day:
            data["utc_day"] = day
            data["day"] = _zero_bucket()
            data["reservations"] = {}

    def _expire(self, data: dict[str, Any]) -> None:
        ttl_ns = int(self.policy.reservation_ttl_s * 1_000_000_000)
        cutoff = int(self._wall() * 1_000_000_000) - ttl_ns
        data["reservations"] = {
            rid: item
            for rid, item in data["reservations"].items()
            if int(item.get("at_ns", 0)) >= cutoff
        }

    # -- public API --------------------------------------------------------
    def check_and_reserve(
        self,
        *,
        est_usd: float,
        est_tokens: int,
        est_reasoning_tokens: int = 0,
    ) -> Reservation:
        """Reserve headroom for one call, or raise `BudgetExceededError`."""
        est_usd = max(0.0, float(est_usd))
        est_tokens = max(0, int(est_tokens))
        est_reasoning = max(0, int(est_reasoning_tokens))
        policy = self.policy

        def mutate(data: dict[str, Any]) -> Reservation:
            day_b = data["day"]
            month_b = data["month"]
            reserved_usd = sum(float(r.get("usd", 0.0)) for r in data["reservations"].values())
            reserved_tokens = sum(int(r.get("tokens", 0)) for r in data["reservations"].values())

            if policy.day_usd is not None:
                projected = float(day_b["usd"]) + reserved_usd + est_usd
                if projected > policy.day_usd + _EPS:
                    raise BudgetExceededError(
                        f"daily USD budget would be exceeded: "
                        f"{projected:.4f} > {policy.day_usd:.4f} (reserved {reserved_usd:.4f})"
                    )
            if policy.month_usd is not None:
                projected = float(month_b["usd"]) + reserved_usd + est_usd
                if projected > policy.month_usd + _EPS:
                    raise BudgetExceededError(
                        f"monthly USD budget would be exceeded: "
                        f"{projected:.4f} > {policy.month_usd:.4f}"
                    )
            if policy.day_tokens is not None:
                projected = int(day_b["tokens"]) + reserved_tokens + est_tokens
                if projected > policy.day_tokens:
                    raise BudgetExceededError(
                        f"daily token budget would be exceeded: "
                        f"{projected} > {policy.day_tokens} (reserved {reserved_tokens})"
                    )
            if policy.month_tokens is not None:
                projected = int(month_b["tokens"]) + reserved_tokens + est_tokens
                if projected > policy.month_tokens:
                    raise BudgetExceededError(
                        f"monthly token budget would be exceeded: {projected} > {policy.month_tokens}"
                    )

            rid = uuid.uuid4().hex
            data["reservations"][rid] = {
                "usd": est_usd,
                "tokens": est_tokens,
                "reasoning_tokens": est_reasoning,
                "at_ns": int(self._wall() * 1_000_000_000),
            }
            return Reservation(
                id=rid,
                usd=est_usd,
                tokens=est_tokens,
                reasoning_tokens=est_reasoning,
                day=data["utc_day"],
            )

        return self._transact(mutate)

    def settle(
        self,
        reservation_id: str,
        *,
        usd: float,
        tokens: int,
        reasoning_tokens: int = 0,
    ) -> bool:
        """Convert a reservation into real spend. Returns False if already settled."""
        usd = max(0.0, float(usd))
        tokens = max(0, int(tokens))
        reasoning_tokens = max(0, int(reasoning_tokens))

        def mutate(data: dict[str, Any]) -> bool:
            item = data["reservations"].pop(reservation_id, None)
            if item is None:
                return False
            for bucket in (data["day"], data["month"]):
                bucket["usd"] = float(bucket["usd"]) + usd
                bucket["tokens"] = int(bucket["tokens"]) + tokens
                bucket["reasoning_tokens"] = int(bucket["reasoning_tokens"]) + reasoning_tokens
                bucket["calls"] = int(bucket["calls"]) + 1
            return True

        return self._transact(mutate)

    def release(self, reservation_id: str) -> bool:
        """Roll a reservation back untouched. Returns False if already gone."""

        def mutate(data: dict[str, Any]) -> bool:
            return data["reservations"].pop(reservation_id, None) is not None

        return self._transact(mutate)

    def snapshot(self) -> LedgerSnapshot:
        def mutate(data: dict[str, Any]) -> LedgerSnapshot:
            reserved = data["reservations"].values()
            return LedgerSnapshot(
                utc_day=str(data["utc_day"]),
                utc_month=str(data["utc_month"]),
                day_usd=float(data["day"]["usd"]),
                day_tokens=int(data["day"]["tokens"]),
                day_reasoning_tokens=int(data["day"]["reasoning_tokens"]),
                month_usd=float(data["month"]["usd"]),
                month_tokens=int(data["month"]["tokens"]),
                month_reasoning_tokens=int(data["month"]["reasoning_tokens"]),
                day_calls=int(data["day"]["calls"]),
                month_calls=int(data["month"]["calls"]),
                open_reservations=len(data["reservations"]),
                reserved_usd=sum(float(r.get("usd", 0.0)) for r in reserved),
                reserved_tokens=sum(int(r.get("tokens", 0)) for r in reserved),
            )

        return self._transact(mutate)

    def remaining(self) -> dict[str, float | int | None]:
        snap = self.snapshot()
        policy = self.policy
        return {
            "day_usd": None if policy.day_usd is None else max(0.0, policy.day_usd - snap.day_usd - snap.reserved_usd),
            "month_usd": None if policy.month_usd is None else max(0.0, policy.month_usd - snap.month_usd - snap.reserved_usd),
            "day_tokens": None if policy.day_tokens is None else max(0, policy.day_tokens - snap.day_tokens - snap.reserved_tokens),
            "month_tokens": None if policy.month_tokens is None else max(0, policy.month_tokens - snap.month_tokens - snap.reserved_tokens),
        }
