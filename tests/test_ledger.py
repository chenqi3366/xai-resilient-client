"""Budget ledger: reserve/settle, ceilings, rollover, TTL expiry, cross-process safety."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from xai_resilient import BudgetExceededError, BudgetLedger, BudgetPolicy


def _ledger(tmp_path: Path, **policy_kwargs) -> BudgetLedger:
    return BudgetLedger(str(tmp_path / "ledger.json"), BudgetPolicy(**policy_kwargs))


def test_reserve_settle_and_ceiling(tmp_path):
    ledger = _ledger(tmp_path, day_usd=1.0)
    r1 = ledger.check_and_reserve(est_usd=0.40, est_tokens=1000)
    r2 = ledger.check_and_reserve(est_usd=0.40, est_tokens=1000)
    snap = ledger.snapshot()
    assert snap.open_reservations == 2
    assert abs(snap.reserved_usd - 0.80) < 1e-9
    assert snap.day_usd == 0.0  # reservations are not spend yet

    with pytest.raises(BudgetExceededError):
        ledger.check_and_reserve(est_usd=0.30, est_tokens=1000)

    assert ledger.settle(r1.id, usd=0.35, tokens=940, reasoning_tokens=140) is True
    snap = ledger.snapshot()
    assert abs(snap.day_usd - 0.35) < 1e-9
    assert snap.day_tokens == 940
    assert snap.day_reasoning_tokens == 140
    assert snap.day_calls == 1

    # Idempotent: settling twice must not double-charge
    assert ledger.settle(r1.id, usd=0.35, tokens=940) is False
    assert abs(ledger.snapshot().day_usd - 0.35) < 1e-9

    # Releasing is idempotent too
    assert ledger.release(r2.id) is True
    assert ledger.release(r2.id) is False
    assert ledger.snapshot().open_reservations == 0


def test_month_ceiling_and_token_ceiling(tmp_path):
    ledger = _ledger(tmp_path, month_usd=0.10, day_tokens=500)
    with pytest.raises(BudgetExceededError):
        ledger.check_and_reserve(est_usd=0.20, est_tokens=10)
    with pytest.raises(BudgetExceededError):
        ledger.check_and_reserve(est_usd=0.01, est_tokens=600)
    ok = ledger.check_and_reserve(est_usd=0.01, est_tokens=400)
    assert ok.tokens == 400


def test_day_rollover_resets_counters(tmp_path):
    clock = {"now": datetime(2026, 12, 9, 23, 59, tzinfo=timezone.utc)}
    ledger = BudgetLedger(
        str(tmp_path / "ledger.json"),
        BudgetPolicy(day_usd=1.0, month_usd=5.0),
        now=lambda: clock["now"],
    )
    r = ledger.check_and_reserve(est_usd=0.5, est_tokens=100)
    ledger.settle(r.id, usd=0.5, tokens=100)
    assert ledger.snapshot().day_usd == 0.5

    clock["now"] += timedelta(minutes=2)  # crosses UTC midnight
    snap = ledger.snapshot()
    assert snap.utc_day == "2026-12-10"
    assert snap.day_usd == 0.0
    assert snap.month_usd == 0.5  # month bucket survives a day rollover
    # Open reservations belong to the old day and must not block the new one
    assert snap.open_reservations == 0

    ledger.check_and_reserve(est_usd=0.9, est_tokens=100)  # fits again


def test_month_rollover_clears_both_buckets(tmp_path):
    clock = {"now": datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)}
    ledger = BudgetLedger(
        str(tmp_path / "ledger.json"), BudgetPolicy(month_usd=5.0), now=lambda: clock["now"]
    )
    r = ledger.check_and_reserve(est_usd=2.0, est_tokens=10)
    ledger.settle(r.id, usd=2.0, tokens=10)
    clock["now"] += timedelta(minutes=2)
    snap = ledger.snapshot()
    assert snap.utc_month == "2027-01"
    assert snap.month_usd == 0.0


def test_stale_reservation_expires(tmp_path):
    wall = {"t": 1_000.0}
    ledger = BudgetLedger(
        str(tmp_path / "ledger.json"),
        BudgetPolicy(day_usd=1.0, reservation_ttl_s=10.0),
        wall_clock=lambda: wall["t"],
    )
    ledger.check_and_reserve(est_usd=0.9, est_tokens=10)
    with pytest.raises(BudgetExceededError):
        ledger.check_and_reserve(est_usd=0.5, est_tokens=10)

    wall["t"] += 11.0  # let the reservation go stale
    snap = ledger.snapshot()
    assert snap.open_reservations == 0
    ledger.check_and_reserve(est_usd=0.5, est_tokens=10)


def test_corrupt_ledger_raises(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text("{not json", encoding="utf-8")
    ledger = BudgetLedger(str(path))
    with pytest.raises(Exception):
        ledger.snapshot()


_CONCURRENT_SCRIPT = """
import sys
sys.path.insert(0, sys.argv[1])
from xai_resilient import BudgetLedger, BudgetPolicy, BudgetExceededError
ledger = BudgetLedger(sys.argv[2], BudgetPolicy(day_usd=1.0))
try:
    ledger.check_and_reserve(est_usd=0.2, est_tokens=10)
except BudgetExceededError:
    print("denied")
else:
    print("granted")
"""


@pytest.mark.skipif(os.name == "nt" and not sys.executable, reason="needs a python binary")
def test_concurrent_processes_cannot_overspend(tmp_path):
    ledger_path = str(tmp_path / "shared.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _CONCURRENT_SCRIPT, str(ROOT / "src"), ledger_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(8)
    ]
    results = [p.communicate(timeout=90)[0].strip() for p in procs]
    for p in procs:
        assert p.returncode == 0
    assert results.count("granted") == 5  # 5 * 0.2 == 1.0 exactly
    assert results.count("denied") == 3
    snap = BudgetLedger(ledger_path, BudgetPolicy(day_usd=1.0)).snapshot()
    assert snap.open_reservations == 5
    assert abs(snap.reserved_usd - 1.0) < 1e-9
