"""`doctor` self-check: offline-safe, machine-readable, and leak-proof."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from xai_resilient import BudgetLedger, BudgetPolicy
from xai_resilient import doctor
from xai_resilient.doctor import FAIL, OK, SKIP, WARN


def test_offline_scan_never_fails_on_runtime_facts():
    checks = doctor.run_checks(offline=True, api_key="xai-" + "a" * 32)
    names = [c.name for c in checks]
    assert names[0] == "python-runtime"
    assert "ledger" in names
    # Runtime and key shape must pass on any supported interpreter
    by_name = {c.name: c for c in checks}
    assert by_name["python-runtime"].status == OK
    assert by_name["api-key"].status == OK
    assert by_name["dns"].status == SKIP
    assert doctor.exit_code(checks) in (0, 1), [
        (c.name, c.status, c.detail) for c in checks if c.status == FAIL
    ]


def test_missing_key_is_a_hard_failure():
    checks = doctor.run_checks(offline=True, api_key="")
    by_name = {c.name: c for c in checks}
    assert by_name["api-key"].status == FAIL
    assert doctor.exit_code(checks) == 2


def test_json_output_is_parseable_and_has_exit_code():
    checks = doctor.run_checks(offline=True, api_key="xai-" + "b" * 32)
    payload = json.loads(doctor.render_json(checks))
    assert payload["version"]
    assert isinstance(payload["exit_code"], int)
    assert len(payload["checks"]) >= 6
    assert all({"name", "status", "detail"} <= set(c) for c in payload["checks"])


def test_fingerprint_never_contains_the_secret():
    secret = "xai-abcdefghijklmnopqrstuvwxyz0123456789"
    fp = doctor.fingerprint(secret)
    assert secret not in fp
    assert len(fp) < 40
    assert "len" in fp


def test_render_json_leaks_no_key_material():
    secret = "xai-" + "z" * 40
    checks = doctor.run_checks(offline=True, api_key=secret)
    blob = doctor.render_json(checks)
    assert secret not in blob
    assert "z" * 40 not in blob


def test_ledger_check_reports_open_reservations(tmp_path):
    ledger = BudgetLedger(str(tmp_path / "ledger.json"), BudgetPolicy(day_usd=2.0))
    ledger.check_and_reserve(est_usd=0.25, est_tokens=100)
    checks = doctor.run_checks(offline=True, api_key="xai-" + "c" * 32, ledger=ledger)
    entry = {c.name: c for c in checks}["ledger"]
    assert entry.status == OK
    assert entry.data["snapshot"]["open_reservations"] == 1
    assert entry.data["path"].endswith("ledger.json")


def test_main_cli_prints_json_and_returns_code(capsys):
    code = doctor.main(["--offline", "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == payload["exit_code"]
    assert code in (0, 1, 2)


def test_cli_help_exits_zero(capsys):
    assert doctor.main(["--help"]) == 0
    assert "doctor" in capsys.readouterr().out
