"""Unit tests for xai-resilient-client."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from xai_resilient import (
    BudgetExceededError,
    BudgetGuard,
    CircuitBreaker,
    CircuitOpenError,
    PromptLeakError,
    PromptRedactor,
    XaiClient,
    XaiHttpError,
)


def _ok_payload(text: str = "pong", p_tok: int = 1000, c_tok: int = 500) -> str:
    return json.dumps({
        "model": "grok-3-mini",
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok},
    })


def test_stdlib_only_imports():
    stdlib = set(sys.stdlib_module_names) | {"__future__", "xai_resilient"}
    for py_file in (ROOT / "src" / "xai_resilient").glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in stdlib
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    assert node.module.split(".")[0] in stdlib


def test_chat_success_and_budget_cap():
    def _post(url, body, headers, timeout):
        assert url.endswith("/chat/completions")
        assert headers["Authorization"] == "Bearer test-key"
        return 200, _ok_payload("done", p_tok=500, c_tok=500)

    budget = BudgetGuard(max_total_tokens=1000, input_usd_per_1m=2.0, output_usd_per_1m=10.0)
    client = XaiClient(api_key="test-key", budget=budget, http_post=_post)
    resp = client.chat([{"role": "user", "content": "ping"}])
    assert resp.content == "done"
    assert resp.prompt_tokens == 500
    assert resp.completion_tokens == 500
    assert budget.snapshot().total_tokens == 1000

    # Next call is blocked cleanly BEFORE HTTP dispatch
    with pytest.raises(BudgetExceededError):
        client.chat([{"role": "user", "content": "one more"}])


def test_retry_on_429_and_fail_fast_on_401():
    attempts = {"n": 0}

    def _flaky(url, body, headers, timeout):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return 429, "rate limited"
        return 200, _ok_payload("recovered")

    client = XaiClient(api_key="test-key", max_retries=3, backoff_base=0.0, http_post=_flaky)
    resp = client.chat([{"role": "user", "content": "hi"}])
    assert resp.content == "recovered"
    assert attempts["n"] == 3

    auth_calls = {"n": 0}

    def _unauth(url, body, headers, timeout):
        auth_calls["n"] += 1
        return 401, "invalid api key"

    client_401 = XaiClient(api_key="bad", max_retries=3, backoff_base=0.0, http_post=_unauth)
    with pytest.raises(XaiHttpError) as ei:
        client_401.chat([{"role": "user", "content": "hi"}])
    assert ei.value.status == 401
    assert auth_calls["n"] == 1


def test_circuit_breaker_opens_and_recovers_after_cooldown():
    now = {"t": 100.0}
    breaker = CircuitBreaker(fail_threshold=2, cooldown_seconds=30.0, clock=lambda: now["t"])

    def _down(url, body, headers, timeout):
        return 503, "service unavailable"

    client = XaiClient(api_key="k", max_retries=2, backoff_base=0.0, breaker=breaker, http_post=_down)
    with pytest.raises(XaiHttpError):
        client.chat([{"role": "user", "content": "hi"}])
    assert breaker.is_open is True

    with pytest.raises(CircuitOpenError):
        client.chat([{"role": "user", "content": "hi again"}])

    # Advance past cooldown -> half-open probe allowed
    now["t"] += 31.0
    assert breaker.is_open is False
    breaker.before_call()


def test_prompt_redactor_mask_and_block():
    sent_bodies: list[dict] = []

    def _capture(url, body, headers, timeout):
        sent_bodies.append(json.loads(body.decode("utf-8")))
        return 200, _ok_payload("ok")

    client_mask = XaiClient(api_key="k", redactor=PromptRedactor(mode="mask"), http_post=_capture)
    client_mask.chat([{"role": "user", "content": "debug key xai-abcdefghijklmnop1234 and account_id=ACC9988"}])
    sent_content = sent_bodies[0]["messages"][0]["content"]
    assert "xai-abcdefghijklmnop1234" not in sent_content
    assert "ACC9988" not in sent_content
    assert "[REDACTED:XAI_KEY]" in sent_content

    client_block = XaiClient(api_key="k", redactor=PromptRedactor(mode="block"), http_post=_capture)
    with pytest.raises(PromptLeakError):
        client_block.chat([{"role": "user", "content": "password=supersecretvalue"}])


def test_dry_run_skips_network():
    def _boom(*args, **kwargs):
        raise AssertionError("network must not be called in dry_run")

    client = XaiClient(api_key="", http_post=_boom)
    resp = client.chat([{"role": "user", "content": "hello"}], dry_run=True)
    assert resp.content == "[dry-run]"
