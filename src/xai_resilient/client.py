"""Zero-dependency stdlib client for xAI's OpenAI-compatible Chat Completions API."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import random
import time
from typing import Callable, Mapping, Sequence
from urllib import error as urlerror
from urllib import request as urlrequest

from .breaker import CircuitBreaker
from .budget import BudgetGuard
from .redact import PromptRedactor

DEFAULT_BASE_URL = "https://api.x.ai/v1"
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


class XaiHttpError(RuntimeError):
    """HTTP error returned by the xAI API."""

    def __init__(self, status: int, body: str) -> None:
        self.status = int(status)
        self.body = body
        super().__init__(f"xAI API HTTP {status}: {body[:240]}")


@dataclass(frozen=True)
class ChatResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_usd: float
    raw: dict


def _stdlib_post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> tuple[int, str]:
    req = urlrequest.Request(url, data=body, headers=headers, method="POST")
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urlerror.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return int(exc.code), err_body


class XaiClient:
    """Stdlib-only Grok API client with budget caps, retries, circuit breaker, and redaction."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        default_model: str = "grok-3-mini",
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_base: float = 0.6,
        budget: BudgetGuard | None = None,
        breaker: CircuitBreaker | None = None,
        redactor: PromptRedactor | None = None,
        http_post: Callable[[str, bytes, dict[str, str], float], tuple[int, str]] = _stdlib_post,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("XAI_API_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.backoff_base = float(backoff_base)
        self.budget = budget or BudgetGuard()
        self.breaker = breaker or CircuitBreaker()
        self.redactor = redactor or PromptRedactor(mode="mask")
        self._http_post = http_post

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        dry_run: bool = False,
    ) -> ChatResponse:
        """Send a chat completion request guarded by redactor, budget cap, and circuit breaker."""
        self.budget.check_before_call()
        self.breaker.before_call()

        sanitized = self.redactor.sanitize_messages([dict(m) for m in messages])
        chosen_model = model or self.default_model

        if dry_run:
            return ChatResponse(
                content="[dry-run]",
                model=chosen_model,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_usd=0.0,
                raw={"dry_run": True, "messages": sanitized},
            )

        if not self.api_key:
            raise ValueError("XAI_API_KEY is not configured")

        payload: dict[str, object] = {
            "model": chosen_model,
            "messages": sanitized,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)

        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "xai-resilient-client/0.1.0",
        }

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                status, resp_text = self._http_post(url, body, headers, self.timeout)
                if status == 200:
                    data = json.loads(resp_text)
                    choices = data.get("choices") or []
                    msg_content = ((choices[0].get("message") or {}).get("content", "")) if choices else ""
                    usage = data.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens") or 0)
                    c_tok = int(usage.get("completion_tokens") or 0)
                    est_usd = self.budget.record_usage(p_tok, c_tok)
                    self.breaker.record_success()
                    return ChatResponse(
                        content=str(msg_content),
                        model=str(data.get("model") or chosen_model),
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        estimated_usd=est_usd,
                        raw=data,
                    )
                err = XaiHttpError(status, resp_text)
                if status not in RETRYABLE_STATUSES:
                    # Non-retryable client/auth error (400/401/403): fail fast
                    raise err
                last_exc = err
            except XaiHttpError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc

            self.breaker.record_failure()
            if attempt < self.max_retries and self.backoff_base > 0:
                delay = self.backoff_base * (2 ** (attempt - 1)) + random.uniform(0.0, 0.25)
                time.sleep(delay)

        assert last_exc is not None
        raise last_exc
