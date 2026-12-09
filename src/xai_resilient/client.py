"""Zero-dependency stdlib client for xAI's OpenAI-compatible Chat Completions API.

v0.2.0 adds:
  * `BudgetLedger` integration (cross-process reserve/settle, two-phase rollback)
  * Grok reasoning-token accounting and the `MissingOutputCap` guard
  * SSE streaming with a hard output-budget ceiling
  * `urllib` opener injection so cassette replay works without patching globals
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import random
import time
from typing import Callable, Mapping, Sequence
from urllib import error as urlerror
from urllib import request as urlrequest

from ._exc import CassetteCorrupt, CassetteExhausted, MissingOutputCap, StreamBudgetExceeded, XaiResilientError
from ._ledger import BudgetLedger, Reservation
from ._streaming import SSEDecoder, estimate_tokens, parse_stream_frame
from .breaker import CircuitBreaker
from .budget import BudgetGuard
from .redact import PromptRedactor

DEFAULT_BASE_URL = "https://api.x.ai/v1"
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
USER_AGENT = "xai-resilient-client/0.2.0"


class XaiHttpError(XaiResilientError):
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
    reasoning_tokens: int = 0


@dataclass
class StreamResult:
    content: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_usd: float = 0.0
    chunks: int = 0
    finish_reason: str | None = None
    truncated: bool = False
    usage_reported: bool = False
    deltas: list[str] = field(default_factory=list)


def _stdlib_post(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout: float,
    opener: urlrequest.OpenerDirector | None = None,
) -> tuple[int, str]:
    req = urlrequest.Request(url, data=body, headers=headers, method="POST")
    opener = opener or urlrequest.build_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urlerror.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return int(exc.code), err_body


def _extract_usage(usage: Mapping[str, object] | None) -> tuple[int, int, int]:
    """Return ``(prompt_tokens, completion_tokens, reasoning_tokens)``.

    xAI bills reasoning tokens inside `completion_tokens`; the detail block is
    surfaced separately so callers can report the split without double counting.
    """
    if not isinstance(usage, Mapping):
        return (0, 0, 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    reasoning = 0
    details = usage.get("completion_tokens_details")
    if isinstance(details, Mapping):
        reasoning = int(details.get("reasoning_tokens") or 0)
    if not reasoning:
        reasoning = int(usage.get("reasoning_tokens") or 0)
    return (prompt, completion, reasoning)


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
        ledger: BudgetLedger | None = None,
        opener: urlrequest.OpenerDirector | None = None,
        http_post: Callable[[str, bytes, dict[str, str], float], tuple[int, str]] | None = None,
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
        self.ledger = ledger
        self._opener = opener
        self._http_post = http_post or self._default_post

    # -- transport ---------------------------------------------------------
    def _default_post(self, url: str, body: bytes, headers: dict[str, str], timeout: float) -> tuple[int, str]:
        return _stdlib_post(url, body, headers, timeout, self._opener)

    # -- budget helpers ----------------------------------------------------
    def _resolve_output_cap(self, max_tokens: int | None, max_output_tokens: int | None) -> int | None:
        cap = max_tokens if max_tokens is not None else max_output_tokens
        if cap is not None:
            return max(1, int(cap))
        policy = self.ledger.policy if self.ledger is not None else None
        if policy is not None and policy.require_output_cap:
            if policy.day_usd is not None or policy.month_usd is not None:
                raise MissingOutputCap(
                    "a USD budget cap is configured but neither max_tokens nor max_output_tokens was set; "
                    "worst-case cost would be unbounded. Pass max_tokens explicitly."
                )
        return None

    def _reserve(self, prompt_est: int, output_cap: int | None) -> Reservation | None:
        if self.ledger is None:
            return None
        out = int(output_cap or 0)
        est_usd = self.budget.estimate_cost(prompt_est, out)
        return self.ledger.check_and_reserve(est_usd=est_usd, est_tokens=prompt_est + out)

    def _settle_success(
        self, reservation: Reservation | None, prompt: int, completion: int, reasoning: int
    ) -> float:
        cost = self.budget.record_usage(prompt, completion)
        if reservation is not None and self.ledger is not None:
            self.ledger.settle(
                reservation.id,
                usd=cost,
                tokens=max(0, prompt) + max(0, completion),
                reasoning_tokens=reasoning,
            )
        return cost

    def _settle_failure(self, reservation: Reservation | None) -> None:
        if reservation is not None and self.ledger is not None:
            self.ledger.release(reservation.id)

    def _prepare(
        self,
        messages: Sequence[Mapping[str, str]],
        model: str | None,
        temperature: float,
        output_cap: int | None,
        reasoning_effort: str | None,
        stream: bool,
    ) -> tuple[dict[str, object], dict[str, str], str]:
        sanitized = self.redactor.sanitize_messages([dict(m) for m in messages])
        chosen_model = model or self.default_model
        payload: dict[str, object] = {
            "model": chosen_model,
            "messages": sanitized,
            "temperature": temperature,
        }
        if output_cap is not None:
            payload["max_tokens"] = int(output_cap)
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if stream:
            payload["stream"] = True
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        url = f"{self.base_url}/chat/completions"
        return payload, headers, url

    # -- non-streaming -----------------------------------------------------
    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
        dry_run: bool = False,
    ) -> ChatResponse:
        """Send a chat completion guarded by redactor, budget cap, and circuit breaker."""
        self.budget.check_before_call()
        self.breaker.before_call()

        output_cap = self._resolve_output_cap(max_tokens, max_output_tokens)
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

        payload, headers, url = self._prepare(
            messages, model, temperature, output_cap, reasoning_effort, stream=False
        )
        body = json.dumps(payload).encode("utf-8")

        prompt_est = sum(estimate_tokens(str(m.get("content", ""))) for m in sanitized) + 8
        reservation = self._reserve(prompt_est, output_cap)

        last_exc: Exception | None = None
        try:
            for attempt in range(1, self.max_retries + 1):
                try:
                    status, resp_text = self._http_post(url, body, headers, self.timeout)
                    if status == 200:
                        data = json.loads(resp_text)
                        choices = data.get("choices") or []
                        msg_content = ((choices[0].get("message") or {}).get("content", "")) if choices else ""
                        p_tok, c_tok, r_tok = _extract_usage(data.get("usage"))
                        est_usd = self._settle_success(reservation, p_tok, c_tok, r_tok)
                        reservation = None
                        self.breaker.record_success()
                        return ChatResponse(
                            content=str(msg_content),
                            model=str(data.get("model") or chosen_model),
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            estimated_usd=est_usd,
                            raw=data,
                            reasoning_tokens=r_tok,
                        )
                    err = XaiHttpError(status, resp_text)
                    if status not in RETRYABLE_STATUSES:
                        raise err
                    last_exc = err
                except (CassetteCorrupt, CassetteExhausted):
                    # Local fixture problems, not transient network errors.
                    raise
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
        except BaseException:
            self._settle_failure(reservation)
            raise

    # -- streaming ---------------------------------------------------------
    def stream_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_exceed: str = "stop",
    ) -> StreamResult:
        """Stream a completion, cutting it off at the output cap.

        ``on_exceed="stop"`` returns early with ``truncated=True``; the partial
        text is kept and the tokens already produced are settled.
        ``on_exceed="raise"`` raises `StreamBudgetExceeded` instead.
        """
        if on_exceed not in ("stop", "raise"):
            raise ValueError("on_exceed must be 'stop' or 'raise'")
        self.budget.check_before_call()
        self.breaker.before_call()
        output_cap = self._resolve_output_cap(max_tokens, max_output_tokens)
        if not self.api_key:
            raise ValueError("XAI_API_KEY is not configured")

        payload, headers, url = self._prepare(
            messages, model, temperature, output_cap, reasoning_effort, stream=True
        )
        body = json.dumps(payload).encode("utf-8")
        prompt_est = sum(estimate_tokens(str(m.get("content", ""))) for m in messages) + 8
        reservation = self._reserve(prompt_est, output_cap)

        req = urlrequest.Request(url, data=body, headers=headers, method="POST")
        opener = self._opener or urlrequest.build_opener()
        result = StreamResult(model=str(model or self.default_model))
        decoder = SSEDecoder()
        try:
            try:
                resp = opener.open(req, timeout=self.timeout)
            except urlerror.HTTPError as exc:
                body_text = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
                self._settle_failure(reservation)
                reservation = None
                raise XaiHttpError(exc.code, body_text) from None

            with resp:
                done = False
                while not done and not result.truncated:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    for event in decoder.feed(chunk):
                        signal = self._handle_event(event.data, result, on_delta)
                        if signal == "done":
                            done = True
                            break
                    if output_cap is not None and estimate_tokens(result.content) > output_cap:
                        result.truncated = True
                if not done and not result.truncated:
                    for event in decoder.close():
                        if self._handle_event(event.data, result, on_delta) == "done":
                            break

            if result.truncated and on_exceed == "raise":
                self._settle_success(
                    reservation,
                    result.prompt_tokens or prompt_est,
                    result.completion_tokens or estimate_tokens(result.content),
                    result.reasoning_tokens,
                )
                reservation = None
                raise StreamBudgetExceeded(
                    f"stream exceeded the output cap of {output_cap} tokens "
                    f"after {len(result.content)} chars"
                )

            if not result.usage_reported:
                result.prompt_tokens = result.prompt_tokens or prompt_est
                result.completion_tokens = result.completion_tokens or estimate_tokens(result.content)
            result.estimated_usd = self._settle_success(
                reservation,
                result.prompt_tokens,
                result.completion_tokens,
                result.reasoning_tokens,
            )
            reservation = None
            self.breaker.record_success()
            return result
        except StreamBudgetExceeded:
            raise
        except BaseException:
            self._settle_failure(reservation)
            raise

    def _handle_event(
        self,
        payload: str,
        result: StreamResult,
        on_delta: Callable[[str], None] | None,
    ) -> str | None:
        payload = payload.strip()
        if not payload:
            return None
        if payload == "[DONE]":
            return "done"
        delta = parse_stream_frame(payload)
        if delta is None:
            return None
        result.chunks += 1
        if delta.model:
            result.model = delta.model
        if delta.content:
            result.content += delta.content
            result.deltas.append(delta.content)
            if on_delta is not None:
                on_delta(delta.content)
        if delta.finish_reason:
            result.finish_reason = delta.finish_reason
        if delta.prompt_tokens or delta.completion_tokens:
            result.prompt_tokens = delta.prompt_tokens
            result.completion_tokens = delta.completion_tokens
            result.reasoning_tokens = delta.reasoning_tokens
            result.usage_reported = True
        return None
