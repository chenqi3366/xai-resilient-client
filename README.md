# xai-resilient-client

[![CI](https://github.com/chenqi3366/xai-resilient-client/actions/workflows/ci.yml/badge.svg)](https://github.com/chenqi3366/xai-resilient-client/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Small, zero-dependency Python stdlib wrapper for the xAI Grok API (`https://api.x.ai/v1/chat/completions`), built for unattended scripts and batch agents where you do not want a retry loop burning through your balance or leaking local secrets in a stack trace.

## What it does

- **Pure stdlib (`urllib.request`)**: No `openai` or `httpx` dependency required; enforced by AST check in CI.
- **Hard Budget Cap (`BudgetGuard`)**: Track cumulative tokens and estimated USD across calls and raise `BudgetExceededError` before dispatch once a limit is hit.
- **Circuit Breaker + Retries (`CircuitBreaker`)**: Exponential backoff on transient `429`/`5xx`/timeouts, fail-fast on `400`/`401`/`403`, and automatic cooldown tripping after repeated errors.
- **Pre-Flight Secret Redaction (`PromptRedactor`)**: Mask or block accidental API keys (`xai-...`, `sk-...`, `ghp_...`), `password=...`, and account IDs before the JSON payload leaves the host.

## Quick Start

```python
from xai_resilient import BudgetGuard, PromptRedactor, XaiClient

client = XaiClient(
    default_model="grok-3-mini",
    budget=BudgetGuard(max_total_tokens=50_000, max_usd=0.50),
    redactor=PromptRedactor(mode="mask"),
)

resp = client.chat([
    {"role": "system", "content": "Return concise JSON only."},
    {"role": "user", "content": "Summarize why a batch job failed with exit code 2."},
])
print(resp.content, client.budget.snapshot())
```

Set `XAI_API_KEY` in your environment (or pass `dry_run=True` to test redaction and budget wiring offline).

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

MIT
