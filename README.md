# xai-resilient-client

[![CI](https://github.com/chenqi3366/xai-resilient-client/actions/workflows/ci.yml/badge.svg)](https://github.com/chenqi3366/xai-resilient-client/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Zero-dependency Python stdlib client for the xAI Grok API. Built for unattended
loops where a runaway job must not quietly spend the month's budget.

Everything here is `urllib`, `json`, `ssl`, `threading`, `msvcrt`/`fcntl` and
`ctypes`. No `requests`, no `httpx`, no `pydantic` — CI fails if a third-party
import sneaks in.

## What v0.2.0 adds

| Capability | Why it exists |
| --- | --- |
| **Cross-process budget ledger** | Two shells, a cron job and an IDE plugin hitting the same account still share one ceiling. Reserve → settle with idempotent rollback. |
| **Reasoning-token accounting** | Grok bills reasoning tokens inside `completion_tokens`. They are reported separately so you can see where the money went. |
| **`MissingOutputCap`** | With a USD cap configured, an unset `max_tokens` makes worst-case cost unbounded. The client refuses to dispatch instead of guessing. |
| **SSE streaming with a hard ceiling** | Chunks are cut off at the output cap; partial text is kept and billed tokens are settled. |
| **VCR cassettes** | Record one real interaction, replay it forever. CI never touches the network. |
| **`doctor`** | Nine cheapest-first checks, `--offline` safe, `--json` for scripts. |

## Quick start

```python
from xai_resilient import BudgetLedger, BudgetPolicy, XaiClient

ledger = BudgetLedger(
    "/var/tmp/xai/ledger.json",
    BudgetPolicy(day_usd=2.00, month_usd=40.00, day_tokens=400_000),
)

client = XaiClient(api_key="...", ledger=ledger)

resp = client.chat(
    [{"role": "user", "content": "summarise this filing"}],
    max_tokens=800,            # required: no cap, no dispatch
    reasoning_effort="medium",
)
print(resp.content)
print(resp.prompt_tokens, resp.completion_tokens, resp.reasoning_tokens)
```

### Two-phase reservations

```python
reservation = ledger.check_and_reserve(est_usd=0.02, est_tokens=4_000)
try:
    resp = client.chat(messages, max_tokens=800)
    ledger.settle(reservation.id, usd=resp.estimated_usd, tokens=resp.prompt_tokens + resp.completion_tokens)
except Exception:
    ledger.release(reservation.id)   # idempotent
    raise
```

`settle()` and `release()` are both idempotent. A retry cannot double-charge.
Reservations left behind by a crashed process expire after 900 s (configurable).

### Streaming with a ceiling

```python
result = client.stream_chat(
    messages,
    max_tokens=512,
    on_delta=lambda piece: print(piece, end="", flush=True),
)
if result.truncated:
    print("\n[cut off at the output cap]")
```

### Offline replay

```python
from xai_resilient import Cassette

cassette = Cassette.load("tests/cassettes/chat_429_then_200.jsonl")
client = XaiClient(api_key="unused", opener=cassette.opener())
```

`CassetteRecorder().wrap(http_post)` captures real interactions into the same
JSONL format; `Authorization` headers are stored as `REDACTED`.

### `doctor`

```console
$ python -m xai_resilient doctor
xai-resilient-client 0.2.0 doctor
------------------------------------------------------------------------
[ok]   python-runtime Python 3.12.4 on Linux (x86_64)
[ok]   cold-import    41.2 ms cold import, 0 third-party modules
[ok]   api-key        present (xai…9f3b7c21·len84)
[ok]   base-url       https://api.x.ai/v1
[ok]   proxy          no system proxy in use
[ok]   dns            api.x.ai -> 104.18.x.x in 3 ms
[ok]   tcp            TCP 443 reachable in 21 ms
[ok]   tls            TLSv1.3 via DigiCert, cert expires in 168d
[ok]   clock          local clock deviates 0s from server
[ok]   models-probe   HTTP 200, 12 model(s) visible, 0 tokens billed
------------------------------------------------------------------------
result: all checks passed (exit 0)
```

`--offline` skips every network probe. `--json` emits the same result for
scripts. Exit codes: `0` ok, `1` warnings, `2` failure.

## Portability notes

| Trap | Handling |
| --- | --- |
| `fcntl` missing on Windows | `msvcrt.locking` branch, byte 0 of a dedicated `.lock` file |
| `msvcrt.locking` is per-handle | paired with a `threading.Lock` for intra-process exclusion |
| `os.replace` fails when the target is open | the JSON file is never held open; only the `.lock` file is |
| `os.kill(pid, 0)` terminates on Windows | liveness uses `OpenProcess(SYNCHRONIZE)` via `ctypes` |
| CRLF corrupts lock bytes | lock file opened with `O_BINARY` |
| `datetime.utcnow()` is naive | all timestamps come from `datetime.now(timezone.utc)` |
| SSE frame split across reads | incremental decoder, blank-line delimited |
| recorded chunk larger than the read buffer | `ChunkedBytesIO` tracks a per-chunk offset instead of skipping ahead |

## Benchmarks (and what they do not measure)

`python benchmarks/bench.py --markdown` runs a loopback `ThreadingHTTPServer`
that returns a fixed Grok payload, then measures cold import, JSON
serialisation, ledger transactions, per-call client overhead and 16-way
concurrent throughput (k=7 × n=200, warmup discarded, CV flagged when >5%).

What it measures: **client-side overhead only**. What it does not measure: real
network latency, TLS handshake, xAI queueing, or model inference. Numbers are
comparable between runs on the same machine and the same Python build — nothing
more. A 3× difference between two laptops is normal; treat the table as a
regression detector, not a leaderboard.

Example run on one desktop (Windows 11, Python 3.13, 10 cores, local AV filter
driver active). Reproduce with `python benchmarks/bench.py --markdown`:

| Metric | Value |
| --- | --- |
| Cold import | 78 ms |
| Ledger reserve + settle | 11.5 ms mean, 15.4 ms p95 |
| JSON serialise | 2.3 µs |
| Client call, loopback | 1.23 ms mean, 1.40 ms p95 over 1400 calls |
| Sequential throughput | 812 req/s |
| 16-way concurrent | 600 req/s |
| Steady RSS | 46 MB |

Known local effect: on Windows with an AV filter driver, each ledger write costs
roughly 10–15 ms (two atomic rewrites per settle). That is irrelevant next to a
multi-second model call, but do not put the ledger on a network share. On a
Linux CI worker the same ledger transaction is sub-millisecond.

`--check-regression baseline.json --tolerance 0.10` turns the same harness into a
coarse CI gate for cold-import and per-call drift.

## Running tests

```bash
pip install -e ".[dev]"
pytest -v
```

The suite covers budget ceilings, day/month rollover, TTL reclamation,
cross-process contention (8 processes against one ledger), platform locking,
SSE reassembly, streaming cut-off, cassette replay parity for 200/429/401,
cassette exhaustion, `doctor --offline`, and an AST check that no non-stdlib
module is ever imported.

## License

MIT
