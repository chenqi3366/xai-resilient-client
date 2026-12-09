# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-09

### Added

- **Cross-process budget ledger** (`BudgetLedger`, `BudgetPolicy`): JSON state file
  guarded by an advisory lock, atomic `os.replace` writes, and two-phase
  `check_and_reserve` / `settle` / `release` with idempotent rollback.
  Day and month buckets roll over on UTC boundaries; orphaned reservations are
  reclaimed after a configurable TTL (900 s default).
- **Platform lock** (`PlatformLock`): `msvcrt.locking` on Windows, `fcntl.flock`
  on POSIX, paired with a `threading.Lock` because the Windows lock is per-handle.
  Lock files are opened with `O_BINARY` and kept in a dedicated `.lock` file so
  the data file is never held open across `os.replace`.
- **Reasoning-token accounting**: `ChatResponse.reasoning_tokens` and
  `LedgerSnapshot.day_reasoning_tokens` split the reasoning portion out of
  `completion_tokens` without double counting.
- **`MissingOutputCap`**: refused before dispatch when a USD cap is configured but
  neither `max_tokens` nor `max_output_tokens` was supplied.
- **Streaming** (`XaiClient.stream_chat`): incremental SSE decoder, `on_delta`
  callback, hard output-cap cut-off (`truncated=True`), optional
  `StreamBudgetExceeded`, and settlement of tokens actually produced.
- **VCR cassettes** (`Cassette`, `CassetteEntry`, `CassetteTransport`,
  `CassetteRecorder`): JSONL record/replay through a `urllib` opener. Replayed
  `4xx` raises `HTTPError` exactly like a live socket, so retry paths stay honest.
  `Authorization` headers are recorded as `REDACTED`.
- **`python -m xai_resilient doctor`**: nine cheapest-first checks,
  `--offline`, `--json`, `--no-auth-probe`, `--ledger PATH`.
- **`benchmarks/bench.py`**: loopback micro-benchmark with `--markdown`,
  `--json`, `--save` and `--check-regression`.

### Changed

- `_stdlib_post` now accepts an injected `urllib` opener, so cassette replay does
  not patch global state (an older `install_opener` approach leaked between tests).
- Success paths record usage through `BudgetGuard.record_usage`, keeping the v0.1
  in-process counters intact alongside the new ledger.

### Fixed

- `addinfourl.status` is read-only; the cassette transport no longer tries to
  assign it.
- The replay hook is `http_open` / `https_open`, not `http_request` — the latter
  is a request *pre-processor* whose return value replaces the `Request` object.
- `ChunkedBytesIO` keeps a per-chunk read offset, so a recorded chunk larger than
  the caller's buffer no longer loses its tail.
- Cassette corruption and exhaustion are no longer retried as if they were
  transient network errors.

## [0.1.0] - 2026-12-07

### Added

- `XaiClient.chat` with retries, circuit breaker, prompt redaction and a
  thread-safe `BudgetGuard` for cumulative token/USD ceilings.
- `PromptRedactor` with mask/block modes for API keys, account IDs and
  `key=value` secrets.
