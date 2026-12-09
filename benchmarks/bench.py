"""Honest, pure-stdlib micro-benchmark for xai-resilient-client.

What this *does* measure: cold import cost, per-call client overhead against a
loopback server, ledger transaction cost, JSON serialisation cost, and 16-way
concurrent throughput.

What this does *not* measure: real network latency, TLS handshake cost, xAI
server-side queueing, or model inference time. Numbers are only comparable
between runs on the same machine with the same Python build.

Usage:
    python benchmarks/bench.py
    python benchmarks/bench.py --markdown
    python benchmarks/bench.py --json
    python benchmarks/bench.py --check-regression benchmarks/baseline.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from xai_resilient import BudgetLedger, BudgetPolicy, XaiClient  # noqa: E402

CANNED = json.dumps(
    {
        "model": "grok-bench",
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 32, "completion_tokens": 8},
    }
).encode()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(CANNED)))
        self.end_headers()
        self.wfile.write(CANNED)

    def log_message(self, *_args: object) -> None:
        pass


def _server() -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _stats(values: list[float]) -> dict[str, float]:
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "n": float(len(values)),
        "mean": mean,
        "median": statistics.median(values),
        "p95": _percentile(values, 95),
        "stdev": stdev,
        "cv_pct": (stdev / mean * 100.0) if mean else 0.0,
    }


def _rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(Counters),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / (1024 * 1024)
        return 0.0
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def bench_cold_import() -> float:
    script = "import sys,time;sys.path.insert(0,sys.argv[1]);t=time.perf_counter();import xai_resilient;print((time.perf_counter()-t)*1000)"
    best = float("inf")
    for _ in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", script, str(ROOT / "src")],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            best = min(best, float(proc.stdout.strip().splitlines()[-1]))
    return best


def bench_ledger(tmp_dir: str) -> dict[str, float]:
    ledger = BudgetLedger(os.path.join(tmp_dir, "bench-ledger.json"), BudgetPolicy(day_usd=100.0))
    latencies: list[float] = []
    for _ in range(200):
        started = time.perf_counter()
        reservation = ledger.check_and_reserve(est_usd=0.0001, est_tokens=10)
        ledger.settle(reservation.id, usd=0.0001, tokens=10)
        latencies.append((time.perf_counter() - started) * 1_000_000)
    return _stats(latencies)


def bench_serialize() -> dict[str, float]:
    payload = {
        "model": "grok-4.7",
        "messages": [{"role": "user", "content": "x" * 400}],
        "temperature": 0.2,
        "max_tokens": 512,
    }
    latencies: list[float] = []
    for _ in range(2000):
        started = time.perf_counter()
        json.dumps(payload).encode("utf-8")
        latencies.append((time.perf_counter() - started) * 1_000_000)
    return _stats(latencies)


def _direct_opener() -> "object":
    """Loopback must not be routed through the system proxy (Clash etc.).

    A proxy hop adds ~15 ms per call on a desktop with a local proxy, which
    would be measured as "client overhead" and is completely false.
    """
    import urllib.request

    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def bench_calls(base_url: str, rounds: int = 7, per_round: int = 200) -> dict[str, float]:
    client = XaiClient(
        api_key="bench",
        base_url=base_url,
        max_retries=1,
        backoff_base=0.0,
        opener=_direct_opener(),
    )
    messages = [{"role": "user", "content": "ping"}]
    for _ in range(20):  # warmup, discarded
        client.chat(messages, max_tokens=16)
    samples: list[float] = []
    for _ in range(rounds):
        for _ in range(per_round):
            started = time.perf_counter()
            client.chat(messages, max_tokens=16)
            samples.append((time.perf_counter() - started) * 1_000_000)
    stats = _stats(samples)
    stats["requests"] = float(len(samples))
    stats["rps"] = 1_000_000.0 / stats["mean"] if stats["mean"] else 0.0
    return stats


def bench_concurrency(base_url: str, workers: int = 16, per_worker: int = 50) -> dict[str, float]:
    messages = [{"role": "user", "content": "ping"}]
    latencies: list[float] = []
    lock = threading.Lock()

    def worker() -> None:
        client = XaiClient(
            api_key="bench",
            base_url=base_url,
            max_retries=1,
            backoff_base=0.0,
            opener=_direct_opener(),
        )
        local: list[float] = []
        for _ in range(per_worker):
            started = time.perf_counter()
            client.chat(messages, max_tokens=16)
            local.append((time.perf_counter() - started) * 1_000_000)
        with lock:
            latencies.extend(local)

    started = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    stats = _stats(latencies)
    stats["wall_s"] = wall
    stats["rps"] = len(latencies) / wall if wall else 0.0
    stats["workers"] = float(workers)
    return stats


def collect(quick: bool = False) -> dict[str, object]:
    tmp_dir = tempfile.mkdtemp(prefix="xai-bench-")
    srv = _server()
    srv.request_queue_size = 128
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}/v1"
    rounds, per_round = (1, 20) if quick else (7, 200)
    workers, per_worker = (4, 10) if quick else (16, 50)
    try:
        result: dict[str, object] = {
            "environment": {
                "python": platform.python_version(),
                "implementation": platform.python_implementation(),
                "os": f"{platform.system()} {platform.release()}",
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
                "client_version": __import__("xai_resilient").__version__,
            },
            "mode": "quick" if quick else "full",
            "cold_import_ms": round(bench_cold_import(), 2),
            "ledger_transaction_us": bench_ledger(tmp_dir),
            "serialize_us": bench_serialize(),
            "call_overhead_us": bench_calls(base_url, rounds=rounds, per_round=per_round),
            "concurrent_16": bench_concurrency(base_url, workers=workers, per_worker=per_worker),
            "rss_mb": round(_rss_mb(), 1),
        }
    finally:
        srv.shutdown()
        srv.server_close()
    return result


def to_markdown(result: dict[str, object]) -> str:
    env = result["environment"]  # type: ignore[index]
    call = result["call_overhead_us"]  # type: ignore[index]
    conc = result["concurrent_16"]  # type: ignore[index]
    ledger = result["ledger_transaction_us"]  # type: ignore[index]
    ser = result["serialize_us"]  # type: ignore[index]
    lines = [
        "| Metric | Value |",
        "| --- | --- |",
        f"| Cold import | {result['cold_import_ms']} ms |",
        f"| Ledger reserve+settle | {ledger['mean']:.0f} µs mean, {ledger['p95']:.0f} µs p95 |",
        f"| JSON serialise | {ser['mean']:.1f} µs |",
        f"| Client call (loopback) | {call['mean']:.0f} µs mean, {call['p95']:.0f} µs p95 over {int(call['requests'])} calls |",
        f"| Sequential throughput | {call['rps']:.0f} req/s |",
        f"| 16-way concurrent | {conc['rps']:.0f} req/s |",
        f"| Steady RSS | {result['rss_mb']} MB |",
        "",
        f"Measured on {env['os']} / Python {env['python']} ({env['machine']}, {env['cpu_count']} cores). "
        "Loopback HTTP, no TLS, no model inference — this is client overhead only.",
    ]
    return "\n".join(lines)


def check_regression(current: dict[str, object], baseline_path: str, tolerance: float) -> int:
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    failures = 0
    for key in ("cold_import_ms", "rss_mb"):
        old = baseline.get(key)
        new = current.get(key)
        if isinstance(old, (int, float)) and isinstance(new, (int, float)) and old > 0:
            drift = (new - old) / old
            if drift > tolerance:
                print(f"REGRESSION {key}: {old} -> {new} ({drift * 100:.1f}% > {tolerance * 100:.0f}%)")
                failures += 1
    for key in ("call_overhead_us", "ledger_transaction_us"):
        old = (baseline.get(key) or {}).get("mean")
        new = (current.get(key) or {}).get("mean")
        if isinstance(old, (int, float)) and isinstance(new, (int, float)) and old > 0:
            drift = (new - old) / old
            if drift > tolerance:
                print(f"REGRESSION {key}.mean: {old:.1f} -> {new:.1f} ({drift * 100:.1f}%)")
                failures += 1
    print("regression check:", "PASS" if failures == 0 else f"{failures} regression(s)")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="xai-resilient-client honest micro-benchmark")
    parser.add_argument("--json", action="store_true", help="emit raw JSON")
    parser.add_argument("--markdown", action="store_true", help="emit a markdown table")
    parser.add_argument("--save", metavar="PATH", help="write the raw JSON to PATH")
    parser.add_argument("--check-regression", metavar="BASELINE", help="compare against a baseline JSON")
    parser.add_argument("--tolerance", type=float, default=0.10, help="allowed drift before failing")
    parser.add_argument("--quick", action="store_true", help="tiny sample, for CI smoke only")
    args = parser.parse_args(argv)

    result = collect(quick=args.quick)
    if args.save:
        Path(args.save).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"saved baseline -> {args.save}")
    if args.json:
        print(json.dumps(result, indent=2))
    elif args.markdown:
        print(to_markdown(result))
    else:
        print(to_markdown(result))
    if args.check_regression:
        return check_regression(result, args.check_regression, args.tolerance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
