"""`python -m xai_resilient doctor` — cheapest-first self-diagnosis.

Nine checks, ordered by cost. Anything that needs the network is skipped when
`--offline` is passed, so this command is safe inside CI.

Exit codes: 0 = all ok, 1 = warnings, 2 = at least one hard failure.

Secrets never leave this module: the API key is only ever printed as a
fingerprint such as ``xai-…9f·3b7c21aa`` (length + first/last chars + hash).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import platform
import socket
import ssl
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

from . import __version__
from ._compat import IS_WINDOWS, default_state_dir
from ._exc import LedgerError
from ._ledger import BudgetLedger

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"


def fingerprint(value: str) -> str:
    """Non-reversible short fingerprint. Never returns any raw key material."""
    if not value:
        return "<missing>"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    head = value[:3] if len(value) > 8 else ""
    return f"{head}…{digest[:8]}·len{len(value)}"


@dataclass
class Check:
    name: str
    status: str
    detail: str
    data: dict[str, Any] = field(default_factory=dict)


def _probe_subprocess() -> dict[str, Any]:
    """Fresh interpreter: real cold-import cost and third-party module count."""
    script = (
        "import sys, time, json\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "t = time.perf_counter()\n"
        "import xai_resilient\n"
        "ms = (time.perf_counter() - t) * 1000.0\n"
        "stdlib = set(sys.stdlib_module_names)\n"
        "ext = sorted({m.split('.')[0] for m in sys.modules\n"
        "              if m.split('.')[0] not in stdlib\n"
        "              and not m.startswith('xai_resilient')\n"
        "              and not m.startswith('_')})\n"
        "print(json.dumps({'cold_import_ms': round(ms, 2), 'third_party': ext}))\n"
    )
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, src],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": str(exc)}
    if proc.returncode != 0:
        return {"error": (proc.stderr or "").strip().splitlines()[-1:] or ["unknown"]}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": "unparseable probe output"}


def check_runtime() -> Check:
    detail = f"Python {platform.python_version()} on {platform.system()} ({platform.machine()})"
    if sys.version_info < (3, 10):
        return Check("python-runtime", FAIL, detail + " — 3.10+ required")
    return Check("python-runtime", OK, detail, {"version": platform.python_version()})


def check_imports(probe: dict[str, Any]) -> Check:
    if "error" in probe:
        return Check("cold-import", FAIL, f"probe failed: {probe['error']}")
    ms = float(probe.get("cold_import_ms", 0.0))
    third = probe.get("third_party") or []
    if third:
        return Check(
            "cold-import",
            FAIL,
            f"{ms:.1f} ms cold import, but third-party modules were imported: {', '.join(third[:6])}",
            {"cold_import_ms": ms, "third_party": third},
        )
    status = OK if ms < 250 else WARN
    return Check("cold-import", status, f"{ms:.1f} ms cold import, 0 third-party modules", {"cold_import_ms": ms})


def check_api_key(api_key: str) -> Check:
    if not api_key:
        return Check("api-key", FAIL, "XAI_API_KEY is not set")
    fp = fingerprint(api_key)
    if len(api_key) < 20:
        return Check("api-key", WARN, f"key looks short ({fp})")
    return Check("api-key", OK, f"present ({fp})", {"fingerprint": fp})


def check_base_url(base_url: str) -> Check:
    parsed = urllib.request.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return Check("base-url", FAIL, f"invalid base url: {base_url!r}")
    detail = f"{parsed.scheme}://{parsed.hostname}{parsed.path or ''}"
    if parsed.scheme != "https":
        return Check("base-url", WARN, detail + " — plain HTTP, traffic not encrypted")
    return Check("base-url", OK, detail, {"host": parsed.hostname})


def check_proxy() -> Check:
    proxies = urllib.request.getproxies()
    https_proxy = proxies.get("https") or proxies.get("http")
    if not https_proxy:
        return Check("proxy", OK, "no system proxy in use", {"proxy": None})
    bypass = False
    try:
        bypass = urllib.request.proxy_bypass("api.x.ai")
    except OSError:
        pass
    detail = f"proxy {https_proxy}; api.x.ai bypassed={bypass}"
    return Check("proxy", WARN if not bypass else OK, detail, {"proxy": https_proxy, "bypass": bypass})


def check_dns(host: str) -> Check:
    started = time.perf_counter()
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        return Check("dns", FAIL, f"{host} does not resolve: {exc}")
    elapsed = (time.perf_counter() - started) * 1000.0
    addrs = sorted({info[4][0] for info in infos})
    return Check("dns", OK, f"{host} -> {', '.join(addrs[:3])} in {elapsed:.0f} ms", {"addresses": addrs[:3]})


def check_tcp(host: str) -> Check:
    started = time.perf_counter()
    try:
        with socket.create_connection((host, 443), timeout=5.0):
            pass
    except OSError as exc:
        return Check("tcp", FAIL, f"cannot connect to {host}:443 ({exc})")
    elapsed = (time.perf_counter() - started) * 1000.0
    status = OK if elapsed < 1500 else WARN
    return Check("tcp", status, f"TCP 443 reachable in {elapsed:.0f} ms", {"connect_ms": round(elapsed, 1)})


def check_tls(host: str) -> Check:
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((host, 443), timeout=5.0) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as tls:
                cert = tls.getpeercert() or {}
                version = tls.version()
    except (OSError, ssl.SSLError) as exc:
        return Check("tls", FAIL, f"TLS handshake failed: {exc}")
    not_after = cert.get("notAfter")
    days = None
    if not_after:
        try:
            expires = ssl.cert_time_to_seconds(not_after)
            days = int((expires - time.time()) // 86400)
        except ValueError:
            days = None
    issuer = ""
    for rdn in cert.get("issuer", ()):
        for key, value in rdn:
            if key == "organizationName":
                issuer = value
    detail = f"{version} via {issuer or 'unknown issuer'}"
    if days is not None:
        detail += f", cert expires in {days}d"
    status = OK
    if days is not None and days < 14:
        status = FAIL
    elif days is not None and days < 45:
        status = WARN
    return Check("tls", status, detail, {"tls_version": version, "issuer": issuer, "cert_days": days})


def check_clock(host: str) -> Check:
    url = f"https://{host}/"
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "xai-resilient-doctor"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            date_header = resp.headers.get("Date")
    except Exception as exc:  # noqa: BLE001 - any network error is a soft warn
        return Check("clock", WARN, f"cannot read server Date header: {exc}")
    if not date_header:
        return Check("clock", WARN, "server returned no Date header")
    from email.utils import parsedate_to_datetime

    try:
        server_epoch = parsedate_to_datetime(date_header).timestamp()
    except (TypeError, ValueError):
        return Check("clock", WARN, f"unparseable Date header: {date_header!r}")
    skew = abs(time.time() - server_epoch)
    detail = f"local clock deviates {skew:.0f}s from server"
    return Check("clock", OK if skew < 120 else WARN, detail, {"skew_s": round(skew, 1)})


def check_models_probe(api_key: str, base_url: str) -> Check:
    if not api_key:
        return Check("models-probe", SKIP, "no API key, skipped")
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "xai-resilient-doctor"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            status = int(resp.status)
            body = resp.read(4096).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return Check("models-probe", FAIL, f"HTTP {exc.code} from {url}")
    except OSError as exc:
        return Check("models-probe", WARN, f"probe failed: {exc}")
    count = 0
    try:
        payload = json.loads(body)
        count = len(payload.get("data") or [])
    except ValueError:
        pass
    return Check("models-probe", OK, f"HTTP {status}, {count} model(s) visible, 0 tokens billed", {"models": count})


def check_ledger(ledger: BudgetLedger | None) -> Check:
    if ledger is None:
        return Check("ledger", SKIP, "no ledger configured")
    try:
        snap = ledger.snapshot()
    except LedgerError as exc:
        return Check("ledger", FAIL, f"ledger unreadable: {exc}")
    remaining = ledger.remaining()
    parts = [f"day ${snap.day_usd:.4f} / {snap.day_tokens} tok"]
    if remaining["day_usd"] is not None:
        parts.append(f"${remaining['day_usd']:.2f} left today")
    parts.append(f"{snap.open_reservations} open reservation(s)")
    status = OK if snap.open_reservations < 50 else WARN
    return Check(
        "ledger",
        status,
        ", ".join(parts),
        {"snapshot": snap.as_dict(), "remaining": remaining, "path": ledger.path},
    )


def run_checks(
    *,
    offline: bool = False,
    no_auth_probe: bool = False,
    api_key: str | None = None,
    base_url: str = "https://api.x.ai/v1",
    ledger: BudgetLedger | None = None,
) -> list[Check]:
    key = (api_key if api_key is not None else os.getenv("XAI_API_KEY", "")).strip()
    host = urllib.request.urlparse(base_url).hostname or "api.x.ai"

    checks: list[Check] = [check_runtime()]
    if offline:
        checks.append(Check("cold-import", SKIP, "skipped in offline mode"))
    else:
        checks.append(check_imports(_probe_subprocess()))
    checks.append(check_api_key(key))
    checks.append(check_base_url(base_url))
    checks.append(check_proxy())

    if offline:
        for name in ("dns", "tcp", "tls", "clock"):
            checks.append(Check(name, SKIP, "skipped in offline mode"))
    else:
        checks.append(check_dns(host))
        checks.append(check_tcp(host))
        checks.append(check_tls(host))
        checks.append(check_clock(host))

    if offline or no_auth_probe:
        checks.append(Check("models-probe", SKIP, "skipped (offline or --no-auth-probe)"))
    else:
        checks.append(check_models_probe(key, base_url))

    checks.append(check_ledger(ledger))
    return checks


def exit_code(checks: list[Check]) -> int:
    if any(c.status == FAIL for c in checks):
        return 2
    if any(c.status == WARN for c in checks):
        return 1
    return 0


def render_text(checks: list[Check]) -> str:
    icons = {OK: "[ok]  ", WARN: "[warn]", FAIL: "[fail]", SKIP: "[----]"}
    lines = [f"xai-resilient-client {__version__} doctor", "-" * 72]
    for c in checks:
        lines.append(f"{icons.get(c.status, '[????]')} {c.name:<14} {c.detail}")
    code = exit_code(checks)
    verdict = {0: "all checks passed", 1: "passed with warnings", 2: "at least one check failed"}[code]
    lines.append("-" * 72)
    lines.append(f"result: {verdict} (exit {code})")
    return "\n".join(lines)


def render_json(checks: list[Check]) -> str:
    return json.dumps(
        {
            "version": __version__,
            "exit_code": exit_code(checks),
            "checks": [{"name": c.name, "status": c.status, "detail": c.detail, "data": c.data} for c in checks],
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )


USAGE = """usage: python -m xai_resilient doctor [options]

options:
  --json              machine-readable output
  --offline           skip every network probe (safe for CI)
  --no-auth-probe     skip the zero-token /v1/models probe
  --ledger PATH       inspect a specific ledger file
  -h, --help          show this help
"""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "-h" in args or "--help" in args:
        print(USAGE)
        return 0
    as_json = "--json" in args
    offline = "--offline" in args
    no_auth = "--no-auth-probe" in args
    ledger_path = None
    if "--ledger" in args:
        idx = args.index("--ledger")
        if idx + 1 >= len(args):
            print("doctor: --ledger needs a path", file=sys.stderr)
            return 2
        ledger_path = args[idx + 1]

    ledger = None
    if ledger_path:
        ledger = BudgetLedger(ledger_path)
    elif os.path.exists(os.path.join(default_state_dir(), "ledger.json")):
        ledger = BudgetLedger()

    checks = run_checks(offline=offline, no_auth_probe=no_auth, ledger=ledger)
    print(render_json(checks) if as_json else render_text(checks))
    return exit_code(checks)
