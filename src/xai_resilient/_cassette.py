"""Offline VCR cassettes: record once, replay forever, no network in CI.

Format is JSONL, one interaction per line, so a cassette stays diff-friendly.

    v          schema version
    seq        monotonic interaction index
    mode       "response" (replayable) or "request" (debug only)
    method     HTTP method
    url        exact request URL
    status     HTTP status code
    headers    response headers; Authorization is always "REDACTED"
    body_b64   base64 of the response body
    chunks_b64 optional list of base64 chunks for streaming bodies
    latency_ms recorded wall time, replay ignores it
    is_stream  True when body_b64 is empty and chunks_b64 is set
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import http.client
import io
import json
import os
import time
import urllib.error
import urllib.request
import urllib.response
from typing import Any, Callable, Iterable, Sequence

from ._exc import CassetteCorrupt, CassetteExhausted
from ._streaming import ChunkedBytesIO

CASSETTE_VERSION = 1
SENSITIVE_HEADERS = frozenset({"authorization", "x-api-key", "api-key", "cookie", "proxy-authorization"})


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


@dataclass
class CassetteEntry:
    seq: int
    method: str
    url: str
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    chunks: list[bytes] = field(default_factory=list)
    latency_ms: float = 0.0
    is_stream: bool = False

    def to_json(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "v": CASSETTE_VERSION,
            "seq": self.seq,
            "mode": "response",
            "method": self.method,
            "url": self.url,
            "status": self.status,
            "headers": self.headers,
            "latency_ms": round(self.latency_ms, 3),
            "is_stream": self.is_stream,
        }
        if self.is_stream:
            row["chunks_b64"] = [_b64(c) for c in self.chunks]
        else:
            row["body_b64"] = _b64(self.body)
        return row

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> "CassetteEntry":
        try:
            is_stream = bool(row.get("is_stream"))
            chunks = [_unb64(c) for c in row.get("chunks_b64") or []] if is_stream else []
            body = b"" if is_stream else _unb64(row.get("body_b64") or "")
            return cls(
                seq=int(row["seq"]),
                method=str(row.get("method", "POST")).upper(),
                url=str(row["url"]),
                status=int(row.get("status", 200)),
                headers={str(k): str(v) for k, v in (row.get("headers") or {}).items()},
                body=body,
                chunks=chunks,
                latency_ms=float(row.get("latency_ms") or 0.0),
                is_stream=is_stream,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CassetteCorrupt(f"malformed cassette entry: {exc}") from exc


class Cassette:
    """An ordered list of recorded HTTP interactions."""

    def __init__(self, entries: Iterable[CassetteEntry] | None = None) -> None:
        self.entries: list[CassetteEntry] = list(entries or [])

    # -- persistence -------------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "Cassette":
        entries: list[CassetteEntry] = []
        with open(path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise CassetteCorrupt(f"{path}:{lineno}: {exc}") from exc
                entries.append(CassetteEntry.from_json(row))
        entries.sort(key=lambda e: e.seq)
        return cls(entries)

    def save(self, path: str) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            for entry in self.entries:
                fh.write(json.dumps(entry.to_json(), ensure_ascii=False, sort_keys=True))
                fh.write("\n")
        os.replace(tmp, path)

    def add(self, entry: CassetteEntry) -> CassetteEntry:
        entry.seq = len(self.entries)
        self.entries.append(entry)
        return entry

    def __len__(self) -> int:
        return len(self.entries)

    # -- replay ------------------------------------------------------------
    def opener(self) -> urllib.request.OpenerDirector:
        return urllib.request.build_opener(CassetteTransport(self.entries))


class CassetteTransport(urllib.request.BaseHandler):
    """Replays recorded interactions through `urllib.request` untouched."""

    handler_order = 100  # run before the real HTTPHandler (500)

    def __init__(self, entries: Sequence[CassetteEntry], *, strict_url: bool = True) -> None:
        self._entries = list(entries)
        self._cursor = 0
        self._strict_url = strict_url

    def reset(self) -> None:
        self._cursor = 0

    def _next(self, request: urllib.request.Request) -> CassetteEntry:
        if self._cursor >= len(self._entries):
            raise CassetteExhausted(
                f"cassette exhausted after {len(self._entries)} interaction(s); "
                f"unexpected extra request {request.get_method()} {request.full_url}"
            )
        entry = self._entries[self._cursor]
        self._cursor += 1
        if self._strict_url and entry.url != request.full_url:
            raise CassetteCorrupt(
                f"cassette mismatch at seq {entry.seq}: expected {entry.url}, got {request.full_url}"
            )
        return entry

    def http_open(self, request: urllib.request.Request) -> Any:
        """Registered as an `handle_open` hook, which is what returns responses.

        A method named `http_request` would be treated as a *request
        pre-processor* whose return value replaces the Request object, so the
        replay hook must be `http_open` / `https_open`.
        """
        entry = self._next(request)
        headers = http.client.HTTPMessage()
        for key, value in entry.headers.items():
            headers[key] = value

        if entry.is_stream:
            stream = ChunkedBytesIO(entry.chunks).as_buffered()
        else:
            stream = io.BytesIO(entry.body)

        if entry.status >= 400:
            raise urllib.error.HTTPError(
                request.full_url,
                entry.status,
                headers.get("content-type", "error"),
                headers,
                stream,
            )

        response = urllib.response.addinfourl(stream, headers, request.full_url, entry.status)
        response.msg = headers
        return response

    https_open = http_open


class CassetteRecorder:
    """Records live `http_post` calls into a cassette.

    Only used by hand when refreshing fixtures; CI never hits the network.
    """

    def __init__(self) -> None:
        self.cassette = Cassette()

    def wrap(
        self, http_post: Callable[[str, bytes, dict[str, str], float], tuple[int, str]]
    ) -> Callable[[str, bytes, dict[str, str], float], tuple[int, str]]:
        def recorded(url: str, body: bytes, headers: dict[str, str], timeout: float) -> tuple[int, str]:
            started = time.monotonic()
            status, text = http_post(url, body, headers, timeout)
            elapsed_ms = (time.monotonic() - started) * 1000.0
            safe = {k: ("REDACTED" if k.lower() in SENSITIVE_HEADERS else v) for k, v in headers.items()}
            self.cassette.add(
                CassetteEntry(
                    seq=0,
                    method="POST",
                    url=url,
                    status=int(status),
                    headers={"content-type": "application/json", "x-cassette-request-headers": json.dumps(safe)},
                    body=text.encode("utf-8"),
                    latency_ms=elapsed_ms,
                )
            )
            return status, text

        return recorded

    def save(self, path: str) -> None:
        self.cassette.save(path)
