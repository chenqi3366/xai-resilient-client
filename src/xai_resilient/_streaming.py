"""SSE decoding and a chunk-preserving in-memory stream.

The SSE decoder is incremental: `feed()` accepts whatever bytes the socket
returned and only emits an event on a blank line, so a frame split across TCP
segments is reassembled correctly.

`ChunkedBytesIO` exists for cassette replay of streaming responses. The trap it
fixes: when a recorded chunk is larger than the caller's buffer, a naive
implementation advances past the whole chunk and silently drops the tail. Here
the read offset is tracked per chunk and the remainder is served on the next
call.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
from typing import Iterable, Iterator

#: Rough characters-per-token used only for *pre-flight* estimates. Real usage
#: numbers from the API always win when the response carries a `usage` object.
CHARS_PER_TOKEN = 3.6


def estimate_tokens(text: str) -> int:
    """Deliberately conservative token estimate for pre-flight budgeting."""
    if not text:
        return 0
    return max(1, int(len(text) / CHARS_PER_TOKEN) + 1)


@dataclass(frozen=True)
class SSEEvent:
    data: str
    event: str | None = None


class SSEDecoder:
    """Incremental `text/event-stream` decoder."""

    def __init__(self) -> None:
        self._buf = b""
        self._data_lines: list[str] = []
        self._event: str | None = None

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        out: list[SSEEvent] = []
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            event = self._consume_line(line.rstrip(b"\r"))
            if event is not None:
                out.append(event)
        return out

    def close(self) -> list[SSEEvent]:
        """Flush a trailing event that arrived without a final blank line."""
        out: list[SSEEvent] = []
        if self._buf:
            event = self._consume_line(self._buf.rstrip(b"\r"))
            self._buf = b""
            if event is not None:
                out.append(event)
        if self._data_lines:
            out.append(SSEEvent(data="\n".join(self._data_lines), event=self._event))
            self._data_lines = []
            self._event = None
        return out

    def _consume_line(self, raw: bytes) -> SSEEvent | None:
        if not raw:
            if not self._data_lines:
                return None
            event = SSEEvent(data="\n".join(self._data_lines), event=self._event)
            self._data_lines = []
            self._event = None
            return event
        if raw.startswith(b":"):
            return None  # heartbeat / comment
        text = raw.decode("utf-8", errors="replace")
        field, sep, value = text.partition(":")
        if not sep:
            return None
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data_lines.append(value)
        elif field == "event":
            self._event = value
        return None


def iter_sse(byte_lines: Iterable[bytes]) -> Iterator[SSEEvent]:
    decoder = SSEDecoder()
    for chunk in byte_lines:
        for event in decoder.feed(chunk):
            yield event
    for event in decoder.close():
        yield event


@dataclass(frozen=True)
class StreamDelta:
    """A parsed streaming frame from an OpenAI-compatible chunk."""

    content: str = ""
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    model: str | None = None
    done: bool = False


def parse_stream_frame(payload: str) -> StreamDelta | None:
    """Parse one `data:` payload. Returns None for frames not worth surfacing."""
    payload = payload.strip()
    if not payload:
        return None
    if payload == "[DONE]":
        return StreamDelta(done=True)
    try:
        obj = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None

    choices = obj.get("choices") or []
    content = ""
    finish: str | None = None
    if choices:
        choice = choices[0] or {}
        finish = choice.get("finish_reason")
        delta = choice.get("delta") or {}
        if isinstance(delta, dict):
            piece = delta.get("content")
            if isinstance(piece, str):
                content = piece
        elif choice.get("text"):
            content = str(choice.get("text"))

    prompt_tokens = completion_tokens = reasoning_tokens = 0
    usage = obj.get("usage") or {}
    if isinstance(usage, dict) and usage:
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details") or {}
        if isinstance(details, dict):
            reasoning_tokens = int(details.get("reasoning_tokens") or 0)
        if not reasoning_tokens:
            reasoning_tokens = int(usage.get("reasoning_tokens") or 0)

    model = obj.get("model") if isinstance(obj.get("model"), str) else None
    return StreamDelta(
        content=content,
        finish_reason=finish,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        model=model,
    )


class ChunkedBytesIO(io.RawIOBase):
    """Raw stream that replays a list of byte chunks without losing tails."""

    def __init__(self, chunks: Iterable[bytes]) -> None:
        self._chunks: list[bytes] = [c for c in chunks if c]
        self._index = 0
        self._offset = 0

    def readable(self) -> bool:  # noqa: D401 - io protocol
        return True

    def readinto(self, buf) -> int:  # type: ignore[override]
        if self._index >= len(self._chunks):
            return 0
        chunk = self._chunks[self._index]
        view = memoryview(buf)
        remaining = len(chunk) - self._offset
        take = min(len(view), remaining)
        if take <= 0:
            return 0
        view[:take] = chunk[self._offset : self._offset + take]
        self._offset += take
        if self._offset >= len(chunk):
            self._index += 1
            self._offset = 0
        return take

    def as_buffered(self) -> io.BufferedReader:
        return io.BufferedReader(self)
