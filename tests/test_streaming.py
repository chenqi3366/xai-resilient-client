"""SSE decoding, chunk-preserving replay, and streaming budget ceilings."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from xai_resilient import (
    BudgetLedger,
    BudgetPolicy,
    SSEDecoder,
    StreamBudgetExceeded,
    XaiClient,
)
from xai_resilient._streaming import ChunkedBytesIO, parse_stream_frame


def test_sse_decoder_reassembles_split_frames():
    decoder = SSEDecoder()
    payload = 'data: {"choices":[{"delta":{"content":"he"}}]}\n\ndata: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
    events = []
    for piece in (payload[:10], payload[10:45], payload[45:]):
        events.extend(decoder.feed(piece.encode()))
    events.extend(decoder.close())
    assert [e.data for e in events] == [
        '{"choices":[{"delta":{"content":"he"}}]}',
        '{"choices":[{"delta":{"content":"llo"}}]}',
    ]


def test_sse_decoder_ignores_comments_and_keeps_done():
    decoder = SSEDecoder()
    raw = b": keepalive\n\ndata: [DONE]\n\n"
    events = decoder.feed(raw)
    assert [e.data for e in events] == ["[DONE]"]


def test_parse_stream_frame_usage_and_reasoning():
    frame = json.dumps(
        {
            "model": "grok-4.7",
            "choices": [{"delta": {"content": "x"}, "finish_reason": None}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 25}},
        }
    )
    delta = parse_stream_frame(frame)
    assert delta is not None
    assert delta.content == "x"
    assert delta.prompt_tokens == 12
    assert delta.completion_tokens == 40
    assert delta.reasoning_tokens == 25
    assert parse_stream_frame("not-json") is None


def test_chunked_bytes_io_keeps_tail_when_chunk_exceeds_buffer():
    """Regression: a naive reader advances past the whole chunk and drops the tail."""
    chunks = [b"0123456789", b"abcdef"]
    stream = ChunkedBytesIO(chunks)
    out = b""
    buf = bytearray(3)
    while True:
        n = stream.readinto(buf)
        if n <= 0:
            break
        out += bytes(buf[:n])
    assert out == b"0123456789abcdef"


class _FakeResponse:
    def __init__(self, chunks: list[bytes], status: int = 200) -> None:
        self._chunks = list(chunks)
        self.status = status

    def read(self, size: int = -1) -> bytes:
        if not self._chunks:
            return b""
        if size is None or size < 0:
            blob = b"".join(self._chunks)
            self._chunks.clear()
            return blob
        chunk = self._chunks[0]
        if len(chunk) <= size:
            return self._chunks.pop(0)
        self._chunks[0] = chunk[size:]
        return chunk[:size]

    def close(self) -> None:
        self._chunks.clear()

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class _FakeOpener:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.calls = 0

    def open(self, request, timeout=None):  # noqa: D401 - urllib protocol
        self.calls += 1
        return _FakeResponse(self.chunks)


def _sse_chunks(parts: list[str], usage: dict | None = None) -> list[bytes]:
    payload = b""
    for part in parts:
        payload += (
            b"data: " + json.dumps({"model": "grok-4.7", "choices": [{"delta": {"content": part}}]}).encode() + b"\n\n"
        )
    if usage:
        payload += b"data: " + json.dumps({"choices": [{"delta": {}}], "usage": usage}).encode() + b"\n\n"
    payload += b"data: [DONE]\n\n"
    # Split into awkward 17-byte pieces to exercise reassembly
    return [payload[i : i + 17] for i in range(0, len(payload), 17)]


def test_stream_chat_settles_usage(tmp_path):
    ledger = BudgetLedger(str(tmp_path / "l.json"), BudgetPolicy(day_usd=1.0))
    opener = _FakeOpener(_sse_chunks(["Hel", "lo, ", "world"], usage={"prompt_tokens": 9, "completion_tokens": 30}))
    deltas: list[str] = []
    client = XaiClient(api_key="k", opener=opener, ledger=ledger)
    result = client.stream_chat(
        [{"role": "user", "content": "hi"}], max_tokens=256, on_delta=deltas.append
    )
    assert result.content == "Hello, world"
    assert result.chunks == 4
    assert result.truncated is False
    assert result.usage_reported is True
    assert result.prompt_tokens == 9
    assert result.completion_tokens == 30
    assert deltas == ["Hel", "lo, ", "world"]
    snap = ledger.snapshot()
    assert snap.day_tokens == 39
    assert snap.open_reservations == 0


def test_stream_chat_cuts_off_at_output_cap(tmp_path):
    ledger = BudgetLedger(str(tmp_path / "l.json"), BudgetPolicy(day_usd=1.0))
    opener = _FakeOpener(_sse_chunks(["x" * 40] * 10))
    client = XaiClient(api_key="k", opener=opener, ledger=ledger)
    result = client.stream_chat([{"role": "user", "content": "go"}], max_tokens=20)
    assert result.truncated is True
    assert len(result.content) < 400
    # Tokens actually produced are still recorded, nothing is left dangling
    assert ledger.snapshot().open_reservations == 0


def test_stream_chat_raises_when_configured_to(tmp_path):
    ledger = BudgetLedger(str(tmp_path / "l.json"), BudgetPolicy(day_usd=1.0))
    opener = _FakeOpener(_sse_chunks(["y" * 40] * 10))
    client = XaiClient(api_key="k", opener=opener, ledger=ledger)
    with pytest.raises(StreamBudgetExceeded):
        client.stream_chat([{"role": "user", "content": "go"}], max_tokens=20, on_exceed="raise")
    assert ledger.snapshot().open_reservations == 0


def test_missing_output_cap_is_refused_before_dispatch(tmp_path):
    ledger = BudgetLedger(str(tmp_path / "l.json"), BudgetPolicy(day_usd=1.0))

    def _boom(*_args, **_kwargs):
        raise AssertionError("must not dispatch without an output cap")

    client = XaiClient(api_key="k", ledger=ledger, http_post=_boom)
    with pytest.raises(Exception) as excinfo:
        client.chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.__class__.__name__ == "MissingOutputCap"


def test_reasoning_tokens_are_split_out_of_completion(tmp_path):
    ledger = BudgetLedger(str(tmp_path / "l.json"), BudgetPolicy(day_usd=1.0))
    body = json.dumps(
        {
            "model": "grok-4.7",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 500,
                "completion_tokens_details": {"reasoning_tokens": 420},
            },
        }
    )

    client = XaiClient(api_key="k", ledger=ledger, http_post=lambda *a: (200, body))
    resp = client.chat([{"role": "user", "content": "think"}], max_tokens=1024)
    assert resp.reasoning_tokens == 420
    assert resp.completion_tokens == 500  # reasoning is already inside completion
    snap = ledger.snapshot()
    assert snap.day_reasoning_tokens == 420
    assert snap.day_tokens == 600
