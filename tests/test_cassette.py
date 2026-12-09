"""Cassette record/replay: offline determinism, error parity, exhaustion, streaming."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from xai_resilient import (
    Cassette,
    CassetteCorrupt,
    CassetteEntry,
    CassetteExhausted,
    CassetteRecorder,
    XaiClient,
    XaiHttpError,
)

CHAT_URL = "https://api.x.ai/v1/chat/completions"


def _ok_body(text: str = "pong") -> bytes:
    return json.dumps(
        {
            "model": "grok-3-mini",
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        }
    ).encode()


def _chat_client(cassette: Cassette) -> XaiClient:
    return XaiClient(api_key="test-key", opener=cassette.opener(), max_retries=3, backoff_base=0.0)


def test_replay_single_success(tmp_path):
    cassette = Cassette([CassetteEntry(seq=0, method="POST", url=CHAT_URL, body=_ok_body("cached"))])
    path = tmp_path / "c.jsonl"
    cassette.save(path)

    loaded = Cassette.load(path)
    resp = _chat_client(loaded).chat([{"role": "user", "content": "hi"}])
    assert resp.content == "cached"
    assert resp.prompt_tokens == 20


def test_replay_429_then_200(tmp_path):
    cassette = Cassette(
        [
            CassetteEntry(seq=0, method="POST", url=CHAT_URL, status=429, body=b"slow down"),
            CassetteEntry(seq=1, method="POST", url=CHAT_URL, status=429, body=b"slow down"),
            CassetteEntry(seq=2, method="POST", url=CHAT_URL, body=_ok_body("finally")),
        ]
    )
    resp = _chat_client(cassette).chat([{"role": "user", "content": "hi"}])
    assert resp.content == "finally"


def test_replay_401_fails_fast_with_error_parity():
    cassette = Cassette(
        [CassetteEntry(seq=0, method="POST", url=CHAT_URL, status=401, body=b'{"error":"bad key"}')]
    )
    with pytest.raises(XaiHttpError) as excinfo:
        _chat_client(cassette).chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.status == 401
    assert "bad key" in excinfo.value.body


def test_cassette_exhaustion_when_extra_request_fires():
    cassette = Cassette([CassetteEntry(seq=0, method="POST", url=CHAT_URL, body=_ok_body())])
    client = _chat_client(cassette)
    client.chat([{"role": "user", "content": "one"}])
    with pytest.raises(CassetteExhausted):
        client.chat([{"role": "user", "content": "two"}])


def test_url_mismatch_is_reported():
    cassette = Cassette([CassetteEntry(seq=0, method="POST", url="https://api.x.ai/v1/other", body=_ok_body())])
    with pytest.raises(CassetteCorrupt):
        _chat_client(cassette).chat([{"role": "user", "content": "hi"}])


def _sse_payload(parts: list[str]) -> bytes:
    blob = b""
    for part in parts:
        blob += b"data: " + json.dumps({"choices": [{"delta": {"content": part}}]}).encode() + b"\n\n"
    blob += b"data: [DONE]\n\n"
    return blob


def test_streaming_replay_from_chunks():
    payload = _sse_payload(["str", "eam", "ed"])
    chunks = [payload[i : i + 11] for i in range(0, len(payload), 11)]
    cassette = Cassette(
        [
            CassetteEntry(
                seq=0,
                method="POST",
                url=CHAT_URL,
                body=b"",
                chunks=chunks,
                is_stream=True,
                headers={"content-type": "text/event-stream"},
            )
        ]
    )
    result = _chat_client(cassette).stream_chat([{"role": "user", "content": "hi"}], max_tokens=64)
    assert result.content == "streamed"
    assert result.truncated is False


def test_recorder_redacts_authorization(tmp_path):
    recorder = CassetteRecorder()

    def _fake_post(url, body, headers, timeout):
        return 200, _ok_body("recorded").decode()

    wrapped = recorder.wrap(_fake_post)
    wrapped(CHAT_URL, b"{}", {"Authorization": "Bearer xai-supersecret-value", "Content-Type": "application/json"}, 5.0)
    path = tmp_path / "rec.jsonl"
    recorder.save(path)

    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    recorded = json.loads(row["headers"]["x-cassette-request-headers"])
    assert recorded["Authorization"] == "REDACTED"
    assert "supersecret" not in path.read_text(encoding="utf-8")
    assert row["status"] == 200


def test_cassette_roundtrip_is_stable(tmp_path):
    entries = [
        CassetteEntry(seq=0, method="POST", url=CHAT_URL, body=b'{"a":1}', headers={"content-type": "application/json"}),
        CassetteEntry(seq=1, method="POST", url=CHAT_URL, status=500, body=b"boom"),
    ]
    first = tmp_path / "a.jsonl"
    Cassette(entries).save(first)
    again = tmp_path / "b.jsonl"
    Cassette.load(first).save(again)
    assert first.read_text(encoding="utf-8") == again.read_text(encoding="utf-8")
