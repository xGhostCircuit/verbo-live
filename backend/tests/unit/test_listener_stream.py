"""Screen-off mode (owner 2026-12-06): one continuous MP3 stream for phone browsers with the screen off.

All audio here is TEST FIXTURE audio (a synthetic 440 Hz tone and silence), never a real voice (rule 4).
"""

from __future__ import annotations

import asyncio
import io
import time
from typing import Any

import numpy as np
import soundfile as sf

from churchtranslate.contracts import SpeechSegment, SpeechStatus, ThoughtTranslation, TranslationStatus
from churchtranslate.listener import hub as hub_mod
from churchtranslate.listener.app import create_listener_app
from churchtranslate.listener.hub import MP3_RATE, ListenerHub, Mp3Stream, mp3_frame_len

FIXTURE_RATE = 48000
FIXTURE_TONE = (0.3 * np.sin(2 * np.pi * 440 * np.arange(FIXTURE_RATE) / FIXTURE_RATE)).astype(np.float32)  # 1 s
TICK = int(hub_mod.STREAM_TICK_S * MP3_RATE)


def tr(n: int) -> ThoughtTranslation:
    return ThoughtTranslation(thought_id=f"thg_{n}", session_id="ses_1", sequence=n, source_segment_ids=[], start_s=n,
                              end_s=n + 1, en_text=f"Hello {n}", ru_text="Привет",
                              status=TranslationStatus.TRANSLATED)  # fmt: skip


def seg(n: int, status: SpeechStatus, muted: bool = False) -> SpeechSegment:
    return SpeechSegment(thought_id=f"thg_{n}", session_id="ses_1", sequence=n, text="Привет", spoken_text="Привет",
                         voice_id="fixture-tone", status=status, muted=muted)  # fmt: skip


def no_clock(monkeypatch: Any) -> None:
    """The real-time loop is replaced: each test makes the stream's audio itself, tick by tick."""

    async def idle(self: Any) -> None:
        return None

    monkeypatch.setattr(hub_mod.VoiceStream, "_run", idle)


def drain(c: Any) -> bytes:
    out = b""
    while not c.queue.empty():
        out += c.queue.get_nowait() or b""
    return out


def decode(data: bytes) -> np.ndarray:
    a, rate = sf.read(io.BytesIO(data), dtype="float32")
    assert rate == MP3_RATE
    return a.reshape(-1)


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a**2))) if len(a) else 0.0


def ticks(h: ListenerHub, enc: Mp3Stream, seconds: float) -> None:
    for _ in range(round(seconds / hub_mod.STREAM_TICK_S)):
        h.stream.produce(enc, TICK)


def test_encoder_output_is_whole_frames_at_a_constant_bit_rate():
    enc = Mp3Stream()
    sizes = set()
    data = b""
    for _ in range(20):
        chunk = enc.encode(np.zeros(TICK, dtype=np.float32))
        i = 0
        while i < len(chunk):  # every chunk is whole frames: a phone can join at any chunk
            n = mp3_frame_len(chunk, i)
            assert n > 0
            sizes.add(n)
            i += n
        assert i == len(chunk)
        data += chunk
    enc.close()
    assert sizes == {192}  # MPEG-2 Layer III, 24 kHz, 64 kbit/s constant: 192 bytes per 24 ms frame
    assert abs(len(decode(data)) / MP3_RATE - 2.0) < 0.15  # 2 s in, ~2 s out (LAME keeps ~50 ms back)


async def test_stream_carries_a_spoken_sentence_then_silence(monkeypatch):
    no_clock(monkeypatch)
    h = ListenerHub()
    h.session_started("ses_1", "")
    c = h.stream.connect()
    assert c is not None
    enc = Mp3Stream()
    ticks(h, enc, 0.5)  # silence before
    h.translation(tr(0))
    await h.speech(seg(0, SpeechStatus.PLAYING), FIXTURE_TONE, FIXTURE_RATE)
    ticks(h, enc, 1.0)  # the 1 s fixture tone
    await h.speech(seg(0, SpeechStatus.SPOKEN), None, 0)
    ticks(h, enc, 1.5)  # silence after, in real time (the stream never stalls)
    a = decode(drain(c))
    r = MP3_RATE
    assert rms(a[: int(0.4 * r)]) < 0.002
    assert rms(a[int(0.7 * r) : int(1.3 * r)]) > 0.1  # the tone (0.3 peak = 0.21 RMS), shifted by LAME's delay
    assert rms(a[int(1.7 * r) :]) < 0.002
    assert abs(len(a) / r - 3.0) < 0.15
    assert h.stream.pending_s == 0
    # the clip players are unchanged: the same sentence still went out as its own MP3
    assert [e["type"] for e in h.buffer][-2:] == ["speak", "spoken"]


async def test_stream_stays_silent_while_muted_and_when_the_voice_is_stopped(monkeypatch):
    no_clock(monkeypatch)
    h = ListenerHub()
    h.session_started("ses_1", "")
    c = h.stream.connect()
    assert c is not None
    enc = Mp3Stream()
    on = [True]
    h.muted = lambda: on[0]  # Mute all (operator)
    h.translation(tr(0))
    await h.speech(seg(0, SpeechStatus.PLAYING), FIXTURE_TONE, FIXTURE_RATE)
    assert h.stream.pending_s == 0  # a muted sentence never reaches the stream
    on[0] = False
    await h.speech(seg(1, SpeechStatus.PLAYING, muted=True), FIXTURE_TONE, FIXTURE_RATE)  # church speaker muted
    assert h.stream.pending_s == 0
    h.translation(tr(2))
    await h.speech(seg(2, SpeechStatus.PLAYING), FIXTURE_TONE, FIXTURE_RATE)
    assert h.stream.pending_s > 0.9
    on[0] = True  # Mute all pressed while it plays: the rest is dropped, not held for later
    ticks(h, enc, 0.5)
    assert h.stream.pending_s == 0
    on[0] = False
    h.translation(tr(3))
    await h.speech(seg(3, SpeechStatus.PLAYING), FIXTURE_TONE, FIXTURE_RATE)
    await h.speech(seg(3, SpeechStatus.INTERRUPTED), None, 0)  # operator stopped the voice
    assert h.stream.pending_s == 0
    ticks(h, enc, 1.5)
    assert rms(decode(drain(c))) < 0.002


async def test_slow_phone_skips_ahead_instead_of_growing_memory(monkeypatch):
    no_clock(monkeypatch)
    monkeypatch.setattr(hub_mod, "_STREAM_QUEUE", 5)
    h = ListenerHub()
    h.session_started("ses_1", "")
    slow, fast = h.stream.connect(), h.stream.connect()
    assert slow is not None and fast is not None
    enc = Mp3Stream()
    got = b""
    for _ in range(100):  # 10 s; the slow phone takes nothing
        h.stream.produce(enc, TICK)
        got += drain(fast)
    assert slow.queue.qsize() <= 5 and slow.skipped > 0
    assert fast.skipped == 0 and abs(len(decode(got)) / MP3_RATE - 10.0) < 0.2


async def test_listener_limit_and_late_joiners_get_a_short_prebuffer(monkeypatch):
    no_clock(monkeypatch)
    h = ListenerHub()
    enc = Mp3Stream()
    first = h.stream.connect()
    assert first is not None
    ticks(h, enc, 2.0)
    late = h.stream.connect()
    assert late is not None
    pre = drain(late)
    assert 0 < len(decode(pre)) / MP3_RATE <= hub_mod.STREAM_PREBUFFER_S + 0.05  # starts promptly, ~0.5 s old
    monkeypatch.setattr(hub_mod, "MAX_LISTENERS", 2)
    assert h.stream.connect() is None
    h.stream.disconnect(first)
    assert h.stream.connect() is not None


async def test_real_time_loop_sends_audio_at_the_speed_it_is_heard():
    h = ListenerHub()
    c = h.stream.connect()
    assert c is not None and h.stream.running
    t0 = time.monotonic()
    got = b""
    while time.monotonic() - t0 < 1.0:
        got += await asyncio.wait_for(c.queue.get(), 1.0) or b""
    secs = len(decode(got)) / MP3_RATE
    assert 0.6 < secs < 1.3  # about real time (no burst, no stall); LAME holds back ~50 ms
    h.stream.disconnect(c)
    await asyncio.sleep(0.25)
    assert not h.stream.running  # stops when nobody listens


async def _asgi_get(app: Any, path: str, chunks: int) -> tuple[int, dict[str, str], bytes]:
    """Call the app like a phone: read the first `chunks` body parts, then hang up."""
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": [(b"host", b"192.168.1.20:8780")], "client": ("192.168.1.30", 5000),
             "server": ("192.168.1.20", 8780)}  # fmt: skip
    status, headers, body, parts = 0, {}, b"", 0
    hang_up = asyncio.Event()
    sent_request = False

    async def receive() -> dict[str, Any]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await hang_up.wait()
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        nonlocal status, headers, body, parts
        if msg["type"] == "http.response.start":
            status = msg["status"]
            headers = {k.decode().lower(): v.decode() for k, v in msg["headers"]}
        elif msg["type"] == "http.response.body":
            body += msg.get("body", b"")
            parts += 1
            if parts >= chunks:
                hang_up.set()

    await asyncio.wait_for(app(scope, receive, send), 5)
    return status, headers, body


async def test_stream_endpoint_is_plain_audio_and_hangs_up_cleanly():
    h = ListenerHub()
    app = create_listener_app(h)
    status, headers, body = await _asgi_get(app, "/stream.mp3", 4)
    assert status == 200 and headers["content-type"] == "audio/mpeg"
    assert "no-cache" in headers["cache-control"] and "no-store" in headers["cache-control"]
    assert "content-length" not in headers  # endless: chunked
    assert "frame-ancestors 'none'" in headers["content-security-policy"]  # same safety headers as the page
    assert mp3_frame_len(body, 0) == 192
    await asyncio.sleep(0.25)
    assert h.stream.clients == {}  # the phone hung up: nothing kept for it
    assert h.served_bytes == len(body)
    # operator routes are still not on the listener app (rule 3)
    for path in ["/api/settings", "/api/sessions", "/api/speech/status", "/api/listener/status", "/docs"]:
        status, _h, _b = await _asgi_get(app, path, 1)
        assert status == 404, path


async def test_stream_endpoint_refuses_beyond_the_listener_limit(monkeypatch):
    monkeypatch.setattr(hub_mod, "MAX_LISTENERS", 0)
    status, _h, _b = await _asgi_get(create_listener_app(ListenerHub()), "/stream.mp3", 1)
    assert status == 503


def test_phone_page_plays_with_the_screen_off_by_default_with_a_switch():
    from pathlib import Path  # noqa: PLC0415

    static = Path(hub_mod.__file__).parent / "static"
    html, js = (static / "index.html").read_text("utf-8"), (static / "listen.js").read_text("utf-8")
    assert 'id="screenoff"' in html and "Звук при выключенном экране" in html
    assert "Keep playing with the screen off" in js
    assert 'store.get("screenoff", true)' in js  # on unless the listener turns it off
    assert '"/stream.mp3' in js
    assert "if (native)" in js and '$("screenoff-row").hidden = true' in js  # the app already plays locked


async def test_phone_counted_while_only_its_screen_off_sound_is_connected():
    """2026-12-06: a phone with its screen off may keep only the sound stream; the top-bar count must still show it,
    and a phone with both connections is not counted twice."""
    h = hub_mod.ListenerHub()
    c = h.stream.connect("local")
    assert c is not None
    assert h.stats()["local"] == 1 and h.stats()["streams"] == 1
    h.stream.disconnect(c)
    assert h.stats()["local"] == 0
    h.stream.close_all()
