"""Listener hub: the one shared timeline every phone follows (step 10, L9-L11).

Fed directly by the SessionManager. Each event gets a sequence number; phones reconnect with the last number they
saw and get what they missed from a bounded replay buffer, or a fresh snapshot when it is too old. Each sentence's
audio is encoded once (MP3) and shared by all listeners. Only listener-safe data is ever stored here: session name,
Russian text, English text (if allowed), audio. No operator data, tokens or file paths.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import secrets
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from churchtranslate.contracts import (
    FinalTranscriptSegment,
    SpeechSegment,
    SpeechStatus,
    ThoughtTranslation,
    TranscriptDelta,
    TranslationStatus,
)

REPLAY = 500  # events kept for reconnecting phones (~ a long sermon's worth of sentences x 3 events)
SNAPSHOT_SENTENCES = 40  # sentences sent to a phone that joins late
# Live source words (owner 2026-11-19: "phone live words", like Live Studio): the pastor's words not yet translated,
# marked "not final" on the phone. Sent only while the operator shows the original language; never stored in the
# replay buffer (one per Whisper pass would push the sentences out of it).
LIVE_WORDS = 60  # the phone shows at most the last this many words
LIVE_PENDING = 30  # finished source sentences waiting for their translation, at most
AUDIO_KEEP = 40  # encoded sentences kept for download
CLIENT_QUEUE = 200
MAX_LISTENERS = 1000
MP3_RATE = 24000  # 24 kHz mono MP3: 7.4 KB per spoken second, ~59 kbit/s per phone (Silero, measured 2026-11-11)


@dataclass
class Client:
    id: str
    kind: str  # "local" now; "remote" when Cloudflare (step 11) arrives
    queue: asyncio.Queue[dict[str, Any] | None] = field(default_factory=lambda: asyncio.Queue(CLIENT_QUEUE))
    connected_at: float = field(default_factory=time.time)
    reconnects: int = 0
    rtt_ms: deque[float] = field(default_factory=lambda: deque(maxlen=6))  # phone <-> this computer round trips


def speaker_pcm(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """A sentence as phones get it: 24 kHz mono, same headroom and soft edges as the church speaker (owner
    2026-11-14: clicking); MP3 itself overshoots near 0 dBFS."""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate != MP3_RATE and len(a):
        n = round(len(a) * MP3_RATE / sample_rate)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    from churchtranslate.tts.player import for_speaker  # noqa: PLC0415

    return for_speaker(a, MP3_RATE, 1.0)


def _mp3(pcm: np.ndarray) -> bytes:
    import soundfile as sf  # noqa: PLC0415

    buf = io.BytesIO()
    sf.write(buf, pcm, MP3_RATE, format="MP3")
    return buf.getvalue()


def encode_mp3(audio: np.ndarray, sample_rate: int) -> bytes:
    return _mp3(speaker_pcm(audio, sample_rate))


# ---------------------------------------------------------------------- screen-off mode: one continuous voice stream
# Owner 2026-12-06: phone BROWSERS lose the voice when the screen turns off (the page's JS is suspended, so the next
# sentence's clip never starts). Default on the phone page (2026-12-20): one endless MP3 (like internet radio) that
# the browser keeps playing locked. Every stream phone hears the same timeline as the church voice: a sentence's audio
# when the church voice plays it, silence in real time between sentences and while Mute all is on.
STREAM_TICK_S = 0.1  # audio is made and sent in steps of this length
STREAM_LEVEL = 0.6  # LAME constant bit rate at 24 kHz mono: 0.6 = 64 kbit/s (measured 2026-12-06), 8 KB/s
STREAM_PREBUFFER_S = 0.5  # a phone that connects gets the last this-much at once, so its player starts promptly
STREAM_CLIENT_S = 8.0  # audio waiting for one slow phone, at most; then it skips ahead to now (memory stays bounded)
STREAM_PENDING_S = 60.0  # voice waiting to be streamed, at most (oldest sentences dropped beyond it)
STREAM_CATCH_UP_S = 1.0  # after a stall of the event loop, at most this much audio is made at once

_STREAM_QUEUE = max(1, round(STREAM_CLIENT_S / STREAM_TICK_S))  # chunks (one per tick)

_L3_KBPS = {1: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
            2: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)}  # fmt: skip
_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}  # MPEG version bits


def mp3_frame_len(b: bytes | bytearray, i: int) -> int:
    """Length of the MPEG Layer III frame starting at b[i], or 0 if no valid frame header is there."""
    if i + 4 > len(b) or b[i] != 0xFF or (b[i + 1] & 0xE0) != 0xE0 or ((b[i + 1] >> 1) & 3) != 1:
        return 0
    ver, br_i, sr_i, pad = (b[i + 1] >> 3) & 3, b[i + 2] >> 4, (b[i + 2] >> 2) & 3, (b[i + 2] >> 1) & 1
    if ver == 1 or br_i in (0, 15) or sr_i == 3:
        return 0
    kbps, rate = _L3_KBPS[1 if ver == 3 else 2][br_i], _RATES[ver][sr_i]
    return (144 if ver == 3 else 72) * kbps * 1000 // rate + pad


class Mp3Stream:
    """One continuous LAME encoder (through libsndfile), constant bit rate: its frames, sent one after another,
    play without gaps. Output is cut at frame boundaries, so a phone can join at any chunk."""

    def __init__(self) -> None:
        import soundfile as sf  # noqa: PLC0415

        self._out = bytearray()
        self._pos = 0
        self._closing = False
        self._f = sf.SoundFile(self, "w", samplerate=MP3_RATE, channels=1, format="MP3",  # type: ignore[arg-type]
                               bitrate_mode="CONSTANT", compression_level=STREAM_LEVEL)  # fmt: skip

    # file-like object for libsndfile (it writes the frames here; it never needs to read or seek in a stream)
    def write(self, b: bytes) -> int:
        if not self._closing:  # on close libsndfile would add tags: nobody hears them
            self._out += b
        self._pos += len(b)
        return len(b)

    def tell(self) -> int:
        return self._pos

    def seek(self, _offset: int, _whence: int = 0) -> int:
        return self._pos

    def read(self, _n: int = -1) -> bytes:
        return b""

    def encode(self, pcm: np.ndarray) -> bytes:
        """Encode the next samples; returns the complete frames ready so far."""
        self._f.write(np.asarray(pcm, dtype=np.float32))
        i, b = 0, self._out
        while i < len(b):
            n = mp3_frame_len(b, i)
            if n == 0:  # not a frame start (never seen from LAME): skip a byte to find the next one
                i += 1
                continue
            if i + n > len(b):
                break
            i += n
        out = bytes(b[:i])
        del b[:i]
        return out

    def close(self) -> None:
        self._closing = True
        with contextlib.suppress(Exception):
            self._f.close()


@dataclass
class StreamClient:
    id: str
    kind: str
    queue: asyncio.Queue[bytes | None] = field(default_factory=lambda: asyncio.Queue(_STREAM_QUEUE))
    skipped: int = 0  # times this phone was too slow and jumped ahead to now


class VoiceStream:
    """Screen-off mode: the church voice as one endless MP3 for every phone that asked for it."""

    def __init__(self, muted: Callable[[], bool]) -> None:
        self.muted = muted
        self.clients: dict[str, StreamClient] = {}
        self._pending: deque[tuple[str, np.ndarray]] = deque()  # (thought id, 24 kHz samples not yet sent)
        self._recent: deque[bytes] = deque(maxlen=max(1, round(STREAM_PREBUFFER_S / STREAM_TICK_S)))
        self._task: asyncio.Task[None] | None = None
        self.sent_s = 0.0  # audio made since the stream started (seconds)

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def pending_s(self) -> float:
        return sum(len(a) for _i, a in self._pending) / MP3_RATE

    def connect(self, kind: str = "local") -> StreamClient | None:
        if len(self.clients) >= MAX_LISTENERS:
            return None
        c = StreamClient(id=secrets.token_hex(6), kind=kind)  # anonymous, like the text connection
        for chunk in self._recent:
            c.queue.put_nowait(chunk)
        self.clients[c.id] = c
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="listener-voice-stream")
        return c

    def disconnect(self, c: StreamClient) -> None:
        self.clients.pop(c.id, None)

    def close_all(self) -> None:
        for c in list(self.clients.values()):
            self._send_to(c, None)

    def add(self, thought_id: str, pcm: np.ndarray) -> None:
        """A sentence the church voice is playing now (already 24 kHz, see speaker_pcm)."""
        if not self.clients or not len(pcm):
            return
        self._pending.append((thought_id, np.asarray(pcm, dtype=np.float32)))
        while self.pending_s > STREAM_PENDING_S and len(self._pending) > 1:
            self._pending.popleft()

    def stop(self, thought_id: str) -> None:
        """The church voice stopped this sentence: so does the stream."""
        self._pending = deque((i, a) for i, a in self._pending if i != thought_id)

    def clear(self) -> None:
        self._pending.clear()

    def take(self, n: int) -> np.ndarray:
        """The next n samples: voice if any is waiting, otherwise silence. Mute all: silence, voice dropped."""
        out = np.zeros(n, dtype=np.float32)
        if self.muted():
            self._pending.clear()
            return out
        i = 0
        while i < n and self._pending:
            tid, a = self._pending[0]
            k = min(n - i, len(a))
            out[i : i + k] = a[:k]
            i += k
            if k == len(a):
                self._pending.popleft()
            else:
                self._pending[0] = (tid, a[k:])
        return out

    def _send_to(self, c: StreamClient, chunk: bytes | None) -> None:
        try:
            c.queue.put_nowait(chunk)
        except asyncio.QueueFull:  # phone too slow: drop what it has not taken and go on from now
            while not c.queue.empty():
                c.queue.get_nowait()
            c.skipped += 1
            c.queue.put_nowait(chunk)

    def produce(self, enc: Mp3Stream, n: int) -> None:
        frames = enc.encode(self.take(n))
        self.sent_s += n / MP3_RATE
        if frames:
            self._recent.append(frames)
            for c in list(self.clients.values()):
                self._send_to(c, frames)

    async def _run(self) -> None:
        enc = Mp3Stream()
        t0, made = time.monotonic(), 0
        try:
            while self.clients:
                due = int((time.monotonic() - t0) * MP3_RATE)
                if due - made > STREAM_CATCH_UP_S * MP3_RATE:  # the loop stalled: do not pile up audio
                    made = due - int(STREAM_CATCH_UP_S * MP3_RATE)
                if due > made:
                    self.produce(enc, due - made)
                    made = due
                await asyncio.sleep(STREAM_TICK_S)
        finally:
            enc.close()
            self._recent.clear()
            self._pending.clear()


_EDITIONS = {"esv": "ESV", "kjv": "KJV"}


def passage_labels(t: ThoughtTranslation) -> tuple[list[str], list[str]]:
    """The thought's Bible passages for phones, in English and in Russian, each with its Bible translation (owner
    2026-11-18: "…what passage, on the software and on the phone also, and which translation")."""
    en: list[str] = []
    ru: list[str] = []
    for r in t.scripture:
        edition = _EDITIONS.get(r.english_edition, "")
        label_en = f"{r.en_ref} · {edition}" if edition else r.en_ref
        label_ru = f"{r.syn_ref} · Синодальный перевод"
        en += [label_en] if label_en not in en else []
        ru += [label_ru] if label_ru not in ru else []
    return en, ru


class ListenerHub:
    def __init__(self, show_english: Callable[[], bool] = lambda: True) -> None:
        self.show_english = show_english
        # Mute all (owner 2026-12-06, for songs): while it is on, phones get no voice AND no text; they go on with the
        # next sentence after Unmute. Everything is still translated and saved for the operator (rule 1).
        self.muted: Callable[[], bool] = lambda: False
        self.mute_from: float | None = None  # a song began here: text from then on is held (SpeechService.mute_from)
        # screen-off mode (owner 2026-12-06), one switch per phone; a lambda: the engine sets `muted` after this
        self.stream = VoiceStream(lambda: self.muted())  # noqa: PLW0108
        self.seq = 0
        self.buffer: deque[dict[str, Any]] = deque(maxlen=REPLAY)
        self.session: dict[str, Any] | None = None
        self.sentences: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.audio: OrderedDict[str, bytes] = OrderedDict()
        self.clients: dict[str, Client] = {}
        self.served_bytes = 0
        # "Same Wi-Fi" hint for phones that came through Cloudflare: the church's public address, learned from this
        # computer's own probe through the tunnel (secret marker, so a phone cannot set it). Kept in memory only.
        self.probe_secret = secrets.token_urlsafe(16)
        self.church_public_ip: str | None = None
        self.local_url: Callable[[], str | None] = lambda: None
        # live source words: finished sentences still waiting for a translation, then the words being heard now
        self._live_pending: OrderedDict[str, tuple[float, str]] = OrderedDict()  # segment id -> (end_s, text)
        self._live_words: list[tuple[float, str]] = []  # committed words of the sentence being heard (end_s, text)
        self._live_tail = ""  # provisional (may still change) words
        self.live_text = ""

    # ------------------------------------------------------------------ events
    def _push(self, type_: str, data: dict[str, Any], keep: bool = True) -> None:
        self.seq += 1
        ev = {"seq": self.seq, "type": type_, "data": data, "at": time.time()}
        if keep:
            self.buffer.append(ev)
        for c in list(self.clients.values()):
            try:
                c.queue.put_nowait(ev)
            except asyncio.QueueFull:  # phone too slow: drop its backlog and make it reload the snapshot
                while not c.queue.empty():
                    c.queue.get_nowait()
                c.queue.put_nowait({"seq": self.seq, "type": "reset", "data": None, "at": time.time()})

    @property
    def _source_key(self) -> str:
        """The pastor's own words: "en" for English → Russian; "ru" for Russian → English (RE7). Sentences always
        carry `ru` = Russian text and `en` = English text, whatever the direction."""
        return "ru" if self.session and self.session.get("target") == "en" else "en"

    def public(self, ev: dict[str, Any]) -> dict[str, Any]:
        """What a phone receives: the pastor's original-language text removed when the operator turned it off."""
        src = self._source_key
        if ev.get("type") == "live" and not self.show_english():
            return {**ev, "data": {"text": ""}}
        if self.show_english() or src not in (ev.get("data") or {}) or ev.get("type") != "sentence":
            return ev
        return {**ev, "data": {k: v for k, v in ev["data"].items() if k != src}}

    def since(self, after: int) -> list[dict[str, Any]] | None:
        """Events after `after`, or None when the phone missed more than the buffer holds."""
        if after >= self.seq:
            return []
        if not self.buffer or after < self.buffer[0]["seq"] - 1:
            return None
        return [e for e in self.buffer if e["seq"] > after]

    def snapshot(self) -> dict[str, Any]:
        recent = list(self.sentences.values())[-SNAPSHOT_SENTENCES:]
        if not self.show_english():
            src = self._source_key
            recent = [{k: v for k, v in s.items() if k != src} for s in recent]
        live = self.live_text if self.show_english() else ""
        return {"seq": self.seq, "session": self.session, "sentences": recent, "english": self.show_english(),
                "live": live}  # fmt: skip

    # ------------------------------------------------------------------ inputs from the session manager
    def session_started(self, session_id: str, name: str, target: str = "ru") -> None:
        self.session = {"id": session_id, "name": name, "live": True, "started": time.time()}
        if target != "ru":  # Russian → English (RE7): the phone page shows English, in English
            self.session["target"] = target
        self.sentences.clear()
        self.audio.clear()
        self.stream.clear()
        self._live_reset()
        self._push("session", self.session)

    def session_ended(self) -> None:
        if self.session:
            self.session = {**self.session, "live": False}
            self._live_reset()
            self._push("live", {"text": ""}, keep=False)
            self._push("session", self.session)

    # ------------------------------------------------------------------ live source words
    def unmuted(self) -> None:
        """After Mute all: phones start again from what is said next, not the words heard during the song."""
        self._live_reset()
        if self.session is not None and self.show_english():
            self._push("live", {"text": ""}, keep=False)

    def _live_reset(self) -> None:
        self._live_pending.clear()
        self._live_words, self._live_tail, self.live_text = [], "", ""

    def _live_send(self) -> None:
        parts = [txt for _e, txt in self._live_pending.values()] + [w for _e, w in self._live_words]
        words = " ".join([*parts, self._live_tail]).split()
        text = " ".join(words[-LIVE_WORDS:])
        if len(words) > LIVE_WORDS:
            text = "… " + text
        if self.muted() or self.mute_from is not None:
            return
        if text != self.live_text:
            self.live_text = text
            if self.show_english():
                self._push("live", {"text": text}, keep=False)

    def live_delta(self, d: TranscriptDelta) -> None:
        """Words recognized while he speaks: committed ones stay, the provisional tail may still change."""
        if self.session is None or d.session_id != self.session["id"]:
            return
        self._live_words += [(w.end_s, w.text) for w in d.committed]
        self._live_tail = " ".join(w.text for w in d.provisional)
        self._live_send()

    def live_segment(self, seg: FinalTranscriptSegment) -> None:
        """A source sentence is finished: it waits for its translation."""
        if self.session is None or seg.session_id != self.session["id"]:
            return
        self._live_words = [(e, w) for e, w in self._live_words if e > seg.end_s + 0.01]
        self._live_pending[seg.segment_id] = (seg.end_s, seg.effective_text)
        while len(self._live_pending) > LIVE_PENDING:
            self._live_pending.popitem(last=False)
        self._live_send()

    def _live_translated(self, t: ThoughtTranslation) -> None:
        """By time, not by id: the paid engines translate their own pieces of the same audio (one session clock)."""
        for sid in t.source_segment_ids:
            self._live_pending.pop(sid, None)
        for sid, (end_s, _txt) in list(self._live_pending.items()):
            if end_s <= t.end_s + 0.05:
                del self._live_pending[sid]
        self._live_words = [(e, w) for e, w in self._live_words if e > t.end_s + 0.05]
        self._live_send()

    def translation(self, t: ThoughtTranslation) -> None:
        if self.session is None or t.session_id != self.session["id"] or t.status == TranslationStatus.PENDING:
            return
        if self.muted() or (self.mute_from is not None and t.start_s >= self.mute_from):
            self._live_translated(t)
            return
        s = self.sentences.get(t.thought_id) or {"id": t.thought_id, "n": t.sequence, "spoken": None}
        refs_en, refs_ru = passage_labels(t)
        if t.target_language == "en":  # Russian → English (RE7): en_text holds the Russian source
            s.update(en=t.effective_ru or None, ru=t.en_text, refs=refs_en, refs_en=refs_en, refs_ru=refs_ru)
        else:
            s.update(en=t.en_text, ru=t.effective_ru or None, refs=refs_ru, refs_en=refs_en, refs_ru=refs_ru)
        self.sentences[t.thought_id] = s
        while len(self.sentences) > 400:
            self.sentences.popitem(last=False)
        self._push("sentence", dict(s))
        self._live_translated(t)

    async def speech(self, seg: SpeechSegment, audio: np.ndarray | None, sample_rate: int) -> None:
        """The church voice started, stopped or finished a sentence. Phones follow the same timeline."""
        if self.session is None or seg.session_id != self.session["id"]:
            return
        s = self.sentences.get(seg.thought_id)
        muted = seg.muted or self.muted()
        if muted and (seg.status == SpeechStatus.PLAYING or s is None):
            return  # Mute all: phones get no voice (and never saw this sentence's text)
        if seg.status == SpeechStatus.PLAYING and audio is not None and len(audio):
            pcm = await asyncio.to_thread(speaker_pcm, audio, sample_rate)
            self.stream.add(seg.thought_id, pcm)  # screen-off phones: same moment as the church voice
            mp3 = await asyncio.to_thread(_mp3, pcm)
            aid = f"{seg.sequence}-{secrets.token_hex(4)}"
            self.audio[aid] = mp3
            while len(self.audio) > AUDIO_KEEP:
                self.audio.popitem(last=False)
            dur = round(len(audio) / sample_rate, 2)
            # how long ago the church voice began it: ~0 for the local voice (sent as it starts), the phrase's length
            # for GPT-Live (sent when it ends) - phones time each clip from its real start (live 2026-11-22)
            age_ms = max(0, int(time.time() * 1000 - seg.started_at_ms)) if seg.started_at_ms else 0
            self._push("speak", {"id": seg.thought_id, "n": seg.sequence, "text": seg.text,
                                 "audio": f"/audio/{aid}.mp3", "duration_s": dur, "age_ms": age_ms})  # fmt: skip
        elif seg.status == SpeechStatus.INTERRUPTED:
            self.stream.stop(seg.thought_id)
            self._push("stop", {"id": seg.thought_id})
        elif seg.status in (SpeechStatus.SPOKEN, SpeechStatus.NOT_SPOKEN):
            spoken = seg.status == SpeechStatus.SPOKEN and not seg.muted  # muted when it started: nobody heard it
            if s is not None:
                s["spoken"] = spoken
            self._push("spoken", {"id": seg.thought_id, "spoken": spoken})

    # ------------------------------------------------------------------ listeners
    def connect(self, kind: str = "local") -> Client | None:
        if len(self.clients) >= MAX_LISTENERS:
            return None
        c = Client(id=secrets.token_hex(6), kind=kind)  # anonymous, per connection; nothing about the phone
        self.clients[c.id] = c
        return c

    def disconnect(self, c: Client) -> None:
        self.clients.pop(c.id, None)

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {"served_mb": round(self.served_bytes / 1e6, 2), "streams": len(self.stream.clients)}
        for kind in ("local", "remote"):
            cs = [c for c in self.clients.values() if c.kind == kind]
            rtts = sorted(r for c in cs for r in c.rtt_ms)
            # A phone with its screen off can lose the text connection while its screen-off sound keeps playing:
            # it is still listening (anonymous connections: a phone with both is not counted twice, max not sum)
            out[kind] = max(len(cs), sum(1 for c in self.stream.clients.values() if c.kind == kind))
            # Measured only: None until a phone on that path has answered a ping.
            out[f"{kind}_rtt_ms"] = round(rtts[len(rtts) // 2]) if rtts else None
            out[f"{kind}_reconnects"] = sum(c.reconnects for c in cs)
        return out
