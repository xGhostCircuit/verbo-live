"""Paid option A (owner 2026-11-19): OpenAI live voice translation.

Model (owner 2026-11-19 evening): GPT-Live (gpt-live-1.1, the voice model of the ChatGPT app) prompted as a
simultaneous interpreter with ONE fixed voice and a small church glossary (live_prompts.py). gpt-realtime-translate
stays available ("translate"): it spoke in sections (52-77 % of the time, stops mid-sentence) and copied the
speaker's voice, which the owner rejected. GPT-Live also sends what it heard, with times: each translated phrase is
paired with the pastor's words and the local transcript blocks (side by side, highlighted).

The pastor's audio (the same 16 kHz feed the local recognizer gets) is streamed to OpenAI; the translated voice comes
back continuously (24 kHz PCM16, silence included) and goes straight to the church speaker, with no waiting for
whole sentences. Measured on our 5-minute clips (2026-11-19, .cache/scratch/openai_rt_2026-11-19): 3-5 s behind the
pastor most of the time.

What this module guarantees:
- Free local AI stays the backup: any connection problem sets state "offline" and the session manager speaks with
  the local voice; reconnecting is tried at once and keeps being tried (owner: "do not ask, switch right away").
- An OpenAI session ends after 60 minutes (expires_at, measured): a new one is opened at a pause in speech after
  ROTATE_AFTER_S; the old one is closed properly so it finishes what it was saying (its voice plays first).
- Spending: seconds of audio sent are counted; at the monthly limit the voice switches to the local AI.
- The key is only ever sent in the Authorization header to api.openai.com; it is never logged.
- Phones and Live Studio get the translation phrase by phrase (cut at pauses in the translated voice), with the
  text OpenAI wrote for it. Every text event is logged per session (for later improvement, never during a service).
Not possible with this model (OpenAI documentation): glossary, prompt, voice choice. Option B will keep them.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soxr

from churchtranslate.paid import live_prompts
from churchtranslate.paid.usage import OPENAI_LIVE_PER_MIN, OPENAI_TRANSLATE_PER_MIN, Usage

log = logging.getLogger(__name__)

URL = "wss://api.openai.com/v1/realtime/translations?model=gpt-realtime-translate"
MODEL = "gpt-realtime-translate"
LIVE_URL = "wss://api.openai.com/v1/live/sessions"
LIVE_MODEL = "gpt-live-1.1"
SOURCE_STALE_S = 10.0  # heard source words older than this always go with the next phrase (side by side stays in step)
LAG_START_S = 2.5  # GPT-Live's usual distance behind the pastor (measured 2026-11-19: 1-3 s with the pace prompt)
LAG_MAX_S = 15.0
TIME_PAIR_WINDOW_S = 4.0  # a phrase end pairs with the pastor's sentence end this close to the expected time
SRC_PER_OUT = {"en": 0.86, "ru": 1.1}  # source words per translated word (measured 2026-11-19: RU→EN lAB, EN→RU 9SV;
# learning it live was worse: OpenAI's transcript of the pastor arrives late; sentence ends correct the rest)
CAPITALIZED_WORDS = {  # capitalized inside a sentence: not the start of a new one (English, and Russian for RU→EN)
    "I", "I'm", "I'll", "I've", "I'd", "God", "God's", "Lord", "Lord's", "Jesus", "Christ", "He", "Him", "His", "Holy",
    "Spirit", "Father", "Son", "Bible", "Scripture", "Бог", "Бога", "Богу", "Богом", "Господь", "Господа", "Господу",
    "Господом", "Иисус", "Иисуса", "Иисусу", "Христос", "Христа", "Христу", "Дух", "Духа", "Святой", "Святого",
    "Отец", "Отца", "Он", "Его", "Ему", "Им", "Нём", "Библия", "Библии", "Писание",
}  # fmt: skip
OUT_RATE = 24000  # OpenAI's audio format both ways
IN_RATE = 16000  # the app's recognition feed
CHUNK = OUT_RATE // 5  # 200 ms: OpenAI's frame size
FRAME = OUT_RATE // 50  # 20 ms playback frames
CONNECT_TIMEOUT_S = 8.0
STALL_S = 5.0  # no event from OpenAI for this long while audio is being sent = connection broken
MAX_UNSENT_S = 3.0  # audio waiting to be sent (network stuck) = connection broken
START_BUFFER_S = 10.0  # while the FIRST connection opens, the pastor's audio is kept and sent (OpenAI hears it all)
RETRY_S = (1.0, 2.0, 3.0, 5.0)  # reconnect waits, then every 5 s
ROTATE_AFTER_S = 50 * 60.0  # sessions expire after 60 min: open the next one at a pause after 50 min
ROTATE_LATEST_S = 56 * 60.0  # ... or at the latest here, pause or not
PAUSE_RMS = 0.01  # input below this (float, full scale 1.0) counts as a pause
SILENT_OUT = 100  # output frame RMS (int16) below this is silence
PHRASE_GAP_S = 0.35  # this much silence in the translated voice ends a phrase (phones, Live Studio)
# live 2026-11-22: 0.6 s / 20 s phrases reached phones 10-30 s late during a continuous Bible reading
# live 2026-11-22 (owner): 0.35 s pauses cut the English into fragments ("truth after truth," | "we repeat,") on Live
# Studio and phones - a short pause now ends a phrase only after a whole sentence; a long pause or the cap still cut
PHRASE_MAX_S = 9.0  # a longer phrase ends at the next short pause (0.2 s)
PHRASE_LONG_GAP_S = 1.2  # a pause this long ends a phrase even mid-sentence (phones keep flowing)
SENTENCE_END = (".", "!", "?", "…", '"', "»", "”", ":", ";")
JITTER_S = 0.3  # voice kept waiting before playing (start, and after the buffer ran dry): replay 2026-11-22 - OpenAI's
# 100 ms pieces arrive up to 0.4 s apart, and playing each at once left 30-75 tiny holes inside words per 3 minutes
# (heard as stutter); with 0.3 s waiting 1-5 remain. The ChatGPT app keeps a small buffer like this too.
CATCH_UP_S = 1.5  # after a hold (Pause, reconnect): long pauses are shortened while more than this waits (never words)
# 2026-11-22 ("like the ChatGPT app"): otherwise the voice plays exactly as it comes; a backlog only builds up while
# the voice is held, so shortening pauses at other times only cut the model's own pacing
HEADROOM = 0.7  # the voice never reaches full scale on the speaker


class Stream(Protocol):
    def write(self, data: np.ndarray) -> None: ...
    def close(self) -> None: ...


def open_device_stream(index: int) -> tuple[Stream, int]:
    """A continuous output on device `index` at its own rate (as the local voice: avoids CoreAudio crackle)."""
    import sounddevice as sd  # noqa: PLC0415

    from churchtranslate.audio.devices import PORTAUDIO  # noqa: PLC0415
    from churchtranslate.tts.player import OUTPUT_LATENCY_S, device_rate  # noqa: PLC0415

    with PORTAUDIO.lock:
        rate = device_rate(sd, index) or OUT_RATE
        s = sd.OutputStream(samplerate=rate, channels=1, dtype="float32", device=index, latency=OUTPUT_LATENCY_S)
        s.start()
        PORTAUDIO.outputs_open += 1

    class _S:
        def write(self, data: np.ndarray) -> None:
            s.write(np.ascontiguousarray(data.reshape(-1, 1)))

        def close(self) -> None:
            try:
                s.close()
            finally:
                with PORTAUDIO.lock:
                    PORTAUDIO.outputs_open -= 1

    return _S(), rate


@dataclass
class Phrase:
    """One stretch of translated voice between pauses, with the text OpenAI wrote for it."""

    text: str
    audio: np.ndarray  # float32, OUT_RATE
    started_at: float  # wall clock when the speaker started it
    duration_s: float
    source: str = ""  # what the pastor said for it (GPT-Live's hearing; empty with gpt-realtime-translate)
    source_end_s: float | None = None  # where those words end, seconds of audio since OpenAI started hearing


class StreamOut:
    """The translated voice to the speaker(s), continuously, in its own thread.

    targets(): output device indexes (the session manager's routed outputs: sound system, + this computer when
    "Hear on this computer" is on); none = a silent clock keeps time. muted(): play silence (time passes, as the
    local Mute). held(): keep everything for later (Pause, and while the local voice finishes after a reconnect);
    afterwards long pauses are shortened until it has caught up. Phrases are cut from what is actually played."""

    def __init__(self, targets: Callable[[], list[int]], volume: Callable[[], float], muted: Callable[[], bool],
                 held: Callable[[], bool], on_phrase: Callable[[Phrase], None],
                 open_stream: Callable[[int], tuple[Stream, int]] = open_device_stream,
                 on_progress: Callable[[str, float], None] | None = None) -> None:  # fmt: skip
        self.targets, self.volume, self.muted, self.held = targets, volume, muted, held
        self.on_phrase, self.open_stream = on_phrase, open_stream
        # owner 2026-11-19: the text must show WHILE the voice speaks it, not after: called with the phrase's text
        # so far (from its first word on, as more is spoken) and the wall clock it started
        self.on_progress = on_progress
        self._ph_shown = -1
        self._buf: deque[np.ndarray] = deque()  # int16 frames, FRAME samples each
        self._partial = np.zeros(0, np.int16)
        self._lock = threading.Lock()
        self.received = 0  # samples received from OpenAI (text is tagged with this)
        self.played = 0  # samples taken from the buffer (played or skipped)
        self._texts: deque[tuple[int, str]] = deque()  # (received-sample position, text delta)
        self._streams: dict[int, tuple[Stream, int, Any]] = {}
        self._ph_audio: list[np.ndarray] = []
        self._ph_text: list[str] = []
        self._ph_start: float | None = None
        self._silent_run = 0
        self._backlog = False  # voice piled up while held: shorten long pauses until caught up
        self._primed = False  # JITTER_S of voice has been waiting since the buffer was last empty
        self._rx_t = 0.0  # when OpenAI's voice last arrived (monotonic)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="openai-voice-out", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def write(self, pcm: np.ndarray) -> None:
        with self._lock:
            a = np.concatenate([self._partial, pcm.astype(np.int16)])
            n = len(a) // FRAME * FRAME
            for i in range(0, n, FRAME):
                self._buf.append(a[i : i + FRAME])
            self._partial = a[n:]
            self.received += len(pcm)
            self._rx_t = time.monotonic()

    def text(self, delta: str) -> None:
        with self._lock:
            self._texts.append((self.received, delta))

    @property
    def waiting_s(self) -> float:
        return len(self._buf) * FRAME / OUT_RATE

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(2.0)
        self._end_phrase(final=True)
        for s, _, _ in self._streams.values():
            with contextlib.suppress(Exception):
                s.close()
        self._streams.clear()

    # ------------------------------------------------------------------ thread
    def _outputs(self) -> list[tuple[Stream, int, Any]]:
        want = list(dict.fromkeys(self.targets()))
        for idx in [i for i in self._streams if i not in want]:
            with contextlib.suppress(Exception):
                self._streams.pop(idx)[0].close()
        for idx in want:
            if idx not in self._streams:
                try:
                    s, rate = self.open_stream(idx)
                except Exception:
                    log.warning("Could not open output %s for the OpenAI voice", idx, exc_info=True)
                    continue
                rs = soxr.ResampleStream(OUT_RATE, rate, 1, dtype="float32") if rate != OUT_RATE else None
                self._streams[idx] = (s, rate, rs)
        return [self._streams[i] for i in want if i in self._streams]

    def _next(self) -> np.ndarray | None:
        with self._lock:
            if self.held() or not self._buf:
                self._backlog = self._backlog or (bool(self._buf) and self.held())
                self._primed = self._primed and bool(self._buf)  # ran dry: wait for JITTER_S again
                return None
            if not self._primed:  # nothing new for a moment (the end): what waits is played anyway
                if self.waiting_s < JITTER_S and time.monotonic() - self._rx_t < JITTER_S:
                    return None
                self._primed = True
            frame = self._buf.popleft()
            self.played += FRAME
            texts = []
            while self._texts and self._texts[0][0] <= self.played:
                texts.append(self._texts.popleft()[1])
        self._ph_text.extend(texts)
        return frame

    def _run(self) -> None:
        silence = np.zeros(FRAME, np.float32)
        next_t = time.monotonic()
        while not self._stop.is_set():
            frame = self._next()
            if frame is not None:
                loud = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2))) >= SILENT_OUT
                self._track(frame, loud)
                self._progress()
                if self._shorten(loud):
                    continue  # behind after a hold: a long pause is shortened (words are never skipped)
                out = silence if self.muted() else frame.astype(np.float32) / 32768 * HEADROOM * self.volume()
            else:
                out = silence
            outs = self._outputs()
            if not outs:  # nobody to play to: keep real time
                next_t = max(next_t + FRAME / OUT_RATE, time.monotonic() - 0.2)
                time.sleep(max(0.0, next_t - time.monotonic()))
                continue
            for s, _rate, rs in outs:
                try:
                    s.write(rs.resample_chunk(out) if rs else out)
                except Exception:
                    log.warning("OpenAI voice output failed; reopening", exc_info=True)
                    for idx, v in list(self._streams.items()):
                        if v[0] is s:
                            self._streams.pop(idx)
            next_t = time.monotonic()

    def _shorten(self, loud: bool) -> bool:
        """Skip this silent frame? Only while catching up after a hold, inside a pause longer than 0.3 s."""
        if self._backlog and self.waiting_s <= CATCH_UP_S:
            self._backlog = False  # caught up after the hold
        return self._backlog and not loud and self._silent_run * FRAME / OUT_RATE > 0.3

    def _track(self, frame: np.ndarray, loud: bool) -> None:
        """Cut phrases at pauses in what is played: phones and Live Studio follow the speaker."""
        if loud:
            if self._ph_start is None:
                self._ph_start = time.time()
            self._silent_run = 0
        else:
            self._silent_run += 1
        if self._ph_start is None:
            return
        self._ph_audio.append(frame)
        gap = self._silent_run * FRAME / OUT_RATE
        length = len(self._ph_audio) * FRAME / OUT_RATE
        whole = "".join(self._ph_text).rstrip().endswith(SENTENCE_END)
        if ((gap >= PHRASE_GAP_S and whole) or gap >= PHRASE_LONG_GAP_S or (length >= PHRASE_MAX_S and gap >= 0.2)
                or length >= PHRASE_MAX_S + 4):  # fmt: skip
            self._end_phrase()

    def _progress(self) -> None:
        if self.on_progress is None or self._ph_start is None:
            return
        text = "".join(self._ph_text).strip()
        if text and len(text) != self._ph_shown:
            self._ph_shown = len(text)
            self.on_progress(text, self._ph_start)

    def _end_phrase(self, final: bool = False) -> None:
        if self._ph_start is None:
            return
        audio = np.concatenate(self._ph_audio).astype(np.float32) / 32768 if self._ph_audio else np.zeros(0)
        raw, carry = "".join(self._ph_text), ""
        with self._lock:
            nxt = self._texts[0][1] if self._texts else ""
        # live 2026-11-19: a pause inside a word split it over two blocks ("Отягощ" | "ает"): the start of a word
        # that continues in the next text goes with the next phrase
        # live 9SV: the rest of the word ("грех" | "овное") often arrives a moment AFTER the pause, so an unfinished
        # last word (no punctuation after it) waits for the next phrase unless the next text starts a new word
        if not final and raw[-1:].isalnum() and (nxt[:1].isalnum() or (not nxt and " " in raw.strip())):
            cut = raw.rfind(" ")
            raw, carry = raw[: cut + 1], raw[cut + 1 :]
        text = raw.strip()
        start = self._ph_start
        self._ph_audio, self._ph_text, self._ph_start, self._ph_shown = [], [carry] if carry else [], None, -1
        if text or len(audio):
            self.on_phrase(Phrase(text=text, audio=audio, started_at=start, duration_s=len(audio) / OUT_RATE))


Connect = Callable[..., Any]


def _default_connect(url: str, key: str) -> Any:
    import websockets  # noqa: PLC0415 - only when a paid session runs

    return websockets.connect(url, additional_headers={"Authorization": f"Bearer {key}"}, max_size=None,
                              open_timeout=CONNECT_TIMEOUT_S, ping_interval=10, ping_timeout=10)  # fmt: skip


class _Conn:
    """One OpenAI translation session (one WebSocket)."""

    def __init__(self, ws: Any, gen: int) -> None:
        self.ws, self.gen = ws, gen
        self.opened = time.monotonic()
        self.last_event = time.monotonic()
        self.closed = asyncio.Event()
        self.reader: asyncio.Task[None] | None = None
        self.expires_at: float | None = None
        self.audio_t0 = 0.0


@dataclass
class VoiceStatus:
    state: str = "off"  # off | connecting | live | offline | limit | stopped
    error: str | None = None
    since: float = field(default_factory=time.time)
    reconnects: int = 0
    sent_s: float = 0.0
    session_cost_usd: float = 0.0


class OpenAiVoice:
    """Streams the pastor to OpenAI and plays the translation. `on_state(state)` tells the session manager when to
    use the local voice (anything but "live")."""

    def __init__(self, key: str, language: str, out: StreamOut, usage: Usage, limit_usd: Callable[[], float],
                 on_state: Callable[[str], Awaitable[None]], log_path: Path | None = None,
                 connect: Connect = _default_connect, url: str | None = None, model: str = "live") -> None:  # fmt: skip
        self._key, self.language, self.out, self.usage, self.limit_usd = key, language, out, usage, limit_usd
        self.on_state, self.log_path, self._connect = on_state, log_path, connect
        self.live = model == "live"
        self.url = url or (LIVE_URL if self.live else URL)
        self.model_name = LIVE_MODEL if self.live else MODEL
        self.per_min = OPENAI_LIVE_PER_MIN if self.live else OPENAI_TRANSLATE_PER_MIN
        self._fed_s = 0.0  # seconds of the pastor's audio fed so far
        self._heard: deque[tuple[str, float]] = deque()  # (source word, end in audio seconds) not yet paired
        self._heard_partial = ""
        self._heard_end = 0.0
        self.lag_s = LAG_START_S  # how far the voice runs behind the pastor (median of the last phrase ends)
        self._lags: list[float] = []
        self._wrong_end = -1e9  # audio time of the last heard word in the wrong language (not the pastor's)
        self._owed = 0  # source words the LAST phrase rendered that OpenAI had not transcribed yet when it ended
        self.status = VoiceStatus()
        self._rs = soxr.ResampleStream(IN_RATE, OUT_RATE, 1, dtype="float32")
        self._pending = np.zeros(0, np.int16)  # 24 kHz audio not yet sent
        self._recent_rms = 1.0
        self._conn: _Conn | None = None
        self._draining: _Conn | None = None
        self._held_out: list[tuple[str, Any]] = []  # output of the new session while the old one finishes
        self._gen = 0
        self._task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._stopping = False
        self._first = True  # the first connection of the session has not been made yet
        self.from_start = True  # OpenAI heard the service from its first second (nothing dropped while connecting)
        self._unbilled_s = 0.0
        self._log_f: Any = None

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_f = self.log_path.open("a", encoding="utf-8")
        self.out.start()
        self._task = asyncio.create_task(self._run(), name="openai-voice")

    def feed(self, mono16: np.ndarray) -> None:
        """The pastor's audio (16 kHz float). Kept short while offline: only live audio is sent, never a backlog
        (the local voice covers what OpenAI did not hear)."""
        if self._stopping:
            return
        a = self._rs.resample_chunk(np.asarray(mono16, dtype=np.float32))
        self._fed_s += len(mono16) / IN_RATE
        if len(mono16):
            self._recent_rms = 0.8 * self._recent_rms + 0.2 * float(np.sqrt(np.mean(np.square(mono16))))
        pcm = (np.clip(a, -1, 1) * 32767).astype(np.int16)
        self._pending = np.concatenate([self._pending, pcm])
        if self._conn is None:
            # first connection: keep the start of the service and send it once connected (live 2026-11-19: the
            # first sentence was otherwise spoken by both voices). Reconnecting: only live audio (local covers it).
            keep = int(START_BUFFER_S * OUT_RATE) if self._first else CHUNK
            if len(self._pending) > keep:
                self._pending = self._pending[-keep:]
                self.from_start = False
        self._wake.set()

    async def stop(self) -> None:
        """End of the service: OpenAI finishes what it heard, then everything closes (<= 15 s)."""
        self._stopping = True
        conn = self._conn
        if conn is not None:
            with contextlib.suppress(Exception):
                await self._send_pending(conn, final=True)
                await conn.ws.send(json.dumps({"type": "session.close"}))
                await asyncio.wait_for(conn.closed.wait(), 15.0)
                deadline = time.monotonic() + 15.0
                while self.out.waiting_s > 0 and time.monotonic() < deadline and not self.out.held():
                    await asyncio.sleep(0.1)
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        for c in (self._conn, self._draining):
            if c is not None:
                with contextlib.suppress(Exception):
                    await c.ws.close()
        self._conn = self._draining = None
        self._bill(force=True)
        await asyncio.to_thread(self.out.close)
        await self._set("stopped")
        if self._log_f:
            self._log_f.close()
            self._log_f = None

    # ------------------------------------------------------------------ helpers
    def _log(self, kind: str, **data: Any) -> None:
        if self._log_f:
            self._log_f.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **data}, ensure_ascii=False))
            self._log_f.write("\n")
            self._log_f.flush()

    async def _set(self, state: str, error: str | None = None) -> None:
        if state == self.status.state and error == self.status.error:
            return
        self.status.state, self.status.error, self.status.since = state, error, time.time()
        self._log("state", state=state, error=error)
        await self.on_state(state)

    def _bill(self, force: bool = False) -> None:
        if self._unbilled_s >= 10.0 or (force and self._unbilled_s > 0):
            self.usage.add_openai_audio(self._unbilled_s, self.per_min)
            self._unbilled_s = 0.0

    def _over_limit(self) -> bool:
        limit = self.limit_usd()
        return limit <= 0 or self.usage.this_month_usd() + self._unbilled_s / 60 * self.per_min >= limit

    # ------------------------------------------------------------------ main loop
    async def _run(self) -> None:
        attempt = 0
        while not self._stopping:
            if self._over_limit():
                await self._set("limit", "Monthly spending limit reached: the free local AI is speaking.")
                return
            await self._set("connecting" if attempt == 0 else "offline", self.status.error)
            try:
                conn = await self._open()
            except Exception as exc:  # noqa: BLE001 - no internet, DNS, refused key, timeouts: all mean "use local"
                msg = _friendly(exc)
                log.warning("OpenAI voice: could not connect (%s)", msg)
                if self._first:  # no start buffer any more: the local voice is speaking it
                    self._first, self.from_start = False, False
                    self._pending = self._pending[-CHUNK:]
                await self._set("offline", msg)
                await asyncio.sleep(RETRY_S[min(attempt, len(RETRY_S) - 1)])
                attempt += 1
                continue
            self._conn = conn
            if attempt and not self._first:
                self.status.reconnects += 1
            if not self._first:
                self.from_start = False
            attempt = 1
            await self._send_pending(conn)  # the start of the service (first connection) or the last 200 ms
            await self._set("live")
            self._first = False
            try:
                await self._pump(conn)
            except Exception as exc:  # noqa: BLE001
                if self._stopping:
                    return
                msg = _friendly(exc)
                log.warning("OpenAI voice: connection lost (%s)", msg)
                self._conn = None
                with contextlib.suppress(Exception):
                    await conn.ws.close()
                await self._set("offline", msg)
            else:
                return

    async def _open(self) -> _Conn:
        ws = await self._connect(self.url, self._key)
        self._gen += 1
        conn = _Conn(ws, self._gen)
        conn.audio_t0 = max(0.0, self._fed_s - len(self._pending) / OUT_RATE)  # its first sample, in audio seconds
        if self.live:
            await ws.send(json.dumps({"type": "session.start", "session": {
                "model": LIVE_MODEL, "instructions": live_prompts.instructions(self.language),
                "audio": {"format": {"type": "audio/pcm", "rate": OUT_RATE},
                          "output": {"voice": live_prompts.VOICES.get(self.language, "marin")}}}}))  # fmt: skip
        else:
            await ws.send(json.dumps({"type": "session.update", "session": {"audio": {
                "input": {"noise_reduction": {"type": "far_field"}},
                "output": {"language": self.language}}}}))  # fmt: skip
        updated = asyncio.get_running_loop().create_future()
        conn.reader = asyncio.create_task(self._read(conn, updated), name=f"openai-voice-read-{conn.gen}")
        try:
            await asyncio.wait_for(updated, CONNECT_TIMEOUT_S)
        except BaseException:
            conn.reader.cancel()
            with contextlib.suppress(Exception):
                await ws.close()
            raise
        return conn

    async def _read(self, conn: _Conn, updated: asyncio.Future[None]) -> None:
        try:
            async for msg in conn.ws:
                conn.last_event = time.monotonic()
                e = json.loads(msg)
                typ = e.get("type")
                if typ == "session.output_audio.delta":
                    self._deliver(conn, "audio", np.frombuffer(base64.b64decode(e["delta"]), np.int16))
                elif typ == "session.output_transcript.delta":
                    self._deliver(conn, "text", e.get("delta", ""))
                    self._log("text", gen=conn.gen, delta=e.get("delta", ""), elapsed_ms=e.get("elapsed_ms"))
                elif typ == "session.input_transcript.delta":
                    self._hear(conn, e.get("delta", ""), e.get("end_ms"))
                    self._log("heard", gen=conn.gen, delta=e.get("delta", ""), end_ms=e.get("end_ms"))
                elif typ in ("session.created", "session.updated", "session.started"):
                    conn.expires_at = e.get("session", {}).get("expires_at") or conn.expires_at
                    if typ in ("session.updated", "session.started") and not updated.done():
                        updated.set_result(None)
                    self._log(typ, gen=conn.gen, expires_at=conn.expires_at)
                elif typ == "error":
                    err = e.get("error") or {}
                    self._log("error", gen=conn.gen, error=err)
                    log.warning("OpenAI voice error: %s", err.get("message"))
                    if not updated.done():
                        updated.set_exception(RuntimeError(err.get("message") or "OpenAI refused the session"))
                elif typ == "session.closed":
                    self._log("closed", gen=conn.gen)
                    break
        finally:
            conn.closed.set()
            if not updated.done():
                updated.set_exception(ConnectionError("OpenAI closed the connection"))
            if self._draining is conn:
                self._finish_drain()

    def _hear(self, conn: _Conn, delta: str, end_ms: Any) -> None:
        """GPT-Live's transcript of the pastor, as words with their end time (side by side pairing)."""
        end = conn.audio_t0 + (float(end_ms) / 1000 if isinstance(end_ms, int | float) else 0.0)
        # replay 2026-11-22: end_ms runs 6-20 % faster than the audio really sent (after 5.5 min: 395 s for 328 s),
        # so pairing slid tens of seconds off; a word can never end after the audio sent so far
        end = min(end, self._fed_s - len(self._pending) / OUT_RATE)
        text = self._heard_partial + delta
        *done, self._heard_partial = text.split(" ")
        for w in done:
            if w and self._wrong_language(w):
                # live 9SV 2026-11-19: after 66 s OpenAI wrote the English pastor down in Russian; those words are
                # not the pastor's — this computer's own transcript shows that part instead
                self._wrong_end = end
            elif w:
                self._heard.append((w, end))
        self._heard_end = end

    def _wrong_language(self, word: str) -> bool:
        cyrillic = any("а" <= c.lower() <= "я" or c in "ёЁ" for c in word)
        latin = sum(c.isascii() and c.isalpha() for c in word) >= 2
        return cyrillic if self.language == "ru" else latin and not cyrillic

    def _sentence_end(self, j: int) -> bool:
        """The j-th heard word ends a sentence: a full stop, or (OpenAI often leaves it out: "with this And
        again") the next word starts with a capital letter that is not "I" or a holy name."""
        h = self._heard
        if h[j - 1][0].rstrip("»\"”’'")[-1:] in ".!?":
            return True
        nxt = h[j][0].lstrip("«\"“‘'") if j < len(h) else ""
        return nxt[:1].isupper() and nxt.rstrip(".,;:!?") not in CAPITALIZED_WORDS

    def _by_time(self) -> int | None:
        """At the end of a phrase: the pastor's sentence end closest to where the voice should be (its usual delay
        behind him). GPT-Live stays a steady few seconds behind and ends phrases where he ended a sentence (live 9SV
        2026-11-19: counting words slid a whole sentence off in long stretches; real delay stayed 1-3 s)."""
        h = self._heard
        target = self._fed_s - self.lag_s
        near = [
            j for j in range(1, len(h) + 1) if abs(h[j - 1][1] - target) <= TIME_PAIR_WINDOW_S and self._sentence_end(j)
        ]
        if not near:
            return None
        k = min(near, key=lambda j: abs(h[j - 1][1] - target))
        self._lags.append(min(LAG_MAX_S, max(0.3, self._fed_s - h[k - 1][1])))
        recent = sorted(self._lags[-5:])
        self.lag_s = recent[len(recent) // 2]
        return k

    def _snap(self, k: int, translated: str) -> int:
        """Move the cut to a sentence end near k: a translated block that ends a sentence (live 9SV: "…что здесь не
        так?") gets a whole source sentence; otherwise the nearest sentence or clause end close by."""
        h = self._heard
        whole = translated.rstrip().rstrip("»\"”’'")[-1:] in ".!?"
        reach = 6 if whole else 3
        best = None
        for j in sorted(range(max(1, k - reach), min(len(h), k + reach) + 1), key=lambda j: abs(j - k)):
            if self._sentence_end(j):
                return j
            if best is None and abs(j - k) <= 3 and h[j - 1][0][-1:] in ",;:—":
                best = j
        return best or k

    def take_until(self, until_s: float) -> tuple[str, float | None]:
        """Every heard word that ended before until_s (the voice had caught up with the pastor and paused)."""
        h, words = self._heard, []
        while h and h[0][1] <= until_s:
            words.append(h.popleft())
        if not words:
            return "", None
        self._owed = 0
        return " ".join(w for w, _ in words), words[-1][1]

    def pay_owed(self) -> tuple[str, float | None]:
        """The words the last phrase is still owed, once OpenAI has transcribed them (snapped to a sentence end)."""
        h = self._heard
        if self._owed <= 0 or not h:
            return "", None
        k = min(len(h), self._owed)
        for j in sorted(range(max(1, k - 3), min(len(h), k + 3) + 1), key=lambda j: abs(j - k)):
            if self._sentence_end(j):
                k = j
                break
        self._owed = max(0, self._owed - k) if k < self._owed else 0
        words = [h.popleft() for _ in range(k)]
        return " ".join(w for w, _ in words), words[-1][1]

    def take_source(self, translated: str, consume: bool = True) -> tuple[str, float | None]:
        """The pastor's words that a translated phrase renders: about as many as its word count implies, snapped to
        a nearby sentence or clause end; words heard long ago always go too, so the pairing never drifts."""
        if self._heard_partial and self._heard_end < self._fed_s - SOURCE_STALE_S:
            self._heard.append((self._heard_partial, self._heard_end))
            self._heard_partial = ""
        h = self._heard
        if not h:
            return "", None
        n_out = len(translated.split())
        want = round(n_out * SRC_PER_OUT.get(self.language, 1.0))
        k = min(len(h), want)
        while k < len(h) and h[k][1] < self._fed_s - SOURCE_STALE_S:
            k += 1
        k = self._snap(k, translated)
        if consume:
            by_time = self._by_time()
            if by_time is not None:
                k, want = by_time, 0  # the sentence the voice has just finished: nothing owed
            # live 9SV 2026-11-19: OpenAI's transcript of the pastor comes a few seconds after the voice, so a long
            # phrase's last words were not there yet and every later block was one clause off: they are owed
            self._owed = max(0, want - len(h)) if want > len(h) else 0
            if self._wrong_end > self._fed_s - SOURCE_STALE_S:
                self._owed = 0  # the missing words were in the wrong language: nothing to wait for
        if k <= 0:
            return "", None
        words = [h.popleft() for _ in range(k)] if consume else list(h)[:k]
        return " ".join(w for w, _ in words), words[-1][1]

    def _deliver(self, conn: _Conn, kind: str, data: Any) -> None:
        """Output in order: a new session's voice waits until the old one has finished (rotation)."""
        if self._draining is not None and conn is not self._draining:
            self._held_out.append((kind, data))
            return
        if kind == "audio":
            self.out.write(data)
        else:
            self.out.text(data)

    def _finish_drain(self) -> None:
        self._draining = None
        held, self._held_out = self._held_out, []
        for kind, data in held:
            if kind == "audio":
                self.out.write(data)
            else:
                self.out.text(data)

    async def _send_pending(self, conn: _Conn, final: bool = False) -> None:
        while len(self._pending) >= CHUNK or (final and len(self._pending)):
            chunk, self._pending = self._pending[:CHUNK], self._pending[CHUNK:]
            kind = "session.input_audio.append" if self.live else "session.input_audio_buffer.append"
            await conn.ws.send(json.dumps({"type": kind,
                                           "audio": base64.b64encode(chunk.tobytes()).decode()}))  # fmt: skip
            secs = len(chunk) / OUT_RATE
            self.status.sent_s += secs
            self.status.session_cost_usd = round(self.status.sent_s / 60 * self.per_min, 3)
            self._unbilled_s += secs

    async def _pump(self, conn: _Conn) -> None:
        while not self._stopping:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), 1.0)
            self._wake.clear()
            if conn.closed.is_set():
                raise ConnectionError("OpenAI closed the connection")
            if len(self._pending) / OUT_RATE > MAX_UNSENT_S:
                raise ConnectionError("the internet connection is too slow or stopped")
            await asyncio.wait_for(self._send_pending(conn), MAX_UNSENT_S)
            if time.monotonic() - conn.last_event > STALL_S:
                raise ConnectionError("OpenAI stopped answering")
            self._bill()
            if self._over_limit():
                with contextlib.suppress(Exception):
                    await conn.ws.send(json.dumps({"type": "session.close"}))
                self._conn = None
                await self._set("limit", "Monthly spending limit reached: the free local AI is speaking.")
                self._stopping = True
                return
            age = time.monotonic() - conn.opened
            if age >= ROTATE_LATEST_S or (age >= ROTATE_AFTER_S and self._recent_rms < PAUSE_RMS):
                conn = await self._rotate(conn)

    async def _rotate(self, old: _Conn) -> _Conn:
        """Hand over to a fresh session before the 60-minute end; the old one finishes its sentence first."""
        try:
            new = await self._open()
        except Exception as exc:  # noqa: BLE001 - keep the old one until it really ends; try again soon
            log.warning("OpenAI voice: could not open the next session yet (%s)", _friendly(exc))
            old.opened = time.monotonic() - ROTATE_AFTER_S + 30.0
            return old
        await self._send_pending(old, final=True)
        self._draining = old
        with contextlib.suppress(Exception):
            await old.ws.send(json.dumps({"type": "session.close"}))
        self._conn = new
        self._log("rotated", old=old.gen, new=new.gen)

        async def close_old() -> None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(old.closed.wait(), 20.0)
            if self._draining is old:
                self._finish_drain()
            with contextlib.suppress(Exception):
                await old.ws.close()

        asyncio.get_running_loop().create_task(close_old(), name="openai-voice-close-old")
        return new


def _friendly(exc: BaseException) -> str:
    text = str(exc) or type(exc).__name__
    low = text.lower()
    if "401" in low or "invalid_api_key" in low or "incorrect api key" in low:
        return "OpenAI did not accept the API key."
    if "429" in low or "quota" in low or "billing" in low:
        return "OpenAI says the account is out of credit or over its limit."
    if "getaddrinfo" in low or "name or service" in low or "nodename" in low or "network is unreachable" in low:
        return "No internet connection."
    if isinstance(exc, TimeoutError) or "timed out" in low:
        return "OpenAI did not answer in time."
    return text[:200]
