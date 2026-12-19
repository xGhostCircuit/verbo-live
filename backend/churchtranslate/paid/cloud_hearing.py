"""Option B, step 1: OpenAI hears the pastor (gpt-live-transcribe) with the church-word list (owner 2026-11-19).

Measured outside the app on our clips (2026-11-19): Russian works, "fatherless" and «Исход» heard right with the
keywords, text 0.6 s after each piece of speech is sent. The model has no automatic turn detection: this class
decides the pieces itself (a short pause, or at most MAX_TURN_S of speech) and sends "commit" for each. Pieces come
back IN ORDER to `on_text(start_s, end_s, text)`.

Anything but "live" (no internet, refused key, no answer, spending limit) is reported through `on_state`, and the
local AI speaks (bridge.py). While offline only live audio is kept, never a backlog.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soxr

from churchtranslate.paid.openai_voice import RETRY_S, START_BUFFER_S, Connect, VoiceStatus, _default_connect, _friendly
from churchtranslate.paid.usage import OPENAI_TRANSCRIBE_PER_MIN, Usage

log = logging.getLogger(__name__)
URL = "wss://api.openai.com/v1/realtime?intent=transcription"
MODEL = "gpt-live-transcribe"
IN_RATE, RATE, CHUNK = 16000, 24000, 4800  # 200 ms chunks of 24 kHz PCM16
CONNECT_TIMEOUT_S = 8.0
PAUSE_S = 0.5  # a pause this long ends a piece of speech
MIN_TURN_S = 1.5
MAX_TURN_S = 8.0  # 12 s in the outside test: 14 of 40 Russian pieces hit it and waited long; 8 s recommended
VOICE_RMS = 0.01  # the loudest a "voice" threshold gets (-40 dBFS); quieter feeds use a level relative to the room
# Live 2026-11-22 (B): the pastor came in at about -45 dBFS, under the fixed -40 dB voice line, so no pause
# was ever seen and 26 of 44 pieces were cut at the 8 s cap mid-word ("Систем|ы", "Подвой итог") - half sentences,
# long waits. Now voice = 10 dB over the room's quiet level (15th percentile of the last 10 s), capped at VOICE_RMS.
# On that sermon recording pieces cut at the cap fell from 92 % to 2 % (median 8.0 s -> 3.2 s).
VOICE_OVER_QUIET = 3.16  # +10 dB
# Live 2026-11-29 (EN -> RU, a boosted mixer): the room between sentences was at -40..-47 dBFS, above the -40 line, so
# half of the pauses were missed and 40 of 202 replayed pieces were cut at the 8 s cap mid-word: "God's | Fatherless"
# for "godless". With `noisy_room` the line may rise to VOICE_RMS_NOISY (-30 dBFS), but never above 13 dB under the loud
# parts: a quiet speaker keeps the old line. Same audio: cut at the cap 40 -> 0, and "godless" was heard.
VOICE_RMS_NOISY = 0.0316
VOICE_UNDER_LOUD = 0.224  # -13 dB
VOICE_RMS_MIN = 0.0015  # -56 dBFS: below this nothing counts as voice (an idle input's hiss)
LEVEL_HISTORY = 100  # 100 ms blocks of feed (10 s)
# Russian → English (live 2026-11-22): 14 % of pieces ran over 6 s (3 % hit the 8 s cap) where the pastor
# spoke without a 0.5 s pause; a sentence end early in such a piece reached the voice up to 6 s late. Once a piece is
# this long, a 0.3 s pause also ends it (replayed on the church recordings 11:13-11:40: pieces over 6 s 13 % -> 6 %,
# cut at the cap 4 % -> 1 %). The chain turns it on for Russian; English → Russian keeps 0.5 s.
LONG_PIECE_S = 4.0
LONG_PAUSE_S = 0.25  # i.e. 3 blocks of 100 ms (0.3 s) - not 0.3, which float steps can miss
ANSWER_S = 6.0  # a committed piece not written back within this = OpenAI stopped answering
MAX_UNSENT_S = 3.0
ROTATE_AFTER_S = 50 * 60.0  # OpenAI realtime sessions end after 60 min: hand over at a pause before that
ROTATE_LATEST_S = 56 * 60.0
PROMPT = "A Christian church sermon (Baptist): Bible books, verses, names and church words."


@dataclass
class _Piece:
    index: int
    start_s: float
    end_s: float
    sent_at: float
    text: str | None = None
    done: bool = False
    item: str = ""  # OpenAI's id for it


@dataclass
class _Conn:
    ws: Any
    gen: int
    opened: float = field(default_factory=time.monotonic)
    commits: deque[_Piece] = field(default_factory=deque)  # committed, waiting for OpenAI's item id
    items: dict[str, _Piece] = field(default_factory=dict)
    reader: asyncio.Task[None] | None = None
    closed: asyncio.Event = field(default_factory=asyncio.Event)


class CloudHearing:
    def __init__(self, key: str, language: str, keywords: list[str], clock: Callable[[], float],
                 on_text: Callable[[float, float, str], Awaitable[None]], usage: Usage,
                 limit_usd: Callable[[], float], on_state: Callable[[str], Awaitable[None]],
                 log_path: Path | None = None, connect: Connect = _default_connect, url: str = URL,
                 max_turn_s: float = MAX_TURN_S, long_piece_s: float | None = None, noisy_room: bool = False,
                 on_gap: Callable[[float, float], Awaitable[None]] | None = None,
                 on_live: Callable[[], None] | None = None) -> None:  # fmt: skip
        self._key, self.language, self.keywords, self.clock = key, language, _clean(keywords), clock
        self.on_text, self.usage, self.limit_usd, self.on_state = on_text, usage, limit_usd, on_state
        self.log_path, self._connect, self.url, self.max_turn_s = log_path, connect, url, max_turn_s
        self.long_piece_s, self.on_gap = long_piece_s, on_gap  # on_gap: a piece that never came back (start, end)
        self.noisy_room = noisy_room
        self.on_live = on_live  # the live words changed (live_text)
        self._live: dict[str, str] = {}  # OpenAI item -> its words so far, in speaking order, until handed to on_text
        self.status = VoiceStatus()
        self._rs = soxr.ResampleStream(IN_RATE, RATE, 1, dtype="float32")
        self._pending = np.zeros(0, np.int16)
        # live 2026-11-19 (B, 9SV): the first sentence was said twice (local + B). As option A: until the FIRST
        # connection is made, the start of the service is kept and sent once connected; B then covers it.
        self._first = True
        self.heard_from: float | None = None  # audio clock of the first sample B heard (first connection only)
        self._first_clock: float | None = None  # audio clock of the first sample fed
        self._trimmed = False  # part of the start was dropped while connecting (longer than START_BUFFER_S)
        self._conn: _Conn | None = None
        self._old: list[_Conn] = []
        self._gen = 0
        self._task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._stopping = False
        self._unbilled_s = 0.0
        self._log_f: Any = None
        self._index = 0  # pieces in speaking order
        self._next_out = 0
        self._pieces: dict[int, _Piece] = {}
        self._turn_start: float | None = None  # audio clock of this piece's first sample (None = between pieces)
        self._last_voice = 0.0
        self._commit_due = False
        self._recent_rms = 1.0
        self._levels: deque[float] = deque(maxlen=LEVEL_HISTORY)

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_f = self.log_path.open("a", encoding="utf-8")
        self._task = asyncio.create_task(self._run(), name="cloud-hearing")

    def feed(self, mono16: np.ndarray) -> None:
        if self._stopping:
            return
        x = np.asarray(mono16, dtype=np.float32)
        now = self.clock()
        if self._first_clock is None:
            self._first_clock = now - len(x) / IN_RATE
        if len(x):
            rms = float(np.sqrt(np.mean(np.square(x))))
            self._recent_rms = 0.8 * self._recent_rms + 0.2 * rms
            self._levels.append(rms)
            if rms > self._voice_rms():
                self._last_voice = now
        a = self._rs.resample_chunk(x)
        self._pending = np.concatenate([self._pending, (np.clip(a, -1, 1) * 32767).astype(np.int16)])
        if self._conn is None:
            keep = int(START_BUFFER_S * RATE) if self._first else CHUNK
            if self._first and len(self._pending) > keep:
                self._trimmed = True
            self._pending = self._pending[-keep:]
            self._turn_start = None
        else:
            if self._turn_start is None:
                self._turn_start = now - len(x) / IN_RATE
            dur = now - self._turn_start
            spoke = self._last_voice > self._turn_start
            long = self.long_piece_s is not None and dur >= self.long_piece_s
            pause = LONG_PAUSE_S if long else PAUSE_S
            if (dur >= MIN_TURN_S and spoke and now - self._last_voice >= pause) or dur >= self.max_turn_s:
                self._commit_due = True
        self._wake.set()

    def _voice_rms(self) -> float:
        """Sound above this is the pastor speaking: 10 dB over the room's quiet parts, at most the old fixed line."""
        if len(self._levels) < 10:
            return VOICE_RMS
        levels = np.fromiter(self._levels, float)
        quiet = float(np.percentile(levels, 15))
        top = VOICE_RMS
        if self.noisy_room:
            top = min(VOICE_RMS_NOISY, max(VOICE_RMS, float(np.percentile(levels, 90)) * VOICE_UNDER_LOUD))
        return min(top, max(VOICE_RMS_MIN, quiet * VOICE_OVER_QUIET))

    def quiet_for(self, now: float) -> float:
        """Seconds since the speaker was last heard, 0 while a piece is still being written back."""
        return 0.0 if self._pieces else max(0.0, now - self._last_voice)

    @property
    def live_text(self) -> str:
        """Words heard but not yet given to `on_text`: OpenAI writes them while the piece is still being spoken."""
        return " ".join(t.strip() for t in self._live.values() if t.strip())

    def _live_changed(self) -> None:
        if self.on_live is not None:
            self.on_live()

    async def stop(self) -> None:
        """End of the service: the last piece is sent and written back (<= 10 s), then everything closes."""
        self._stopping = True
        conn = self._conn
        if conn is not None:
            with contextlib.suppress(Exception):
                await self._send_pending(conn, final=True)
                if self._turn_start is not None:
                    await self._commit(conn)
                deadline = time.monotonic() + 10.0
                while any(not p.done for p in self._pieces.values()) and time.monotonic() < deadline:
                    await asyncio.sleep(0.1)
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        for c in [self._conn, *self._old]:
            if c is not None:
                with contextlib.suppress(Exception):
                    await c.ws.close()
        self._conn, self._old = None, []
        self._bill(force=True)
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
            self.usage.add_openai_audio(self._unbilled_s, OPENAI_TRANSCRIBE_PER_MIN)
            self._unbilled_s = 0.0

    def _over_limit(self) -> bool:
        limit = self.limit_usd()
        return limit <= 0 or self.usage.this_month_usd() + self._unbilled_s / 60 * OPENAI_TRANSCRIBE_PER_MIN >= limit

    def _drop_unanswered(self, conn: _Conn) -> None:
        """A lost connection: its pieces never come back (the local AI speaks that stretch). Keep the order going."""
        for p in [*conn.commits, *conn.items.values()]:
            if not p.done:
                p.done, p.text = True, None
            self._live.pop(p.item, None)
        conn.commits.clear()
        conn.items.clear()

    async def _flush(self) -> None:
        while (p := self._pieces.get(self._next_out)) is not None and p.done:
            del self._pieces[self._next_out]
            self._next_out += 1
            self._live.pop(p.item, None)
            if p.text:
                await self.on_text(p.start_s, p.end_s, p.text)
            elif p.text is None and self.on_gap is not None:  # lost or failed (an empty text = nothing was said)
                self._log("gap", start_s=round(p.start_s, 2), end_s=round(p.end_s, 2))
                await self.on_gap(p.start_s, p.end_s)
        self._live_changed()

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
                log.warning("Cloud hearing: could not connect (%s)", msg)
                if self._first:  # no start buffer any more: the local voice is speaking it
                    self._first = False
                    self._pending = self._pending[-CHUNK:]
                await self._set("offline", msg)
                await asyncio.sleep(RETRY_S[min(attempt, len(RETRY_S) - 1)])
                attempt += 1
                continue
            if attempt:
                self.status.reconnects += 1
            attempt = 1
            self._conn, self._turn_start, self._commit_due = conn, None, False
            if self._first:  # the start of the service: sent now, B covers it from its first second (live 9SV:
                # a fast connection still let the local voice say the first sentence too)
                self._turn_start = self.clock() - len(self._pending) / RATE
                untrimmed = self._first_clock is not None and not self._trimmed
                self.heard_from = min(self._turn_start, self._first_clock) if untrimmed else self._turn_start  # type: ignore[type-var]
            else:
                self._pending = self._pending[-CHUNK:]
            self._first = False
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._send_pending(conn), MAX_UNSENT_S * 2)  # the kept start, before the
                # "network stuck" check below sees it as a backlog
            await self._set("live")
            try:
                await self._pump(conn)
            except Exception as exc:  # noqa: BLE001
                if self._stopping:
                    return
                msg = _friendly(exc)
                log.warning("Cloud hearing: connection lost (%s)", msg)
                self._conn = None
                self._drop_unanswered(conn)
                self._live.clear()
                await self._flush()
                with contextlib.suppress(Exception):
                    await conn.ws.close()
                await self._set("offline", msg)
            else:
                return

    async def _open(self) -> _Conn:
        ws = await self._connect(self.url, self._key)
        self._gen += 1
        conn = _Conn(ws, self._gen)
        transcription: dict[str, Any] = {"model": MODEL, "languages": [self.language], "prompt": PROMPT,
                                         "delay": "low"}  # fmt: skip
        if self.keywords:
            transcription["keywords"] = self.keywords
        await ws.send(json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": RATE}, "transcription": transcription,
            "noise_reduction": {"type": "far_field"}, "turn_detection": None}}}}))  # fmt: skip
        updated = asyncio.get_running_loop().create_future()
        conn.reader = asyncio.create_task(self._read(conn, updated), name=f"cloud-hearing-read-{conn.gen}")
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
                e = json.loads(msg)
                typ = e.get("type", "")
                if typ == "input_audio_buffer.committed":
                    if conn.commits:
                        p = conn.commits.popleft()
                        p.item = e.get("item_id", "")
                        conn.items[p.item] = p
                elif typ.endswith("input_audio_transcription.delta"):
                    item = e.get("item_id", "")
                    self._live[item] = self._live.get(item, "") + (e.get("delta") or "")
                    self._live_changed()
                elif typ.endswith("input_audio_transcription.completed"):
                    p = conn.items.pop(e.get("item_id", ""), None)
                    if p is not None:
                        p.text, p.done = (e.get("transcript") or "").strip(), True
                        self._live[p.item] = p.text or ""
                        self._log("heard", gen=conn.gen, start_s=round(p.start_s, 2), end_s=round(p.end_s, 2),
                                  text=p.text, after_s=round(time.monotonic() - p.sent_at, 2))  # fmt: skip
                        await self._flush()
                elif typ.endswith("input_audio_transcription.failed"):
                    p = conn.items.pop(e.get("item_id", ""), None)
                    self._log("failed", gen=conn.gen, error=e.get("error"))
                    if p is not None:
                        p.done = True  # never silent: the bridge sees the gap and the local AI covers it
                        await self._flush()
                elif typ in ("session.created", "session.updated", "transcription_session.updated"):
                    if typ != "session.created" and not updated.done():
                        updated.set_result(None)
                    self._log(typ, gen=conn.gen)
                elif typ == "error":
                    err = e.get("error") or {}
                    self._log("error", gen=conn.gen, error=err)
                    log.warning("Cloud hearing error: %s", err.get("message"))
                    if not updated.done():
                        updated.set_exception(RuntimeError(err.get("message") or "OpenAI refused the session"))
        finally:
            conn.closed.set()
            if not updated.done():
                updated.set_exception(ConnectionError("OpenAI closed the connection"))

    async def _send_pending(self, conn: _Conn, final: bool = False) -> None:
        while len(self._pending) >= CHUNK or (final and len(self._pending)):
            chunk, self._pending = self._pending[:CHUNK], self._pending[CHUNK:]
            await conn.ws.send(json.dumps({"type": "input_audio_buffer.append",
                                           "audio": base64.b64encode(chunk.tobytes()).decode()}))  # fmt: skip
            secs = len(chunk) / RATE
            self.status.sent_s += secs
            self.status.session_cost_usd = round(self.status.sent_s / 60 * OPENAI_TRANSCRIBE_PER_MIN, 3)
            self._unbilled_s += secs

    async def _commit(self, conn: _Conn) -> None:
        start = self._turn_start if self._turn_start is not None else self.clock()
        p = _Piece(self._index, start, self.clock(), time.monotonic())
        self._index += 1
        self._pieces[p.index] = p
        conn.commits.append(p)
        self._turn_start, self._commit_due = None, False
        await conn.ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

    async def _pump(self, conn: _Conn) -> None:
        while not self._stopping:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), 1.0)
            self._wake.clear()
            if conn.closed.is_set():
                raise ConnectionError("OpenAI closed the connection")
            if len(self._pending) / RATE > MAX_UNSENT_S:
                raise ConnectionError("the internet connection is too slow or stopped")
            await asyncio.wait_for(self._send_pending(conn, final=self._commit_due), MAX_UNSENT_S)
            if self._commit_due:
                await self._commit(conn)
                age = time.monotonic() - conn.opened
                if age >= ROTATE_AFTER_S and (self._recent_rms < VOICE_RMS or age >= ROTATE_LATEST_S):
                    conn = await self._rotate(conn)
            oldest = min((p.sent_at for p in [*conn.commits, *conn.items.values()]), default=None)
            if oldest is not None and time.monotonic() - oldest > ANSWER_S:
                raise ConnectionError("OpenAI stopped answering")
            self._bill()
            if self._over_limit():
                self._conn = None
                self._stopping = True
                await self._set("limit", "Monthly spending limit reached: the free local AI is speaking.")
                return

    async def _rotate(self, old: _Conn) -> _Conn:
        """A fresh session before the 60-minute end, at a piece boundary; the old one writes back its last piece."""
        try:
            new = await self._open()
        except Exception as exc:  # noqa: BLE001 - keep the old one; try again at the next piece
            log.warning("Cloud hearing: could not open the next session yet (%s)", _friendly(exc))
            return old
        self._conn = new
        self._old.append(old)
        self._log("rotated", old=old.gen, new=new.gen)

        async def close_old() -> None:
            deadline = time.monotonic() + ANSWER_S
            while (old.commits or old.items) and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            self._drop_unanswered(old)
            await self._flush()
            with contextlib.suppress(Exception):
                await old.ws.close()
            if old in self._old:
                self._old.remove(old)

        asyncio.get_running_loop().create_task(close_old(), name="cloud-hearing-close-old")
        return new


def _clean(words: list[str]) -> list[str]:
    """OpenAI refuses the whole session for a keyword with <, >, or a line break."""
    out = [w.strip() for w in words if w and w.strip() and not any(c in w for c in "<>\r\n")]
    return list(dict.fromkeys(out))[:150]
