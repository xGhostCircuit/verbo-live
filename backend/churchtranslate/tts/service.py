"""Speaks approved Russian translations in order, and reports exactly when each one plays.

Rules (E3, E10, E11, U1):
- Only approved text is spoken: a finished translation's current Russian (operator corrections
  included). The subtitle is that same text; the voice reads its number-expanded form.
- Order is the translation order. The next sentence is synthesized while the current one plays.
- Nothing is dropped. A sentence that cannot be spoken (translation failed, voice error) is
  reported as NOT_SPOKEN, never silently skipped. Pause stops the sentence; resume replays it.
- Falling behind: speak up to 10% faster (setting). Never skip to catch up.
- Synthesis runs in one dedicated voice thread; playback in its own thread (rule 7).
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from churchtranslate.contracts import SpeechSegment, SpeechStatus, ThoughtTranslation, TranslationStatus, now_ms
from churchtranslate.prosody.planner import SpeechPlan
from churchtranslate.settings.schema import SpeechSettings
from churchtranslate.tts.engines import SpeechEngine
from churchtranslate.tts.expressive import render
from churchtranslate.tts.normalize import normalize_for_speech
from churchtranslate.tts.player import Player

log = logging.getLogger(__name__)

Emit = Callable[[SpeechSegment], Awaitable[None]]
# (thought, spoken text, voice behind?) -> plan
Planner = Callable[[ThoughtTranslation, str, bool], Awaitable[SpeechPlan]]
MAX_CATCH_UP = 0.10
UNHURRIED_MAX_LAG_S = (
    6.0  # slower English only while the voice stays close to the pastor (live: 17-20 s behind at 0.80)
)
PREPARE_AHEAD = 2  # sentences synthesized ahead of the one playing
# English voice far behind (owner 2026-11-18, YouTube ru-sermon-C: 46 s behind on average at 1.10-1.21): up to 1.3×
FAR_BEHIND_S, FAR_RAMP_S, FAR_MAX_RATE = 20.0, 10.0, 1.3
EST_CHARS_PER_S = 15.0  # English voice at 1.1 (Kokoro), for sentences not yet synthesized
# English voice: no catch-up while less than this much English is left to say (this sentence included). Live
# 2026-11-18 (ru-sermon-C run 3) the two pauses came after sentences sped up to 1.2 with only 9 s and 19 s queued:
# the voice ran out of words while the pastor was still in a long sentence. Owner chose this test.
CATCH_UP_MIN_LEFT_S = 20.0


# Unhurried only for a sentence this short (Russian seconds). Live 2026-11-18 (YouTube ru-sermon-A): 20, 22 and 29 s
# sentences spoken at 0.80 took 25, 34 and 36 s — about 28 s of delay the voice never won back. Owner chose this fix.
UNHURRIED_MAX_SOURCE_S = 10.0


@dataclass
class _Item:
    seg: SpeechSegment
    end_s: float  # English end time of the thought (session audio seconds)
    audio: np.ndarray | None = None
    sample_rate: int = 0
    synth_text: str | None = None  # text the current audio was made from
    thought: ThoughtTranslation | None = None  # source of the expressive plan
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    hold_until: float | None = None  # monotonic time before which it may not start (a planned reserve)


def catch_up_rate(base: float, lag_s: float | None, settings: SpeechSettings, far: bool = False) -> float:
    """far (English voice, owner 2026-11-18): more than FAR_BEHIND_S behind, the speed rises further, to FAR_MAX_RATE
    at FAR_BEHIND_S + FAR_RAMP_S."""
    if not settings.catch_up or lag_s is None or lag_s <= settings.catch_up_lag_s:
        return base
    extra = min(MAX_CATCH_UP, (lag_s - settings.catch_up_lag_s) / settings.catch_up_lag_s * MAX_CATCH_UP)
    rate = base * (1 + extra)
    if far and lag_s > FAR_BEHIND_S:
        rate = max(rate, min(FAR_MAX_RATE, rate + (FAR_MAX_RATE - rate) * (lag_s - FAR_BEHIND_S) / FAR_RAMP_S))
    return round(rate, 3)


# Russian voice (English → Russian, live 2026-12-06): the speed was chosen from how late the sentence was when its
# translation arrived (~1-2 s), not from the queue in front of it, so it almost never sped up while sentences waited
# 4-9 s (voice talking 97% of the sermon). Now: from the moment it will START, up to 1.25x over RU_RAMP_S. Replay of
# that sermon's busiest 8 minutes (catch-up from 3 s): typical 5.7 -> 4.6 s after the pastor's last word,
# slow 9.6 -> 7.8 s.
RU_MAX_RATE, RU_RAMP_S = 1.25, 5.0


def catch_up_rate_ru(base: float, start_lag_s: float, settings: SpeechSettings) -> float:
    """Russian voice speed from how far behind the pastor this sentence will START (queue included)."""
    if not settings.catch_up or start_lag_s <= settings.catch_up_lag_s:
        return base
    extra = min(RU_MAX_RATE - 1, (start_lag_s - settings.catch_up_lag_s) / RU_RAMP_S * (RU_MAX_RATE - 1))
    return round(base * (1 + extra), 3)


MIN_CHARS_PER_S, MAX_CHARS_PER_S = 5.0, 25.0  # all good benchmark audio: 7.5-20 chars/s (26 voices, 2026-11-11)


# Owner 2026-11-19 ("switch a bit faster between sentences"): Kokoro starts every sentence with ~0.45 s of silence and
# ends it with ~0.75 s (measured, am_michael at 0.85), so ~1.2 s of silence between sentences even when the next one
# was ready (live 2026-11-18: the player itself switched within 0.002 s). Trimmed to a natural ~0.3 s.
EDGE_SILENCE_DB = -45.0
KEEP_LEAD_S = 0.05
KEEP_TAIL_S = 0.25


def trim_edges(audio: np.ndarray, sr: int, lead_s: float = KEEP_LEAD_S, tail_s: float = KEEP_TAIL_S) -> np.ndarray:
    """Cut silence at the start and end of a sentence down to `lead_s` / `tail_s`. Only silence (below
    EDGE_SILENCE_DB in 10 ms steps) is removed: never a word, never the pauses planned inside the audio."""
    a = np.asarray(audio).reshape(-1)
    win = max(1, sr // 100)
    n = len(a) // win
    if n == 0:
        return audio
    rms = np.sqrt(np.mean(a[: n * win].astype(np.float64).reshape(n, win) ** 2, axis=1))
    loud = np.flatnonzero(20 * np.log10(np.maximum(rms, 1e-9)) > EDGE_SILENCE_DB)
    if len(loud) == 0:
        return audio  # nothing audible: leave it (the length check decides what to do)
    start = max(0, loud[0] * win - int(lead_s * sr))
    end = min(len(a), (loud[-1] + 1) * win + int(tail_s * sr))
    return a[start:end]


def plausible_length(text: str, duration_s: float, rate: float = 1.0) -> bool:
    if len(text) < 15:  # too short to judge ("Аминь.")
        return duration_s > 0.1
    if duration_s <= 0:
        return False
    cps = len(text) / duration_s / rate
    return MIN_CHARS_PER_S <= cps <= MAX_CHARS_PER_S


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    import soundfile as sf  # noqa: PLC0415

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class SpeechService:
    def __init__(
        self,
        engine: SpeechEngine,
        settings: SpeechSettings,
        emit: Emit,
        player: Player,
        audio_now: Callable[[], float] = lambda: 0.0,
        dictionary: Callable[[], list[tuple[str, str]]] = list,
        fallback: SpeechEngine | None = None,
        planner: Planner | None = None,
        normalize: Callable[[str, list[tuple[str, str]]], str] = normalize_for_speech,
        target_name: str = "Russian",
        source_name: str = "English",
        rate_setting: str = "rate",
        trim_silence: bool = False,
    ) -> None:
        self.trim_silence = trim_silence  # English voice only (owner 2026-11-19); the Russian voice is unchanged
        self.rate_setting = rate_setting  # the English voice has its own speed, "english_rate" (RE8)
        # what the voice says for a text: Russian numbers-as-words by default; English voices (RE6) use normalize_en
        self.normalize = normalize
        self._no_text = f"No {target_name} translation ({source_name} shown instead)."
        self.planner = planner  # expressive speech: builds a SpeechPlan from the pastor's delivery
        self.engine, self.s, self.emit, self.player = engine, settings, emit, player
        self.fallback = fallback  # reliable voice used when a generative voice produces broken audio
        self.audio_now, self.dictionary = audio_now, dictionary
        self.voice_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        self.play_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-play")
        self.items: dict[str, _Item] = {}
        self.order: deque[_Item] = deque()  # not yet finished, in speaking order
        self.paused = False
        self.muted = False
        # A song began at this second (auto-mute, owner 2026-12-20 "it needs to finish, then pause"): what was said
        # before it is still spoken, what was heard from then on is silent. None = no song starting.
        self.mute_from: float | None = None
        self.stopped = False  # Stop session pressed (owner 2026-12-06: "stop right away"): nothing more is spoken
        self.current: _Item | None = None
        self.spoken = 0
        self.not_spoken = 0
        self._wake = asyncio.Event()
        self._resume = asyncio.Event()
        self._resume.set()
        # Cleared while the previous direction's voice finishes its own sentences (engine, direction switch)
        self.gate = asyncio.Event()
        self.gate.set()
        self._tasks: list[asyncio.Task[None]] = []
        self._loaded = False

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if not self._loaded:
            await asyncio.get_running_loop().run_in_executor(self.voice_thread, self.engine.load)
            if self.fallback is not None:
                await asyncio.get_running_loop().run_in_executor(self.voice_thread, self.fallback.load)
            self._loaded = True
        if not self._tasks:
            self._tasks = [asyncio.create_task(self._synth_loop(), name="tts-synth"),
                           asyncio.create_task(self._play_loop(), name="tts-play")]  # fmt: skip

    async def close(self) -> None:
        self.player.stop()
        for t in self._tasks:
            t.cancel()
        self._tasks = []
        self.voice_thread.shutdown(wait=False, cancel_futures=True)
        self.play_thread.shutdown(wait=False, cancel_futures=True)

    @property
    def queued(self) -> int:
        return sum(1 for i in self.order if i.seg.status in (SpeechStatus.QUEUED, SpeechStatus.READY,
                                                              SpeechStatus.INTERRUPTED))  # fmt: skip

    def status(self) -> dict[str, Any]:
        cur = self.current.seg if self.current else None
        lag = round(self.audio_now() - self.current.end_s, 1) if self.current else None
        return {"voice": self.engine.voice_id, "paused": self.paused, "muted": self.muted, "queued": self.queued,
                "spoken": self.spoken, "not_spoken": self.not_spoken, "lag_s": lag,
                "current": cur.model_dump(mode="json") if cur else None}  # fmt: skip

    async def idle(self, timeout_s: float = 30.0) -> None:
        """Wait until everything queued has been spoken (tests, end of file sessions)."""
        end = time.monotonic() + timeout_s
        while self.order and time.monotonic() < end:
            await asyncio.sleep(0.01)

    # ------------------------------------------------------------------ input
    async def submit(self, t: ThoughtTranslation) -> None:
        """Called for every translation update. Acts on finished translations and later corrections."""
        if t.status == TranslationStatus.PENDING:
            return
        item = self.items.get(t.thought_id)
        text = (t.effective_ru or "").strip()
        if item is None:
            seg = SpeechSegment(thought_id=t.thought_id, session_id=t.session_id, sequence=t.sequence, text=text,
                                spoken_text="", voice_id=self.engine.voice_id)  # fmt: skip
            item = _Item(seg=seg, end_s=t.end_s, thought=t)
            self.items[t.thought_id] = item
            if self.stopped or t.status == TranslationStatus.FAILED or not text:
                seg.status, seg.reason = SpeechStatus.NOT_SPOKEN, "Session stopped" if self.stopped else self._no_text
                self.not_spoken += 1
                await self.emit(seg)
                return
            seg.spoken_text = self.normalize(text, self.dictionary())
            self.order.append(item)
            await self.emit(seg)
            self._wake.set()
            return
        if text and text != item.seg.text and item.seg.status in (SpeechStatus.QUEUED, SpeechStatus.READY,
                                                                  SpeechStatus.INTERRUPTED):  # fmt: skip
            item.seg.text, item.seg.spoken_text = text, self.normalize(text, self.dictionary())
            item.thought = t
            item.ready.clear()  # synthesize again from the corrected text
            item.seg.status = SpeechStatus.QUEUED
            await self.emit(item.seg)
            self._wake.set()

    # ------------------------------------------------------------------ controls
    def pause(self) -> None:
        self.paused = True
        self._resume.clear()
        self.player.stop()

    def resume(self) -> None:
        self.paused = False
        self._resume.set()

    def set_muted(self, muted: bool) -> None:
        self.muted = muted

    def _silent(self, item: _Item) -> bool:
        return self.muted or (self.mute_from is not None and self._start_s(item) >= self.mute_from)

    @staticmethod
    def _start_s(item: _Item) -> float:
        return item.thought.start_s if item.thought is not None else item.end_s

    def finishing(self) -> bool:
        """Something said before the song is still waiting to be spoken, or is being spoken."""
        return any(not self._silent(i) for i in self.order)

    async def stop_now(self, reason: str = "Session stopped") -> None:
        """Stop session: silent at once. Sentences not yet spoken are marked NOT_SPOKEN with the reason (their text
        stays saved, rule 1); translations that still arrive are not spoken either, until the next session."""
        self.stopped = True
        waiting = [i for i in self.order if i is not self.current]
        self.order = deque(i for i in self.order if i is self.current)
        self.player.stop()
        for item in waiting:
            item.seg.status, item.seg.reason = SpeechStatus.NOT_SPOKEN, reason
            item.audio = None
            self.not_spoken += 1
            await self.emit(item.seg)

    def start_again(self) -> None:
        """A new session: the voice speaks again (after stop_now)."""
        self.stopped = False

    # ------------------------------------------------------------------ voice thread
    def _base_rate(self, item: _Item) -> float:
        """The voice's speed before catch-up. The English voice (Russian → English) speaks unhurried while nothing
        waits behind this sentence: English is shorter than the Russian, so at full speed it ran out of words and
        went silent until the pastor finished his next long sentence (owner 2026-11-18).
        English → Russian: as before."""
        base = float(getattr(self.s, self.rate_setting))
        if self.rate_setting != "english_rate":
            return base
        order = list(self.order)
        at = order.index(item) if item in order else len(order)
        waiting = len(order) - at - 1
        if waiting > 0 or self._start_lag(item) - self._planned(item) > UNHURRIED_MAX_LAG_S:  # behind: normal speed
            return base
        t = getattr(item, "thought", None)
        if t is not None and t.end_s - t.start_s > UNHURRIED_MAX_SOURCE_S:
            return base  # a long sentence keeps the voice busy anyway; slowed, 22 s of Russian took 34 s (2026-11-18)
        return min(base, float(self.s.english_rate_unhurried))

    @staticmethod
    def _planned(item: _Item) -> float:
        """Seconds behind the end of its source that this sentence is MEANT to start (Precision, Russian → English:
        `release.speak_from_s`, a reserve so the voice flows). Not "behind" for catch-up or the unhurried speed."""
        t = getattr(item, "thought", None)
        frm = (getattr(t, "release", None) or {}).get("speak_from_s") if t is not None else None
        return max(0.0, float(frm) - item.end_s) if frm is not None else 0.0

    def _hold_s(self, item: _Item) -> float:
        """How long the sentence at the head must still wait for its planned start (0 = play now). Counted on the
        wall clock from the first check, so it can never wait longer than planned (the audio clock stops at Stop)."""
        t = item.thought
        frm = (t.release or {}).get("speak_from_s") if t is not None else None
        if frm is None:
            return 0.0
        if item.hold_until is None:
            item.hold_until = time.monotonic() + max(0.0, float(frm) - self.audio_now())
        return max(0.0, item.hold_until - time.monotonic())

    def _lag(self, item: _Item) -> float:
        return max(0.0, self.audio_now() - item.end_s)

    def _word_lag(self, item: _Item) -> float:
        """Catch-up for the English voice: how old the pastor's words are, on average, when this sentence starts —
        from the MIDDLE of his sentence. Measured from its end, 15-22 s pieces looked 12-18 s late and stayed at
        1.10-1.15 while their words were 28-35 s old (owner 2026-11-18, YouTube ru-sermon-C run 2)."""
        t = getattr(item, "thought", None)
        half = max(0.0, (t.end_s - t.start_s) / 2) if t is not None else 0.0
        return self._start_lag(item) + half

    def _left_to_say(self, item: _Item) -> float:
        """Seconds of English still to be spoken up to the end of this sentence (estimated from its length)."""
        own = len(getattr(item.seg, "spoken_text", "") or "") / EST_CHARS_PER_S
        return self._start_lag(item) - self._lag(item) + own

    def _start_lag(self, item: _Item) -> float:
        """How far behind the pastor this sentence will be when it STARTS: now + everything still to be spoken before
        it. The catch-up speed is chosen when the sentence is prepared (right after its translation), when it looks
        only ~5 s late; live it then played 25-40 s behind at 1.10 (owner 2026-11-18)."""
        order = list(self.order)
        at = order.index(item) if item in order else len(order)
        ahead = 0.0
        for i in order[:at]:
            seg = getattr(i, "seg", None)
            dur = getattr(seg, "duration_s", None)
            if dur is None:
                dur = len(getattr(seg, "spoken_text", "") or "") / EST_CHARS_PER_S
            started = getattr(seg, "started_at_ms", None)
            if i is self.current and started:
                dur = max(0.0, dur - (now_ms() - started) / 1000)
            ahead += float(dur)
        return self._lag(item) + ahead

    async def _synthesize_checked(
        self, loop: asyncio.AbstractEventLoop, item: _Item, text: str, rate: float, plan: SpeechPlan | None = None
    ) -> tuple[np.ndarray, int]:
        """Generative voices can loop, go silent or stop early. Audio whose length is implausible for its text is
        made again once; if still wrong (or the voice errors), the backup voice speaks the sentence."""

        def make(engine: SpeechEngine) -> tuple[np.ndarray, int]:
            if plan is None:
                return engine.synthesize(text, rate)
            return render(engine, plan, rate * plan.rate)

        pauses = plan.pause_s if plan else 0.0
        problem = ""
        for _attempt in range(2):
            try:
                audio, sr = await loop.run_in_executor(self.voice_thread, make, self.engine)
            except Exception as exc:  # noqa: BLE001 - falls through to the backup voice
                problem = f"main voice error: {exc}"
                break
            if plausible_length(text, max(0.0, (len(audio) / sr if sr else 0.0) - pauses), rate):
                return audio, sr
            problem = "main voice output had an implausible length"
        if self.fallback is None:
            raise RuntimeError(problem)
        audio, sr = await loop.run_in_executor(self.voice_thread, make, self.fallback)
        item.seg.voice_id = self.fallback.voice_id
        item.seg.reason = f"Spoken by the backup voice ({problem})."[:300]
        log.warning("Backup voice used for %s: %s", item.seg.thought_id, problem)
        return audio, sr

    async def _synth_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            todo = [i for i in list(self.order)[: PREPARE_AHEAD + 1] if not i.ready.is_set()]
            if not todo:
                self._wake.clear()
                await self._wake.wait()
                continue
            item = todo[0]
            text = item.seg.spoken_text
            base = self._base_rate(item)
            english = self.rate_setting == "english_rate"  # English → Russian: as before
            if english:  # Russian → English: unchanged
                lag = self._word_lag(item) - self._planned(item)
                rate = catch_up_rate(base, lag, self.s, far=True)
            else:
                rate = catch_up_rate_ru(base, self._start_lag(item), self.s)
            if english and self._left_to_say(item) < CATCH_UP_MIN_LEFT_S:
                rate = base  # about to run out of words: speeding up would only make the next pause longer
            plan = None
            if self.s.style != "natural" and self.planner is not None and item.thought is not None:
                behind = rate > base or self.queued > 1
                try:
                    plan = await self.planner(item.thought, text, behind)
                except Exception:
                    log.exception("Expressive plan failed; speaking plainly")
            item.seg.plan = plan.summary() if plan else None
            t0 = time.perf_counter()
            try:
                audio, sr = await self._synthesize_checked(loop, item, text, rate, plan)
                if self.trim_silence and sr:
                    audio = trim_edges(audio, sr)
            except Exception as exc:
                log.exception("Voice failed")
                item.audio, item.synth_text = None, text
                item.seg.reason = f"The voice failed on this sentence: {exc}"[:300]
                item.ready.set()
                continue
            if text != item.seg.spoken_text:  # corrected while synthesizing
                continue
            item.audio, item.sample_rate, item.synth_text = audio, sr, text
            item.seg.synth_ms = round((time.perf_counter() - t0) * 1000, 1)
            item.seg.duration_s = round(len(audio) / sr, 2) if sr else None
            item.seg.rate = round(rate * (plan.rate if plan else 1.0), 3)
            if item.seg.status == SpeechStatus.QUEUED:
                item.seg.status = SpeechStatus.READY
            item.ready.set()

    # ------------------------------------------------------------------ playback thread
    async def _play_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            if not self.order:
                self._wake.clear()
                await self._wake.wait()
                continue
            item = self.order[0]
            await self.gate.wait()
            await self._resume.wait()
            await item.ready.wait()
            if item.synth_text != item.seg.spoken_text:
                await asyncio.sleep(0.01)  # stale audio; the voice thread is redoing it
                continue
            seg = item.seg
            if self.stopped:  # Stop session: the sentence cut off is not started again
                seg.status, seg.reason = SpeechStatus.NOT_SPOKEN, "Session stopped"
                self.not_spoken += 1
                self.order.popleft()
                item.audio = None
                await self.emit(seg)
                continue
            if item.audio is None:
                seg.status = SpeechStatus.NOT_SPOKEN
                self.not_spoken += 1
                self.order.popleft()
                await self.emit(seg)
                self._wake.set()
                continue
            if self.paused:
                continue
            if (hold := self._hold_s(item)) > 0:  # a planned reserve (Precision RU→EN); re-checked every 0.2 s
                await asyncio.sleep(min(hold, 0.2))
                continue
            self.current = item
            seg.status, seg.started_at_ms, seg.ended_at_ms = SpeechStatus.PLAYING, now_ms(), None
            seg.lag_s, seg.muted = round(self._lag(item), 2), self._silent(item)
            await self.emit(seg)
            self._wake.set()  # prepare the next sentences while this one plays
            volume = 0.0 if seg.muted else self.s.volume
            try:
                finished = await loop.run_in_executor(self.play_thread, self.player.play, item.audio,
                                                      item.sample_rate, volume)  # fmt: skip
            except Exception as exc:  # noqa: BLE001 - a sentence the speaker could not play is shown, never skipped
                log.warning("Voice playback failed: %s", exc)
                self.current = None
                seg.ended_at_ms = now_ms()
                seg.status, seg.reason = SpeechStatus.NOT_SPOKEN, f"Could not play on the speaker: {exc}"
                self.not_spoken += 1
                self.order.popleft()
                item.audio = None
                await self.emit(seg)
                self._wake.set()
                continue
            self.current = None
            seg.ended_at_ms = now_ms()
            if finished:
                seg.status = SpeechStatus.SPOKEN
                self.spoken += 1
                self.order.popleft()
                item.audio = None  # free memory; the text and timing stay
            else:
                seg.status = SpeechStatus.INTERRUPTED
            await self.emit(seg)
