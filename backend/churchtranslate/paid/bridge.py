"""How a live session uses paid option A next to the free local AI (owner 2026-11-19).

The local AI keeps running exactly as before (recognition, translation, voice loaded): hot standby. While OpenAI is
"live", the local translations of speech OpenAI heard are kept (saved, logged) but not spoken or shown; OpenAI's
voice is the one the church hears. Rule 1 (never omit speech) at every switch:
- OpenAI lost (internet, error, spending limit, operator): the local voice speaks the local translations of the last
  FAILOVER_BACK_S seconds that OpenAI may not have finished, then everything after. It waits until OpenAI's voice
  already received has played (no two voices at once).
- OpenAI back: switch at once (owner: "do not ask … switch right away"). Local translations of speech from before
  the reconnect are still spoken by the local voice; OpenAI's voice waits for them, then shortens pauses to catch up.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from churchtranslate.contracts import (
    SpeechSegment,
    SpeechStatus,
    ThoughtTranslation,
    TranslationStatus,
    new_id,
    now_ms,
)
from churchtranslate.paid import keys
from churchtranslate.paid.chain import CloudChain
from churchtranslate.paid.openai_voice import MODEL, OUT_RATE, START_BUFFER_S, OpenAiVoice, Phrase, StreamOut
from churchtranslate.paid.usage import Usage, within_limit
from churchtranslate.paths import data_dir
from churchtranslate.tts.player import RoutedPlayer

if TYPE_CHECKING:
    from churchtranslate.engine import SessionManager

log = logging.getLogger(__name__)
FAILOVER_BACK_S = 8.0  # OpenAI speaks ~3-5 s behind; what it heard in the last seconds may never have been spoken
VOICE_ID = "openai-voice"
PAIR_TOL_S = 0.4  # a transcript segment belongs to the translation whose source time holds its middle (± this)
CAUGHT_UP_PAUSE_S = 2.0  # a pause this long before A's next phrase: the voice had caught up with the pastor
CAUGHT_UP_MARGIN_S = 1.0  # ... with what he said up to this long before the last phrase ended


class PaidBridge:
    def __init__(self, sm: SessionManager, usage: Usage | None = None) -> None:
        self.sm = sm
        self.usage = usage or Usage()
        self.voice: OpenAiVoice | None = None
        self.chain: CloudChain | None = None  # option B (cloud + church words)
        self.chain_kwargs: dict[str, Any] = {}  # tests: fake OpenAI / Claude
        self.make_voice = OpenAiVoice  # tests: a fake OpenAI server via connect=
        self.voice_kwargs: dict[str, Any] = {}
        self.speaking: dict[str, Any] | None = None  # the OpenAI phrase being spoken now (shown while it plays)
        # side by side (owner 2026-11-19, A and B): local transcript segments not yet paired (id, start_s, end_s),
        # and the recent paid translations with the source time they render ([t, s0, s1])
        self.unpaired: deque[tuple[str, float, float]] = deque()
        self.paired: deque[list[Any]] = deque()
        self.a_src_until = 0.0
        self.a_lag_s: float | None = None
        self.a_last: ThoughtTranslation | None = None  # A's last finished block (late source words go back to it)
        self.a_last_end: tuple[float, float] | None = None  # when it ended: (wall clock, audio fed to OpenAI)
        self.open_stream: Any = None  # tests: fake speaker streams
        self.live_from_s: float | None = None  # audio clock when OpenAI became live (None = local speaks)
        self.hold_openai = False  # OpenAI's voice waits while the local voice finishes (after a reconnect)
        # while A or B makes its FIRST connection the local voice says nothing (owner 2026-11-19: "make sure that
        # local AI doesnt effect in any way plan A or B"); it speaks only what the paid AI did not hear
        self.pre_live: dict[str, ThoughtTranslation] | None = None
        self.ended_live = False  # A or B was speaking when the service ended
        self.first_until = 0.0
        self.note: str | None = None  # why the paid engine is not used, for the operator
        self.standby: dict[str, ThoughtTranslation] = {}  # local translations not spoken while OpenAI speaks
        self.closing = False
        self.last_seq = 0
        self.started_at_s = 0.0
        self.gap_from: float | None = None  # paid AI only: when the connection was lost (nothing translates then)
        self._tasks: set[asyncio.Task[Any]] = set()

    # ------------------------------------------------------------------ session
    def wanted(self) -> bool:
        return self.sm.settings.settings.paid_ai.engine in ("openai_voice", "cloud_chain")

    def paid_only(self) -> bool:
        """Settings → Paid AI: "Free local AI as backup" off (owner 2026-11-20): A or B alone, nothing local loaded."""
        cfg = self.sm.settings.settings.paid_ai
        return self.wanted() and not cfg.local_backup

    def why_not_paid_only(self, direction: str, realtime: bool) -> str | None:
        """None if a paid-only session may start; otherwise why not (Start session shows it; nothing starts)."""
        why = self.can_start(direction, realtime, True)
        if why is None:
            return None
        why = why.replace("; the free local AI is speaking.", ".")
        why = why.replace("this file replay uses the free local AI.", "replaying a file is not possible.")
        off = "The free local AI is off (Settings → Paid AI → Free local AI as backup), so nothing could translate."
        return f"{why} {off}"

    def _chosen_b(self) -> bool:
        return self.sm.settings.settings.paid_ai.engine == "cloud_chain"

    def can_start(self, direction: str, realtime: bool, local_ready: bool) -> str | None:
        """None if option A may run now; otherwise why not (shown to the operator; the local AI speaks)."""
        cfg = self.sm.settings.settings.paid_ai
        if self._chosen_b():
            return self._can_start_b(direction, realtime, local_ready)
        if direction not in ("en-ru", "ru-en"):
            return "Instant does not support this direction; the free local AI is speaking."
        if not realtime:
            return "Instant needs real-time audio; this file replay uses the free local AI."
        if not local_ready:
            return "Instant needs the local translator ready as its backup (Settings → Translation)."
        if keys.load("openai") is None:
            return "No OpenAI API key saved on this computer (Settings → Paid AI); the free local AI is speaking."
        if not within_limit(self.usage, cfg.monthly_limit_usd):
            return ("The monthly spending limit is $0 or used up (Settings → Paid AI); the free local AI is "
                    "speaking.")  # fmt: skip
        return None

    def _can_start_b(self, direction: str, realtime: bool, local_ready: bool) -> str | None:
        if direction not in ("en-ru", "ru-en"):
            return "Precision does not support this direction; the free local AI is speaking."
        if not realtime:
            return "Precision needs real-time audio; this file replay uses the free local AI."
        if not local_ready:
            return "Precision needs the local translator ready as its backup (Settings → Translation)."
        if keys.load("openai") is None:
            return "No OpenAI API key saved on this computer (Settings → Paid AI); the free local AI is speaking."
        if self.sm.settings.settings.paid_ai.b_translator == "claude" and keys.load("anthropic") is None:
            return "No Claude API key saved on this computer (Settings → Paid AI); the free local AI is speaking."
        if not within_limit(self.usage, self.sm.settings.settings.paid_ai.monthly_limit_usd):
            return ("The monthly spending limit is $0 or used up (Settings → Paid AI); the free local AI is "
                    "speaking.")  # fmt: skip
        return None

    def _start_b(self) -> None:
        okey, ckey = keys.load("openai"), keys.load("anthropic")
        assert okey is not None
        self.closing, self.standby, self.live_from_s, self.hold_openai, self.note = False, {}, None, False, None
        self.chain = CloudChain(self.sm, self.usage, okey, ckey, **self.chain_kwargs)
        self.chain.on_change = self._chain_changed
        self.chain.start()
        self._hold_first_connection()

    def _chain_changed(self) -> None:
        if self.chain is not None:
            self.watch_gap(self.chain.state())
        self.sm.bus.publish("paid.state", self.status())

    def start(self, session_id: str) -> None:
        if self._chosen_b():
            self._start_b()
            return
        key = keys.load("openai")
        assert key is not None
        sm = self.sm

        def targets() -> list[int]:
            sp = sm.speech
            if sp is None or not sm.settings.settings.speech.enabled or not isinstance(sp.player, RoutedPlayer):
                return []
            return sp.player.targets()

        loop = asyncio.get_running_loop()

        def on_phrase(p: Phrase) -> None:  # playback thread
            loop.call_soon_threadsafe(self._phrase_done, p)

        def on_progress(text: str, started: float) -> None:  # playback thread
            loop.call_soon_threadsafe(self._phrase_progress, text, started)

        out_kw: dict[str, Any] = {"on_progress": on_progress}
        if self.open_stream:
            out_kw["open_stream"] = self.open_stream
        out = StreamOut(targets, lambda: sm.settings.settings.speech.volume,
                        lambda: bool(sm.speech and sm.speech.muted),
                        lambda: self.hold_openai or bool(sm.speech and sm.speech.paused), on_phrase,
                        **out_kw)  # fmt: skip
        self.closing, self.standby, self.live_from_s, self.hold_openai, self.note = False, {}, None, False, None
        target = "en" if (sm.session or {}).get("direction") == "ru-en" else "ru"  # step 2: Russian → English
        limit = lambda: sm.settings.settings.paid_ai.monthly_limit_usd  # noqa: E731
        log_file = data_dir() / "paid_logs" / f"{session_id}.jsonl"
        model = "live" if sm.settings.settings.paid_ai.a_model == "gpt-live" else "translate"
        self.voice = self.make_voice(key, target, out, self.usage, limit, self._on_state, log_file,
                                     **{"model": model, **self.voice_kwargs})  # fmt: skip
        self.unpaired.clear()
        self.paired.clear()
        self.a_src_until, self.a_lag_s, self.a_last = 0.0, None, None
        self.started_at_s = sm._audio_now()  # noqa: SLF001 - OpenAI hears the pastor from here on
        self.voice.start()
        self._hold_first_connection()

    def _hold_first_connection(self) -> None:
        self.pre_live, self.first_until = {}, self.sm._audio_now() + START_BUFFER_S  # noqa: SLF001
        self.ended_live = False
        self._spawn(self._settle_first_connection())

    def _paid_live_from(self) -> float | None:
        return self.chain.live_from_s if self.chain is not None else self.live_from_s

    async def _settle_first_connection(self) -> None:
        """A or B connected (or never did): each held local sentence goes to the paid AI's standby if it heard it,
        else the local voice says it — nothing is lost, nothing is said twice."""
        sm = self.sm
        while (self.pre_live is not None and sm.session is not None and not self.closing
               and self._paid_live_from() is None and sm._audio_now() < self.first_until + 1.0):  # noqa: SLF001  # fmt: skip
            await asyncio.sleep(0.1)
        held, self.pre_live = self.pre_live or {}, None
        live_from = self._paid_live_from()
        standby = self.chain.standby if self.chain is not None else self.standby
        for t in sorted(held.values(), key=lambda x: x.sequence):
            if live_from is not None and t.start_s >= live_from - 0.3:
                standby[t.thought_id] = t  # the paid AI speaks it; kept for a later failover
            else:
                t.release = {k: v for k, v in t.release.items() if k != "standby"}
                await sm._publish_translation(t)  # noqa: SLF001

    def feed(self, mono16: Any) -> None:
        if self.chain is not None:
            self.chain.feed(mono16)
        if self.voice is not None:
            self.voice.feed(mono16)

    async def stop(self) -> None:
        """End of the service: OpenAI finishes; the local AI's copies of what it said stay unspoken."""
        # live 9SV 2026-11-19 (B): at the end the local voice said B's last sentence again — A or B finishes the
        # service, so whatever the local AI still translates after Stop stays unspoken
        self.ended_live = self._paid_live_from() is not None
        voice, self.closing = self.voice, True
        chain, self.chain = self.chain, None
        if chain is not None:
            await chain.stop()
        if voice is not None:
            await voice.stop()
        self.voice = None
        for t in list(self._tasks):
            with contextlib.suppress(Exception):
                await asyncio.wait_for(t, 2.0)

    def reset(self) -> None:
        self.live_from_s, self.hold_openai, self.standby, self.closing = None, False, {}, False
        self.gap_from, self.last_seq = None, 0
        self.ended_live = False
        self.pre_live = None
        self.unpaired.clear()
        self.paired.clear()
        self.a_src_until, self.speaking, self.a_last = 0.0, None, None

    # ------------------------------------------------------------------ local translations
    def source_segment(self, seg: Any) -> None:
        """A finished local transcript segment goes with the paid translation whose source time holds its middle;
        one recognized later than its translation is attached afterwards (the screen updates the block in place)."""
        if self.voice is None and self.chain is None:
            return
        mid = (seg.start_s + seg.end_s) / 2
        for item in reversed(self.paired):
            t, s0, s1 = item
            if s0 - PAIR_TOL_S <= mid <= s1 + PAIR_TOL_S:
                t.source_segment_ids.append(seg.segment_id)
                self.sm.bus.publish("translation.segment", t)
                if self.sm.settings.settings.recording.save_transcripts:
                    self.sm.store.upsert_translation(t)
                return
        self.unpaired.append((seg.segment_id, seg.start_s, seg.end_s))
        while len(self.unpaired) > 200:
            self.unpaired.popleft()

    def pair(self, t: ThoughtTranslation, s0: float, s1: float) -> None:
        """A paid translation of the pastor's audio from s0 to s1 (session seconds): it takes the transcript
        segments recognized for that time (and any older ones left over, so none stays alone)."""
        keep: deque[tuple[str, float, float]] = deque()
        for sid, a, b in self.unpaired:
            if (a + b) / 2 <= s1 + PAIR_TOL_S:
                if sid not in t.source_segment_ids:
                    t.source_segment_ids.append(sid)
            else:
                keep.append((sid, a, b))
        self.unpaired = keep
        for item in self.paired:
            if item[0].thought_id == t.thought_id:  # the same block again (spoken further / finished)
                item[0], item[1], item[2] = t, min(item[1], s0), max(item[2], s1)
                return
        self.paired.append([t, s0, s1])
        while len(self.paired) > 60:
            self.paired.popleft()

    def covers(self, t: ThoughtTranslation) -> bool:
        """True: OpenAI is speaking this stretch, so the local translation is kept but not spoken or shown."""
        if self.closing and self.ended_live:
            return True
        if self.pre_live is not None and (t.thought_id in self.pre_live or t.start_s < self.first_until):
            t.release = {**t.release, "standby": "connecting"}
            self.pre_live[t.thought_id] = t  # the paid AI is still connecting and will say this itself
            return True
        if self.chain is not None:
            return self.chain.covers(t)
        if t.thought_id in self.standby:
            self.standby[t.thought_id] = t
            return True
        if self.live_from_s is None or t.start_s < self.live_from_s:
            return False
        t.release = {**t.release, "standby": "openai-voice"}
        self.standby[t.thought_id] = t
        return True

    # ------------------------------------------------------------------ switching
    async def _on_state(self, state: str) -> None:
        sm = self.sm
        self.watch_gap(state)
        sm.bus.publish("paid.state", self.status())
        if state == "live" and self.live_from_s is None:
            v = self.voice
            # OpenAI heard everything from the first second: it speaks all of it, the local voice none of it
            now = sm._audio_now()  # noqa: SLF001
            self.live_from_s = self.started_at_s if v is not None and v.from_start else now
            log.info("OpenAI live voice speaking from %.1f s", self.live_from_s)
            sp = sm.speech
            if sp is not None and (sp.order or sp.current):  # local voice still has speech from before
                self.hold_openai = True
                self._spawn(self._release_openai_when_local_done())
        elif state != "live" and self.live_from_s is not None and not self.closing:
            await self._failover(state)

    async def _release_openai_when_local_done(self) -> None:
        sp = self.sm.speech
        while sp is not None and (sp.order or sp.current) and self.live_from_s is not None:
            await asyncio.sleep(0.1)
        self.hold_openai = False

    async def _failover(self, why: str) -> None:
        sm = self.sm
        cutoff = sm._audio_now() - FAILOVER_BACK_S  # noqa: SLF001
        self.live_from_s, self.hold_openai = None, False
        waiting = sorted(self.standby.values(), key=lambda t: t.sequence)
        self.standby = {}
        log.warning("OpenAI live voice %s: the local voice takes over from %.1f s", why, cutoff)
        sp = sm.speech
        gate = sp is not None and sm.retiring is None
        if gate and sp is not None and self.voice is not None:
            sp.gate.clear()  # no two voices at once: OpenAI's voice already received plays first
            self._spawn(self._open_gate_when_openai_done(sp, self.voice))
        for t in waiting:
            if t.end_s > cutoff and t.status != TranslationStatus.PENDING:
                t.release = {k: v for k, v in t.release.items() if k != "standby"}
                await sm._publish_translation(t)  # noqa: SLF001

    async def _open_gate_when_openai_done(self, sp: Any, voice: OpenAiVoice) -> None:
        end = time.monotonic() + 30.0
        while voice.out.waiting_s > 0 and not voice.out.held() and time.monotonic() < end:
            await asyncio.sleep(0.1)
        if self.sm.retiring is None:
            sp.gate.set()

    def watch_gap(self, state: str) -> None:
        """Paid AI only: no backup, so a lost connection means speech goes untranslated. Never silent (rule 1): Live
        Studio warns at once and the session notes the missed time when the paid AI is back."""
        sm = self.sm
        if not (sm.session or {}).get("paid_only") or self.closing:
            return
        now = sm._audio_now()  # noqa: SLF001
        if state in ("offline", "limit") and self.gap_from is None:
            self.gap_from = now
            sm.paid_gap(f"Paid AI is not connected ({state}) and the free local AI is off: speech from "
                        f"{_clock(now)} is NOT being translated until the connection is back.")  # fmt: skip
        elif state == "live" and self.gap_from is not None:
            start, self.gap_from = self.gap_from, None
            sm.paid_gap(f"Paid AI is back. Speech from {_clock(start)} to {_clock(now)} was not translated "
                        "(connection lost; the free local AI is off).")  # fmt: skip

    async def use(self, engine: str) -> dict[str, Any]:
        """Live Studio buttons: "Switch to free local" / "Use OpenAI again" during a service."""
        sm = self.sm
        if sm.session is None:
            raise RuntimeError("No live session.")
        if engine == "local":
            if sm.session.get("paid_only"):
                raise RuntimeError("The free local AI is off for this session (Settings → Paid AI → Free local AI "
                                   "as backup). Turn it on, then start a new session.")  # fmt: skip
            if self.chain is not None:
                chain, self.chain = self.chain, None
                await chain.switch_off("switched off by the operator")
            if self.voice is not None:
                voice = self.voice
                await self._failover("switched off by the operator")  # waits for voice's last words first
                self.voice = None
                self._spawn(voice.stop())
            self.note = "Switched to the free local AI by the operator."
        else:
            why = self.can_start(sm.session["direction"], bool(sm.session.get("realtime", True)),
                                 sm.translation is not None)  # fmt: skip
            if why:
                raise RuntimeError(why)
            if self.voice is None and self.chain is None:
                self.start(sm.session["session_id"])
        sm.bus.publish("paid.state", self.status())
        return self.status()

    # ------------------------------------------------------------------ OpenAI phrases
    def _next_seq(self) -> int:
        # one numbering with the local translations (sessions.db: unique per session; screens sort by it)
        g = self.sm.grouper
        if g is not None:
            seq, g.sequence = g.sequence, g.sequence + 1
            return seq
        self.last_seq += 1
        return self.last_seq

    def _phrase_progress(self, text: str, started: float) -> None:
        """The voice is speaking a phrase: its text so far goes to the screens and phones now, highlighted (owner
        2026-11-19: "russian … only showing up after it speaks"). The same block is completed when it ends."""
        sm = self.sm
        if sm.session is None:
            return
        cur = self.speaking
        if cur is None:
            self._caught_up(started)
            cur = self.speaking = {"seq": self._next_seq(), "id": new_id("thg"), "started": started}
        src, tgt = ("ru", "en") if sm.session.get("direction") == "ru-en" else ("en", "ru")
        now = sm._audio_now()  # noqa: SLF001
        t = cur.get("t")
        if t is None:
            t = cur["t"] = ThoughtTranslation(
                thought_id=cur["id"], session_id=sm.session["session_id"], sequence=cur["seq"], source_segment_ids=[],
                start_s=max(0.0, now - (time.time() - started)), end_s=now, en_text="", ru_text=text,
                source_language=src, target_language=tgt, status=TranslationStatus.TRANSLATED,
                release={"engine": VOICE_ID})  # fmt: skip
        t.ru_text, t.end_s = text, now
        # the pastor's sentences this phrase renders are paired WHILE it is spoken: both sides light up together
        v = self.voice
        if v is not None and getattr(v, "live", False):
            self._pay_owed()
            source, src_end = v.take_source(text, consume=False)
            if src_end is not None:
                s1 = max(self.a_src_until, self.started_at_s + src_end)
                t.en_text = source
                self.pair(t, max(self.a_src_until, self.started_at_s), s1)
                # how far behind the pastor (Live Studio): measured at each phrase end (counting words read 10 s
                # while the voice was 1-3 s behind, live 9SV 2026-11-19)
                self.a_lag_s = round(float(getattr(v, "lag_s", max(0.0, now - s1))), 1)
        sm.bus.publish("translation.segment", t)
        sm.listeners.translation(t)
        if cur.get("seg") is None:
            cur["seg"] = SpeechSegment(
                thought_id=cur["id"], session_id=t.session_id, sequence=cur["seq"], text=text, spoken_text=text,
                voice_id=VOICE_ID, status=SpeechStatus.PLAYING, started_at_ms=int(started * 1000),
                muted=bool(sm.speech and sm.speech.muted))  # fmt: skip
            sm.bus.publish("speech.segment", cur["seg"])
        cur["seg"].text = cur["seg"].spoken_text = text

    def _caught_up(self, started: float) -> None:
        """A new phrase after a real pause: the voice had caught up with the pastor (live 9SV 2026-11-19: 6 s pause,
        then the next block showed the previous block's last English sentence). All the pastor said up to the end
        of the last phrase goes with that block."""
        v, last, end = self.voice, self.a_last, self.a_last_end
        if v is None or last is None or end is None or not hasattr(v, "take_until"):
            return
        wall_end, fed_end = end
        if started - wall_end < CAUGHT_UP_PAUSE_S:
            return
        self.a_last_end = None
        text, src_end = v.take_until(fed_end - CAUGHT_UP_MARGIN_S)
        if text:
            self._add_to_last(text, src_end)

    def _add_to_last(self, text: str, end: float | None) -> None:
        last, sm = self.a_last, self.sm
        if last is None:
            return
        last.en_text = f"{last.en_text} {text}".strip()
        if end is not None:
            s0 = self.a_src_until
            self.a_src_until = max(self.a_src_until, self.started_at_s + end)
            self.pair(last, s0, self.a_src_until)
            self._record_source(last, text, s0, self.a_src_until)
        if sm.settings.settings.recording.save_transcripts:
            sm.store.upsert_translation(last)
        sm.bus.publish("translation.segment", last)
        sm.listeners.translation(last)

    def _record_source(self, t: ThoughtTranslation, text: str, s0: float, s1: float) -> None:
        """Paid AI only: OpenAI's transcript of the speaker IS the session's record (nothing local heard it)."""
        if not text or not (self.sm.session or {}).get("paid_only"):
            return
        seg_id = self.sm.cloud_source(s0, s1, text, "openai", "gpt-live")
        if seg_id is not None and seg_id not in t.source_segment_ids:
            t.source_segment_ids.append(seg_id)

    def _pay_owed(self) -> None:
        """Pastor's words OpenAI transcribed after the phrase that rendered them ended go back to that block."""
        v, last = self.voice, self.a_last
        if v is None or last is None or not hasattr(v, "pay_owed"):
            return
        text, end = v.pay_owed()
        if text:
            self._add_to_last(text, end)

    def speech_overlay(self) -> dict[str, Any] | None:
        """While option A speaks: what Live Studio's voice card and highlight show (the local voice is silent then;
        its status said "nothing playing" every few seconds and wiped the highlight — owner 2026-11-19)."""
        if self.voice is None or self.live_from_s is None:
            return None
        cur = self.speaking
        seg = cur.get("seg") if cur else None
        return {"current": seg.model_dump(mode="json") if seg is not None else None, "lag_s": self.a_lag_s}

    def _phrase_done(self, p: Phrase) -> None:
        cur, self.speaking = self.speaking, None
        self._spawn(self._phrase(p, cur))

    async def _phrase(self, p: Phrase, cur: dict[str, Any] | None = None) -> None:
        sm = self.sm
        if sm.session is None:
            return
        sid = sm.session["session_id"]
        end = sm._audio_now()  # noqa: SLF001
        seq = cur["seq"] if cur else self._next_seq()
        src, tgt = ("ru", "en") if sm.session.get("direction") == "ru-en" else ("en", "ru")
        # ru_text holds the TRANSLATION whatever the direction (contracts.ThoughtTranslation); en_text the source:
        # GPT-Live's hearing of it, and the local transcript blocks it covers (Live Studio pairs and highlights them)
        v = self.voice
        source, src_end = "", None
        if v is not None and getattr(v, "live", False):
            self._pay_owed()
            source, src_end = v.take_source(p.text)
        ids: list[str] = []
        extra = {"thought_id": cur["id"]} if cur else {}
        if cur and cur.get("t") is not None:
            ids = list(cur["t"].source_segment_ids)  # paired while it was spoken
        t = ThoughtTranslation(**extra, session_id=sid, sequence=seq, source_segment_ids=ids,
                               start_s=max(0.0, end - p.duration_s), end_s=end, en_text=source,
                               ru_text=p.text or None, source_language=src, target_language=tgt,
                               status=TranslationStatus.TRANSLATED, model=v.model_name if v else MODEL,
                               release={"engine": VOICE_ID})  # fmt: skip
        if src_end is not None:
            s0 = max(self.a_src_until, self.started_at_s)
            self.a_src_until = max(s0, self.started_at_s + src_end)
            self.pair(t, s0, self.a_src_until)
            self._record_source(t, source, s0, self.a_src_until)
        if sm.settings.settings.recording.save_transcripts:
            sm.store.upsert_translation(t)
        sm.bus.publish("translation.segment", t)
        sm.listeners.translation(t)
        self.a_last = t
        if v is not None:
            self.a_last_end = (p.started_at + p.duration_s, getattr(v, "_fed_s", 0.0))
        seg = SpeechSegment(thought_id=t.thought_id, session_id=sid, sequence=t.sequence, text=p.text,
                            spoken_text=p.text, voice_id=VOICE_ID, status=SpeechStatus.PLAYING,
                            duration_s=round(p.duration_s, 2), started_at_ms=int(p.started_at * 1000),
                            muted=bool(sm.speech and sm.speech.muted))  # fmt: skip
        sm.bus.publish("speech.segment", seg)
        await sm.listeners.speech(seg, p.audio, OUT_RATE)
        seg.status, seg.ended_at_ms = SpeechStatus.SPOKEN, now_ms()
        if sm.settings.settings.recording.save_transcripts:
            sm.store.upsert_speech(seg)
        sm.bus.publish("speech.segment", seg)
        await sm.listeners.speech(seg, None, 0)

    def _spawn(self, coro: Any) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(_report)

    # ------------------------------------------------------------------ operator
    def status(self) -> dict[str, Any]:
        only = bool((self.sm.session or {}).get("paid_only")) if self.sm.session else self.paid_only()
        return {**self._status(), "paid_only": only,
                "gap_from_s": round(self.gap_from, 1) if self.gap_from is not None else None}  # fmt: skip

    def _status(self) -> dict[str, Any]:
        c = self.chain
        if c is not None:
            cs = c.status()
            return {"chosen": self.sm.settings.settings.paid_ai.engine,
                    "speaking": "cloud_chain" if c.live else "local", "state": cs["state"], "error": cs["error"],
                    "note": self.note, "reconnects": cs["reconnects"], "session_cost_usd": cs["session_cost_usd"],
                    "month": self.usage.summary(), "limit_usd": self.sm.settings.settings.paid_ai.monthly_limit_usd,
                    "waiting_s": cs["waiting_s"]}  # fmt: skip
        v = self.voice
        st = v.status if v else None
        engine = "openai_voice" if self.live_from_s is not None else "local"
        return {
            "chosen": self.sm.settings.settings.paid_ai.engine,
            "speaking": engine,  # who the church hears now
            "state": st.state if st else "off",
            "error": st.error if st else None,
            "note": self.note,
            "reconnects": st.reconnects if st else 0,
            "session_cost_usd": st.session_cost_usd if st else 0.0,
            "month": self.usage.summary(),
            "limit_usd": self.sm.settings.settings.paid_ai.monthly_limit_usd,
            "waiting_s": round(v.out.waiting_s, 1) if v else 0.0,
        }


def _clock(s: float) -> str:
    s = max(0, int(s))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _report(task: asyncio.Task[Any]) -> None:
    if not task.cancelled() and task.exception() is not None:
        log.error("OpenAI live voice: %s", task.exception(), exc_info=task.exception())
