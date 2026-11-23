"""Thought grouping and ordered translation of finalized English segments.

This is the step-6 policy (sentence-based). The adaptive LISTEN/PREPARE/
COMMIT/SPEAK controller (step 12) will replace ThoughtGrouper's release rule.

Guarantees (tested):
- every finalized English segment is assigned to exactly one thought (coverage);
- thoughts are translated and emitted strictly in order;
- a failed translation is retried once, then emitted as FAILED with the English
  text — never skipped.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from churchtranslate.bible.context import (
    READ_AHEAD_VERSES,
    ScriptureContext,
    build_context,
    number_equivalents,
    scripture_block,
)
from churchtranslate.bible.english import EnglishBible
from churchtranslate.bible.read_aloud import READ_SHARE, READ_WHOLE, quoted, read_share
from churchtranslate.bible.references import ReferenceTracker, ScriptureRef
from churchtranslate.bible.store import SynodalBible
from churchtranslate.contracts import (
    FinalTranscriptSegment,
    ScriptureInfo,
    ThoughtTranslation,
    TranslationFlag,
    TranslationStatus,
)
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.checks import Flag, check_translation, looks_like_loop, max_tokens_for
from churchtranslate.translation.prompt import build_messages
from churchtranslate.translation.providers import Translator
from churchtranslate.translation.verify import SemanticVerifier, VerifierResult, is_high_risk

log = logging.getLogger(__name__)
RECENT_PASSAGE_THOUGHTS = 3  # B5: a passage stays in the prompt for this many thoughts after it is announced
_SENTENCE_END = re.compile(r"[.?!…][\"'”’)\]]*$")

# Problems that trigger one automatic re-translation (clear-cut, checkable).
AUTO_FIX_CODES = {"negation_missing", "number_missing", "invented_name", "too_short", "repetition_loop",
                  "condition_missing", "truncated", "duplicate_previous", "empty", "scripture_numbering",
                  "quote_word_added", "scripture_not_quoted"}  # fmt: skip
# "addition" included 2026-11-14 (live test: "fatherless and orphans" became «сиротах и вдовах»; flagged but not
# fixed). As in Russian -> English; the retry is still kept only if it scores better.
AUTO_FIX_REVIEWER = {"verifier_omission", "verifier_addition", "verifier_wrong_number", "verifier_wrong_name",
                     "verifier_grammar_error"}  # fmt: skip


def _score(flags: list[Flag], review: VerifierResult | None) -> tuple[int, int]:
    """Lower is better: (high-severity problems, medium-severity problems)."""
    all_f = flags + (review.as_flags() if review else [])
    return (sum(f.severity == "high" for f in all_f), sum(f.severity == "medium" for f in all_f))


class ThoughtGrouper:
    """Fixed grouping (the step 6 policy): 1-3 sentences, min words, pause, hold while speaking."""

    policy = "thought"

    def __init__(self, session_id: str, settings: TranslationSettings) -> None:
        self.session_id = session_id
        self.s = settings
        self.pending: list[FinalTranscriptSegment] = []
        self.sequence = 0

    def _release(self, reason: str = "", now_s: float | None = None) -> ThoughtTranslation | None:
        if not self.pending:
            return None
        segs, self.pending = self.pending, []
        t = ThoughtTranslation(
            session_id=self.session_id, sequence=self.sequence,
            source_segment_ids=[s.segment_id for s in segs], start_s=segs[0].start_s, end_s=segs[-1].end_s,
            en_text=" ".join(s.effective_text for s in segs),
        )  # fmt: skip
        waited = round(now_s - segs[-1].end_s, 2) if now_s is not None else None
        t.release = {"policy": self.policy, "reason": reason, "sentences": len(segs), "waited_s": waited}
        self.sequence += 1
        return t

    def add(self, seg: FinalTranscriptSegment) -> list[ThoughtTranslation]:
        out: list[ThoughtTranslation] = []
        # a long pause starts a new thought
        if seg.paragraph_start and self.pending and (t := self._release("long pause", seg.start_s)) is not None:
            out.append(t)
        self.pending.append(seg)
        words = sum(len(s.verbatim_text.split()) for s in self.pending)
        complete = bool(_SENTENCE_END.search(seg.verbatim_text.strip()))
        full = len(self.pending) >= self.s.max_sentences or (complete and words >= self.s.min_words)
        if full and (t := self._release("full" if len(self.pending) >= self.s.max_sentences else "complete",
                                         seg.end_s)) is not None:  # fmt: skip
            out.append(t)
        return out

    def tick(self, audio_now_s: float, speech_pending: bool = False) -> list[ThoughtTranslation]:
        """Release a waiting thought after a real pause (audio time, so replay is deterministic).

        While the recognizer is still hearing speech (`speech_pending`), the
        next sentence is on its way: keep waiting so the translator sees the
        whole thought. Verified failure without this: "This is not an emotional
        issue, a logical issue." was translated alone as "not emotional, BUT
        logical", reversing part of the meaning before "It's a theological
        issue" arrived. `max_hold_s` bounds the wait so nothing stalls.
        """
        if not self.pending:
            return []
        waited = audio_now_s - self.pending[-1].end_s
        if (waited >= self.s.hold_s and not speech_pending) or waited >= self.s.max_hold_s:
            t = self._release("pause" if waited < self.s.max_hold_s else "longest wait", audio_now_s)
            return [t] if t else []
        return []

    def flush(self) -> list[ThoughtTranslation]:
        t = self._release("end of session")
        return [t] if t else []


Emit = Callable[[ThoughtTranslation], Awaitable[None]]


class TranslationService:
    def __init__(
        self,
        translator: Translator,
        settings: TranslationSettings,
        emit: Emit,
        bible: SynodalBible | None = None,
        review: bool = True,
    ) -> None:
        self.translator = translator
        self.review = review  # False: no meaning review (paid option B, owner 2026-11-19: it added ~2 s)
        self.bible = bible if bible is not None else SynodalBible()
        self.references = ReferenceTracker()  # in thought order, so "verse 17" follows the last reference
        self._english_bible: EnglishBible | None = None  # to recognize a verse read aloud (ESV if imported, KJV)
        self._read_whole_ru: list[tuple[str, str]] = []  # (Synodal label, Synodal text) read completely
        self.s = settings
        self.emit = emit
        self.queue: asyncio.Queue[ThoughtTranslation | None] = asyncio.Queue()
        self.history: list[tuple[str, str]] = []
        self.completed = 0
        self.failed = 0
        self.reviewed = 0
        self.retried = 0
        self.fixed = 0
        self.attention = 0
        self.review_skipped = 0
        self.verifier = SemanticVerifier(translator)
        self.last_latency_ms: float | None = None
        self._task: asyncio.Task[None] | None = None
        self._current: ThoughtTranslation | None = None
        self._waiting = 0
        self._numbers_eq: dict[str, set[str]] = {}
        self._recent: list[ScriptureContext] = []
        self._recent_left = 0
        self._scripture_text = ""

    @property
    def busy(self) -> bool:
        """A translation is in progress or waiting (the adaptive controller groups instead of queueing)."""
        return self._current is not None or self._waiting > 0

    @property
    def backlog(self) -> int:
        """Translations waiting behind the one in progress (the end-of-session marker is not counted)."""
        return self._waiting

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="translation")

    async def submit(self, thought: ThoughtTranslation) -> None:
        thought.latency_ms["queued_at"] = time.monotonic() * 1000
        await self.emit(thought)  # PENDING: lets the UI show the slot immediately, in order
        self._waiting += 1
        await self.queue.put(thought)

    async def _generate(self, msgs: list[dict[str, str]], t: ThoughtTranslation) -> tuple[str | None, str, Any]:
        """One translation with the existing retry rules. Returns (text, error, completion)."""
        last_error = ""
        for _attempt in range(2):
            t.attempts += 1
            try:
                c = await asyncio.wait_for(
                    self.translator.complete(msgs, max_tokens=max_tokens_for(t.en_text)), self.s.timeout_s
                )
            except Exception as exc:  # noqa: BLE001 - retry once, then report visibly
                last_error = str(exc) or type(exc).__name__
                log.warning("Translation attempt %d failed: %s", t.attempts, last_error)
                continue
            if not c.text.strip():
                last_error = "empty translation"
                continue
            if (looks_like_loop(c.text) or c.finish_reason == "length") and _attempt == 0:
                # Verified failure mode (small models): "по-настоящему по-настоящему ...". Retry once;
                # if it repeats, keep it: it is flagged, so the operator sees it.
                last_error = "model repeated itself"
                continue
            return c.text, "", c
        return None, last_error, None

    def _checks(self, en: str, ru: str, finish_reason: str | None) -> list[Flag]:
        previous = self.history[-1] if self.history else None
        flags = check_translation(
            en, ru, finish_reason=finish_reason, previous=previous, number_equivalents=self._numbers_eq
        )
        for label, text in self._read_whole_ru:
            if not quoted(text, ru):
                msg = f"The pastor read {label} aloud; use the Synodal wording exactly: «{text}»"
                flags.append(Flag("scripture_not_quoted", msg))
        return flags

    def _read_aloud_en(self, spoken: str, refs: list[ScriptureRef]) -> list[tuple[ScriptureContext, float]]:
        """English → Russian (owner 2026-11-18: "…and if we translate to Russian then RST"): verses of the current
        or recent passage the pastor is reading aloud, matched against the English Bible (ESV and KJV)."""
        if self._english_bible is None:
            self._english_bible = EnglishBible("esv")
        eb = self._english_bible
        seen: set[tuple[str, int, int]] = set()
        out: list[tuple[ScriptureContext, float]] = []
        for r in refs:
            if r.verse_start is None:
                continue
            for v in range(r.verse_start, (r.verse_end or r.verse_start) + READ_AHEAD_VERSES + 1):
                if (r.book, r.chapter, v) in seen:
                    continue
                seen.add((r.book, r.chapter, v))
                texts = [x.text for x in eb.verses(r.book, r.chapter, v, v)]
                texts += [x.text for x in eb.kjv.verses(r.book, r.chapter, v, v)]
                share = max((read_share(x, spoken) for x in texts), default=0.0)
                if share >= READ_SHARE:
                    one = ScriptureRef(r.book, r.chapter, v, v, r.spoken, r.relative)
                    out += [(c, share) for c in build_context([one], self.bible) if c.verses]
        return out

    def _scripture(self, t: ThoughtTranslation) -> str:
        """Detect references, look up the Synodal Bible (local, offline) and record them on the thought."""
        try:
            refs = self.references.scan(t.en_text)
            contexts = build_context(refs, self.bible)
            # Following verses only for the NEXT thoughts: shown in the same thought they made the model
            # write a range ("Romans 16:25" -> «14:24-26») or keep an English verse number (verified).
            ahead = build_context(refs, self.bible, ahead=READ_AHEAD_VERSES) if refs else []
        except Exception as exc:  # noqa: BLE001 - Bible lookup must never block translation
            log.warning("Scripture lookup failed: %s", exc)
            contexts, ahead = [], []
        recent: list[ScriptureContext] = []
        if contexts:
            self._recent, self._recent_left = ahead, RECENT_PASSAGE_THOUGHTS
        elif self._recent_left > 0:
            recent, self._recent_left = self._recent, self._recent_left - 1
        self._numbers_eq = number_equivalents(contexts)
        read: list[tuple[ScriptureContext, float]] = []
        try:
            read = self._read_aloud_en(t.en_text, [c.ref for c in (contexts or recent)])
        except Exception as exc:  # noqa: BLE001 - never blocks translation
            log.warning("Read-aloud check failed: %s", exc)
        read_labels = {c.syn_label for c, _ in read}
        t.scripture = [
            ScriptureInfo(en_ref=c.ref.label, syn_ref=c.syn_label, renumbered=c.renumbered, relative=c.ref.relative,
                          synodal_text=[f"{v.chapter}:{v.verse} {v.text}" for v in c.verses],
                          read_aloud=c.syn_label in read_labels)
            for c in contexts
        ]  # fmt: skip
        shown = {s.syn_ref for s in t.scripture}
        t.scripture += [
            ScriptureInfo(en_ref=c.ref.label, syn_ref=c.syn_label, renumbered=c.renumbered, relative=c.ref.relative,
                          synodal_text=[f"{v.chapter}:{v.verse} {v.text}" for v in c.verses], read_aloud=True)
            for c, _ in read if c.syn_label not in shown
        ]  # fmt: skip
        self._read_whole_ru = [(c.syn_label, " ".join(v.text for v in c.verses)) for c, share in read
                               if share >= READ_WHOLE]  # fmt: skip
        block = scripture_block(contexts, recent)
        if read:
            lines = ["The pastor is READING ALOUD in the CURRENT segment (his words match the English Bible):"]
            lines += [f"- {c.syn_label} (Russian Synodal): «{' '.join(v.text for v in c.verses)}»" for c, _ in read]
            lines.append(
                "For the words where he reads it, write exactly this Synodal text (only the part he reads), "
                "with its reference as he says it. Translate his own comments around it normally."
            )
            block = "\n".join([b for b in (block, *lines) if b])
        return block

    async def _translate(self, t: ThoughtTranslation) -> None:
        mode = self.s.verification_mode
        context = self.history[-self.s.context_segments :] if self.s.context_segments else []
        scripture = self._scripture(t)
        self._scripture_text = scripture
        msgs = build_messages(t.en_text, context, topic=self.s.topic or None, scripture=scripture)
        ru, err, c = await self._generate(msgs, t)
        if ru is None:
            t.status, t.error = TranslationStatus.FAILED, err
            return
        t.latency_ms["translate"] = round(c.total_ms, 1)
        if c.first_token_ms is not None:
            t.latency_ms["first_token"] = round(c.first_token_ms, 1)
        flags = self._checks(t.en_text, ru, c.finish_reason)
        info: dict[str, Any] = {"mode": mode, "reviewed": False, "retried": False, "kept": "first"}

        review = None
        wants_review = mode == "maximum" or (mode == "balanced" and is_high_risk(t.en_text, flags))
        if wants_review and not self.review:
            wants_review = False
            info["review_skipped"] = "off"  # recorded, never silent
        busy = self.s.review_backlog_limit > 0 and self.backlog >= self.s.review_backlog_limit
        suspicious = any(f.severity in ("high", "medium") for f in flags)
        if wants_review and busy and not suspicious:
            # Keep up with the preacher: skip the meaning review while translations are waiting.
            # Recorded and shown ("not reviewed — busy"), never silent.
            info["review_skipped"] = "busy"
            self.review_skipped += 1
        elif wants_review:
            review = await self._review(t.en_text, ru, context)
            info |= {"reviewed": True, "verdict": review.verdict, "review_ms": review.ms}

        fixable = [f for f in flags if f.code in AUTO_FIX_CODES] + [
            f for f in (review.as_flags() if review else []) if f.code in AUTO_FIX_REVIEWER
        ]
        if fixable and mode != "fast":
            # Retry once, telling the model exactly what was wrong. The retry is kept only if it
            # removes problems without adding new ones; reviewer "meaning_changed" verdicts are
            # never auto-applied (the reviewer was wrong on a correct sentence in testing).
            info["retried"] = True
            retry_msgs = [
                *msgs,
                {"role": "assistant", "content": ru},
                {"role": "user", "content": "A reviewer found these problems in your translation:\n"
                 + "\n".join(f"- {f.message}" for f in fixable)
                 + "\nTranslate the CURRENT segment again, fixing only these problems and keeping everything else."},
            ]  # fmt: skip
            ru2, _err2, c2 = await self._generate(retry_msgs, t)
            if ru2 is not None:
                flags2 = self._checks(t.en_text, ru2, c2.finish_reason)
                review2 = await self._review(t.en_text, ru2, context) if review is not None else None
                if _score(flags2, review2) < _score(flags, review):
                    ru, flags, review, info["kept"] = ru2, flags2, review2, "retry"
                    t.latency_ms["retry"] = round(c2.total_ms, 1)

        all_flags = flags + (review.as_flags() if review else [])
        t.ru_text = ru
        t.status = TranslationStatus.TRANSLATED
        t.model = self.translator.model
        t.flags = [TranslationFlag(code=f.code, message=f.message, severity=f.severity,
                                   source="reviewer" if f.code.startswith("verifier_") else "check")
                   for f in all_flags]  # fmt: skip
        t.needs_attention = any(f.severity == "high" for f in all_flags)
        t.verification = info
        self.history.append((t.en_text, ru))
        self.reviewed += int(info["reviewed"])
        self.retried += int(info["retried"])
        self.fixed += int(info["kept"] == "retry")
        self.attention += int(t.needs_attention)

    async def _review(self, en: str, ru: str, context: list[tuple[str, str]]) -> VerifierResult:
        try:
            return await asyncio.wait_for(
                self.verifier.verify(en, ru, " ".join(e for e, _ in context[-2:]), self._scripture_text),
                self.s.timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 - a broken review never blocks the translation
            log.warning("Meaning review failed: %s", exc)
            return VerifierResult("unknown")

    async def _run(self) -> None:
        while True:
            t = await self.queue.get()
            if t is None:
                return
            self._current = t
            self._waiting -= 1
            await self._translate(t)
            self._current = None
            queued = t.latency_ms.pop("queued_at", None)
            if queued is not None:
                t.latency_ms["queue_and_translate"] = round(time.monotonic() * 1000 - queued, 1)
            self.last_latency_ms = t.latency_ms.get("queue_and_translate")
            if t.status == TranslationStatus.TRANSLATED:
                self.completed += 1
            else:
                self.failed += 1
            await self.emit(t)

    async def drain(self, timeout_s: float = 300.0) -> None:
        """Finish everything queued (end of session). Nothing is dropped."""
        await self.queue.put(None)
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout_s)
            except TimeoutError:
                log.error("Translation did not finish within %ss", timeout_s)
                self._task.cancel()
                unfinished: list[ThoughtTranslation | None] = [self._current] if self._current else []
                while not self.queue.empty():
                    unfinished.append(self.queue.get_nowait())
                for t in unfinished:
                    if t is not None:
                        t.status, t.error = TranslationStatus.FAILED, "session ended before translation finished"
                        await self.emit(t)
                return
