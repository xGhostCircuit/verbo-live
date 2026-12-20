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
from dataclasses import replace
from typing import Any

from churchtranslate.bible.context import (
    READ_AHEAD_VERSES,
    ScriptureContext,
    build_context,
    number_equivalents,
    scripture_block,
)
from churchtranslate.bible.english import EnglishBible
from churchtranslate.bible.read_aloud import quoted, said_twice, stems
from churchtranslate.bible.reading_en import PREVIOUS_S, PREVIOUS_WORDS, Key, Reading, go_on, shared_finder, tokens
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
# (verse, what he read of it, the Synodal words of that, English words of them he did not say)
ReadPart = tuple[ScriptureContext, Reading, str, str]
READING_ON_S = 60.0  # audio seconds a verse he read keeps its neighbours easy to find (a reading is split in pieces)
ANNOUNCED_S = 60.0  # ... and a verse whose number he said
QUOTE_MIN_WORDS = 3  # a read part with fewer words (3+ letters) is not checked word by word
QUOTE_OWN_WORDS = 4  # a few words of a verse inside his own sentence: the text is offered, not demanded
ONLY_READING = 0.7  # this share of the words of a piece is the verse: he does nothing but read
QUOTE_SHARE = 0.8  # his words must follow the verse this closely before its exact wording is demanded


_TO_GOD = re.compile(
    r"\byou (?:have )?(?:sent|gave|came|died|rose|loved)\b|\byour (?:own |only |beloved )*(?:son|spirit)\b",
    re.IGNORECASE,
)


def _word_for_word(r: Reading) -> bool:
    """Surely reading, not saying a few words of the verse inside his own sentence ("we're born under the law and we
    break the law constantly")."""
    return r.share >= QUOTE_SHARE and max(r.own, r.phrase - 1) >= QUOTE_OWN_WORDS


_SENTENCE_END = re.compile(r"[.?!…][\"'”’)\]]*$")

# Problems that trigger one automatic re-translation (clear-cut, checkable).
AUTO_FIX_CODES = {"negation_missing", "number_missing", "invented_name", "too_short", "repetition_loop",
                  "condition_missing", "truncated", "duplicate_previous", "empty", "scripture_numbering",
                  "quote_word_added", "scripture_not_quoted", "english_left",
                  "not_translated", "broken_word", "rule_spoken", "negation_moved", "verse_twice"}  # fmt: skip
# A line with one of these never becomes context for the next ones: Claude copied its own "romanticize" from there, also
# into its second try (replay of live 2026-12-20, 4 of 8 runs).
CONTEXT_SPOILERS = {"english_left", "not_translated", "broken_word", "rule_spoken"}
# "addition" included 2026-11-14 (live test: "fatherless and orphans" became «сиротах и вдовах»; flagged but not
# fixed). As in Russian -> English; the retry is still kept only if it scores better.
AUTO_FIX_REVIEWER = {"verifier_omission", "verifier_addition", "verifier_wrong_number", "verifier_wrong_name",
                     "verifier_grammar_error"}  # fmt: skip


def _braces(ru: str, en: str) -> bool:
    return any(m in ru and m not in en for m in "{}")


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
    reads_english = True  # the pastor speaks English: find the verses he reads (Russian → English has its own way)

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
        # paid option B, English → Russian: what another recognizer heard for this thought (owner 2026-11-29)
        self.second_hearing: Callable[[ThoughtTranslation], str | None] | None = None
        self.references = ReferenceTracker()  # in thought order, so "verse 17" follows the last reference
        self._english_bible: EnglishBible | None = None  # to recognize a verse read aloud (ESV if imported, KJV)
        self._only_verse = ""  # the Synodal text of this piece when he only reads
        self._read_whole_ru: list[tuple[str, str]] = []  # (Synodal label, the Synodal words of the part he read)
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
        self._reading: dict[Key, float] = {}  # verse he read aloud -> audio time
        self._announced: dict[Key, float] = {}  # verse he gave the number of (and the next ones) -> audio time
        self._given: dict[Key, tuple[str, float, float]] = {}  # verse -> (Synodal part, how far he read, audio time)
        self._said_before: tuple[list[str], float] = ([], -1e9)  # his last words (bible/reading_en.py), their end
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
            elif said_twice(text, ru, en):
                msg = f"The words of {label} are there twice: the Synodal text and your own version of the same words. "
                flags.append(Flag("verse_twice", msg + "Keep only the Synodal text for them.", "medium"))
        return flags

    def _english(self) -> EnglishBible:
        if self._english_bible is None:
            self._english_bible = EnglishBible("esv")
        return self._english_bible

    def _prepare_reading(self) -> None:
        """Build the index of the Bible (once per app start, about a second); never blocks translation."""
        try:
            shared_finder(self._english(), self.bible).build()
        except Exception as exc:  # noqa: BLE001 - without it, references and their text still work
            log.warning("Bible index failed: %s", exc)

    def _fits(self, t: ThoughtTranslation, options: list[ScriptureRef]) -> ScriptureRef | None:
        """ "Verse 6" with several chapters open: the one whose verse 6 he is saying in this piece."""
        keys = {(r.book, r.chapter, v): r for r in options if r.verse_start is not None
                for v in range(r.verse_start, (r.verse_end or r.verse_start) + 1)}  # fmt: skip
        found = shared_finder(self._english(), self.bible).find(t.en_text, announced=keys, anywhere=False)
        best = max(found, key=lambda r: r.score, default=None)
        return keys.get(best.key) if best else None

    def _read_aloud_en(self, t: ThoughtTranslation) -> list[ReadPart]:
        """English → Russian (owner 2026-11-18: "…and if we translate to Russian then RST"): the verses he is reading
        in this piece, each with the part of its Synodal text he read (bible/reading_en.py)."""
        now = t.start_s
        self._reading = {k: at for k, at in self._reading.items() if now - at <= READING_ON_S}
        self._announced = {k: at for k, at in self._announced.items() if now - at <= ANNOUNCED_S}
        words, at = self._said_before
        before = words if now - at <= PREVIOUS_S else []
        self._said_before = ((before + tokens(t.en_text))[-PREVIOUS_WORDS:], t.end_s)
        finder = shared_finder(self._english(), self.bible)
        out: list[ReadPart] = []
        for r in finder.find(t.en_text, before, self._announced, self._reading, self.references.open_chapters(now)):
            for c in build_context([ScriptureRef(*r.key, r.verse)], self.bible):
                part, skipped = finder.synodal_part(r, " ".join(v.text for v in c.verses)) if c.verses else ("", "")
                if part:
                    before, end, at = self._given.get(r.key, ("", 1.0, -1e9))
                    if now - at <= READING_ON_S and r.span[0] >= end - 0.1:
                        part = go_on(part, before)
                    self._given[r.key] = (part, r.span[1], t.end_s)
                    out.append((c, r, part, skipped))
            self._reading[r.key] = t.end_s
            self.references.was_read(*r.key, t.end_s, quoted_only=r.tier == "anywhere")
        return out

    def _scripture(self, t: ThoughtTranslation) -> str:
        """Detect references, look up the Synodal Bible (local, offline) and record them on the thought."""
        refs: list[ScriptureRef] = []
        try:
            refs = self.references.scan(t.en_text, t.start_s, lambda options: self._fits(t, options))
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
        # "Verse 6" that may belong to another open chapter: not shown on the phones, and in the prompt only when its
        # Synodal number differs (psalms)
        sure = [c for c in contexts if c.ref.sure]
        contexts = [c for c in contexts if c.ref.sure or c.renumbered]
        recent = [c for c in recent if c.verses or c.ref.sure]
        for r in refs:
            if r.verse_start is not None:  # ... and the next ones: he usually reads on
                last = (r.verse_end or r.verse_start) + READ_AHEAD_VERSES
                self._announced |= {(r.book, r.chapter, v): t.end_s for v in range(r.verse_start, last + 1)}
        read: list[ReadPart] = []
        try:
            read = self._read_aloud_en(t)
        except Exception as exc:  # noqa: BLE001 - never blocks translation
            log.warning("Read-aloud check failed: %s", exc)
        read_labels = {c.syn_label for c, *_ in read}
        t.scripture = [
            ScriptureInfo(en_ref=c.ref.label, syn_ref=c.syn_label, renumbered=c.renumbered, relative=c.ref.relative,
                          synodal_text=[f"{v.chapter}:{v.verse} {v.text}" for v in c.verses],
                          read_aloud=c.syn_label in read_labels)
            for c in sure
        ]  # fmt: skip
        shown = {s.syn_ref for s in t.scripture}
        t.scripture += [
            ScriptureInfo(en_ref=c.ref.label, syn_ref=c.syn_label, renumbered=c.renumbered, relative=c.ref.relative,
                          synodal_text=[f"{v.chapter}:{v.verse} {v.text}" for v in c.verses], read_aloud=True)
            for c, *_ in read if c.syn_label not in shown
        ]  # fmt: skip
        his = tokens(t.en_text)
        covered = len({i for _c, r, _p, _s in read for i in r.places}) / max(1, len(his))
        self._only_verse = " ".join(p for *_x, p, _s in read) if covered >= ONLY_READING else ""
        # "You sent forth your Son": he tells the verse to God in a prayer, so it must stay «Ты»
        prayed = _TO_GOD.search(t.en_text) is not None
        self._read_whole_ru = [
            (c.syn_label, part)
            for c, r, part, skipped in read
            if not skipped and _word_for_word(r) and not prayed and len(stems(part)) >= QUOTE_MIN_WORDS
        ]
        return self._scripture_prompt(contexts, recent, read, prayed)

    def _scripture_prompt(self, contexts: list[ScriptureContext], recent: list[ScriptureContext],
                          read: list[ReadPart], prayed: bool = False) -> str:  # fmt: skip
        """The Bible section for the translator. Only the part of a verse he reads is shown: shown whole (live
        2026-12-20), the rest was spoken too, before he read it and again when he did (Matthew 1:19, Galatians 4:5),
        and the verse's narration got into his quotation («Мария же сказала Ангелу: …», Luke 1:34)."""
        if not read:
            return scripture_block(contexts, recent)
        labels = {c.syn_label for c, *_ in read}
        block = scripture_block([replace(c, verses=[]) if c.syn_label in labels else c for c in contexts])
        lines = ["The pastor is READING ALOUD in the CURRENT segment (his words match the English Bible):"]
        for c, r, part, skipped in read:
            only = "" if part == " ".join(v.text for v in c.verses) else ", only the part he reads now"
            lines.append(f"- {c.syn_label} (Russian Synodal{only}): «{part}»")
            if prayed:
                lines.append("  He says it to God in his prayer: use its wording, but keep «Ты», «Твой» as he does")
            elif not _word_for_word(r):
                lines.append("  Only a few words of it, maybe inside his own sentence: use its wording for them, "
                             "fitted to the grammar of his sentence")  # fmt: skip
            if skipped:
                lines.append(f"  He does NOT read these words of it now, so leave out their Russian: {skipped}")
        lines.append(
            "For the words where he reads it, write exactly this Synodal text (only the part he reads), with its "
            "reference only if he says it. It REPLACES your own translation of those words: write them once, never a "
            "second translation of them, also not when it lacks a word he says (as sons), and never add the rest of "
            "the verse or who is speaking in it. "
            "Translate his own comments around it normally."
        )
        return "\n".join([b for b in (block, *lines) if b])

    def _heard_too(self, t: ThoughtTranslation) -> str | None:
        try:
            return self.second_hearing(t) if self.second_hearing else None
        except Exception:  # a second opinion never blocks the translation
            log.warning("Second hearing failed", exc_info=True)
            return None

    async def _translate(self, t: ThoughtTranslation) -> None:
        mode = self.s.verification_mode
        context = self.history[-self.s.context_segments :] if self.s.context_segments else []
        scripture = self._scripture(t)
        self._scripture_text = scripture
        heard_too = self._heard_too(t)
        msgs = build_messages(t.en_text, context, topic=self.s.topic or None, scripture=scripture,
                              heard_too=heard_too)  # fmt: skip
        ru, err, c = await self._generate(msgs, t)
        if ru is None:
            t.status, t.error = TranslationStatus.FAILED, err
            return
        if self.second_hearing and _braces(ru, t.en_text):  # the marks are never spoken: ask again without them
            heard_too = None
            msgs = build_messages(t.en_text, context, topic=self.s.topic or None, scripture=scripture)
            ru, err, c = await self._generate(msgs, t)
            if ru is None:
                t.status, t.error = TranslationStatus.FAILED, err
                return
            if _braces(ru, t.en_text):
                ru = re.sub(r"[{}]", "", ru).strip()
        t.latency_ms["translate"] = round(c.total_ms, 1)
        if c.first_token_ms is not None:
            t.latency_ms["first_token"] = round(c.first_token_ms, 1)
        flags = self._checks(t.en_text, ru, c.finish_reason)
        info: dict[str, Any] = {"mode": mode, "reviewed": False, "retried": False, "kept": "first"}
        if heard_too:
            info["second_hearing"] = heard_too  # recorded: the source text itself is never changed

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
            if any(f.code in CONTEXT_SPOILERS for f in fixable):  # it copies a bad answer it is shown: start fresh
                words = ", ".join(dict.fromkeys(re.findall(r"[A-Za-z][A-Za-z'’-]+", ru))) or "every word"
                note = f"\n\n(Write the whole translation in Russian letters. Translate these too: {words})"
                retry_msgs = [*msgs[:-1], {**msgs[-1], "content": msgs[-1]["content"] + note}]
            ru2, _err2, c2 = await self._generate(retry_msgs, t)
            if ru2 is not None:
                flags2 = self._checks(t.en_text, ru2, c2.finish_reason)
                review2 = await self._review(t.en_text, ru2, context) if review is not None else None
                if _score(flags2, review2) < _score(flags, review):
                    ru, flags, review, info["kept"] = ru2, flags2, review2, "retry"
                    t.latency_ms["retry"] = round(c2.total_ms, 1)

        if self._only_verse and any(f.code == "verse_twice" for f in flags):
            # still the verse and its own version of it: he did nothing but read here, so the verse itself is the answer
            ru, info["kept"] = self._only_verse, "synodal"
            flags = self._checks(t.en_text, ru, None)
        all_flags = flags + (review.as_flags() if review else [])
        t.ru_text = ru
        t.status = TranslationStatus.TRANSLATED
        t.model = self.translator.model
        t.flags = [TranslationFlag(code=f.code, message=f.message, severity=f.severity,
                                   source="reviewer" if f.code.startswith("verifier_") else "check")
                   for f in all_flags]  # fmt: skip
        t.needs_attention = any(f.severity == "high" for f in all_flags)
        t.verification = info
        if not any(f.code in CONTEXT_SPOILERS for f in all_flags):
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
        if self.reads_english:
            await asyncio.to_thread(self._prepare_reading)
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
