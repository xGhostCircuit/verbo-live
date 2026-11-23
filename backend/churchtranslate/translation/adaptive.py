"""Adaptive interpretation controller (step 12): decides WHEN finalized English goes to the translator.

Core rule, from the benchmark: a sentence that waits in the translator's queue gets no faster, so
- translator free  -> release a complete, self-contained thought at once (lowest delay);
- translator busy  -> keep grouping sentences (up to max_sentences / MAX_WORDS) and release them together as soon as
                      it is free: the same delay, but the translator sees the whole thought and makes fewer calls.
On top of that it holds briefly when the meaning is clearly not finished yet (sentence cut off, ends with a
connector, open quotation, a question whose answer follows, a short "not ..." whose contrast follows).

Inputs used (S5): completeness, dependency cues, quotation state, negation, questions, recognizer stability
(`speech_pending`), translator load (`busy`), pause length. Never truncates and never predicts content: it only
chooses grouping and timing of text the recognizer already finalized. Every release records its reason.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from churchtranslate.contracts import FinalTranscriptSegment, ThoughtTranslation
from churchtranslate.settings.schema import TranslationSettings

MAX_WORDS = 70  # a bigger unit makes one translation call long enough to delay the voice
SOFT_HOLD_S = 2.5  # longest wait for an answer/contrast/continuation while the pastor keeps speaking
SHORT_WORDS = 4  # "Amen." / "Right?" alone is worth joining to the next sentence if it follows quickly
_END = re.compile(r"[.?!…][\"'”’»)\]]*$")
_CONNECTOR_END = {"and", "but", "or", "because", "so", "that", "which", "who", "whom", "whose", "if", "when",
                  "then", "than", "not", "the", "a", "an", "to", "of", "for", "with", "is", "are", "was"}  # fmt: skip
_NEGATION = re.compile(r"\b(not|never|no|nothing|none|nobody|neither|nor)\b|n't\b", re.I)
_CONTRAST = re.compile(r"\b(but|rather|instead|except|only)\b", re.I)


def _words(text: str) -> list[str]:
    return text.split()


def dependency(text: str) -> tuple[str, bool] | None:
    """Why this text should not be translated alone yet: (reason, hard). Hard = the sentence is unfinished; soft =
    the next sentence probably completes the meaning (wait only while speech continues, at most SOFT_HOLD_S)."""
    t = text.strip()
    if not t:
        return None
    last_sentence = re.split(r"(?<=[.?!…])\s+", t)[-1]
    lw = re.sub(r"[^\w']", "", _words(t)[-1].lower()) if _words(t) else ""
    if t[-1] in ",:;—–-" or (not _END.search(t) and lw in _CONNECTOR_END):
        return ("ends mid-sentence", True)
    if not _END.search(t):
        return ("sentence not finished", True)
    if t.count("“") > t.count("”") or t.count('"') % 2 == 1:
        return ("quotation still open", True)
    if last_sentence.endswith("?"):
        return ("question — the answer usually follows", False)
    n = len(_words(last_sentence))
    if _NEGATION.search(last_sentence) and not _CONTRAST.search(last_sentence) and n <= 14:
        return ("negation — a contrast may follow (“not X … but Y”)", False)
    if n < SHORT_WORDS:
        return ("very short sentence", False)
    return None


class AdaptiveGrouper:
    """Drop-in for ThoughtGrouper (same add / tick / flush)."""

    policy = "adaptive"

    def __init__(self, session_id: str, settings: TranslationSettings,
                 busy: Callable[[], bool] = lambda: False) -> None:  # fmt: skip
        self.session_id, self.s, self.busy = session_id, settings, busy
        self.pending: list[FinalTranscriptSegment] = []
        self.sequence = 0

    # ------------------------------------------------------------------ helpers
    @property
    def text(self) -> str:
        return " ".join(s.effective_text for s in self.pending)

    def _release(self, reason: str, now_s: float | None = None) -> ThoughtTranslation | None:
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

    def _dependency(self) -> tuple[str, bool] | None:
        return dependency(self.text)  # Russian → English uses Russian rules (adaptive_ru.py, RE8)

    def _full(self) -> bool:
        return len(self.pending) >= self.s.max_sentences or len(_words(self.text)) >= MAX_WORDS

    # ------------------------------------------------------------------ events
    def add(self, seg: FinalTranscriptSegment) -> list[ThoughtTranslation]:
        out: list[ThoughtTranslation] = []
        # a long pause before this sentence closes the previous thought
        if seg.paragraph_start and (t := self._release("long pause before the next sentence", seg.start_s)):
            out.append(t)
        self.pending.append(seg)
        dep = self._dependency()
        if self._full():
            reason = "grouped while the translator was busy" if len(self.pending) > 1 else "unit full"
            if (t := self._release(f"{reason} ({len(self.pending)} sentences)", seg.end_s)) is not None:
                out.append(t)
        elif dep is None and not self.busy() and (t := self._release("complete thought, translator free", seg.end_s)):
            out.append(t)
        return out

    def tick(self, audio_now_s: float, speech_pending: bool = False) -> list[ThoughtTranslation]:
        if not self.pending:
            return []
        waited = audio_now_s - self.pending[-1].end_s
        dep = self._dependency()
        reason: str | None = None
        if waited >= self.s.max_hold_s:
            reason = f"longest wait reached ({self.s.max_hold_s:g} s)"
        elif dep is not None and dep[1]:  # unfinished: wait for more words, or a real pause
            if waited >= self.s.hold_s and not speech_pending:
                reason = f"pause after an unfinished sentence ({dep[0]})"
        elif self.busy():
            return []  # keep grouping: waiting here costs nothing, the translator could not start anyway
        elif dep is not None:  # soft: give the next sentence a moment while the pastor is still speaking
            if not speech_pending or waited >= SOFT_HOLD_S:
                reason = f"released after waiting: {dep[0]}"
        else:
            reason = "translator free" + (f" (grouped {len(self.pending)} sentences)" if len(self.pending) > 1 else "")
        if reason is None:
            return []
        t = self._release(reason, audio_now_s)
        return [t] if t else []

    def flush(self) -> list[ThoughtTranslation]:
        t = self._release("end of session")
        return [t] if t else []
