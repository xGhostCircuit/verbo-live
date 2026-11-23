"""Adaptive timing for Russian → English (P12 step RE8): WHEN finalized Russian goes to the translator.

Same controller as English → Russian (adaptive.py, unchanged): release a complete thought at once when the translator
is free, keep grouping while it (or the English voice) is busy, and hold briefly when the meaning is clearly not
finished. What differs is Russian grammar:
- a sentence cut off after a conjunction, preposition or relative pronoun («и», «но», «потому что», «который», «в»);
- an open «ёлочки» quotation (the pastor reads Scripture inside «…»);
- «не …» / «нет …» before the contrast that usually follows («не по делам, а по благодати»): English needs both halves
  to place "not … but …" correctly;
- a question whose answer follows (rhetorical questions are frequent in Russian sermons);
- English word order: a Russian sentence can put the verb last («Христос за нас умер»), so a sentence is only released
  when it is complete — never word by word.
Never truncates and never predicts content; every release records its reason.
"""

from __future__ import annotations

import logging
import re

from churchtranslate.contracts import FinalTranscriptSegment, ThoughtTranslation
from churchtranslate.translation.adaptive import SHORT_WORDS, AdaptiveGrouper

_END_RU = re.compile(r"[.?!…][\"'”’»)\]]*$")
_CONNECTOR_END_RU = {
    "и", "а", "но", "или", "либо", "да", "что", "чтобы", "потому", "поэтому", "так", "как", "если", "когда", "пока",
    "хотя", "чем", "ибо", "который", "которая", "которое", "которые", "которого", "которой", "которому", "которым",
    "котором", "которых", "чей", "чья", "где", "куда", "откуда", "не", "ни", "в", "во", "на", "с", "со", "к", "ко",
    "по", "о", "об", "от", "из", "у", "за", "для", "до", "без", "через", "при", "про", "над", "под", "перед", "это",
    "то", "же", "ли", "бы",
}  # fmt: skip
_NEGATION_RU = re.compile(r"(?<![\w-])(не|нет|ни|никогда|ничего|никто|ничто|нигде|нельзя)(?![\w-])", re.I)
_CONTRAST_RU = re.compile(r"(?<![\w-])(а|но|однако|только|лишь|кроме|напротив|наоборот)(?![\w-])", re.I)


CLAUSE_MIN_WORDS = 6  # same as asr.streaming.CLAUSE_MIN_WORDS
UNFINISHED_PAUSE_S = 2.0  # same as asr.streaming.RU_CONFIRM_PAUSE_S: a shorter silence is a breath, not an end
FRAGMENT_WORDS = 3  # an unfinished piece this short waits longer for the rest of its sentence
FRAGMENT_PAUSE_S = 6.0


def clause_part_ok(text: str) -> bool:
    """A part of a very long sentence ending at a comma that English can say before the rest is heard: not while a
    «quotation» is open (Scripture stays whole) and not too short. «не просто людей, | но …» may be split: English keeps
    the Russian order ("not simply people, | but …"), and the 33 s sentence of 2026-11-18 was exactly that."""
    part = re.split(r"(?<=[.?!…])\s+", text.strip())[-1]
    if len(part.split()) < CLAUSE_MIN_WORDS:
        return False
    return not (text.count("«") > text.count("»") or text.count("“") > text.count("”") or text.count('"') % 2 == 1)


def dependency_ru(text: str) -> tuple[str, bool] | None:
    """Why this Russian text should not be translated alone yet: (reason, hard) — as adaptive.dependency."""
    t = text.strip()
    if not t:
        return None
    words = t.split()
    last_sentence = re.split(r"(?<=[.?!…])\s+", t)[-1]
    lw = re.sub(r"[^\w-]", "", words[-1].lower()) if words else ""
    if t[-1] in ",:;" and lw not in _CONNECTOR_END_RU and clause_part_ok(t):
        return None  # the first part of a very long sentence (asr Segmenter, RU_LONG_SENTENCE_S): may go alone
    if t[-1] in ",:;—–-" or (not _END_RU.search(t) and lw in _CONNECTOR_END_RU):
        return ("ends mid-sentence", True)
    if not _END_RU.search(t):
        return ("sentence not finished", True)
    if re.search(r"(\.\.\.|…)[\"'”’»)\]]*$", t):
        # Whisper writes "…" where the pastor hesitates mid-sentence; after a ~1 s hesitation the segment is
        # finalized («…куда в конечном итоге могут привести… | греховные желания этого человека», 2026-11-18).
        # While he keeps speaking, wait for the rest (tick: UNFINISHED_MAX_S); a real pause releases it.
        return ("hesitation «…» — the sentence may go on", True)
    if t.count("«") > t.count("»") or t.count("“") > t.count("”") or t.count('"') % 2 == 1:
        return ("quotation still open", True)
    if last_sentence.endswith("?"):
        return ("question — the answer usually follows", False)
    n = len(last_sentence.split())
    if _NEGATION_RU.search(last_sentence) and not _CONTRAST_RU.search(last_sentence) and n <= 14:
        return ("negation — a contrast may follow («не … а …»)", False)
    if n < SHORT_WORDS:
        return ("very short sentence", False)
    return None


LONG_PART_S = 12.0  # same as asr.streaming.RU_LONG_SENTENCE_S (owner 2026-11-19: 20 → 12 s)
UNFINISHED_MAX_S = 30.0  # longest an unfinished Russian sentence waits for its end while the pastor keeps speaking
MAX_BLOCK_S = 45.0  # longest stretch of speech ever held as one block, whatever the reason (72 s live, 2026-11-18)
# A sentence identical to the previous one in less audio than anyone can say it is the recognizer writing the same
# words twice (live 2026-11-18: «Бог есть любовь…» 10 words ×3 within 0.9 s; «Приветствую всех» again in 0.1 s).
# The pastor's own repeats («Он умирает за своё дитя» ×2) take real time and are kept.
MIN_S_PER_WORD = 0.15

log = logging.getLogger(__name__)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower().replace("ё", "е")).split())


def recognizer_repeat(prev: FinalTranscriptSegment | None, seg: FinalTranscriptSegment) -> bool:
    """`seg` repeats `prev` word for word in too little audio to have been spoken again."""
    if prev is None or _norm(seg.effective_text) != _norm(prev.effective_text) or not _norm(seg.effective_text):
        return False
    return seg.end_s - seg.start_s < MIN_S_PER_WORD * len(_norm(seg.effective_text).split())


class RuAdaptiveGrouper(AdaptiveGrouper):
    """AdaptiveGrouper with Russian dependency rules; thoughts carry their languages (ru → en)."""

    policy = "adaptive-ru"
    _last_seg: FinalTranscriptSegment | None = None

    def add(self, seg: FinalTranscriptSegment) -> list[ThoughtTranslation]:
        """Owner 2026-11-19 (review item D): a recognizer-made repeat is spoken once. The Russian stays in the
        transcript; only the second translation/voice is skipped, and the log says so."""
        if recognizer_repeat(self._last_seg, seg):
            log.info("Recognizer repeat not translated again: %r (%.1f-%.1f s)", seg.effective_text, seg.start_s,
                     seg.end_s)  # fmt: skip
            return []
        self._last_seg = seg
        return super().add(seg)

    def _span_s(self) -> float:
        return self.pending[-1].end_s - self.pending[0].start_s if self.pending else 0.0

    def _dependency(self) -> tuple[str, bool] | None:
        dep = dependency_ru(self.text)
        if dep is not None and dep[1] and self._long_part_ready():
            return None  # a part of a very long sentence (asr Segmenter, RU_LONG_SENTENCE_S): it may go alone
        if dep is not None and dep[0] == "quotation still open" and self._span_s() >= LONG_PART_S:
            # Live 2026-11-18 (Revelation 20:11-14): Whisper opened « and never closed it → 14 finished sentences,
            # 72 s, held as ONE block = over a minute of silence. A quotation holds only up to LONG_PART_S; the text
            # already ends a sentence here (the end checks come first in dependency_ru).
            return None
        return dep

    def _long_part_ready(self) -> bool:
        """20 s or more of unfinished Russian waiting: send it as a part (owner 2026-11-18, «split long blocks»;
        live: 25-62 s blocks without punctuation waited for their end, then up to 30 s more — 39 s of silence).
        Not while a «quotation» is open, not in pieces too short to translate, not ending on «и» / «в» / «что»."""
        if not self.pending or self.pending[-1].end_s - self.pending[0].start_s < LONG_PART_S:
            return False
        text = self.text
        lw = re.sub(r"[^\w-]", "", text.split()[-1].lower())
        if lw in _CONNECTOR_END_RU or len(text.split()) < CLAUSE_MIN_WORDS:
            return False
        # Not clause_part_ok: its "last clause ≥ 6 words" held «…смысл жизни. … люди достигают этих целей,» (live
        # 2026-11-18, YouTube ru-sermon-D: 40 s of silence while two finished 22 s parts waited).
        return not (text.count("«") > text.count("»") or text.count("“") > text.count("”") or text.count('"') % 2 == 1)

    def tick(self, audio_now_s: float, speech_pending: bool = False) -> list[ThoughtTranslation]:
        """An UNFINISHED sentence waits for its end while the pastor is still speaking, up to UNFINISHED_MAX_S
        instead of max_hold_s (owner 2026-11-18: «…он описывает не просто людей, которые | духовно слабые…», a 33 s
        sentence, was translated in two halves after the 8 s limit: "a small pause which could lose meaning").
        A real pause (hold_s, no speech) still releases it at once; English → Russian keeps max_hold_s."""
        if self.pending and not speech_pending:
            dep = self._dependency()
            if dep is not None and dep[1]:
                short = len(self.text.split()) <= FRAGMENT_WORDS  # «мы» / «знаем» alone means nothing in English
                if audio_now_s - self.pending[-1].end_s < (FRAGMENT_PAUSE_S if short else UNFINISHED_PAUSE_S):
                    return []  # «мы… знаем… исходя из Библии»: the pastor drew a word out, not the end (2026-11-18)
        if self.pending and speech_pending:
            dep = self._dependency()
            if dep is not None and dep[1]:
                if self._span_s() >= MAX_BLOCK_S:  # new segments keep arriving, so the wait below never runs out
                    t = self._release(f"longest block reached ({MAX_BLOCK_S:g} s, {dep[0]})", audio_now_s)
                    return [t] if t else []
                if audio_now_s - self.pending[-1].end_s < UNFINISHED_MAX_S:
                    return []
                t = self._release(f"longest wait reached ({UNFINISHED_MAX_S:g} s, sentence unfinished)", audio_now_s)
                return [t] if t else []
        return super().tick(audio_now_s, speech_pending)

    def _full(self) -> bool:
        """Grouping limit — but never cut an unfinished sentence (live 2026-11-18: three sentences grouped while the
        translator was busy were sent with the third one half-said). Bounded by tick's UNFINISHED_MAX_S."""
        dep = self._dependency()
        return super()._full() and not (dep is not None and dep[1])

    def _release(self, reason: str, now_s: float | None = None) -> ThoughtTranslation | None:
        t = super()._release(reason, now_s)
        if t is not None:
            t.source_language, t.target_language = "ru", "en"
        return t
