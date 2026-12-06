"""Rolling-window streaming transcription and sentence-level source finalization."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from churchtranslate.asr.base import ASR_SAMPLE_RATE, AsrProvider, RecognizedWord
from churchtranslate.asr.stabilizer import HypothesisStabilizer, TimedWord, norm
from churchtranslate.contracts import FinalTranscriptSegment, TranscriptDelta, TranscriptWord
from churchtranslate.settings.schema import AsrSettings

log = logging.getLogger(__name__)

_ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "rev.", "ch.", "v.", "vv."}
# Russian: т.е. (that is), т.к. (because), гл. (chapter), ст. (verse), см. (see), св. (saint), ап. (apostle)
_ABBREVIATIONS_RU = {"т.", "т.е.", "т.к.", "т.н.", "гл.", "ст.", "см.", "св.", "ап.", "прор."}
_SENTENCE_END = re.compile(r"[.?!…][\"'”’)\]]*$")
_SENTENCE_END_RU = re.compile(r"[.?!…][\"'”’»)\]]*$")  # Russian quotes close with »


def ends_sentence(text: str, language: str = "en") -> bool:
    if language == "ru":
        return bool(_SENTENCE_END_RU.search(text)) and text.lower() not in _ABBREVIATIONS_RU
    return bool(_SENTENCE_END.search(text)) and text.lower() not in _ABBREVIATIONS


def continues(word: str) -> bool:
    """A word that cannot start a sentence: it begins with a lowercase letter (English or Russian)."""
    w = word.strip().lstrip("\"'“‘«(—-")
    return bool(w) and w[0].isalpha() and w[0].islower()


# Russian → English (owner 2026-11-18): a sentence ends at the next capitalized word, or after this much silence. With
# 0.8 s, a short breath after a Whisper period cut sentences («…находится в рабстве. | собственных похотей.»); Whisper's
# word times show ~0 s there either way, so only waiting for the next word tells a breath from a real end.
RU_CONFIRM_PAUSE_S = 2.0
# English → Russian (owner 2026-11-19: "EN→RU whole sentences"): the same wait for the next committed word; with no
# next word, this much silence ends the sentence (English pauses are shorter than this pastor's Russian ones).
EN_CONFIRM_PAUSE_S = 1.5
# Russian → English (owner 2026-11-18): whole sentences, except one still going after this long, which ends a part at
# its next comma (this pastor: 3 sentences of 20-33 s in 8 min left the English silent up to 17 s).
# Owner 2026-11-19 (review: "speak long sentences in parts"): 20 s → 12 s; live 2026-11-18 long sentences waited ~21 s.
RU_LONG_SENTENCE_S = 12.0
CLAUSE_MIN_WORDS = 6  # a part shorter than this is not worth its own translation
# …and when Whisper writes no commas (owner 2026-11-18, YouTube ru-sermon-A: 16 blocks of 25-62 s without one sentence
# end; its word times show no breaths there), the part ends before the next word that starts a clause. Measured on
# that sermon (replayed): pieces over 25 s 16 → 7, longest 62 s → 38 s.
CLAUSE_STARTERS_RU = frozenset({
    "и", "а", "но", "однако", "поэтому", "потому", "тогда", "когда", "если", "друзья", "вот", "то",
    "мы", "он", "она", "я", "ты", "вы", "они",
})  # fmt: skip
# never right after one of these («что ‖ он», «и ‖ мы»): the part would end on a word that needs the next one
_NO_PART_AFTER_RU = frozenset({
    "и", "а", "но", "или", "что", "чтобы", "как", "если", "когда", "потому", "так", "не", "ни", "в", "во", "на",
    "с", "со", "к", "по", "о", "от", "из", "у", "за", "для", "до", "при", "про", "над", "под", "это", "то", "же",
    "ли", "бы", "который", "которые", "где", "ибо", "чем", "было", "был", "была", "были", "есть",
})  # fmt: skip


class Segmenter:
    """Groups committed words into finalized English source segments (≈ one sentence).

    This is source finalization, not thought segmentation: the Phase-4
    interpretation controller groups these into translation units.
    """

    def __init__(
        self,
        session_id: str,
        settings: AsrSettings,
        provider_name: str,
        model_name: str,
        max_words: int = 80,
        start_sequence: int = 0,
    ) -> None:
        self.session_id = session_id
        self.s = settings
        self.provider_name = provider_name
        self.model_name = model_name
        self.max_words = max_words
        self.sequence = start_sequence
        self.current: list[TimedWord] = []
        self.last_end: float | None = None

    def _word(self, w: TimedWord) -> TranscriptWord:
        low = w.probability is not None and w.probability < self.s.low_confidence_threshold
        return TranscriptWord(text=w.text, start_s=round(w.start, 3), end_s=round(w.end, 3),
                              probability=w.probability, low_confidence=low)  # fmt: skip

    def _finalize(self, audio_now_s: float) -> FinalTranscriptSegment:
        words = [self._word(w) for w in self.current]
        text = " ".join(w.text for w in words)
        para = self.last_end is None or (words[0].start_s - self.last_end) >= self.s.paragraph_pause_s
        seg = FinalTranscriptSegment(
            session_id=self.session_id,
            sequence=self.sequence,
            start_s=words[0].start_s,
            end_s=words[-1].end_s,
            verbatim_text=text,
            readable_text=text,
            paragraph_start=para,
            words=words,
            low_confidence_words=sum(w.low_confidence for w in words),
            asr_provider=self.provider_name,
            asr_model=self.model_name,
            latency_ms={"asr_commit_lag": round(max(0.0, audio_now_s - words[-1].end_s) * 1000, 1)},
        )
        self.sequence += 1
        self.last_end = words[-1].end_s
        self.current = []
        return seg

    def _waits_for_next_word(self) -> bool:
        """Russian → English: a sentence end is confirmed by the next COMMITTED word, never by the provisional one
        (owner 2026-11-18: "it needs to translate full sentences"). Whisper writes "." or "…" where the pastor only
        pauses mid-sentence («чтобы мы были готовы… встретить… нечестивого лжеучителя»: «встретить…» was spoken
        alone as "to meet…"), and its provisional next word is often still capitalized, turning lowercase one pass
        later. Costs ~1 s per sentence; a real pause (finalize_pause_s) still ends it. English → Russian: the same
        since 2026-11-19 (owner), unless `whole_sentences_en` is off."""
        return self.s.language == "ru" or bool(getattr(self.s, "whole_sentences_en", False))

    def _long_sentence_part_done(self) -> bool:
        """Russian → English: a sentence still going after RU_LONG_SENTENCE_S ends a part at a comma (; :), so the
        English voice is not silent until the pastor finishes it. Committed words only; nothing cut or predicted. The
        grouper keeps the part waiting when it cannot stand alone (open «quotation», «не …» before «а …»)."""
        if self.s.language != "ru" or len(self.current) < CLAUSE_MIN_WORDS:
            return False
        return self.current[-1].text.rstrip()[-1:] in ",;:" and (
            self.current[-1].end - self.current[0].start >= RU_LONG_SENTENCE_S
        )

    def _long_sentence_part_before(self, w: TimedWord) -> bool:
        """Russian → English, no comma for 20 s: end the part before `w` when `w` starts a clause («… ‖ и дальше мы
        видим слова», «… ‖ когда не так посмотрел»). Nothing is cut or reworded: `w` begins the next part."""
        if self.s.language != "ru" or len(self.current) < CLAUSE_MIN_WORDS:
            return False
        if self.current[-1].end - self.current[0].start < RU_LONG_SENTENCE_S:
            return False
        if re.sub(r"[^\w-]", "", self.current[-1].text.lower()) in _NO_PART_AFTER_RU:
            return False
        return re.sub(r"[^\w-]", "", w.text.lower()) in CLAUSE_STARTERS_RU

    def add(
        self, words: list[TimedWord], audio_now_s: float, has_provisional: bool, next_text: str | None = None
    ) -> list[FinalTranscriptSegment]:
        """`next_text`: the first provisional (not yet committed) word, used to see whether a sentence goes on.

        Whisper often writes a period or question mark mid-sentence and continues in lowercase ("a very large
        thing. in our lives that takes up…", "my Lord Jesus Christ? and this activity?"): 20 of 268 recorded
        segments, 2026-11-17), which split one sentence into two translations. A sentence end followed by a
        lowercase word (committed, or the first provisional one) is held instead; otherwise it is finalized at
        once, so no added delay. Measured limit: when the period is committed, Whisper's next provisional word is
        usually still capitalized and turns lowercase one pass later, so this catches only a few cases
        (en_5min: 9 -> 8). Russian → English waits for the next committed word (owner 2026-11-18, ~1 s).
        """
        out = []
        for i, w in enumerate(words):
            if self.current and ends_sentence(self.current[-1].text, self.s.language) and not continues(w.text):
                out.append(self._finalize(audio_now_s))  # a held sentence end: the next word starts a new sentence
            elif self._long_sentence_part_before(w):
                out.append(self._finalize(audio_now_s))
            self.current.append(w)
            if len(self.current) >= self.max_words or self._long_sentence_part_done():
                out.append(self._finalize(audio_now_s))
            elif ends_sentence(w.text, self.s.language):
                nxt = words[i + 1].text if i + 1 < len(words) else next_text
                if self._waits_for_next_word() and i + 1 >= len(words):
                    continue  # the next committed word (or a real pause) decides
                if not (nxt and continues(nxt)):
                    out.append(self._finalize(audio_now_s))
        pause = self.s.finalize_pause_s
        if self._waits_for_next_word():
            pause = RU_CONFIRM_PAUSE_S if self.s.language == "ru" else EN_CONFIRM_PAUSE_S
        if (
            self.current
            and not has_provisional
            and audio_now_s - self.current[-1].end >= max(pause, self.s.finalize_pause_s)
        ):
            out.append(self._finalize(audio_now_s))
        return out

    def flush(self, audio_now_s: float) -> list[FinalTranscriptSegment]:
        return [self._finalize(audio_now_s)] if self.current else []


LOOP_RUN = 5  # the same word this many times in a row is a Whisper loop, not speech («свят, свят, свят» is 3)
LOOP_RETRIES = 3  # passes ignored in a row before only the looped run is removed (the buffer must not grow forever)


def loop_runs(words: list[RecognizedWord]) -> list[tuple[int, int]]:
    """(start, end) index ranges where a unit of 1-3 words repeats LOOP_RUN+ times in a row
    («Исход, Исход, …» and «Исход, Второзаконие, Исход, Второзаконие, …», both seen on the Russian sermon)."""
    t = [norm(w.text) for w in words]
    runs, i = [], 0
    while i < len(t):
        best: tuple[int, int] | None = None
        for n in (1, 2, 3):
            k = 1
            while i + (k + 1) * n <= len(t) and t[i + k * n : i + (k + 1) * n] == t[i : i + n]:
                k += 1
            if k >= LOOP_RUN and (best is None or k * n > best[1] - best[0]):
                best = (i, i + k * n)
        if best:
            runs.append(best)
            i = best[1]
        else:
            i += 1
    return runs


# English (live 2026-12-06): during communion music the local hearing wrote a lone "Amen." / "Thank you." every few
# seconds, 7-13 s after anyone spoke (×19 in one service). Every real one that day came right after the pastor's own
# words ("…in Christ's name we pray. Amen." 0.2-0.5 s later). A pass with nothing but these words, longer than this
# after the last word heard, is not the pastor's speech. Held back where words are handed on (screen, translation,
# phones); the recognizer's own context is left as it was (filtering inside the pass changed it, and on replay of the
# 2026-12-06 communion music the recognizer then looped more: ×52 instead of ×15).
# Live 2026-12-06: on a song the local hearing wrote "Holy. You will always be." ×190 and in a prayer "and your son was
# just" ×15. Every copy was stamped at (almost) the same moment: 60 words at 128.9 s, 20+ words within 0.7 s. Nobody
# speaks or sings that fast (real speech: 2-5 words/s). A word is held back when PILE_WORDS words already start
# within PILE_S before it AND it repeats one of the last words shown. The first words of a pile are still shown.
PILE_WORDS, PILE_S, PILE_RECENT = 10, 1.0, 30


def piled_repeats(words: list[TimedWord], before: list[TimedWord]) -> set[int]:
    """Indices of `words` that are stacked copies (see PILE_WORDS). `before`: words handed on just before."""
    out: set[int] = set()
    history = list(before)
    for k, w in enumerate(words):
        near = sum(1 for h in history[-PILE_WORDS * 3 :] if w.start - PILE_S <= h.start <= w.start + 0.01)
        recent = {norm(h.text) for h in history[-PILE_RECENT:]}
        if near >= PILE_WORDS and norm(w.text) in recent:
            out.add(k)
        history.append(w)
    return out


COURTESY_EN = frozenset({"amen", "thank", "you", "thanks"})
COURTESY_GAP_S = 1.5


def lone_courtesy(words: list[TimedWord], last_end: float | None, next_start: float | None) -> bool:
    """Newly committed words that are only "Amen." / "Thank you.", with no speech just before or right after them
    (English). Times are absolute (audio seconds)."""
    if not words or len(words) > 4 or any(norm(w.text) not in COURTESY_EN for w in words):
        return False
    if next_start is not None and next_start - words[-1].end <= COURTESY_GAP_S:
        return False  # "Thank you … for coming": the sentence goes on
    return last_end is None or words[0].start - last_end > COURTESY_GAP_S


# Captions Whisper learned from Russian videos and writes on silence, music or a cut word — never a sermon sentence.
# Removed only when the WHOLE sentence is one of these (start of a pass or after .?!…), counted and logged.
INVENTED_RU = (("продолжение", "следует"), ("спасибо", "за", "просмотр"), ("подписывайтесь", "на", "канал"),
               ("субтитры",), ("редактор", "субтитров"), ("корректор",))  # fmt: skip
_SENT_END = re.compile(r"[.?!…]$")


def invented_sentences(words: list[RecognizedWord]) -> set[int]:
    """Indices of words that form a known Whisper caption sentence («Продолжение следует...», «Субтитры сделал …»).
    "Subtitles"/"editor" sentences are removed to their end (the name after them varies)."""
    t = [norm(w.text) for w in words]
    drop: set[int] = set()
    i = 0
    while i < len(t):
        if i == 0 or _SENT_END.search(words[i - 1].text.strip()):
            end = i
            while end < len(t) - 1 and not _SENT_END.search(words[end].text.strip()):
                end += 1
            sentence = tuple(t[i : end + 1])
            for phrase in INVENTED_RU:
                whole = sentence == phrase
                caption = len(phrase) <= 2 and phrase[0] in ("субтитры", "редактор", "корректор")
                if whole or (caption and sentence[: len(phrase)] == phrase and len(sentence) <= 8):
                    drop.update(range(i, end + 1))
                    break
            else:
                # «Добавил субтитры» / «Субтитры создавал …» (live 2026-11-18): a short sentence about subtitles
                if len(sentence) <= 6 and any(w.startswith("субтитр") for w in sentence):
                    drop.update(range(i, end + 1))
            i = end + 1
        else:
            i += 1
    return drop


@dataclass
class TranscriberStats:
    passes: int = 0
    skipped_silent: int = 0
    last_inference_ms: float = 0.0
    avg_inference_ms: float = 0.0
    buffer_s: float = 0.0
    unrecognized_trimmed_s: float = 0.0  # audio trimmed with no recognizable words (music/noise)
    forced_commits: int = 0  # words committed by the stall guard rather than by agreement
    loops_rejected: int = 0  # passes ignored because Whisper looped («Исход, Исход, …», "Amen. Amen."); both languages
    captions_removed: int = 0  # invented captions removed («Продолжение следует...»; English lone "Amen." on music)

    def record(self, ms: float) -> None:
        self.passes += 1
        self.last_inference_ms = ms
        self.avg_inference_ms += (ms - self.avg_inference_ms) / self.passes


DeltaCb = Callable[[TranscriptDelta], Awaitable[None]]
SegmentCb = Callable[[FinalTranscriptSegment], Awaitable[None]]


class StreamingTranscriber:
    def __init__(
        self,
        provider: AsrProvider,
        settings: AsrSettings,
        session_id: str,
        speech_gate_dbfs: float,
        on_delta: DeltaCb,
        on_segment: SegmentCb,
        executor: ThreadPoolExecutor,
    ) -> None:
        self.provider = provider
        self.s = settings
        self.session_id = session_id
        self.gate = speech_gate_dbfs
        self.on_delta = on_delta
        self.on_segment = on_segment
        self.executor = executor
        # Whisper can rewrite the last committed words one pass later; without this the whole re-heard passage was
        # committed twice (Russian RE1; English: 4 sentences repeated in a full-sermon soak, 2026-11-13)
        self.stab = HypothesisStabilizer(revised_tail_words=4)
        self.segmenter = Segmenter(session_id, settings, provider.name, provider.model)
        self.stats = TranscriberStats()
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_offset_s = 0.0
        self.received_s = 0.0
        self._last_pass_at_s = 0.0
        self._loop_streak = 0
        self._last_commit_end: float | None = None  # end of the last committed word (lone "Amen." check)
        self._handed: list[TimedWord] = []  # last committed words (stacked-loop check), held-back ones included

    # ---------------------------------------------------------------- feeding
    def feed(self, mono16k: np.ndarray) -> None:
        self._buf = np.concatenate([self._buf, mono16k])
        self.received_s += len(mono16k) / ASR_SAMPLE_RATE

    def due(self) -> bool:
        return self.received_s - self._last_pass_at_s >= self.s.step_s

    # ---------------------------------------------------------------- helpers
    def _has_speech(self, from_s: float) -> bool:
        start = max(0, int((from_s - self._buf_offset_s) * ASR_SAMPLE_RATE))
        x = self._buf[start:]
        if len(x) < 1600:
            return False
        frames = x[: len(x) // 1600 * 1600].reshape(-1, 1600)
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        return bool(20 * np.log10(max(float(rms.max()), 1e-9)) > self.gate)

    def _thanks_on_silence(self, words: list[RecognizedWord], offset: float) -> bool:
        if len(words) != 1 or norm(words[0].text) != "спасибо":
            return False
        w = words[0]
        a = max(0, int((w.start + offset - self._buf_offset_s) * ASR_SAMPLE_RATE))
        b = max(a, int((w.end + offset - self._buf_offset_s) * ASR_SAMPLE_RATE))
        x = self._buf[a:b]
        if len(x) < 1600:
            return True  # no audio at all where the word was "heard"
        frames = x[: len(x) // 1600 * 1600].reshape(-1, 1600)
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        return bool(20 * np.log10(max(float(rms.max()), 1e-9)) <= self.gate)

    def _prompt(self) -> str:
        # Only text whose audio has scrolled OUT of the window. Prompting with words
        # still inside the window makes Whisper skip them (verified omission bug).
        before = [w for w in self.stab.committed if w.end <= self._buf_offset_s][-40:]
        # A run the recognizer already looped on ("Amen. Amen. …") is not context: prompting with it made Whisper
        # write it again on music, pass after pass (live 2026-12-06). One copy is kept.
        for a, b in reversed(loop_runs([RecognizedWord(w.text, w.start, w.end, None) for w in before])):
            unit = next(n for n in (1, 2, 3) if (b - a) % n == 0 and all(
                norm(before[a + k].text) == norm(before[a + k % n].text) for k in range(b - a)))  # fmt: skip
            del before[a + unit : b]
        before = [w.text for w in before]
        return f"{self.s.prompt_for_language()} {' '.join(before)}".strip()[-900:]

    def _cut(self, t: float) -> None:
        t = max(t, self._buf_offset_s)
        n = int((t - self._buf_offset_s) * ASR_SAMPLE_RATE)
        self._buf = self._buf[n:]
        self._buf_offset_s += n / ASR_SAMPLE_RATE

    def _trim(self) -> list[TimedWord]:
        """Keep the window bounded; every trim must make progress.

        Normal case: cut at the last committed sentence end (or committed word)
        that lies meaningfully inside the window. If agreement has stalled
        (verified on a real sermon: the window grew to 90 s), force-commit the
        older provisional words. They were heard on many passes, so they are
        real recognized speech; nothing is invented or discarded.
        """
        forced: list[TimedWord] = []
        buf_len = len(self._buf) / ASR_SAMPLE_RATE
        if buf_len <= self.s.max_window_s:
            return forced
        min_cut = self._buf_offset_s + 1.0  # a cut must advance the window
        in_window = [w for w in self.stab.committed if w.end > min_cut]
        sentence_ends = [w.end for w in in_window if ends_sentence(w.text, self.s.language)]
        cut = sentence_ends[-1] if sentence_ends else (in_window[-1].end if in_window else None)
        if cut is None and buf_len > self.s.max_window_s + self.s.stall_grace_s:
            limit = self._buf_offset_s + buf_len - self.s.max_window_s / 2
            forced = self.stab.commit_before(limit)
            self.stats.forced_commits += len(forced)
            if forced:
                cut = forced[-1].end
            else:
                self.stats.unrecognized_trimmed_s += limit - self._buf_offset_s
                cut = limit
        if cut is not None:
            self._cut(cut)
        return forced

    async def _emit(self, newly: list[TimedWord], final: bool = False) -> None:
        provisional = [] if final else self.stab.provisional
        if newly:
            piled = piled_repeats(newly, self._handed)
            self._handed = (self._handed + newly)[-PILE_WORDS * 3 :]
            if piled:
                log.info("Recognizer stacked %d repeated words at %.1f s (a loop); not shown", len(piled),
                         newly[min(piled)].start)  # fmt: skip
                self.stats.loops_rejected += 1
                newly = [w for k, w in enumerate(newly) if k not in piled]
        if newly:
            last_end, self._last_commit_end = self._last_commit_end, newly[-1].end
            if self.s.language == "en" and lone_courtesy(newly, last_end,
                                                         provisional[0].start if provisional else None):  # fmt: skip
                log.info("Recognizer wrote a lone %r with no speech before it (music or silence); not shown",
                         " ".join(w.text for w in newly))  # fmt: skip
                self.stats.captions_removed += 1
                newly = []
        if newly or not final:
            await self.on_delta(
                TranscriptDelta(
                    session_id=self.session_id,
                    committed=[self.segmenter._word(w) for w in newly],  # noqa: SLF001
                    provisional=[self.segmenter._word(w) for w in provisional],  # noqa: SLF001
                )
            )
        segs = self.segmenter.add(newly, self.received_s, has_provisional=bool(provisional),
                                  next_text=provisional[0].text if provisional else None)  # fmt: skip
        if final:
            segs += self.segmenter.flush(self.received_s)
        for seg in segs:
            await self.on_segment(seg)

    # ---------------------------------------------------------------- main step
    async def step(self) -> None:
        self._last_pass_at_s = self.received_s
        if not self._has_speech(self.stab.last_committed_end):
            self.stats.skipped_silent += 1
            if not self.stab.provisional:
                # Drop silent audio but keep 1 s of lead-in for the next utterance.
                self._cut(self._buf_offset_s + len(self._buf) / ASR_SAMPLE_RATE - 1.0)
            await self._emit([])
            return
        audio = self._buf.copy()
        offset = self._buf_offset_s
        t0 = time.perf_counter()
        words = await asyncio.get_running_loop().run_in_executor(
            self.executor, self.provider.transcribe, audio, self._prompt()
        )
        self.stats.record((time.perf_counter() - t0) * 1000)
        # Loop guard for both languages (English since live 2026-12-06: over instrumental music the local hearing
        # wrote "Thank you." ×463 and "Amen." ×564, zero-length, and phones heard «Спасибо. Спасибо. Спасибо.»)
        runs = loop_runs(words)
        if runs and self._loop_streak < LOOP_RETRIES:
            # Ignore the whole pass and keep the audio: the next pass, with more audio, re-recognizes it.
            # Never trim here — a looped window would otherwise look like "no words" and be cut (speech lost).
            self._loop_streak += 1
            self.stats.loops_rejected += 1
            log.info("Recognizer looped (%s ×%d); pass ignored", words[runs[0][0]].text, runs[0][1] - runs[0][0])
            await self._emit([])
            return
        if runs:  # still looping: drop only the repeated words, keep the rest of the pass
            drop = {k for a, b in runs for k in range(a, b)}
            words = [w for k, w in enumerate(words) if k not in drop]
            self.stats.loops_rejected += 1
        self._loop_streak = 0
        if self.s.language != "en":  # Russian-only caption filters (English path unchanged here)
            invented = invented_sentences(words)
            if invented:  # «Продолжение следует...» on a cut word/silence: not the pastor's speech
                log.info("Recognizer wrote a video caption (%s); removed",
                         " ".join(words[k].text for k in sorted(invented)))  # fmt: skip
                self.stats.captions_removed += 1
                words = [w for k, w in enumerate(words) if k not in invented]
            if self._thanks_on_silence(words, offset):
                # A lone «Спасибо.» with no voice under it: Whisper's caption on silence (live 2026-11-18, ×5 before
                # the service and after it). A «Спасибо» the pastor really says has his voice under it and stays.
                log.info("Recognizer wrote «Спасибо.» on silence; removed")
                self.stats.captions_removed += 1
                words = []
        newly = self.stab.insert(words, offset)
        newly += self._trim()
        self.stats.buffer_s = len(self._buf) / ASR_SAMPLE_RATE
        await self._emit(newly)

    async def finish(self) -> None:
        """End of stream: one last pass, then commit whatever was heard."""
        if self._has_speech(self.stab.last_committed_end):
            await self.step()
        await self._emit(self.stab.flush(), final=True)
