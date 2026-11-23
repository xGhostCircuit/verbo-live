"""Adaptive interpretation controller + timing benchmark simulator (step 12).

The simulator tests use a FAKE translator and voice (fixed durations): they check the clock arithmetic only.
"""

from __future__ import annotations

from churchtranslate.contracts import FinalTranscriptSegment, TranscriptWord, TranslationStatus
from churchtranslate.interp.bench import Wait3, simulate, summarize
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.adaptive import AdaptiveGrouper, dependency


def seg(n: int, text: str, start: float, end: float, paragraph: bool = False) -> FinalTranscriptSegment:
    ws = text.split()
    step = (end - start) / len(ws)
    words = [TranscriptWord(text=w, start_s=start + i * step, end_s=start + (i + 1) * step) for i, w in enumerate(ws)]
    return FinalTranscriptSegment(session_id="s", sequence=n, start_s=start, end_s=end, verbatim_text=text,
                                  readable_text=text, words=words, paragraph_start=paragraph, asr_provider="t",
                                  asr_model="t")  # fmt: skip


def test_dependency_cues():
    assert dependency("God so loved the world, and") == ("ends mid-sentence", True)
    assert dependency("He said:") == ("ends mid-sentence", True)
    assert dependency("For God so loved the world") == ("sentence not finished", True)
    assert dependency('He said, "Follow me.') == ("quotation still open", True)
    assert dependency("And what does that mean for us?")[0].startswith("question")  # type: ignore[index]
    assert dependency("This is not an emotional issue.")[0].startswith("negation")  # type: ignore[index]
    assert dependency("It is not this, but that.") is None  # contrast already there
    assert dependency("Amen.") == ("very short sentence", False)
    assert dependency("For God so loved the world that he gave his only begotten Son.") is None


def test_free_translator_gets_a_complete_thought_at_once():
    g = AdaptiveGrouper("s", TranslationSettings(), busy=lambda: False)
    out = g.add(seg(0, "For God so loved the world that he gave his only begotten Son.", 0, 4))
    assert len(out) == 1 and out[0].release["reason"] == "complete thought, translator free"


def test_busy_translator_groups_then_releases_when_free():
    busy = {"v": True}
    g = AdaptiveGrouper("s", TranslationSettings(max_sentences=3), busy=lambda: busy["v"])
    assert g.add(seg(0, "The first sentence is long enough to stand on its own here.", 0, 3)) == []
    assert g.add(seg(1, "And the second sentence also stands on its own very well.", 3, 6)) == []
    assert g.tick(6.5, speech_pending=True) == []  # still busy: keep grouping
    busy["v"] = False
    out = g.tick(6.6, speech_pending=True)
    assert len(out) == 1 and out[0].release["sentences"] == 2 and "grouped 2" in out[0].release["reason"]


def test_full_unit_released_even_while_busy():
    g = AdaptiveGrouper("s", TranslationSettings(max_sentences=2), busy=lambda: True)
    g.add(seg(0, "The first sentence is long enough to stand on its own here.", 0, 3))
    out = g.add(seg(1, "And the second sentence also stands on its own very well.", 3, 6))
    assert len(out) == 1 and "2 sentences" in out[0].release["reason"]


def test_question_waits_for_its_answer_while_the_pastor_keeps_speaking():
    g = AdaptiveGrouper("s", TranslationSettings(), busy=lambda: False)
    assert g.add(seg(0, "And what does that mean for us today?", 0, 2)) == []
    assert g.tick(3.0, speech_pending=True) == []  # answer coming
    out = g.add(seg(1, "It means that God keeps every one of his promises to us.", 2.2, 5))
    assert len(out) == 1 and out[0].en_text.startswith("And what") and out[0].release["sentences"] == 2


def test_soft_hold_is_bounded_and_unfinished_waits_for_a_pause():
    s = TranslationSettings(hold_s=1.5, max_hold_s=8)
    g = AdaptiveGrouper("s", s, busy=lambda: False)
    g.add(seg(0, "This is not an emotional issue.", 0, 2))
    assert g.tick(4.0, speech_pending=True) == []
    out = g.tick(4.6, speech_pending=True)  # > SOFT_HOLD_S after the sentence: never stalls
    assert len(out) == 1 and "negation" in out[0].release["reason"]
    g.add(seg(1, "For God so loved the world", 5, 7))
    assert g.tick(9.0, speech_pending=True) == []  # unfinished, speech continues
    out = g.tick(9.0, speech_pending=False)
    assert len(out) == 1 and out[0].release["reason"].startswith("pause after an unfinished")


def test_nothing_is_lost_or_reordered():
    g = AdaptiveGrouper("s", TranslationSettings(), busy=lambda: False)
    texts = ["Is it true?", "Yes.", "He is risen and he lives today for all of us here.", "Amen."]
    out = []
    for i, t in enumerate(texts):
        out += g.add(seg(i, t, i * 2, i * 2 + 1.5))
        out += g.tick(i * 2 + 1.6, speech_pending=True)
    out += g.flush()
    assert " ".join(t.en_text for t in out) == " ".join(texts)
    assert [t.sequence for t in out] == list(range(len(out)))


def test_wait3_releases_words_three_behind_and_flushes_at_sentence_end():
    w = Wait3("s", hold_s=1.5)
    words = [{"text": t, "start": i, "end": i + 0.5, "at": i + 1} for i, t in enumerate(
        ["For", "God", "so", "loved", "the", "world", "that", "he", "gave"])]  # fmt: skip
    out = [u for x in words for u in w.word(x, x["at"])]
    assert [u.en_text for u in out] == ["For God so", "loved the world"]
    out = w.word({"text": "Son.", "start": 9, "end": 9.5, "at": 10}, 10)
    assert out[0].en_text == "that he gave Son." and out[0].release["reason"] == "sentence end"


async def test_simulator_clock_with_fake_translator_and_voice():
    trace = {"audio_s": 10.0, "steps": [[1.0, True], [6.0, False], [9.0, False]], "words": [], "segments": [
        {"at": 2.0, "segment": seg(0, "For God so loved the world that he gave his only Son.", 0, 2)
         .model_dump(mode="json")},
        {"at": 4.0, "segment": seg(1, "And whoever believes in him shall not perish but live.", 2, 4)
         .model_dump(mode="json")}]}  # fmt: skip

    async def translate(u):  # FAKE: 3 s per unit
        u.ru_text, u.status = "Русский текст.", TranslationStatus.TRANSLATED
        return 3.0

    async def speak(_ru, _rate):  # FAKE: 0.5 s to synthesize, 2 s of audio
        return 0.5, 2.0

    rows = await simulate("sentence", trace, translate, speak)
    assert [r["translate_start"] for r in rows] == [2.0, 5.0]  # second waits for the translator
    assert [r["play_start"] for r in rows] == [5.5, 8.5]
    s = summarize(rows, trace, {0: [2.0], 1: [4.0]})
    assert s["units"] == 2 and s["word_lag_s"]["p50"] == 3.5
    rows = await simulate("adaptive", trace, translate, speak)
    assert len(rows) == 2 and rows[0]["translate_start"] == 2.0


async def test_translation_service_busy_signal_and_default_policy():
    from churchtranslate.translation.service import TranslationService  # noqa: PLC0415

    assert TranslationSettings().timing == "adaptive"

    async def emit(_t):
        return None

    svc = TranslationService(object(), TranslationSettings(), emit)  # type: ignore[arg-type]
    assert not svc.busy
    svc._waiting = 1  # noqa: SLF001
    assert svc.busy
