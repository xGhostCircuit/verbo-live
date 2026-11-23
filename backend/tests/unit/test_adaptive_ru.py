"""Adaptive timing for Russian → English (step RE8). Sentences marked "real" are from the recognized Russian sermon
(ru-sermon-T, data/eval/ru_en_re1); the others are made up to cover a rule."""

from __future__ import annotations

import pytest

from churchtranslate.contracts import FinalTranscriptSegment
from churchtranslate.settings.schema import SpeechSettings, TranslationSettings
from churchtranslate.translation.adaptive import AdaptiveGrouper, dependency
from churchtranslate.translation.adaptive_ru import MAX_BLOCK_S, UNFINISHED_MAX_S, RuAdaptiveGrouper, dependency_ru


@pytest.mark.parametrize(
    ("text", "reason", "hard"),
    [
        ("Каждый по-своему является прообразом Христа и Его дел.", None, None),  # real: complete
        ("Потому что Христос умер за нас, и", "ends mid-sentence", True),
        ("Это слово, которое", "ends mid-sentence", True),
        ("Мы спасены по благодати через", "ends mid-sentence", True),
        ("И сказал Господь: «Сие творите в Моё воспоминание.", "quotation still open", True),
        ("Почему вообще прообразы возможны?", "question", False),  # real
        ("Мы спасены не по делам.", "negation", False),  # «… а по благодати» usually follows
        ("Мы спасены не по делам, а по благодати.", None, None),  # contrast already there
        ("Аминь.", "very short", False),
        ("Ну, хорошо, откоснулись с вами прообразов, друзья.", None, None),  # real
    ],
)
def test_russian_rules(text, reason, hard):
    d = dependency_ru(text)
    if reason is None:
        assert d is None
    else:
        assert d is not None and reason in d[0] and d[1] is hard


def test_english_rules_are_unchanged():
    assert dependency("Grace is not something you earn.") == ("negation — a contrast may follow (“not X … but Y”)",
                                                              False)  # fmt: skip
    assert AdaptiveGrouper.policy == "adaptive" and RuAdaptiveGrouper.policy == "adaptive-ru"


def seg(i: int, text: str, start: float) -> FinalTranscriptSegment:
    return FinalTranscriptSegment(session_id="s", sequence=i, start_s=start, end_s=start + 2.5, verbatim_text=text,
                                  readable_text=text, words=[], asr_provider="t", asr_model="t")  # fmt: skip


def test_free_translator_gets_a_complete_thought_at_once_with_languages():
    g = RuAdaptiveGrouper("s", TranslationSettings())
    out = g.add(seg(0, "Каждый по-своему является прообразом Христа и Его дел.", 0))
    assert len(out) == 1 and (out[0].source_language, out[0].target_language) == ("ru", "en")
    assert out[0].release["policy"] == "adaptive-ru"


def test_question_waits_for_its_answer_and_negation_for_its_contrast():
    g = RuAdaptiveGrouper("s", TranslationSettings())
    assert g.add(seg(0, "Почему вообще прообразы возможны?", 0)) == []
    assert g.tick(3.0, speech_pending=True) == []  # pastor still speaking: give the answer a moment
    out = g.add(seg(1, "Потому что Бог действует в истории искупления последовательно.", 3.0))
    assert len(out) == 1 and "Почему" in out[0].en_text and "Потому что" in out[0].en_text

    assert g.add(seg(2, "Мы спасены не по делам.", 6)) == []
    out = g.add(seg(3, "А по благодати через веру.", 8.6))
    assert len(out) == 1 and out[0].en_text == "Мы спасены не по делам. А по благодати через веру."


def test_unfinished_sentence_waits_but_never_forever():
    s = TranslationSettings()
    g = RuAdaptiveGrouper("s", s)
    assert g.add(seg(0, "Потому что Христос умер за нас, и", 0)) == []
    assert g.tick(2.5 + s.hold_s + 0.1, speech_pending=True) == []  # still speaking
    # owner 2026-11-18: while the pastor keeps speaking, an unfinished sentence waits for its end (not max_hold_s)
    assert g.tick(2.5 + s.max_hold_s + 0.1, speech_pending=True) == []
    out = g.tick(2.5 + UNFINISHED_MAX_S + 0.1, speech_pending=True)
    assert len(out) == 1 and "longest wait" in out[0].release["reason"]  # nothing is ever dropped


def test_busy_translator_or_voice_groups_sentences():
    busy = {"v": True}
    g = RuAdaptiveGrouper("s", TranslationSettings(max_sentences=3), busy=lambda: busy["v"])
    assert g.add(seg(0, "Первое – это Адам, это Исход и Давид.", 0)) == []  # real
    assert g.add(seg(1, "Каждый по-своему является прообразом Христа и Его дел.", 3)) == []  # real
    busy["v"] = False
    out = g.tick(6.0)
    assert len(out) == 1 and out[0].release["sentences"] == 2


def test_english_voice_speed_is_its_own_setting():
    s = SpeechSettings()
    assert (s.rate, s.english_rate) == (1.0, 1.1)  # Russian voice speed unchanged


# Real segments of the live sermon 2026-11-18 (ses_35a89ab1d4ef42ba, Revelation 20:11-14): Whisper opened « and never
# closed it, so all 14 sentences (72 s) were held as ONE block — over a minute of silence for the listeners.
OPEN_QUOTE_LIVE = [
    (1394.1, 1402.9, "«Сидящий на нем от лица которого бежало небо и земля, и не нашлось им места, "
                     "Друзья, кто эти люди?"),
    (1403.0, 1407.7, "Это те люди, которые никогда не признали библейского Евангелия."),
    (1408.5, 1420.6, "И здесь написана такая форма предложения, что они до конца своего существования здесь на земле "
                     "сопротивлялись Богу, своей какой -то иллюзорной истиной."),
    (1420.8, 1426.9, "И до самого конца они убегали, но здесь написано, не нашлось им места от Него."),
    (1427.2, 1429.8, "Придет момент, где Бог будет судить."),
    (1430.0, 1431.3, "Это плохая весть."),
    (1432.5, 1434.0, "12 стих."),
    (1435.2, 1439.2, "И увидел я мертвых и малых, и великих, стоящих пред Богом."),
    (1439.5, 1444.5, "И книги раскрыты были, и иная книга раскрыта, которая есть книга жизни."),
    (1444.7, 1450.0, "И судимы были мертвые по написанному в книгах сообразно с делами своими."),
    (1451.0, 1455.5, "Тогда... отдало море мертвых бывших в нем."),
    (1455.8, 1459.4, "И смерть, и ад отдали мертвых, которые были в них."),
    (1459.6, 1462.7, "И судим был каждый по делам своим."),
    (1463.6, 1466.4, "И смерть, и ад повреждены."),
]  # fmt: skip


def _replay(segments, busy=lambda: False):
    g = RuAdaptiveGrouper("s", TranslationSettings(), busy=busy)
    out = []
    for i, (start, end, text) in enumerate(segments):
        s = FinalTranscriptSegment(session_id="s", sequence=i, start_s=start, end_s=end, verbatim_text=text,
                                   readable_text=text, words=[], asr_provider="t", asr_model="t")  # fmt: skip
        out += g.add(s)
        out += g.tick(end + 0.3, speech_pending=True)  # the pastor keeps reading
    out += g.tick(segments[-1][1] + 60, speech_pending=False)
    return out


def test_an_unclosed_quotation_never_holds_a_whole_passage():
    out = _replay(OPEN_QUOTE_LIVE)
    assert len(out) >= 2
    assert max(t.end_s - t.start_s for t in out) <= 40  # was one 72 s block
    joined = " ".join(t.en_text for t in out)
    assert all(text in joined for _, _, text in OPEN_QUOTE_LIVE)  # nothing dropped, nothing reordered
    assert out[0].end_s <= 1421  # the first part goes once 20 s are reached at a sentence end


def test_a_short_quotation_still_waits_for_its_end():
    out = _replay([(0.0, 4.0, "И сказал Господь: «Сие творите в Моё воспоминание."),
                   (4.2, 7.0, "Это заповедь для нас.»")])  # fmt: skip
    assert len(out) == 1 and "воспоминание." in out[0].en_text and "заповедь" in out[0].en_text


def test_no_block_ever_grows_past_the_cap_even_while_busy():
    busy = {"v": True}
    segs = [(i * 5.0, i * 5.0 + 4.8, f"«Стих номер {i} читается дальше и дальше без конца.") for i in range(20)]
    out = _replay(segs, busy=lambda: busy["v"])
    assert out and max(t.end_s - t.start_s for t in out) <= MAX_BLOCK_S + 5


def ru_seg(i: int, text: str, start: float, end: float) -> FinalTranscriptSegment:
    return seg(i, text, start).model_copy(update={"end_s": end})


def test_a_recognizer_repeat_is_spoken_once_but_the_pastors_own_repeat_twice():
    """Owner 2026-11-19 (item D). Live 2026-11-18: «Бог есть любовь и какое-то время. Бог есть любовь» 207.7-217.0 s,
    then the same words at 217.0-217.9 s and 217.9-217.9 s (impossible to say in that time)."""
    text = "Бог есть любовь и какое -то время. Бог есть любовь"
    g = RuAdaptiveGrouper("s", TranslationSettings())
    first = g.add(ru_seg(0, text, 207.7, 217.0)) + g.tick(222.0)
    assert g.add(ru_seg(1, text, 217.0, 217.9)) == [] and g.add(ru_seg(2, text, 217.9, 217.9)) == []
    assert len(first) == 1 and g.tick(230.0) == []
    g2 = RuAdaptiveGrouper("s", TranslationSettings())  # the pastor says it again himself: real time, kept
    line = "Он умирает за своё дитя."
    out = g2.add(ru_seg(0, line, 10.0, 12.0)) + g2.tick(15.0) + g2.add(ru_seg(1, line, 12.5, 14.5)) + g2.tick(20.0)
    assert [t.en_text for t in out] == [line, line]
