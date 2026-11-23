"""Expressive English speech for Russian → English (step RE9). Measured features are TEST FIXTURES (made-up numbers in
the analyzer's format); the analyzer itself is tested on synthetic signals in test_prosody.py."""

from __future__ import annotations

from churchtranslate.glossary.ru_en import RuEnTerm
from churchtranslate.prosody.analyze import Features
from churchtranslate.prosody.planner import plan_speech
from churchtranslate.prosody.planner_en import plan_speech_en


def feat(rate_rel=None, stressed=(), energy_rel=None, words=8) -> Features:
    return Features("x", words, 3.0, 2.5, 10.0, 4.0, -20.0, "fall", 0.8,
                    [{"index": 0, "word": w, "score": 3.0} for w in stressed], 0.9, rate_rel, energy_rel)  # fmt: skip


def test_natural_plan_changes_nothing():
    p = plan_speech_en("natural", "We are saved by grace. Not by works.", [feat(1.3, ["благодатью"])], [], False)
    assert (p.rate, p.gain_db, p.stress, p.breaks_s) == (1.0, 0.0, [], [0.0])


def test_russian_stress_reaches_the_english_word_with_the_same_meaning():
    p = plan_speech_en("expressive", "We are saved not by works.", [feat(stressed=["не"])], [], False)
    assert [s.ru for s in p.stress] == ["not"]  # (Stress.ru holds the spoken word: here English)
    p = plan_speech_en("expressive", "Only Christ saves.", [feat(stressed=["только"])], [], False)
    assert [s.ru for s in p.stress] == ["Only"]
    p = plan_speech_en("expressive", "He will never leave you.", [feat(stressed=["никогда"])], [], False)
    assert [s.ru for s in p.stress] == ["never"]


def test_glossary_term_stress_and_no_guessing():
    g = [RuEnTerm("grace", "Благодать")]
    p = plan_speech_en("expressive", "We are saved by grace.", [feat(stressed=["благодатью"])], [], False, g)
    assert [s.ru for s in p.stress] == ["grace"]
    p = plan_speech_en("expressive", "Adam was tested.", [feat(stressed=["испытание"])], [], False, g)
    assert p.stress == [] and "no sure English word" in p.reasons[0]


def test_pace_pauses_and_words_follow_the_same_rules_as_the_russian_voice():
    f = [feat(1.4, energy_rel=6.0), feat(1.4, energy_rel=6.0)]
    en = plan_speech_en("expressive", "First sentence here. Second sentence here.", f, [0.8], False)
    ru = plan_speech("expressive", "Первое предложение. Второе предложение.", f, [0.8], False)
    assert (en.rate, en.gain_db, en.breaks_s) == (ru.rate, ru.gain_db, ru.breaks_s)
    assert " ".join(en.sentences) == "First sentence here. Second sentence here."  # never changes the words
    behind = plan_speech_en("expressive", "One. Two.", [feat(0.6), feat(0.6)], [0.8], True)
    assert behind.rate == 1.0 and behind.breaks_s[0] <= 0.15


def test_studio_instruction_is_english():
    p = plan_speech_en("studio", "Only Christ saves.", [feat(stressed=["только"])], [], False)
    assert p.instruct and p.instruct.startswith("Speak English") and '"Only"' in p.instruct
