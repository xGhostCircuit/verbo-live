"""Expressive speech (step 13): source prosody analysis, meaning-aware planner, renderer, speech queue wiring.

The analyzer is tested on a SYNTHETIC signal (harmonic tones standing in for words) — not real speech; real-sermon
results are in BENCHMARKS.md. Voices here are ToneEngine / fake test fixtures.
"""

from __future__ import annotations

import re

import numpy as np

from churchtranslate.contracts import ThoughtTranslation, TranslationStatus
from churchtranslate.prosody.analyze import SR, AudioRing, Baseline, Features, analyze
from churchtranslate.prosody.planner import plan_speech, split_sentences
from churchtranslate.settings.schema import SpeechSettings
from churchtranslate.tts.engines import ToneEngine
from churchtranslate.tts.expressive import render, sentence_ssml
from churchtranslate.tts.player import ClockPlayer
from churchtranslate.tts.service import SpeechService


def tone(hz: float, secs: float, amp: float, rise_st: float = 0.0) -> np.ndarray:
    t = np.arange(int(secs * SR)) / SR
    f = hz * 2 ** ((rise_st * t / secs) / 12)
    phase = 2 * np.pi * np.cumsum(f) / SR
    return (amp * sum(np.sin(k * phase) / k for k in range(1, 5))).astype(np.float32)


def synthetic_sentence(stress_at: int | None = None, final_rise: float = 0.0):
    words, chunks, t = [], [], 0.0
    names = ["God", "will", "never", "leave", "his", "people", "alone"]
    for i, w in enumerate(names):
        loud = i == stress_at
        last = i == len(names) - 1
        chunks.append(tone(190 if loud else 140, 0.32, 0.5 if loud else 0.12, final_rise if last else 0.0))
        words.append((w, t, t + 0.32))
        chunks.append(np.zeros(int(0.06 * SR), dtype=np.float32))
        t += 0.38
    return np.concatenate(chunks), words


def test_analyzer_finds_the_louder_higher_word_on_a_synthetic_signal():
    audio, words = synthetic_sentence(stress_at=2)
    f = analyze(audio, 0.0, words, "s1")
    assert [s["word"] for s in f.stressed] == ["never"]
    assert f.words == 7 and 2.0 < f.words_per_s < 3.5
    assert f.ms < 2000


def test_analyzer_contour_and_no_stress_in_an_even_sentence():
    audio, words = synthetic_sentence(final_rise=6.0)
    f = analyze(audio, 0.0, words, "s2")
    assert f.stressed == []
    assert f.contour == "rise"
    audio, words = synthetic_sentence(final_rise=-6.0)
    assert analyze(audio, 0.0, words, "s3").contour == "fall"


def feat(rate_rel=None, stressed=(), energy_rel=None, words=8) -> Features:
    return Features("x", words, 3.0, 2.5, 10.0, 4.0, -20.0, "fall", 0.8,
                    [{"index": 0, "word": w, "score": 3.0} for w in stressed], 1.0, rate_rel, energy_rel)  # fmt: skip


def test_baseline_makes_features_relative_to_this_pastor():
    b = Baseline()
    for _ in range(6):
        b.apply(feat())
    f = b.apply(Features("y", 8, 3.0, 5.0, 12.0, 4.0, -14.0, "fall", 0.8, [], 1.0))
    assert f.rate_rel == 2.0 and f.energy_rel_db == 6.0 and f.pitch_rel_st == 2.0


def test_audio_ring_returns_exact_session_audio_or_none():
    r = AudioRing(seconds=2.0)
    r.append(np.arange(SR * 3, dtype=np.float32))
    x = r.slice(2.0, 2.5)
    assert x is not None and x[0] == 2 * SR and len(x) == SR // 2
    assert r.slice(0.0, 0.5) is None  # already gone
    assert r.slice(2.5, 3.5) is None  # not yet heard


def test_natural_plan_changes_nothing():
    p = plan_speech("natural", "Бог не оставит тебя. Никогда.", [feat(1.5, ["never"])], [], False)
    assert p.rate == 1.0 and p.stress == [] and p.gain_db == 0 and p.breaks_s == [0.0]


def test_stress_is_carried_over_only_with_a_sure_russian_word():
    p = plan_speech("expressive", "Бог не оставит тебя.", [feat(1.0, ["not", "leave"])], [], False)
    assert [s.ru for s in p.stress] == ["не оставит"]  # negation + the word it negates
    assert any("“leave” not carried over" in r for r in p.reasons)  # no sure Russian word: dropped, recorded
    p = plan_speech("expressive", "Только вера спасает.", [feat(1.0, ["only"])], [], False)
    assert [s.ru for s in p.stress] == ["Только"]
    p = plan_speech("expressive", "Он пришёл к нам.", [feat(1.0, ["came"])], [], False)
    assert p.stress == [] and "no sure Russian word" in p.reasons[0]


def test_pace_follows_pastor_a_little_and_never_slows_when_behind():
    assert plan_speech("expressive", "Да.", [feat(2.0)], [], False).rate == 1.06  # capped
    assert plan_speech("expressive", "Да.", [feat(0.5)], [], False).rate == 0.95  # capped
    p = plan_speech("expressive", "Да.", [feat(0.5)], [], voice_behind=True)
    assert p.rate == 1.0 and "behind" in p.reasons[0]


def test_pauses_only_where_the_pastor_paused_and_shorter_when_behind():
    two = "Первое предложение. Второе предложение. Третье."
    p = plan_speech("expressive", two, [feat(1.0)] * 3, [0.9, 0.1], False)
    assert p.breaks_s == [0.54, 0.0]
    p = plan_speech("expressive", two, [feat(1.0)] * 3, [0.9, 0.1], True)
    assert p.breaks_s == [0.15, 0.0]


def test_plan_never_changes_the_words():
    text = "Бог не оставит тебя, никогда! Только верь. Аминь."
    for profile in ("natural", "expressive", "studio"):
        p = plan_speech(profile, text, [feat(1.3, ["never", "only"])], [0.5, 0.5], False)  # type: ignore[arg-type]
        assert p.text == text
        for s in p.stress:
            assert p.sentences[s.sentence][s.start : s.end] == s.ru
    assert split_sentences(text) == ["Бог не оставит тебя, никогда!", "Только верь.", "Аминь."]


def test_studio_plan_has_a_calm_instruction_naming_the_stressed_words():
    p = plan_speech("studio", "Бог не оставит тебя.", [feat(1.0, ["not"], energy_rel=5)], [], False)
    assert p.instruct and "not theatrical" in p.instruct and "«не оставит»" in p.instruct


def test_ssml_escapes_text_and_wraps_only_the_stressed_span():
    x = sentence_ssml("Бог <не> оставит & тебя.", [(4, 8)], 1.05)
    inner = 'Бог <prosody pitch="high">&lt;не&gt;</prosody> оставит &amp; тебя.'
    assert x == f'<speak><prosody rate="105%">{inner}</prosody></speak>'
    assert sentence_ssml("Да.", [], 1.0) == "<speak>Да.</speak>"


class FakeSsmlEngine(ToneEngine):
    ssml = True

    def __init__(self) -> None:
        super().__init__("silero-xenia")
        self.ssml_seen: list[str] = []

    def synthesize_ssml(self, ssml: str):
        self.ssml_seen.append(ssml)
        return self.synthesize(re.sub(r"<[^>]+>", "", ssml))


def test_render_uses_ssml_pauses_and_gain():
    eng = FakeSsmlEngine()
    p = plan_speech("expressive", "Бог не оставит тебя. Аминь.", [feat(1.0, ["not"], energy_rel=5), feat(1.0)],
                    [0.8], False)  # fmt: skip
    audio, sr = render(eng, p, 1.0)
    assert 'pitch="high">не оставит<' in eng.ssml_seen[0]
    plain = [ToneEngine().synthesize(s)[0] for s in p.sentences]
    assert len(audio) == len(plain[0]) + len(plain[1]) + int(sr * p.breaks_s[0])
    assert p.gain_db == 1.5


async def test_speech_queue_uses_the_plan_when_expressive_and_records_it():
    events = []

    async def emit(seg):
        events.append(seg.model_copy())

    async def planner(t, text, behind):
        return plan_speech("expressive", text, [feat(1.0, ["not"])], [], behind)

    eng = FakeSsmlEngine()
    svc = SpeechService(eng, SpeechSettings(enabled=True, style="expressive"), emit, ClockPlayer(0.0), planner=planner)
    await svc.start()
    await svc.submit(ThoughtTranslation(session_id="s", sequence=0, source_segment_ids=["a"], start_s=0, end_s=1,
                                        en_text="God will not leave you.", ru_text="Бог не оставит тебя.",
                                        status=TranslationStatus.TRANSLATED))  # fmt: skip
    await svc.idle()
    spoken = next(e for e in events if e.status == "spoken")
    assert spoken.plan and spoken.plan["stress"] == ["не оставит"] and spoken.text == "Бог не оставит тебя."
    svc.s = SpeechSettings(enabled=True, style="natural")
    amen = ThoughtTranslation(session_id="s", sequence=1, source_segment_ids=["b"], start_s=1, end_s=2,
                              en_text="Amen.", ru_text="Аминь.", status=TranslationStatus.TRANSLATED)  # fmt: skip
    await svc.submit(amen)
    await svc.idle()
    assert [e for e in events if e.status == "spoken"][-1].plan is None
    await svc.close()


def test_glossary_stress_only_for_one_word_terms():
    class G:
        def __init__(self, en, ru):
            self.en, self.ru, self.pattern = en, ru, re.compile(rf"\b{en}\b", re.I)

    gl = [G("God", "Бог"), G("John", "Евангелие от Иоанна")]
    p = plan_speech("expressive", "Бог любит мир.", [feat(1.0, ["God"])], [], False, gl)
    assert [s.ru for s in p.stress] == ["Бог"]
    p = plan_speech("expressive", "В Евангелии от Иоанна сказано.", [feat(1.0, ["John"])], [], False, gl)
    assert p.stress == [] and "“John” not carried over" in p.reasons[0]
