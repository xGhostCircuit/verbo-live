"""Russian → English, step RE1: Russian speech recognition settings and streaming.

Streaming tests use the ScriptedAsr TEST FIXTURE (not a real recognizer); the real-model run on Russian sermon audio
is the `transcribe/evaluate --language ru` benchmark (BENCHMARKS.md).
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from churchtranslate.asr.providers import MlxWhisperProvider, build_provider, english_only
from churchtranslate.asr.streaming import ends_sentence
from churchtranslate.settings.schema import AsrSettings
from tests.conftest import make_script, speech_like_audio
from tests.unit.test_streaming import run

RU = (
    "Братья и сестры, доброе утро! Откройте Евреям гл. 2, ст. 10. "
    "Христос пришел, т.е. воплотился ради нас. Разве это не благодать? Он сказал: «Совершилось»."
)


def test_english_stays_the_default_and_its_prompt_is_unchanged():
    s = AsrSettings()
    assert s.language == "en"
    assert s.prompt_for_language() == s.vocabulary_prompt
    assert s.prompt_for_language().startswith("Sermon.")


def test_russian_uses_a_russian_vocabulary_prompt():
    s = AsrSettings(language="ru")
    prompt = s.prompt_for_language()
    assert prompt == s.vocabulary_prompt_ru
    assert "Проповедь" in prompt and "Sermon" not in prompt  # an English prompt pushes Whisper toward English


def test_russian_sentence_ends_and_abbreviations():
    assert ends_sentence("утро!", "ru") and ends_sentence("благодать?", "ru") and ends_sentence("«Совершилось».", "ru")
    assert ends_sentence("Совершилось»", "ru") is False  # closing quote without punctuation
    for abbr in ("гл.", "ст.", "т.е.", "т.к.", "см.", "св."):
        assert not ends_sentence(abbr, "ru"), abbr
    # English rules are untouched
    assert not ends_sentence("Mr.") and ends_sentence("world.") and not ends_sentence("e.g.")


async def test_russian_stream_commits_every_word_once_and_splits_on_real_sentence_ends_only():
    script = make_script(RU)
    audio = speech_like_audio(script, script[-1][2] + 2.0)
    *_, segs = await run(script, audio, AsrSettings(language="ru"))
    assert [w.text for s in segs for w in s.words] == RU.split()  # nothing lost, nothing doubled
    assert [s.verbatim_text for s in segs] == [
        "Братья и сестры, доброе утро!",
        "Откройте Евреям гл. 2, ст. 10.",
        "Христос пришел, т.е. воплотился ради нас.",
        "Разве это не благодать?",
        "Он сказал: «Совершилось».",
    ]


async def test_russian_prompt_reaches_the_recognizer():
    script = make_script(RU)
    audio = speech_like_audio(script, script[-1][2] + 2.0)
    t, *_ = await run(script, audio, AsrSettings(language="ru"))
    prompt = t._prompt()  # noqa: SLF001
    assert prompt.startswith("Проповедь") and "Sermon" not in prompt


def test_english_only_models_are_refused_for_russian():
    assert english_only("Systran/faster-whisper-small.en")
    assert not english_only("mlx-community/whisper-large-v3-turbo")
    with pytest.raises(ValueError, match="English only"):
        build_provider("faster_whisper", "Systran/faster-whisper-small.en", "ru")
    build_provider("faster_whisper", "Systran/faster-whisper-small.en", "en")  # English: still allowed


@pytest.mark.skipif(sys.platform != "darwin", reason="MLX Whisper runs on Apple Silicon only")
def test_language_reaches_whisper(monkeypatch):
    calls: list[dict] = []
    fake = types.ModuleType("mlx_whisper")

    def transcribe(_audio, **kw):
        calls.append(kw)
        return {"segments": [{"words": [{"word": " Бог", "start": 0.0, "end": 0.3, "probability": 0.9}]}]}

    fake.transcribe = transcribe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
    p = build_provider("mlx_whisper", "/tmp/model", "ru")
    assert isinstance(p, MlxWhisperProvider)
    monkeypatch.setattr("churchtranslate.asr.providers.resolve_model_files", lambda m: (m, False))
    p.load()
    words = p.transcribe(np.zeros(16000, dtype=np.float32), "Проповедь.")
    assert [c["language"] for c in calls] == ["ru", "ru"]
    assert [w.text for w in words] == ["Бог"]
    assert build_provider("mlx_whisper", "/tmp/model").language == "en"  # default unchanged


class LoopingAsr:
    """TEST FIXTURE: wraps ScriptedAsr and, for the first `loops` passes, prepends a Whisper-style loop
    («Исход, Исход, …») like the real model did on the Russian sermon at 15:45."""

    def __init__(self, inner, loops: int) -> None:
        self.inner, self.loops = inner, loops
        self.name, self.model = inner.name, inner.model

    def transcribe(self, audio, prompt):
        from churchtranslate.asr.base import RecognizedWord  # noqa: PLC0415

        words = self.inner.transcribe(audio, prompt)
        if self.loops > 0 and words:
            self.loops -= 1
            start = words[0].start
            words = [RecognizedWord("Исход,", start, start + 0.1, 0.5) for _ in range(8)] + words
        return words


async def _run_looping(text, loops, language):
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from churchtranslate.asr.base import ASR_SAMPLE_RATE  # noqa: PLC0415
    from churchtranslate.asr.streaming import StreamingTranscriber  # noqa: PLC0415
    from tests.conftest import ScriptedAsr  # noqa: PLC0415

    script = make_script(text)
    audio = speech_like_audio(script, script[-1][2] + 2.0)
    segs = []

    async def on_seg(s):
        segs.append(s)

    async def nop(_d):
        return None

    holder = {}
    asr = LoopingAsr(ScriptedAsr(script, lambda: holder["t"]._buf_offset_s), loops)  # noqa: SLF001
    t = StreamingTranscriber(asr, AsrSettings(language=language), "s", -50.0, nop, on_seg, ThreadPoolExecutor(1))
    holder["t"] = t
    n = int(0.05 * ASR_SAMPLE_RATE)
    for i in range(0, len(audio), n):
        t.feed(audio[i : i + n])
        while t.due():
            await t.step()
    await t.finish()
    return t, segs


async def test_russian_whisper_loop_is_ignored_and_no_real_word_is_lost():
    t, segs = await _run_looping(RU, loops=2, language="ru")
    assert [w.text for s in segs for w in s.words] == RU.split()  # every real word once; no «Исход» invented
    assert t.stats.loops_rejected == 2


async def test_persistent_loop_drops_only_the_repeated_words():
    t, segs = await _run_looping(RU, loops=50, language="ru")
    words = [w.text for s in segs for w in s.words]
    assert "Исход," not in words
    assert words == RU.split()
    assert t.stats.loops_rejected > 3


def test_loop_detection_threshold():
    from churchtranslate.asr.base import RecognizedWord  # noqa: PLC0415
    from churchtranslate.asr.streaming import loop_runs  # noqa: PLC0415

    def ws(*xs):
        return [RecognizedWord(x, 0, 0, None) for x in xs]

    assert loop_runs(ws("Свят,", "свят,", "свят", "Господь")) == []  # real speech: three times
    assert loop_runs(ws("a", "Исход,", "Исход,", "исход", "Исход.", "Исход", "b")) == [(1, 6)]
    alternating = ["Писание,", "Божий,"] + ["Исход,", "Второзаконие,"] * 20 + ["Втор", "Вспомнить", "избавление."]
    assert loop_runs(ws(*alternating)) == [(2, 42)]  # clip 25:00: two words taking turns
    assert loop_runs(ws("Свят,", "свят,", "свят", "Господь", "Саваоф,", "свят,", "свят,", "свят")) == []
    assert loop_runs(ws(*("и", "вот", "и", "вот"))) == []  # two repeats of a pair: real speech


async def test_english_loop_guard_keeps_every_real_word():
    """English got the loop guard on 2026-12-06 (live: "Amen." ×564 and "Thank you." ×463 on music). TEST FIXTURE
    loop («Исход» ×8) in front of real English: every real English word stays, once."""
    t, segs = await _run_looping(TEXT_EN, loops=2, language="en")
    assert [w.text for s in segs for w in s.words] == TEXT_EN.split()
    assert t.stats.loops_rejected == 2


async def test_english_without_a_loop_is_unchanged():
    t, segs = await _run_looping(TEXT_EN, loops=0, language="en")
    assert [w.text for s in segs for w in s.words] == TEXT_EN.split()
    assert t.stats.loops_rejected == 0


def test_prompt_keeps_one_copy_of_a_looped_phrase():
    """Live 2026-12-06: the committed "Amen. Amen. …" went back into the prompt and Whisper wrote it again on music."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from churchtranslate.asr.stabilizer import TimedWord  # noqa: PLC0415
    from churchtranslate.asr.streaming import StreamingTranscriber  # noqa: PLC0415
    from tests.conftest import ScriptedAsr  # noqa: PLC0415

    async def nop(_x):
        return None

    t = StreamingTranscriber(ScriptedAsr([], lambda: 0.0), AsrSettings(language="en", vocabulary_prompt=""), "s",
                             -50.0, nop, nop, ThreadPoolExecutor(1))  # fmt: skip
    said = ["Jesus", "Christ", "our", "Lord.", *["Amen."] * 12, "Thank", "you.", "Thank", "you.", "Thank", "you.",
            "Thank", "you.", "Thank", "you.", "Holy,", "holy,", "holy."]  # fmt: skip
    t.stab.committed = [TimedWord(w, i, i + 0.5, 0.9) for i, w in enumerate(said)]
    t._buf_offset_s = 100.0  # noqa: SLF001 - all of it scrolled out of the window
    assert t._prompt() == "Jesus Christ our Lord. Amen. Thank you. Holy, holy, holy."  # noqa: SLF001


TEXT_EN = "For God so loved the world. Grace is not something you earn."


def _tw(text: str, start: float):
    from churchtranslate.asr.base import RecognizedWord  # noqa: PLC0415

    return [RecognizedWord(w, start + i * 0.3, start + i * 0.3 + 0.25, 0.9) for i, w in enumerate(text.split())]


def _committed_after(stab, passes):
    for text in passes:
        stab.insert(_tw(text, 0.5), 0.0)
    return [w.text for w in stab.committed] + [w.text for w in stab.flush()]


# Real case from the Russian sermon at 16:04: Whisper commits «бы … с которой», then revises it.
REVISION_PASSES = [
    "если бы он выдержал это испытание, вот эта безгрешность, с которой он был бы сотворен, с которой",
    "если бы он выдержал это испытание, вот эта безгрешность, с которой он был бы сотворен, с которой он",
    "если бы он выдержал это испытание, вот эта безгрешность, с которой он был сотворен, она достигла",
    "если бы он выдержал это испытание, вот эта безгрешность, с которой он был сотворен, она достигла бы зрелости.",
]


def test_russian_revised_tail_does_not_duplicate_the_sentence():
    from churchtranslate.asr.stabilizer import HypothesisStabilizer  # noqa: PLC0415

    stab = HypothesisStabilizer(revised_tail_words=4)
    words = _committed_after(stab, REVISION_PASSES)
    assert words.count("выдержал") == 1  # was: the whole sentence twice
    assert words[-3:] == ["достигла", "бы", "зрелости."]  # the new words are kept
    assert stab.revised_anchors >= 1


def test_revised_anchor_never_drops_new_speech():
    from churchtranslate.asr.stabilizer import HypothesisStabilizer  # noqa: PLC0415

    stab = HypothesisStabilizer(revised_tail_words=4)
    words = _committed_after(
        stab,
        [
            "Бог любит нас и дал Сына, чтобы",
            "Бог любит нас и дал Сына, чтобы всякий",
            "Бог любит нас и дал Сына, и всякий верующий в Него не погиб.",
            "Бог любит нас и дал Сына, и всякий верующий в Него не погиб.",
        ],
    )
    assert words[-6:] == ["всякий", "верующий", "в", "Него", "не", "погиб."]


EN_REVISION_PASSES = [  # real: full-sermon soak en-sermon-K 21:13, four sentences were committed twice
    "right? What good is faith if it doesn't lead to actions? And I believe there's five practical ways we see in "
    "Hebrews chapter 11 that our faith should work itself out. First, we see that our faith should work itself",
    "right? What good is faith if it doesn't lead to actions? And I believe there's five practical ways we see in "
    "Hebrews chapter 11 that our faith should work itself out. First, we see that our faith should work itself out.",
    "right? What good is faith if it doesn't lead to actions? And I believe there's five practical ways we see in "
    "Hebrews chapter 11 that our faith should work itself out. First, we see that our faith should lead us to an",
    "right? What good is faith if it doesn't lead to actions? And I believe there's five practical ways we see in "
    "Hebrews chapter 11 that our faith should work itself out. First, we see that our faith should lead us to an "
    "outworking of our faith should be sacrificial worship.",
]


def test_english_revised_tail_does_not_repeat_four_sentences():
    """English → Russian (2026-11-13): the same fix as Russian RE1; the live recognizer now uses it for both."""
    from types import SimpleNamespace  # noqa: PLC0415

    from churchtranslate.asr.stabilizer import HypothesisStabilizer  # noqa: PLC0415
    from churchtranslate.asr.streaming import StreamingTranscriber  # noqa: PLC0415

    stab = HypothesisStabilizer(revised_tail_words=4)
    words = _committed_after(stab, EN_REVISION_PASSES)
    assert words.count("good") == 1 and words.count("Hebrews") == 1  # was: four sentences twice
    assert words[-3:] == ["be", "sacrificial", "worship."]  # the new words are kept
    asr = SimpleNamespace(name="test", model="test")
    for lang in ("en", "ru"):
        t = StreamingTranscriber(asr, AsrSettings(language=lang), "s", -50.0, None, None, None)  # type: ignore[arg-type]
        assert t.stab.revised_tail_words == 4


def _timed(pairs, offset=0.0):
    from churchtranslate.asr.base import RecognizedWord  # noqa: PLC0415

    return [RecognizedWord(w, a - offset, b - offset, 0.9) for w, a, b in pairs]


def test_new_speech_that_looks_like_a_misheard_rehearing_is_kept():
    """Real passes (en-sermon-K from 740 s, English → Russian): «…That yes, we believe in God.» was committed and the
    window restarted at 24.80 s; the NEW words «We believe that God created…» were dropped as a re-hearing with one
    misheard word ("that" for "in"). The new "God" ends 2.06 s after the committed one: new speech, kept."""
    from churchtranslate.asr.stabilizer import HypothesisStabilizer  # noqa: PLC0415

    first = [("right?", 22.62, 22.76), ("That", 22.88, 23.04), ("yes,", 23.04, 23.64), ("we", 23.78, 23.84),
             ("believe", 23.84, 24.2), ("in", 24.2, 24.44), ("God.", 24.44, 24.8)]  # fmt: skip
    nxt = [("We", 25.36, 25.9), ("believe", 25.9, 26.3), ("that", 26.3, 26.5), ("God", 26.5, 26.82),
           ("created", 26.82, 27.36), ("the", 27.36, 27.58), ("world,", 27.58, 27.94)]  # fmt: skip
    for revised in (0, 4):
        stab = HypothesisStabilizer(revised_tail_words=revised)
        for _ in range(2):
            stab.insert(_timed(first, 22.0), 22.0)
        for _ in range(2):
            stab.insert(_timed(nxt, 24.8), 24.8)
        text = [w.text for w in stab.committed] + [w.text for w in stab.flush()]
        assert " ".join(text) == "right? That yes, we believe in God. We believe that God created the world,", revised


def test_a_misheard_rehearing_at_the_same_moment_is_still_not_repeated():
    """The allowance still works for a real re-hearing: same words, one misheard, same timing."""
    from churchtranslate.asr.stabilizer import HypothesisStabilizer  # noqa: PLC0415

    old = [("we", 1.0, 1.2), ("believe", 1.2, 1.6), ("in", 1.6, 1.8), ("God.", 1.9, 2.3)]
    again = [("we", 1.0, 1.2), ("believe", 1.2, 1.6), ("and", 1.6, 1.8), ("God.", 1.9, 2.4), ("Amen.", 2.6, 3.0)]
    stab = HypothesisStabilizer(revised_tail_words=4)
    for _ in range(2):
        stab.insert(_timed(old), 0.0)
    for _ in range(2):
        stab.insert(_timed(again), 0.0)
    text = [w.text for w in stab.committed] + [w.text for w in stab.flush()]
    assert text == ["we", "believe", "in", "God.", "Amen."]


def _tw_abs(*items):
    from churchtranslate.asr.stabilizer import TimedWord  # noqa: PLC0415

    return [TimedWord(t, a, a + 0.4, 0.9) for t, a in items]


def test_lone_amen_on_music_is_held_back_but_the_pastors_amen_stays():
    """Timings from the live service 2026-12-06 (local hearing, session ses_3aaabc99): every real "Amen." came 0.2-0.5 s
    after the pastor's own words; the invented ones came 7-13 s after anyone spoke, during communion music."""
    from churchtranslate.asr.streaming import lone_courtesy  # noqa: PLC0415

    # real: "...in Christ's name we pray." ended 2359.2, "Amen." at 2359.6 -> kept
    assert not lone_courtesy(_tw_abs(("Amen.", 2359.6)), 2359.2, None)
    assert not lone_courtesy(_tw_abs(("Amen.", 468.4)), 468.2, 471.8)
    # invented: nothing said since 696.0, "Amen." 708.7 / "Thank you." 709.7 during the music -> held back
    assert lone_courtesy(_tw_abs(("Amen.", 708.7), ("Thank", 709.7), ("you.", 710.0)), 696.0, None)
    assert lone_courtesy(_tw_abs(("Amen.", 724.5)), 711.2, None)
    assert lone_courtesy(_tw_abs(("Amen.", 0.0)), None, None)  # first words of a session, before anyone spoke
    # "Thank you" that starts a real sentence (next words follow at once) is never held back
    assert not lone_courtesy(_tw_abs(("Thank", 994.9), ("you", 995.2)), 990.0, 995.6)
    # never touches longer speech
    assert not lone_courtesy(_tw_abs(("Amen", 900.0), ("and", 900.3), ("amen.", 900.5), ("Yes,", 900.8),
                                     ("Lord.", 901.0)), 800.0, None)  # fmt: skip
    assert not lone_courtesy([], None, None)


async def test_lone_amen_after_a_long_pause_never_reaches_screen_or_translation():
    """TEST FIXTURES (ScriptedAsr, synthetic audio). The pastor's words, then 10 s later a lone "Amen." (the 2026-12-06
    communion-music pattern): every word of his sentence and his own "Amen." are handed on; the lone one is not."""
    from tests.unit.test_streaming import run as run_stream  # noqa: PLC0415

    script = [*make_script("We thank you in Jesus name we pray. Amen."), ("Amen.", 14.0, 14.4)]
    audio = speech_like_audio(script, 17.0)
    t, _asr, deltas, segs = await run_stream(script, audio)
    said = [w.text for s in segs for w in s.words]
    assert said == ["We", "thank", "you", "in", "Jesus", "name", "we", "pray.", "Amen."]
    assert [w.text for d in deltas for w in d.committed] == said
    assert t.stats.captions_removed == 1


def test_stacked_song_loop_is_held_back_but_fast_real_speech_is_not():
    """Live 2026-12-06 pattern: "Holy. You will always be." written 60 times at the same moment (128.9 s)."""
    from churchtranslate.asr.streaming import piled_repeats  # noqa: PLC0415

    sung = _tw_abs(("Holy.", 122.2), ("You", 122.9), ("will", 123.2), ("always", 123.5), ("be.", 123.9))
    pile = _tw_abs(*[(t, 128.9) for t in ["Holy.", "You", "will", "always", "be."] * 6])
    held = piled_repeats(pile, sung)
    assert len(held) >= 20 and min(held) >= 5  # the first words of the pile still show, the copies do not
    # the fastest real speech (6 words/s), even repeating itself, is never held back
    fast = _tw_abs(
        *[
            (t, 200 + i / 6)
            for i, t in enumerate(["no", "no", "no", "I", "said", "no", "no", "no", "not", "that", "one", "no"])
        ]
    )
    assert piled_repeats(fast, []) == set()
    # many words at one moment that are NOT repeats (a timestamp glitch on new words) stay
    new = _tw_abs(
        *[(t, 300.0) for t in ["and", "the", "sound", "of", "a", "trumpet", "and", "the", "voice", "of", "words", "so"]]
    )
    assert piled_repeats(new, []) == set()
