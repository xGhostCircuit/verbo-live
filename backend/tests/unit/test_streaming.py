from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from churchtranslate.asr.base import ASR_SAMPLE_RATE
from churchtranslate.asr.streaming import StreamingTranscriber, ends_sentence
from churchtranslate.settings.schema import AsrSettings
from tests.conftest import ScriptedAsr, make_script, speech_like_audio

TEXT = (
    "For God so loved the world. Turn with me to John chapter 3, verse 16. "
    "Grace is not something you earn. It is not a reward. If you confess with your mouth, you will be saved."
)


async def run(script, audio, settings=None, chunk_s=0.05):
    deltas, segs = [], []

    async def on_delta(d):
        deltas.append(d)

    async def on_seg(s):
        segs.append(s)

    holder = {}
    asr = ScriptedAsr(script, lambda: holder["t"]._buf_offset_s)  # noqa: SLF001
    t = StreamingTranscriber(asr, settings or AsrSettings(), "ses", -50.0, on_delta, on_seg, ThreadPoolExecutor(1))
    holder["t"] = t
    n = int(chunk_s * ASR_SAMPLE_RATE)
    for i in range(0, len(audio), n):
        t.feed(audio[i : i + n])
        while t.due():
            await t.step()
    await t.finish()
    return t, asr, deltas, segs


async def test_every_spoken_word_is_committed_exactly_once_in_order():
    script = make_script(TEXT)
    audio = speech_like_audio(script, script[-1][2] + 2.0)
    _t, _asr, _deltas, segs = await run(script, audio)
    words = [w.text for s in segs for w in s.words]
    assert words == TEXT.split()
    assert [s.sequence for s in segs] == list(range(len(segs)))


async def test_segments_finalize_at_sentence_boundaries():
    script = make_script(TEXT)
    audio = speech_like_audio(script, script[-1][2] + 2.0)
    *_, segs = await run(script, audio)
    assert [s.verbatim_text for s in segs] == [
        "For God so loved the world.",
        "Turn with me to John chapter 3, verse 16.",
        "Grace is not something you earn.",
        "It is not a reward.",
        "If you confess with your mouth, you will be saved.",
    ]
    assert segs[0].paragraph_start and not segs[1].paragraph_start


async def test_negation_survives_stabilization():
    script = make_script("God did not abandon you.")
    *_, segs = await run(script, speech_like_audio(script, 4.0))
    assert segs[0].verbatim_text == "God did not abandon you."


async def test_window_stays_bounded_during_long_speech():
    long_text = " ".join(f"word{i}" + ("." if i % 12 == 11 else "") for i in range(400))
    script = make_script(long_text)
    audio = speech_like_audio(script, script[-1][2] + 2.0)
    t, _asr, _d, segs = await run(script, audio, AsrSettings(max_window_s=8.0))
    assert [w.text for s in segs for w in s.words] == long_text.split()
    assert t.stats.buffer_s <= 8.0 + 2 * AsrSettings().step_s


async def test_silence_does_not_invoke_asr_or_produce_text():
    # Guards against Whisper's tendency to hallucinate on silence ("Thank you.").
    audio = np.zeros(10 * ASR_SAMPLE_RATE, dtype=np.float32)
    _t, asr, _d, segs = await run([], audio)
    assert asr.calls == 0 and segs == []


async def test_pause_finalizes_unpunctuated_thought():
    script = make_script("and the Lord said")
    _t, _a, _d, segs = await run(script, speech_like_audio(script, 5.0))
    assert [s.verbatim_text for s in segs] == ["and the Lord said"]


async def test_low_confidence_words_are_kept_and_flagged_not_dropped():
    script = make_script("Melchizedek blessed Abram.")

    class LowConf(ScriptedAsr):
        def transcribe(self, audio, prompt):
            words = super().transcribe(audio, prompt)
            for w in words:
                if w.text.startswith("Melch"):
                    w.probability = 0.2
            return words

    holder = {}
    segs = []

    async def noop(_d):
        pass

    async def on_seg(s):
        segs.append(s)

    asr = LowConf(script, lambda: holder["t"]._buf_offset_s)  # noqa: SLF001
    t = StreamingTranscriber(asr, AsrSettings(), "ses", -50.0, noop, on_seg, ThreadPoolExecutor(1))
    holder["t"] = t
    t.feed(speech_like_audio(script, 4.0))
    while t.due():
        await t.step()
    await t.finish()
    assert segs[0].words[0].text == "Melchizedek" and segs[0].words[0].low_confidence
    assert segs[0].low_confidence_words == 1


def test_sentence_end_detection():
    assert ends_sentence("saved.") and ends_sentence("Why?") and ends_sentence('Lord."')
    assert not ends_sentence("Dr.") and not ends_sentence("3,") and not ends_sentence("St.")


async def test_window_stays_bounded_when_agreement_stalls():
    """Regression (real sermon): a token that never agrees must not let the window grow without bound."""
    script = make_script(" ".join(f"w{i}" + ("." if i % 15 == 14 else "") for i in range(300)))
    STUCK = 40  # word index whose text flips every pass

    class Flaky(ScriptedAsr):
        def transcribe(self, audio, prompt):
            words = super().transcribe(audio, prompt)
            for w in words:
                if w.text.startswith(f"w{STUCK}"):
                    w.text = f"w{STUCK}-{self.calls}"  # disagrees on every pass
            return words

    deltas, segs = [], []

    async def on_delta(d):
        deltas.append(d)

    async def on_seg(s):
        segs.append(s)

    holder = {}
    asr = Flaky(script, lambda: holder["t"]._buf_offset_s)  # noqa: SLF001
    settings = AsrSettings(max_window_s=8.0, stall_grace_s=4.0)
    t = StreamingTranscriber(asr, settings, "ses", -50.0, on_delta, on_seg, ThreadPoolExecutor(1))
    holder["t"] = t
    audio = speech_like_audio(script, script[-1][2] + 2.0)
    max_buf = 0.0
    for i in range(0, len(audio), 800):
        t.feed(audio[i : i + 800])
        while t.due():
            await t.step()
            max_buf = max(max_buf, len(t._buf) / ASR_SAMPLE_RATE)  # noqa: SLF001
    await t.finish()
    assert max_buf <= 8.0 + 4.0 + 2.0
    texts = [w.text for s in segs for w in s.words]
    assert len(texts) == 300  # every word, the unstable one included, committed exactly once
    assert texts[STUCK].startswith(f"w{STUCK}")
    assert t.stats.forced_commits > 0


def _seg_texts(batches, next_texts=None, language="en"):
    """Feed committed-word batches to the Segmenter; returns finalized segment texts."""
    from churchtranslate.asr.stabilizer import TimedWord  # noqa: PLC0415
    from churchtranslate.asr.streaming import Segmenter  # noqa: PLC0415

    seg = Segmenter("ses", AsrSettings(language=language), "scripted", "test")
    out, t = [], 0.0
    for i, batch in enumerate(batches):
        words = []
        for w in batch.split():
            words.append(TimedWord(w, t, t + 0.3, 0.9))
            t += 0.3
        nxt = next_texts[i] if next_texts else None
        out += seg.add(words, t, has_provisional=nxt is not None, next_text=nxt)
    out += seg.flush(t + 5)
    return [s.verbatim_text for s in out]


def test_whisper_period_before_a_lowercase_word_does_not_split_the_sentence():
    # Live test 2026-11-17 (Scarlett 2i2): "a very large thing. in our lives that takes up…" became two translations.
    assert _seg_texts(["It could be sports is a very large thing. in our lives. Things changed."]) == [
        "It could be sports is a very large thing. in our lives.", "Things changed."]  # fmt: skip
    assert _seg_texts(["Is this serving my Lord Jesus Christ? and this activity? And it may"]) == [
        "Is this serving my Lord Jesus Christ? and this activity?", "And it may"]  # fmt: skip


def test_sentence_end_held_across_batches_by_the_provisional_word():
    # The sentence end is the last committed word; the provisional next word is lowercase: wait for it.
    assert _seg_texts(["a large thing.", "in our lives.", "Next one."], [" in", " Next", None]) == [
        "a large thing. in our lives.", "Next one."]  # fmt: skip
    # Provisional word was lowercase, but the committed next word is capitalized: the sentence ends there.
    assert _seg_texts(["a large thing.", "Things changed."], [" in", None]) == ["a large thing.", "Things changed."]


def test_normal_sentence_end_is_finalized_at_once_with_whole_sentences_off():
    """The behavior before 2026-11-19 (setting off). With it on (default) see test_continuous_ru_en."""
    from churchtranslate.asr.stabilizer import TimedWord  # noqa: PLC0415
    from churchtranslate.asr.streaming import Segmenter  # noqa: PLC0415

    seg = Segmenter("ses", AsrSettings(whole_sentences_en=False), "scripted", "test")
    words = [TimedWord(w, i * 0.3, i * 0.3 + 0.3, 0.9) for i, w in enumerate(["We", "are", "saved", "by", "grace."])]
    assert [s.verbatim_text for s in seg.add(words, 2.0, has_provisional=True, next_text=" Turn")] == [
        "We are saved by grace."]  # fmt: skip
    seg2 = Segmenter("ses", AsrSettings(whole_sentences_en=False), "scripted", "test")
    assert len(seg2.add(words, 2.0, has_provisional=False)) == 1


def test_russian_lowercase_continuation_is_one_sentence():
    assert _seg_texts(["Исход был совершен заново. а в славном виде. Дальше."], language="ru") == [
        "Исход был совершен заново. а в славном виде.", "Дальше."]  # fmt: skip
