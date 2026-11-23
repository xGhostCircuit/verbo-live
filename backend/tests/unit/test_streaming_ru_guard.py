"""Russian recognition: Whisper's invented video captions are removed, real speech never (RU→EN; English unchanged)."""

from __future__ import annotations

from churchtranslate.asr.base import RecognizedWord
from churchtranslate.asr.streaming import invented_sentences


def words(text: str) -> list[RecognizedWord]:
    return [RecognizedWord(text=" " + w, start=i * 0.3, end=i * 0.3 + 0.25, probability=0.9)
            for i, w in enumerate(text.split())]  # fmt: skip


def test_caption_at_the_start_of_a_cut_clip_is_removed():
    w = words("Продолжение следует... И, возможно, наиболее очевидно, это вечеря Господня.")  # real G2 pass start
    assert invented_sentences(w) == {0, 1}


def test_caption_after_a_sentence_and_subtitle_credits_are_removed():
    w = words("Для вас невозможно угодить Богу. Продолжение следует...")
    assert invented_sentences(w) == {5, 6}
    w = words("Аминь. Субтитры сделал DimaTorzok")
    assert invented_sentences(w) == {1, 2, 3}


def test_real_speech_with_the_same_words_is_kept():
    for text in ("Продолжение следует в следующее воскресенье.", "Спасибо за просмотр этого фильма, друзья.",
                 "Его продолжение следует за первой частью.", "Спасибо за внимание."):  # fmt: skip
        assert invented_sentences(words(text)) == set(), text


def test_short_subtitle_sentences_are_removed_wherever_the_word_is():
    """Live 2026-11-18: «Добавил субтитры» was spoken as "Added subtitles"."""
    w = words("Аминь. Добавил субтитры.")
    assert invented_sentences(w) == {1, 2}
    assert (
        invented_sentences(words("Мы говорили о том, что в церкви теперь есть субтитры на экране для всех.")) == set()
    )


def _transcriber_with(audio_db: float | None):
    """A Russian transcriber whose buffer holds 2 s of silence or of a tone at audio_db (dBFS)."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from churchtranslate.asr.streaming import ASR_SAMPLE_RATE, StreamingTranscriber  # noqa: PLC0415
    from churchtranslate.settings.schema import AsrSettings  # noqa: PLC0415

    async def noop(*_a):
        return None

    class Asr:
        name, model = "test", "test"

    t = StreamingTranscriber(Asr(), AsrSettings(language="ru"), "ses", -50.0, noop, noop, ThreadPoolExecutor(1))  # type: ignore[arg-type]
    n = 2 * ASR_SAMPLE_RATE
    if audio_db is None:
        t._buf = np.zeros(n, dtype=np.float32)  # noqa: SLF001
    else:
        amp = 10 ** (audio_db / 20) * np.sqrt(2)
        t._buf = (amp * np.sin(np.arange(n) * 2 * np.pi * 220 / ASR_SAMPLE_RATE)).astype(np.float32)  # noqa: SLF001
    return t


def test_a_lone_thank_you_on_silence_is_removed_but_a_spoken_one_stays():
    """Live 2026-11-18: «Спасибо.» → "Thank you." ×5 in the silence before the service and again after it."""
    thanks = [RecognizedWord(text=" Спасибо.", start=0.5, end=1.2, probability=0.4)]
    assert _transcriber_with(None)._thanks_on_silence(thanks, 0.0)  # noqa: SLF001
    assert not _transcriber_with(-20.0)._thanks_on_silence(thanks, 0.0)  # noqa: SLF001 - the pastor said it
    two = [*thanks, RecognizedWord(text=" друзья.", start=1.3, end=1.8, probability=0.9)]
    assert not _transcriber_with(None)._thanks_on_silence(two, 0.0)  # noqa: SLF001 - only a lone «Спасибо.»
