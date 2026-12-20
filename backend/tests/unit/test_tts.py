"""Russian voice: text normalization, speaking order, corrections, pause/resume, nothing dropped.

Uses ToneEngine/ClockPlayer test fixtures (no real voice, no sound)."""

import asyncio
import re

import numpy as np
import pytest

from churchtranslate.contracts import Revision, SpeechStatus, ThoughtTranslation, TranslationStatus
from churchtranslate.settings.schema import SpeechSettings
from churchtranslate.tts.engines import ToneEngine, VoiceUnavailable, sha256, split_for_speech, verified_file
from churchtranslate.tts.normalize import normalize_for_speech as norm
from churchtranslate.tts.player import ClockPlayer
from churchtranslate.tts.service import SpeechService, catch_up_rate, plausible_length
from churchtranslate.tts.voices import VOICES, default_voice


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Откройте Псалом 67, стих 2.", "Откройте Псалом шестьдесят седьмой, стих второй."),
        ("В псалме 50:12 сказано", "В псалме пятидесятом, стих двенадцатый сказано"),
        ("Римлянам 14:24–26", "Римлянам, глава четырнадцатая, стихи с двадцать четвёртого по двадцать шестой"),
        ("В 1-й книге Царств", "В первой книге Царств"),
        ("1-й стих", "первый стих"),
        ("с 1-го по 3-е число", "с первого по третье число"),
        ("В 2026 году", "В две тысячи двадцать шестом году"),
        ("82 процента, а это 340 000 человек.", "восемьдесят два процента, а это триста сорок тысяч человек."),
        ("2 книги и 1 церковь", "две книги и одна церковь"),
        ("21 глава, 22 стиха", "двадцать первая глава, двадцать два стиха"),
        ("около 2,5 миллиона", "около две целых пять десятых миллиона"),
        ("50% людей", "пятьдесят процентов людей"),
        ("Аминь.", "Аминь."),
        # owner, live 2026-11-18: book numbers as ordinals in the Russian voice too
        ("2 Коринфянам 5:21", "Второе Коринфянам, глава пятая, стих двадцать первый"),
        ("4 Царств 2:11", "Четвёртая Царств, глава вторая, стих одиннадцатый"),
        (
            "1 Иоанна 1:9 и Иоанна 3:16",
            "Первое Иоанна, глава первая, стих девятый и Иоанна, глава третья, стих шестнадцатый",
        ),
        ("в стихе 2 Петра нет", "в стихе втором Петра нет"),  # a verse number, not a book
    ],
)
def test_numbers_and_scripture_are_written_out_for_the_voice(text, spoken):
    assert norm(text) == spoken


def test_pronunciation_dictionary_is_applied_to_whole_words_only():
    d = [("Иеровоам", "Иерово+ам")]
    assert norm("Иеровоам и Иеровоамов", d) == "Иерово+ам и Иеровоамов"


def test_splitting_long_text_keeps_every_word_in_order():
    text = ("Первое предложение, довольно длинное, с запятыми. " * 6 + "Конец!").strip()
    parts = split_for_speech(text, 120)
    assert all(len(p) <= 120 for p in parts)
    assert " ".join(parts).split() == text.split()


def test_catch_up_is_modest_and_only_when_behind():
    s = SpeechSettings(rate=1.0, catch_up=True, catch_up_lag_s=8.0)
    assert catch_up_rate(1.0, 3.0, s) == 1.0
    assert 1.0 < catch_up_rate(1.0, 10.0, s) < 1.1
    assert catch_up_rate(1.0, 100.0, s) == pytest.approx(1.1)
    assert catch_up_rate(1.0, 100.0, SpeechSettings(catch_up=False)) == 1.0


def thought(seq, ru, status=TranslationStatus.TRANSLATED, end_s=0.0):
    return ThoughtTranslation(session_id="s", sequence=seq, source_segment_ids=[f"seg{seq}"], start_s=0, end_s=end_s,
                              en_text=f"english {seq}", ru_text=ru, status=status)  # fmt: skip


async def make(engine=None, speed=0.0):
    events = []

    async def emit(seg):
        events.append(seg.model_copy())

    svc = SpeechService(engine or ToneEngine(), SpeechSettings(enabled=True), emit, ClockPlayer(speed))
    await svc.start()
    return svc, events


async def test_speaks_approved_text_in_order_and_reports_failures():
    svc, events = await make()
    eng = svc.engine
    await svc.submit(thought(0, None, TranslationStatus.PENDING))  # pending: ignored
    await svc.submit(thought(0, "Первая мысль, глава 3."))
    await svc.submit(thought(1, None, TranslationStatus.FAILED))
    await svc.submit(thought(2, "Третья мысль."))
    await svc.idle()
    assert eng.spoken == ["Первая мысль, глава третья.", "Третья мысль."]  # type: ignore[attr-defined]
    final = {e.sequence: e for e in events if e.status in (SpeechStatus.SPOKEN, SpeechStatus.NOT_SPOKEN)}
    assert [final[i].status for i in range(3)] == [SpeechStatus.SPOKEN, SpeechStatus.NOT_SPOKEN, SpeechStatus.SPOKEN]
    assert final[0].text == "Первая мысль, глава 3."  # subtitle = approved text as written
    assert final[1].reason
    playing = [e for e in events if e.status == SpeechStatus.PLAYING]
    assert [e.sequence for e in playing] == [0, 2]
    assert all(e.started_at_ms and e.duration_s for e in playing)
    await svc.close()


async def test_operator_correction_before_playback_is_what_gets_spoken():
    svc, _ = await make(speed=1.0)
    eng = svc.engine
    await svc.submit(thought(0, "Длинная первая мысль, которую голос говорит какое-то время."))
    t1 = thought(1, "Ошибка.")
    await svc.submit(t1)
    await asyncio.sleep(0.05)
    t1.revisions.append(Revision(author="operator", field="ru_text", old="Ошибка.", new="Исправлено."))
    await svc.submit(t1)
    await svc.idle(10)
    assert eng.spoken[-1] == "Исправлено."  # type: ignore[attr-defined]
    assert svc.items[t1.thought_id].seg.text == "Исправлено."
    await svc.close()


async def test_pause_interrupts_and_resume_replays_the_same_sentence():
    svc, events = await make(speed=1.0)
    await svc.submit(thought(0, "Эту фразу прервут посередине и потом повторят."))
    await asyncio.sleep(0.3)
    svc.pause()
    await asyncio.sleep(0.1)
    assert any(e.status == SpeechStatus.INTERRUPTED for e in events)
    assert svc.queued == 1
    svc.resume()
    await svc.idle(10)
    assert [e.status for e in events if e.sequence == 0][-1] == SpeechStatus.SPOKEN
    assert svc.spoken == 1
    await svc.close()


async def test_voice_failure_is_visible_not_silent():
    svc, events = await make(ToneEngine(fail_on="сломается"))
    await svc.submit(thought(0, "Эта фраза сломается."))
    await svc.submit(thought(1, "А эта прозвучит."))
    await svc.idle()
    by_seq = {e.sequence: e for e in events}
    assert by_seq[0].status == SpeechStatus.NOT_SPOKEN and "voice failed" in (by_seq[0].reason or "")
    assert by_seq[1].status == SpeechStatus.SPOKEN
    assert svc.not_spoken == 1
    await svc.close()


def test_voice_file_with_wrong_checksum_is_never_loaded(tmp_path):
    f = tmp_path / "v5_ru.pt"
    f.write_bytes(b"tampered")
    with pytest.raises(VoiceUnavailable, match="checksum"):
        verified_file("https://example.invalid/never-fetched", f, "0" * 64)
    assert verified_file("https://example.invalid/never-fetched", f, sha256(f)) == f


class BrokenLengthEngine(ToneEngine):
    """TEST FIXTURE: returns far too much audio for the text, like a generative voice stuck in a loop."""

    def synthesize(self, text, rate=1.0):
        self.spoken.append(text)
        return np.zeros(self.sample_rate * 60, dtype=np.float32), self.sample_rate


async def test_backup_voice_speaks_when_main_voice_output_is_broken():
    events = []

    async def emit(seg):
        events.append(seg.model_copy())

    main, backup = BrokenLengthEngine("voxcpm2-male"), ToneEngine("silero-xenia")
    svc = SpeechService(main, SpeechSettings(enabled=True), emit, ClockPlayer(), fallback=backup)
    await svc.start()
    await svc.submit(thought(0, "Это предложение голос испортит, повторив его по кругу."))
    await svc.idle()
    final = [e for e in events if e.status == SpeechStatus.SPOKEN][-1]
    assert len(main.spoken) == 2  # tried twice
    assert backup.spoken == ["Это предложение голос испортит, повторив его по кругу."]
    assert final.voice_id == "silero-xenia" and "backup voice" in (final.reason or "")
    await svc.close()


def test_plausible_length_bounds():
    text = "Двадцать три символа тут"  # 24 chars
    assert plausible_length(text, 2.0)  # 12 chars/s
    assert not plausible_length(text, 60.0)  # looping
    assert not plausible_length(text, 0.3)  # cut off
    assert plausible_length("Аминь.", 0.5)


def test_owner_order_is_the_list_order_and_top_is_default():
    top = [v.id for v in sorted(VOICES, key=lambda v: v.rank)][:5]
    assert top == ["silero-xenia", "silero-aidar", "silero-baya", "silero-eugene", "voxcpm2-male"]
    assert default_voice().id == "silero-xenia"
    assert len(VOICES) == 26


def test_english_sentences_lose_only_their_edge_silence():
    """Owner 2026-11-19: switch faster between sentences. Kokoro left ~0.45 s before and ~0.75 s after every
    sentence; only that silence is trimmed (to 0.05 s / 0.25 s), never sound and never a pause inside."""
    import numpy as np  # noqa: PLC0415

    from churchtranslate.tts.service import trim_edges  # noqa: PLC0415

    sr = 24000
    tone = (0.3 * np.sin(np.arange(sr) * 2 * np.pi * 220 / sr)).astype(np.float32)  # 1 s "word"
    inner = np.zeros(int(0.6 * sr), np.float32)  # a planned pause between two sentences
    audio = np.concatenate(
        [np.zeros(int(0.45 * sr), np.float32), tone, inner, tone, np.zeros(int(0.75 * sr), np.float32)]
    )
    out = trim_edges(audio, sr)
    assert abs(len(out) / sr - (0.05 + 1 + 0.6 + 1 + 0.25)) < 0.02  # 1.2 s of edges -> 0.3 s; inner pause kept
    assert np.isclose(np.abs(out).max(), 0.3, atol=1e-3)  # the sound itself untouched
    silent = np.zeros(sr, np.float32)
    assert trim_edges(silent, sr) is silent  # nothing audible: left as it was


def test_only_the_english_voice_is_trimmed():
    import inspect  # noqa: PLC0415

    from churchtranslate.tts.service import SpeechService  # noqa: PLC0415

    assert inspect.signature(SpeechService).parameters["trim_silence"].default is False  # Russian voice unchanged


async def test_a_planned_reserve_holds_the_sentence_until_its_time_and_never_longer():
    """Precision RU→EN (live 2026-11-22): a sentence starts no earlier than `release.speak_from_s` on the audio clock;
    the wait is counted on the wall clock, so a stopped audio clock can never keep it waiting."""
    import time  # noqa: PLC0415

    svc, events = await make()
    svc.audio_now = lambda: 100.0  # frozen audio clock (after Stop)
    t = thought(0, "Первая мысль.", end_s=99.0)
    t.release = {"speak_from_s": 100.4}
    t0 = time.time()
    await svc.submit(t)
    await svc.idle(5)
    started = next(e for e in events if e.status == SpeechStatus.PLAYING)
    assert 0.35 <= (started.started_at_ms / 1000) - t0 <= 1.5  # held ~0.4 s, then spoken
    assert svc.engine.spoken == ["Первая мысль."]  # type: ignore[attr-defined]
    await svc.close()


async def test_stop_now_silences_at_once_and_keeps_every_sentence_saved():
    """Owner 2026-12-06: "when I press stop session it needs to stop right away". The sentence being spoken is cut,
    nothing waiting is spoken, nothing that arrives later is spoken; every text stays saved as NOT_SPOKEN (rule 1)."""
    svc, events = await make(speed=1.0)
    await svc.submit(thought(0, "Эту длинную фразу оборвут посередине, когда нажмут стоп."))
    await svc.submit(thought(1, "Эта фраза ждёт в очереди."))
    await asyncio.sleep(0.3)
    await svc.stop_now()
    await svc.submit(thought(2, "Этот перевод пришёл после стопа."))
    await svc.idle(5)
    last = {e.sequence: e for e in events}
    assert [last[i].status for i in range(3)] == [SpeechStatus.NOT_SPOKEN] * 3
    assert all(last[i].reason == "Session stopped" and last[i].text for i in range(3))
    assert svc.spoken == 0 and not svc.order
    svc.start_again()  # the next session speaks again
    await svc.submit(thought(3, "Новая служба."))
    await svc.idle(10)
    assert svc.spoken == 1
    await svc.close()


def test_russian_catch_up_follows_the_queue_and_stays_modest():
    """Live 2026-12-06: the Russian voice talked 97% of the sermon and sentences waited 4-9 s; catch-up starts from the
    moment a sentence will START (queue included), up to 1.25x."""
    from churchtranslate.tts.service import catch_up_rate_ru  # noqa: PLC0415

    s = SpeechSettings(enabled=True, catch_up=True, catch_up_lag_s=3.0)
    assert catch_up_rate_ru(1.0, 2.0, s) == 1.0  # close to the pastor: natural speed
    assert catch_up_rate_ru(1.0, 5.5, s) == 1.125  # half-way up the ramp
    assert catch_up_rate_ru(1.0, 30.0, s) == 1.25  # never faster than 1.25x
    assert catch_up_rate_ru(1.0, 30.0, s.model_copy(update={"catch_up": False})) == 1.0  # owner's switch respected


class RateEngine(ToneEngine):
    def __init__(self) -> None:
        super().__init__()
        self.rates: list[float] = []

    def synthesize(self, text, rate=1.0):
        self.rates.append(rate)
        return super().synthesize(text, rate)


async def test_russian_voice_speeds_up_for_sentences_waiting_behind_a_long_one():
    """TEST FIXTURES (ToneEngine, ClockPlayer, no sound). Translations arrive on time (lag 0 when translated), but the
    third one must wait for two long sentences: before 2026-12-06 it was spoken at 1.0 anyway."""
    events = []

    async def emit(seg):
        events.append(seg)

    eng = RateEngine()
    svc = SpeechService(eng, SpeechSettings(enabled=True, catch_up=True, catch_up_lag_s=3.0), emit, ClockPlayer(0.0))
    await svc.start()
    long = "Очень длинное предложение, которое голос будет произносить довольно долго. " * 2
    for i, text in enumerate([long, long, "Короткое."]):
        await svc.submit(thought(i, text))
    await svc.idle()
    assert eng.rates[0] == 1.0
    assert eng.rates[2] > 1.0  # ~19 s of speech in front of it
    await svc.close()


@pytest.mark.parametrize(
    ("written", "spoken"),
    [  # owner, live 2026-12-20: «в семь главе» must be «в седьмой главе», applied to every reference and date
        ("у Исаии в 7 главе, в 14 стихе, за 700 лет", "у Исаии в седьмой главе, в четырнадцатом стихе, за семьсот лет"),
        ("к 7 главе, из 7 главы, в начале главы 12", "к седьмой главе, из седьмой главы, в начале главы двенадцатой"),
        ("стихи 4 и 5", "стихи четвёртый и пятый"),
        ("в стихах 4, 5 и 7", "в стихах четвёртом, пятом и седьмом"),
        ("стихи с 12 по 17", "стихи с двенадцатого по семнадцатый"),
        ("в 3 главе 5 стихе", "в третьей главе пятом стихе"),
        ("Посланию к Галатам, глава 4.", "Посланию к Галатам, глава четвёртая."),
        ("Послании к Галатам 4", "Послании к Галатам, глава четвёртая"),
        ("В Послании к Галатам 4 мы видим", "В Послании к Галатам, в четвёртой главе, мы видим"),
        ("в Исаии 7:14.", "в Исаии, в седьмой главе, четырнадцатом стихе."),
        ("в стихе 25: смотрите", "в стихе двадцать пятом: смотрите"),
        ("В главе 6 книги Исаии", "В главе шестой книги Исаии"),
        ("закон, в Исходе 19 и 20.", "закон, в Исходе, главы девятнадцатая и двадцатая."),
        ("Исход 20 — это", "Исход, глава двадцатая — это"),
        ("Галатам 4 стих 5", "Галатам, глава четвёртая стих пятый"),
        ("Римлянам 5:6: «Ибо", "Римлянам, глава пятая, стих шестой: «Ибо"),
        ("В 1 Иоанна 4 говорится", "В Первом Иоанна, в четвёртой главе, говорится"),
        ("в 23 псалме", "в двадцать третьем псалме"),
        ("Псалом 22:1", "Псалом двадцать второй, стих первый"),
        ("рождённых 12 декабря", "рождённых двенадцатого декабря"),
        ("с 24 по 26 декабря", "с двадцать четвёртого по двадцать шестое декабря"),
        ("после 400 лет молчания", "после четырёхсот лет молчания"),
        # the translator wrote the number as a word
        ("стихи четыре и пять", "стихи четвёртый и пятый"),
        ("Послание к Галатам, глава четыре.", "Послание к Галатам, глава четвёртая."),
        ("в семь главе", "в седьмой главе"),
        ("в стихе двадцать пять, где", "в стихе двадцать пятом, где"),
        ("В этой главе семь обещаний", "В этой главе семь обещаний"),
        ("семь глав и три стиха", "семь глав и три стиха"),
        ("двадцать один стих", "двадцать один стих"),
        ("стих один из самых известных", "стих один из самых известных"),
        # counts stay counts, people stay people
        ("7 глав, 3 стиха, 2 главы", "семь глав, три стиха, две главы"),
        ("у Иакова 12 сыновей", "у Иакова двенадцать сыновей"),
        ("взял Петра, Иакова и Иоанна 3 раза", "взял Петра, Иакова и Иоанна три раза"),
        ("с 6 до 8 вечера", "с шесть до восемь вечера"),
    ],
)
def test_references_and_dates_agree_with_their_noun(written, spoken):
    assert norm(written) == spoken


@pytest.mark.parametrize(
    ("written", "spoken"),
    [  # owner, live 2026-12-20: these sentences were never spoken
        ("И tick tock и YouTube, вы", "И Тик-Ток и Ютуб, вы"),
        ("А я купил вот такой старый Ford Bronco II,", "А я купил вот такой старый Форд Бронко два,"),
        ("журнал Time, за 25 лет", "журнал Тайм, за двадцать пять лет"),
        ("на Его plecháh", "на Его плечах"),
        ("дано в Бытие, в третьей главе", "дано в Бытии, в третьей главе"),
        ("из Исаия 7", "из Исаии, глава седьмая"),
        ("Бог в Исходе говорит", "Бог в Исходе говорит"),
    ],
)
def test_latin_words_are_heard_and_book_names_declined(written, spoken):
    assert norm(written) == spoken


def test_no_latin_letters_ever_reach_the_russian_voice():
    out = norm("спеть «Hark the Herald Angels Sing» и romanticize, exegerazo, O\u2019Brien")
    assert not re.search(r"[A-Za-z]", out) and out.startswith("спеть «")
