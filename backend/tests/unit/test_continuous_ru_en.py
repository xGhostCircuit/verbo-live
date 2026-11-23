"""Continuous English speech for Russian → English (owner 2026-11-18). On a pastor with long Russian sentences the
English voice was silent ~30% of the time (English is ~2/3 the length of the Russian), and Whisper's "…" at a
hesitation sent single words alone («встретить…» → "to meet…"). Russian → English only:
- whole sentences, a sentence end confirmed by the next committed word (~1 s, owner: "translate full sentences");
- the English voice speaks unhurried (0.85) while nothing is waiting.
English → Russian: the same sentence wait since 2026-11-19 (owner)."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from churchtranslate.asr.stabilizer import TimedWord
from churchtranslate.asr.streaming import Segmenter
from churchtranslate.contracts import FinalTranscriptSegment
from churchtranslate.settings.schema import AsrSettings, SpeechSettings, TranslationSettings
from churchtranslate.translation.adaptive_ru import RuAdaptiveGrouper, dependency_ru
from churchtranslate.tts.engines import ToneEngine
from churchtranslate.tts.player import ClockPlayer
from churchtranslate.tts.service import SpeechService


def split(text: str) -> list[str]:
    return text.split()


def timed(words: Sequence[str], start: float = 0.0, step: float = 0.45) -> list[TimedWord]:
    return [TimedWord(w, start + i * step, start + i * step + step, 0.9) for i, w in enumerate(words)]


def segmenter(language: str) -> Segmenter:
    return Segmenter("s", AsrSettings(language=language), "t", "t")  # type: ignore[arg-type]


def test_hesitation_dots_do_not_cut_a_russian_sentence():
    """Real (MGP recording 2026-11-18): «…чтобы мы были готовы… встретить… нечестивого лжеучителя…»."""
    seg = segmenter("ru")
    assert seg.add(timed(split("чтобы мы были готовы...")), 3.0, has_provisional=True, next_text=" Встретить") == []
    assert seg.add([TimedWord("встретить...", 2.0, 2.5, 0.9)], 3.5, has_provisional=True) == []
    out = seg.add(timed(split("нечестивого лжеучителя."), start=2.5), 6.0, has_provisional=False)
    assert [s.verbatim_text for s in out] == ["чтобы мы были готовы... встретить... нечестивого лжеучителя."]


def test_a_period_whisper_puts_mid_sentence_waits_for_the_next_committed_word():
    seg = segmenter("ru")
    # the provisional next word is still capitalized (Whisper lowercases it one pass later): do not trust it
    assert seg.add(timed(split("Это очень большая вещь.")), 3.0, has_provisional=True, next_text=" В") == []
    out = seg.add(timed(split("в нашей жизни. Дальше"), start=2.0), 4.0, has_provisional=True)
    assert [s.verbatim_text for s in out] == ["Это очень большая вещь. в нашей жизни."]


def test_a_real_sentence_end_is_finalized_by_the_next_sentence_or_a_pause():
    seg = segmenter("ru")
    assert seg.add(timed(split("В 10 стихе апостол Петр пишет.")), 3.0, has_provisional=True) == []
    out = seg.add([TimedWord("Они", 3.0, 3.3, 0.9)], 3.5, has_provisional=True)
    assert [s.verbatim_text for s in out] == ["В 10 стихе апостол Петр пишет."]
    seg2 = segmenter("ru")
    assert seg2.add(timed(split("Апостол Петр пишет...")), 1.5, has_provisional=True) == []
    assert len(seg2.add([], 4.0, has_provisional=False)) == 1  # the pastor stopped (2 s): no wait for a next word


def test_english_sentences_also_wait_for_the_next_word_since_2026_11_19():
    """Owner 2026-11-19 ("EN→RU whole sentences"): English → Russian confirms a sentence end like Russian → English."""
    seg = segmenter("en")
    assert seg.add(timed(split("This is a very large thing.")), 3.0, has_provisional=True, next_text=" In") == []
    out = seg.add(timed(split("in our lives. Then"), start=2.7), 4.5, has_provisional=True)
    assert [s.verbatim_text for s in out] == ["This is a very large thing. in our lives."]
    seg2 = segmenter("en")
    assert seg2.add(timed(split("We are saved by grace.")), 2.5, has_provisional=True) == []
    assert len(seg2.add([], 4.0, has_provisional=False)) == 1  # he stopped (1.5 s): no wait for a next word
    old = Segmenter("s", AsrSettings(language="en", whole_sentences_en=False), "t", "t")
    assert len(old.add(timed(split("We are saved by grace.")), 3.0, has_provisional=True)) == 1  # off: as before


def service(rate_setting: str) -> SpeechService:
    async def emit(*_args: object) -> None:
        return None

    return SpeechService(ToneEngine(), SpeechSettings(enabled=True), emit, ClockPlayer(), rate_setting=rate_setting)


def test_english_voice_is_unhurried_only_while_nothing_waits():
    svc = service("english_rate")
    a: Any = type("I", (), {"end_s": 0.0})()
    b: Any = type("I", (), {"end_s": 0.0})()
    svc.order.extend([a, b])
    assert svc._base_rate(a) == 1.1  # noqa: SLF001 - b waits behind a: normal English speed (+ catch-up)
    assert svc._base_rate(b) == 0.85  # noqa: SLF001 - nothing behind b: fill the time
    svc.s.english_rate = 0.8
    assert svc._base_rate(b) == 0.8  # noqa: SLF001 - never faster than the operator's own setting


def test_russian_voice_speed_is_unchanged():
    svc = service("rate")
    a: Any = type("I", (), {"end_s": 0.0})()
    svc.order.append(a)
    assert svc._base_rate(a) == 1.0  # noqa: SLF001 - English → Russian: as before


def ru_seg(i: int, text: str, start: float, end: float) -> FinalTranscriptSegment:
    return FinalTranscriptSegment(session_id="s", sequence=i, start_s=start, end_s=end, verbatim_text=text,
                                  readable_text=text, words=[], asr_provider="t", asr_model="t")  # fmt: skip


def test_a_long_unfinished_sentence_is_translated_whole_while_the_pastor_keeps_speaking():
    """Real (MGP recording 2026-11-18, a 33 s sentence): the first half waited 8 s (max_hold_s) and was translated
    alone ("…describes not simply people who"), then the rest."""
    g = RuAdaptiveGrouper("s", TranslationSettings())
    first = "И возвращаясь к словам апостола Петра, мы должны видеть, что он описывает не просто людей, которые"
    assert g.add(ru_seg(0, first, 382.8, 398.8)) == []
    for now in (400.0, 407.0, 410.0, 415.0):  # past the 8 s limit, the pastor still speaking
        assert g.tick(now, speech_pending=True) == []
    out = g.add(ru_seg(1, "духовно слабые, но тех, кто следует греховным желаниям.", 398.9, 416.2))
    assert len(out) == 1 and out[0].en_text.startswith("И возвращаясь") and out[0].en_text.endswith("желаниям.")


def test_an_unfinished_sentence_is_still_released_on_a_real_pause_or_after_the_longest_wait():
    g = RuAdaptiveGrouper("s", TranslationSettings())
    assert g.add(ru_seg(0, "Апостол Петр описывает людей, которые", 0, 4)) == []
    assert len(g.tick(6.0, speech_pending=False)) == 1  # the pastor stopped: translate what was said
    g2 = RuAdaptiveGrouper("s", TranslationSettings())
    assert g2.add(ru_seg(0, "Апостол Петр описывает людей, которые", 0, 4)) == []
    assert g2.tick(30.0, speech_pending=True) == []
    assert len(g2.tick(34.5, speech_pending=True)) == 1  # never waits forever


def test_a_sentence_cut_at_a_hesitation_waits_for_its_rest_while_the_pastor_speaks():
    """Real (MGP recording 2026-11-18): «…куда в конечном итоге могут привести…» | «греховные желания этого
    человека.» was spoken as two translations after a ~1 s hesitation."""
    g = RuAdaptiveGrouper("s", TranslationSettings())
    first = "чтобы мы видели, куда в конечном итоге могут привести..."
    assert g.add(ru_seg(0, first, 10, 14)) == []
    assert g.tick(17.0, speech_pending=True) == []
    out = g.add(ru_seg(1, "греховные желания этого человека.", 15, 17.5))
    assert len(out) == 1 and out[0].en_text == first + " греховные желания этого человека."
    g2 = RuAdaptiveGrouper("s", TranslationSettings())
    assert g2.add(ru_seg(0, first, 10, 14)) == []
    assert len(g2.tick(16.0, speech_pending=False)) == 1  # he really stopped there: translated, nothing lost


def test_english_voice_is_not_slowed_when_it_is_already_behind():
    """Live 2026-11-18 at 0.80: nothing was waiting, yet the voice was 20 s behind the pastor."""
    svc = service("english_rate")
    item: Any = type("I", (), {"end_s": 10.0})()
    svc.order.append(item)
    svc.audio_now = lambda: 12.0
    assert svc._base_rate(item) == 0.85  # noqa: SLF001 - 2 s behind: fill the time
    svc.audio_now = lambda: 30.0
    assert svc._base_rate(item) == 1.1  # noqa: SLF001 - 20 s behind: normal speed, catch-up on top


def test_a_short_breath_after_a_whisper_period_does_not_cut_a_russian_sentence():
    """Real (full sermon 2026-11-18): «…не осознавать, что он находится в рабстве. | собственных похотей.»."""
    seg = segmenter("ru")
    words = timed(split("но не осознавать, что он находится в рабстве."))
    end = words[-1].end
    assert seg.add(words, end + 0.5, has_provisional=True) == []
    assert seg.add([], end + 1.2, has_provisional=False) == []  # a breath: no new words yet, not an end
    out = seg.add(timed(split("собственных похотей."), start=end + 1.3), end + 2.5, has_provisional=True)
    out += seg.add([], end + 5.0, has_provisional=False)
    assert [s.verbatim_text for s in out] == ["но не осознавать, что он находится в рабстве. собственных похотей."]


def test_a_real_pause_ends_a_sentence_in_both_directions():
    seg = segmenter("ru")
    words = timed(split("Он находится в рабстве."))
    assert seg.add(words, words[-1].end + 1.2, has_provisional=False) == []
    assert len(seg.add([], words[-1].end + 2.1, has_provisional=False)) == 1
    en = segmenter("en")
    ew = timed(split("He is in slavery."))
    assert en.add(ew, ew[-1].end + 0.9, has_provisional=False) == []  # English → Russian waits 1.5 s since 11-19
    assert len(en.add([], ew[-1].end + 1.6, has_provisional=False)) == 1


def test_english_voice_counts_the_sentences_still_to_be_spoken_before_slowing_down():
    """Live 2026-11-18: each sentence looked close when prepared, yet the voice drifted 17 s behind at 0.80."""
    svc = service("english_rate")
    seg = type("S", (), {"duration_s": 9.0})()
    playing: Any = type("I", (), {"end_s": 10.0, "seg": seg})()
    nxt: Any = type("I", (), {"end_s": 12.0, "seg": type("S", (), {"duration_s": None})()})()
    svc.order.extend([playing, nxt])
    svc.audio_now = lambda: 13.0  # 1 s after nxt ended, but 9 s of English still to play before it
    assert svc._base_rate(nxt) == 1.1  # noqa: SLF001
    svc.order.clear()
    svc.order.append(nxt)
    assert svc._base_rate(nxt) == 0.85  # noqa: SLF001 - nothing ahead: close to the pastor, fill the time


def test_one_drawn_out_word_waits_for_the_rest_of_its_sentence():
    """Real (full sermon 2026-11-18): «мы» (2 s) | «знаем» | «исходя из Библии…» were spoken as "We", "know"."""
    g = RuAdaptiveGrouper("s", TranslationSettings())
    assert g.add(ru_seg(0, "мы", 441.5, 443.6)) == []
    assert g.tick(446.5, speech_pending=False) == []  # 3 s of silence: still one sentence
    assert g.add(ru_seg(1, "знаем", 443.7, 445.4)) == []
    out = g.add(ru_seg(2, "исходя из Библии, что Писание говорит о двух видах рабства.", 445.4, 452.0))
    assert len(out) == 1 and out[0].en_text.startswith("мы знаем исходя из Библии")
    g2 = RuAdaptiveGrouper("s", TranslationSettings())
    assert g2.add(ru_seg(0, "мы", 0, 2)) == []
    assert len(g2.tick(8.5, speech_pending=False)) == 1  # he really stopped: never held back forever


def test_grouping_limit_never_cuts_an_unfinished_sentence():
    """Live 2026-11-18: three sentences grouped while the translator was busy went out with the third half-said."""
    busy = {"v": True}
    g = RuAdaptiveGrouper("s", TranslationSettings(max_sentences=3), busy=lambda: busy["v"])
    assert g.add(ru_seg(0, "И самое страшное, они как в танке, в броне.", 0, 5)) == []
    assert g.add(ru_seg(1, "Они ничего не слышат, непробиваемые.", 5, 8)) == []
    assert g.add(ru_seg(2, "они даже не осознают, куда", 8, 10)) == []  # third, unfinished: keep it
    out = g.add(ru_seg(3, "направились.", 10, 11))
    assert len(out) == 1 and out[0].en_text.endswith("куда направились.")


def test_only_a_very_long_russian_sentence_is_spoken_in_parts():
    """Owner 2026-11-18: whole sentences, except one still going after a long time (this pastor: up to 33 s);
    owner 2026-11-19: that limit is 12 s (was 20 s; live, long sentences waited ~21 s)."""
    long_words = split(
        "И возвращаясь к словам апостола Петра, мы должны понимать, мы должны видеть, что апостол "
        "Петр здесь вот именно в этой главе он описывает не просто людей, которые духовно слабые."
    )
    seg = segmenter("ru")
    out = seg.add(timed(long_words, step=1.6), 40.0, has_provisional=True) + seg.flush(40.0)
    assert len(out) == 3 and all(p.end_s - p.start_s >= 12 for p in out)  # at a comma, or before «он …»
    assert out[0].verbatim_text.endswith("понимать,") and out[2].verbatim_text.startswith("он описывает")
    assert " ".join(s.verbatim_text for s in out) == " ".join(long_words)  # nothing dropped or added
    seg2 = segmenter("ru")  # the same words spoken in 10 s: one sentence
    assert len(seg2.add(timed(long_words, step=0.33), 40.0, has_provisional=True) + seg2.flush(40.0)) == 1
    g = RuAdaptiveGrouper("s", TranslationSettings())
    assert len(g.add(ru_seg(0, out[0].verbatim_text, out[0].start_s, out[0].end_s))) == 1  # part goes at once
    assert dependency_ru("И сказал Господь ученикам Своим: «Сие творите, ") is not None  # open quotation waits


# Real words (YouTube ru-sermon-A, 2026-11-18, 812-874 s): 62 s of Russian without one comma or period.
NO_PUNCTUATION = split(
    "и как не воевали мы там как мы не хотели этого делать все равно не разрешили это все равно не разрешили тогда "
    "мы пришли к директору школы и он сказал что этого делать нельзя и мы долго говорили с ним об этом но он стоял "
    "на своем и тогда мы поняли что надо молиться"
)


def test_a_long_russian_block_without_punctuation_is_spoken_in_parts():
    """Owner 2026-11-18 («split long blocks»): no comma for 12 s (20 s until 2026-11-19) → a part ends before a word
    starting a clause."""
    seg = segmenter("ru")
    out = seg.add(timed(NO_PUNCTUATION, step=1.2), 80.0, has_provisional=True) + seg.flush(80.0)
    assert len(out) >= 2
    assert all(s.end_s - s.start_s <= 30 for s in out)  # a part needs a clause start; none for 25 s here
    assert " ".join(s.verbatim_text for s in out).split() == NO_PUNCTUATION  # every word kept, in order, unchanged
    for a, b in pairwise(out):
        assert a.end_s - a.start_s >= 12  # never before 12 s
        assert b.verbatim_text.split()[0] in {"и", "а", "но", "тогда", "когда", "если", "мы", "он", "то", "вот"}
        assert a.verbatim_text.split()[-1] not in {"что", "и", "как", "не"}  # never «что ‖ он»


def test_a_short_block_without_punctuation_stays_whole_and_english_to_russian_is_unchanged():
    seg = segmenter("ru")
    words = NO_PUNCTUATION[:22]  # 11 s at 0.5 s a word
    assert len(seg.add(timed(words, step=0.5), 40.0, has_provisional=True) + seg.flush(40.0)) == 1
    en = segmenter("en")
    long_en = ("and we went to the principal and he said that we could not do it and we talked " * 4).split()
    assert len(en.add(timed(long_en, step=1.2), 90.0, has_provisional=True) + en.flush(90.0)) == 1


def test_a_long_unpunctuated_part_is_translated_without_waiting_for_its_end():
    """Live 2026-11-18: such blocks waited for their end plus 30 s (39 s, 28 s and 21 s of silence)."""
    g = RuAdaptiveGrouper("s", TranslationSettings())
    part = " ".join(NO_PUNCTUATION[:40])  # «… и он сказал что этого делать нельзя» — ends without a period
    out = g.add(ru_seg(0, part, 812.0, 834.0))
    assert len(out) == 1 and out[0].en_text == part
    g2 = RuAdaptiveGrouper("s", TranslationSettings())
    assert g2.add(ru_seg(0, "и как не воевали мы там как мы не хотели", 812.0, 820.0)) == []  # short: waits as before
    g3 = RuAdaptiveGrouper("s", TranslationSettings())
    assert g3.add(ru_seg(0, " ".join(NO_PUNCTUATION[:39]), 812.0, 834.0)) == []  # ends on «что»: waits for the rest


def test_the_english_voice_never_slows_down_for_a_long_sentence():
    """Live 2026-11-18: 22 s of Russian spoken at 0.80 took 34 s of English (+12 s the voice never won back)."""
    svc = service("english_rate")
    svc.audio_now = lambda: 30.0
    long_t: Any = type("T", (), {"start_s": 4.0, "end_s": 26.0})()
    short_t: Any = type("T", (), {"start_s": 22.0, "end_s": 28.0})()
    long_item: Any = type("I", (), {"end_s": 26.0, "thought": long_t})()
    short_item: Any = type("I", (), {"end_s": 28.0, "thought": short_t})()
    svc.order.append(long_item)
    assert svc._base_rate(long_item) == 1.1  # noqa: SLF001
    svc.order.clear()
    svc.order.append(short_item)
    assert svc._base_rate(short_item) == 0.85  # noqa: SLF001 - short and nothing waiting: unhurried as before


def test_a_long_part_whose_last_clause_is_short_is_not_held():
    """Live 2026-11-18 (YouTube ru-sermon-D, 158-204 s): two 22 s parts ending «…люди достигают этих целей,» and
    «…многие богатые,» waited for each other — 40 s of silence."""
    g = RuAdaptiveGrouper("s", TranslationSettings())
    a = ("нам говорят, стань успешным, зарабатывай много денег. добивайся высокого положения. стань известным и "
         "влиятельным. мир убеждает, что именно в этом заключается счастье и смысл жизни. но очень часто происходит "
         "совсем иначе. люди достигают этих целей,")  # fmt: skip
    out = g.add(ru_seg(0, a, 158.4, 180.5))
    assert len(out) == 1 and out[0].en_text == a
    g2 = RuAdaptiveGrouper("s", TranslationSettings())
    assert g2.add(ru_seg(0, "И сказал Господь: «Сие творите, люди мои, и ходите путями Моими,", 0, 22)) == []  # quote


def test_english_catch_up_uses_how_late_the_sentence_will_play():
    """Live 2026-11-18 (YouTube ru-sermon-C): prepared right after translation, sentences looked ~5 s late and were
    spoken at 1.10 while the voice was 25-40 s behind (46 s on average). Owner chose: real catch-up + up to 1.3."""
    from churchtranslate.tts.service import catch_up_rate  # noqa: PLC0415

    svc = service("english_rate")
    ahead = [type("I", (), {"end_s": 0.0, "seg": type("S", (), {"duration_s": 10.0})()})() for _ in range(3)]
    nxt: Any = type("I", (), {"end_s": 95.0, "seg": type("S", (), {"duration_s": None, "spoken_text": "x" * 150})()})()
    svc.order.extend([*ahead, nxt])
    svc.audio_now = lambda: 100.0  # 5 s after the pastor finished it, but 30 s of English still to play first
    assert svc._start_lag(nxt) == 35.0  # noqa: SLF001
    assert catch_up_rate(1.1, 35.0, svc.s, far=True) == 1.3
    assert catch_up_rate(1.1, 25.0, svc.s, far=True) == 1.255  # halfway from 1.21 (20 s) to 1.3 (30 s)
    assert catch_up_rate(1.1, 16.0, svc.s, far=True) == 1.21  # below 20 s: as before
    assert catch_up_rate(1.0, 35.0, svc.s) == 1.1  # English → Russian: unchanged (max +10%)


def test_spoken_filler_is_left_out_and_not_reported_as_omission():
    """Owner 2026-11-18: «ну», «вот», «то есть» as filler made the English 16% longer than the Russian."""
    from churchtranslate.translation.ru_en import SYSTEM_RULES_RU_EN  # noqa: PLC0415
    from churchtranslate.translation.ru_en_verify import REVIEW_RULES_RU_EN, check_ru_en  # noqa: PLC0415

    assert "Spoken filler is not content and is left out" in SYSTEM_RULES_RU_EN
    assert '«знаете, почему?» -> "do you know why?"' in SYSTEM_RULES_RU_EN
    assert "Spoken filler left out of the English is correct, not an omission" in REVIEW_RULES_RU_EN
    ru = "То есть, ну, вот, там, это самое, благодать, которую мы получили от Господа."
    assert not any(f.code == "too_short" for f in check_ru_en(ru, "The grace that we received from the Lord."))


def test_english_catch_up_counts_from_the_middle_of_a_long_sentence():
    """Run 2 of ru-sermon-C: a 21 s piece started 12 s after the pastor finished it (1.13×) while its words were
    ~33 s old. Owner 2026-11-18 chose: measure from the middle of the sentence (fix B)."""
    from churchtranslate.tts.service import catch_up_rate  # noqa: PLC0415

    svc = service("english_rate")
    thought = type("T", (), {"start_s": 218.0, "end_s": 239.0})()
    item: Any = type("I", (), {"end_s": 239.0, "thought": thought, "seg": type("S", (), {"duration_s": None})()})()
    svc.order.append(item)
    svc.audio_now = lambda: 251.0
    assert svc._start_lag(item) == 12.0  # noqa: SLF001 - from the end, as before
    assert svc._word_lag(item) == 22.5  # noqa: SLF001 - its words are on average 22.5 s old
    assert catch_up_rate(1.1, svc._word_lag(item), svc.s, far=True) > 1.21  # noqa: SLF001


def test_english_does_not_speed_up_when_it_is_about_to_run_out_of_words():
    """Run 3 of ru-sermon-C: sentences sped up to 1.2 with only 9 s / 19 s of English queued, then the voice waited
    3.8 s / 8.0 s for the pastor. Owner 2026-11-18: test normal speed when less than 20 s is left to say."""
    from churchtranslate.tts.service import CATCH_UP_MIN_LEFT_S  # noqa: PLC0415

    svc = service("english_rate")
    seg = type("S", (), {"duration_s": None, "spoken_text": "x" * 150, "started_at_ms": None})()
    item: Any = type("I", (), {"end_s": 239.0, "thought": None, "seg": seg})()
    svc.order.append(item)
    svc.audio_now = lambda: 251.0
    assert svc._left_to_say(item) == 10.0  # noqa: SLF001 - nothing ahead, 150 characters ≈ 10 s
    assert svc._left_to_say(item) < CATCH_UP_MIN_LEFT_S  # noqa: SLF001
    ahead = type(
        "I",
        (),
        {
            "end_s": 230.0,
            "thought": None,
            "seg": type("S", (), {"duration_s": 15.0, "spoken_text": "", "started_at_ms": None})(),
        },
    )()
    svc.order.appendleft(ahead)
    assert svc._left_to_say(item) == 25.0  # noqa: SLF001 - enough queued: catch-up as before
