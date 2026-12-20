"""Fixes from the live service of 2026-12-20 (real sentences of that day; the Claude here is a fake, rule 4)."""

import pytest

from churchtranslate.bible.read_aloud import said_twice
from churchtranslate.contracts import ThoughtTranslation
from churchtranslate.paid.chain import EN_COMMA_AFTER_S, EN_SENTENCE_MAX_S, WithLocalBackup, split_joined
from churchtranslate.paid.claude import EN_RU_RULES
from churchtranslate.paid.second_hearing import second_hearing
from churchtranslate.settings.schema import AppSettings
from churchtranslate.translation.checks import check_translation, not_russian
from churchtranslate.translation.prompt import SYSTEM_RULES, build_messages, without_restarts
from churchtranslate.translation.providers import Completion
from churchtranslate.translation.service import AUTO_FIX_CODES, TranslationService


def split(*parts):
    return split_joined(list(parts), EN_SENTENCE_MAX_S, EN_COMMA_AFTER_S, whole_phrases=True)


def test_a_piece_never_ends_on_an_unfinished_word():
    ready, rest = split((0.0, 6.0, "we lift up our voices and we saw the"))
    assert ready is not None and ready[2] == "we lift up our voices and we saw" and rest[0][2] == "the"
    assert ready[1] == rest[0][0]  # no time lost between them


def test_a_comma_after_one_word_is_no_place_to_cut():
    assert split((0.0, 4.0, "To, to glorify your name"))[0] is None
    ready, rest = split((0.0, 4.0, "When the fullness of time had come, God sent"))
    assert ready is not None and ready[2] == "When the fullness of time had come," and rest[0][2] == "God sent"


def test_unfinished_words_alone_are_still_sent_in_the_end():
    assert split((0.0, 6.0, "and the"))[0] is None
    assert split((0.0, 9.5, "and the")) == ((0.0, 9.5, "and the"), [])  # never omitted (rule 1)


def test_russian_to_english_joining_is_unchanged():
    assert split_joined([(0.0, 7.5, "он вошёл в дом и")])[0] == (0.0, 7.5, "он вошёл в дом и")


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        ("I want, I want to look at it", "I want to look at it"),
        ("through the, through the intersection", "through the intersection"),
        ("I don't, I don't know why", "I don't know why"),
        ("It, it, it separates him", "It separates him"),
        ("speaking of, of, of babies", "speaking of babies"),
        # on purpose, or correct English: untouched
        ("Holy, holy, holy is the Lord", "Holy, holy, holy is the Lord"),
        ("My God, my God, why have you forsaken me?", "My God, my God, why have you forsaken me?"),
        ("He is risen, he is risen indeed", "He is risen, he is risen indeed"),
        ("Truly, truly, I say to you", "Truly, truly, I say to you"),
        ("no, no, never", "no, no, never"),
        ("he said that that man", "he said that that man"),
        ("God sent forth his Son. God sent forth his Son.", "God sent forth his Son. God sent forth his Son."),
    ],
)
def test_accidental_restarts_go_and_deliberate_repeats_stay(said, shown):
    assert without_restarts(said) == shown
    assert build_messages(said, [], glossary=[])[1]["content"].endswith(shown)


@pytest.mark.parametrize(
    ("en", "ru", "code"),
    [
        ("it doesn't take long to see that everyone believed", "никто из них не верил в это", "negation_moved"),
        ("the ability of mass media.", "the They ability of mass media.", "not_translated"),
        ("he's a natural man", "он был бы natural человеком", "english_left"),
        ("upon his shoulder", "на Его plecháh", "broken_word"),
        ("will overshadow you", "осенит тебя, и Ты, Тебя, Твой", "rule_spoken"),
    ],
)
def test_todays_wrong_lines_are_caught_and_retried(en, ru, code):
    assert code in {f.code for f in check_translation(en, ru)} and code in AUTO_FIX_CODES


def test_ordinary_lines_raise_none_of_the_new_flags():
    new = {"negation_moved", "not_translated", "english_left", "broken_word", "rule_spoken"}
    for en, ru in [("I don't know anything", "Я ничего не знаю"), ("Nobody came", "Никто не пришёл"),
                   ("He never left us", "Он никогда не оставлял нас"), ("I bought a Ford", "Я купил Ford"),
                   ("YouTube", "YouTube")]:  # fmt: skip
        assert not new & {f.code for f in check_translation(en, ru)}
    assert not not_russian("Я купил старый Ford Bronco II") and not_russian("I bought an old Ford")
    assert "Ты, Тебя, Твой" not in EN_RU_RULES  # these words were spoken


class Fake:
    name = model = "fake"
    cost_usd = 0.0

    def __init__(self, text):
        self.text = text

    async def complete(self, _messages, max_tokens=512):
        return Completion(text=self.text, raw=self.text, first_token_ms=None, total_ms=1.0, generation_tokens=1,
                          generation_tps=None, peak_memory_gb=None, finish_reason="stop")  # fmt: skip


async def test_an_english_answer_is_translated_by_the_local_model_and_claude_is_not_rested():
    t = WithLocalBackup(Fake("the They ability of mass media."), Fake("возможности массмедиа."), to_russian=True)
    msgs = [{"role": "system", "content": SYSTEM_RULES}, {"role": "user", "content": "x"}]
    for _ in range(4):
        assert (await t.complete(msgs)).text == "возможности массмедиа."
    assert not t.resting and t.backup_used == 4


def test_the_first_word_of_a_piece_is_compared_although_pieces_overlap_a_little():
    heard = "we saw the glory of it God I pray that you would continue to draw us"
    words = [(w, 10 + i * 0.4, 10.3 + i * 0.4) for i, w in enumerate(heard.split())]
    out = second_hearing("You got to pray that you would continue to draw us", 12.35, 16.5, words,
                         ("we saw the glory of it", 10.0))  # fmt: skip
    assert out is not None and out.startswith("{You got to / God I}")


async def test_a_line_with_english_left_in_it_is_no_context_for_the_next_one():
    async def emit(_t):
        pass

    for answer, kept in (("мы склонны romanticize всю картину", 0), ("мы склонны приукрашивать всю картину", 1)):
        sv = TranslationService(Fake(answer), AppSettings().translation, emit, review=False)
        t = ThoughtTranslation(session_id="s", sequence=1, source_segment_ids=[], start_s=0, end_s=3,
                               en_text="we tend to romanticize the whole picture", source_language="en",
                               target_language="ru")  # fmt: skip
        await sv._translate(t)  # noqa: SLF001
        assert t.ru_text == answer and len(sv.history) == kept  # still spoken and saved either way


ADOPTION = "дабы нам получить усыновление."


def test_a_verse_and_the_translators_own_version_of_it_is_caught():
    said = "That we might receive the adoption as sons."
    assert said_twice(ADOPTION, f"«{ADOPTION}» Чтобы мы получили усыновление как сыновья.", said)
    assert not said_twice(ADOPTION, f"«{ADOPTION}»", said)
    # he said it twice himself: both stay
    assert not said_twice(
        ADOPTION, f"«{ADOPTION}» Чтобы мы получили усыновление.", f"{said} So we receive the adoption."
    )


async def test_when_he_only_reads_and_the_answer_is_double_the_verse_itself_is_spoken():
    async def emit(_t):
        pass

    for sentence, want in (
        ("That we might receive the adoption as sons.", ADOPTION),
        ("It is for this reason, my dear friends, that we might receive the adoption as sons, you see.", None),
    ):
        answer = f"«{ADOPTION}» Чтобы мы получили усыновление как сыновья."
        sv = TranslationService(Fake(answer), AppSettings().translation, emit, review=False)
        for i, en in enumerate(("Galatians chapter 4 verse 5.", sentence)):
            t = ThoughtTranslation(session_id="s", sequence=i, source_segment_ids=[], start_s=i * 4, end_s=i * 4 + 3,
                                   en_text=en, source_language="en", target_language="ru")  # fmt: skip
            await sv._translate(t)  # noqa: SLF001
        assert t.ru_text == (want or answer)  # his own words around it are never dropped
