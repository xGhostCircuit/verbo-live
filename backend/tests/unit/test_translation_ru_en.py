"""Russian → English translation (step RE2). Translator = TEST FIXTURE (FakeTranslator), not a real model."""

from __future__ import annotations

from churchtranslate.contracts import FinalTranscriptSegment, TranslationStatus
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.ru_en import (
    RuEnTranslationService,
    RuThoughtGrouper,
    build_messages_ru_en,
    clean_output_en,
)
from tests.conftest import FakeTranslator


def seg(i: int, text: str, start: float) -> FinalTranscriptSegment:
    return FinalTranscriptSegment(session_id="s", sequence=i, start_s=start, end_s=start + 2, verbatim_text=text,
                                  readable_text=text, words=[], asr_provider="t", asr_model="t")  # fmt: skip


SENTENCES = [
    "Братья и сестры, откройте Евреям, вторая глава.",
    "Христос пришел ради нас, и это благодать.",
    "Он сказал: «Я есмь путь и истина и жизнь».",
    "Разве это не благодать?",
]


def test_grouper_covers_every_russian_sentence_once_and_knows_russian_quotes():
    g = RuThoughtGrouper("s", TranslationSettings(min_words=6))
    thoughts = [t for i, x in enumerate(SENTENCES) for t in g.add(seg(i, x, i * 3.0))] + g.flush()
    ids = [i for t in thoughts for i in t.source_segment_ids]
    assert len(ids) == len(set(ids)) == len(SENTENCES)
    assert any(t.en_text.endswith("жизнь».") and t.release["reason"] == "complete" for t in thoughts)  # » ends it
    assert all((t.source_language, t.target_language) == ("ru", "en") for t in thoughts)


async def test_translates_in_order_and_a_failure_is_shown_never_skipped():
    out = []

    async def emit(t):
        if t.status != TranslationStatus.PENDING:
            out.append(t)

    fake = FakeTranslator(fail_on={"Разве": 5})  # fails every attempt for the last thought
    svc = RuEnTranslationService(fake, TranslationSettings(), emit)
    svc.start()
    g = RuThoughtGrouper("s", TranslationSettings(min_words=1, max_sentences=1))
    for i, x in enumerate(SENTENCES):
        for t in g.add(seg(i, x, i * 3.0)):
            await svc.submit(t)
    await svc.drain()
    assert [t.sequence for t in out] == [0, 1, 2, 3]
    assert out[-1].status == TranslationStatus.FAILED and out[-1].en_text == SENTENCES[-1]  # Russian kept, shown
    assert all(t.status == TranslationStatus.TRANSLATED for t in out[:3])
    translate = [m for m in fake.calls if "interpreter" in m[0]["content"]]
    review = [m for m in fake.calls if "strict reviewer of Russian-to-English" in m[0]["content"]]
    assert review  # balanced mode: risky thoughts («не», «Разве», «Христос») get the meaning review
    sys_prompt = translate[0][0]["content"]
    assert "from Russian into English" in sys_prompt and "не, ни, нет" in sys_prompt
    assert "Synodal" not in sys_prompt  # English → Russian rules are not used
    later = [m[1]["content"] for m in translate if "RU: Братья и сестры" in m[1]["content"]]
    assert later and "do NOT translate again" in later[0]  # earlier thoughts are context only
    # the fixture echoes the Russian back: the check catches it and one re-translation is tried, never silent
    assert all(any(f.code == "untranslated" for f in t.flags) for t in out[:3])
    assert any("Russian words left in the English" in m[-1]["content"] for m in translate)


def test_prompt_marks_context_and_current():
    m = build_messages_ru_en("Аминь.", [("Слава Богу.", "Praise God.")], topic="Благодать")
    user = m[1]["content"]
    assert (
        user.index("Sermon topic") < user.index("RU: Слава Богу.") < user.index("CURRENT segment to translate:\nАминь.")
    )


def test_clean_output():
    assert clean_output_en("<think>x</think>EN: God is good.") == "God is good."
    assert clean_output_en('"Grace."') == "Grace."


def test_checks_catch_the_clear_cut_errors():
    from churchtranslate.translation.ru_en_verify import check_ru_en, is_high_risk_ru  # noqa: PLC0415

    def codes(ru, en):
        return {f.code for f in check_ru_en(ru, en)}

    ru = "Если бы Адам прошел испытание, он не согрешил бы никогда."
    assert codes(ru, "If Adam had passed the test, he would never have sinned.") == set()
    assert "negation_missing" in codes(ru, "If Adam had passed the test, he would have sinned.")
    assert "condition_missing" in codes("Если вы верите, вы спасены.", "You believe, you are saved.")
    assert "number_missing" in codes("Их было 340 000 человек.", "There were 34,000 people.")
    assert codes("Их было 340 000 человек.", "There were 340,000 people.") == set()
    assert "question_lost" in codes("Разве это не благодать?", "This is not grace.")
    assert "too_short" in codes("Адам, помещенный в сад, чтобы научиться ходить с Богом в полном послушании.",
                                "Adam was in the garden.")  # fmt: skip
    assert "untranslated" in codes("Аминь.", "Amen, друзья.")
    assert codes("Не могли бы вы встать?", "Would you please stand?") == set()  # polite «не» is not a negation
    assert is_high_risk_ru("Он был сотворен безгрешным.", [])  # capital «Он»: who is meant? reviewed
    assert not is_high_risk_ru("Ну хорошо, друзья.", [])


def test_reviewer_answer_is_parsed_and_unclear_source_is_shown_not_changed():
    from churchtranslate.translation.ru_en_verify import _parse  # noqa: PLC0415

    raw = ('{"verdict": "problem", "problems": [{"type": "pronoun_error", "severity": "major", "russian": "Он делал",'
           ' "english": "He did", "explain": "Adam, not God"}, {"type": "source_unclear", "severity": "minor",'
           ' "russian": "так он усвоил", "english": "he learned", "explain": "likely missing не"}]}')  # fmt: skip
    r = _parse(raw)
    assert r.verdict == "problem"
    flags = {f.code: f for f in r.as_flags()}
    assert flags["verifier_pronoun_error"].severity == "high" and "He did" in flags["verifier_pronoun_error"].message
    assert flags["verifier_source_unclear"].severity == "low"  # the service raises it to medium (shown to operator)
    assert _parse("not json").verdict == "unknown"


def test_english_negation_without_not_is_accepted():
    from churchtranslate.translation.ru_en_verify import check_ru_en  # noqa: PLC0415

    ru = "И Христос совершил то, чего Адам не смог сделать."
    assert check_ru_en(ru, "And Christ accomplished what Adam was unable to do.") == []  # was a false alarm + bad retry
    assert check_ru_en("Он не прошел испытание.", "He failed the test.") == []
    # filler: a retry once turned this into "we see this image with you"
    assert check_ru_en("И вот здесь мы с вами видим этот образ.", "And here we see this image.") == []


def test_capitalized_pronoun_for_a_person_is_flagged_by_rule():
    from churchtranslate.translation.ru_en_verify import mark_capital_pronouns, pronoun_problems  # noqa: PLC0415

    marked, words = mark_capital_pronouns("Adam loved God and honored Him in everything He did. He never doubted.")
    assert marked == "Adam loved God and honored [1:him] in everything [2:he] did. He never doubted."  # 1st word kept
    assert words == ["Him", "He"]
    found = pronoun_problems('{"1": "God", "2": "Adam"}', words)
    assert [p["type"] for p in found] == ["pronoun_error"] and "Adam" in found[0]["explain"]
    assert pronoun_problems('{"1": "God", "2": "Christ"}', words) == []
    assert pronoun_problems("not json", words) == []
    assert mark_capital_pronouns("Christ walked. His Father sent Him.")[1] == ["Him"]


async def test_minor_reviewer_remark_never_triggers_a_retranslation():
    from churchtranslate.translation.ru_en_verify import RuEnVerifier  # noqa: PLC0415
    from churchtranslate.translation.verify import VerifierResult  # noqa: PLC0415

    class EnglishOnly(FakeTranslator):
        async def complete(self, messages, max_tokens=512):
            c = await super().complete(messages, max_tokens)
            c.text = "And so here, we can see this very image."
            return c

    async def minor(self, ru, en, context_ru=""):
        return VerifierResult("ok", [{"type": "omission", "severity": "minor", "russian": "with you", "explain": "x"}])

    out = []

    async def emit(t):
        if t.status != TranslationStatus.PENDING:
            out.append(t)

    RuEnVerifier.verify, saved = minor, RuEnVerifier.verify
    try:
        svc = RuEnTranslationService(EnglishOnly(), TranslationSettings(verification_mode="maximum"), emit)
        svc.start()
        g = RuThoughtGrouper("s", TranslationSettings(min_words=1))
        for t in g.add(seg(0, "И вот здесь мы с вами видим этот образ.", 0.0)):
            await svc.submit(t)
        await svc.drain()
    finally:
        RuEnVerifier.verify = saved
    assert out[0].verification["reviewed"] and not out[0].verification["retried"]
    assert out[0].ru_text == "And so here, we can see this very image."
