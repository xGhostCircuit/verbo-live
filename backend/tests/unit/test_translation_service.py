from churchtranslate.contracts import FinalTranscriptSegment, TranslationStatus
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.service import ThoughtGrouper, TranslationService
from tests.conftest import FakeTranslator


def seg(seq, text, start, end=None, para=False):
    return FinalTranscriptSegment(session_id="s", sequence=seq, start_s=start, end_s=end or start + 2,
                                  verbatim_text=text, readable_text=text, paragraph_start=para, words=[],
                                  asr_provider="t", asr_model="t")  # fmt: skip


SERMON = [
    "Missions is not just something that we do overseas.",
    "Amen.",
    "Turn with me to Psalm 68.",
    "Let God arise, let his enemies be scattered.",
    "Why does this matter?",
    "and the Lord said",
    "Because he is the father of the fatherless.",
]


def test_every_segment_lands_in_exactly_one_thought_in_order():
    g = ThoughtGrouper("s", TranslationSettings(min_words=8, max_sentences=3))
    thoughts = []
    segs = [seg(i, t, i * 3.0, para=(i == 4)) for i, t in enumerate(SERMON)]
    for s in segs:
        thoughts += g.add(s)
    thoughts += g.flush()
    covered = [sid for t in thoughts for sid in t.source_segment_ids]
    assert covered == [s.segment_id for s in segs]  # exactly once, original order
    assert [t.sequence for t in thoughts] == list(range(len(thoughts)))
    assert " ".join(t.en_text for t in thoughts) == " ".join(SERMON)


def test_short_sentence_waits_for_more_but_pause_releases_it():
    g = ThoughtGrouper("s", TranslationSettings(min_words=12, hold_s=1.5))
    assert g.add(seg(0, "Amen.", 0.0, 0.5)) == []  # too short alone
    assert g.tick(1.0) == []  # pause not long enough yet
    released = g.tick(2.1)
    assert len(released) == 1 and released[0].en_text == "Amen."


def test_paragraph_break_and_max_sentences_split_thoughts():
    g = ThoughtGrouper("s", TranslationSettings(min_words=60, max_sentences=2))
    out = g.add(seg(0, "One two.", 0)) + g.add(seg(1, "Three four.", 2)) + g.add(seg(2, "Five.", 4))
    assert [t.en_text for t in out] == ["One two. Three four."]
    out = g.add(seg(3, "New topic.", 20, para=True))
    assert [t.en_text for t in out] == ["Five."]


async def test_retry_then_visible_failure_never_skipped_and_order_kept():
    emitted = []

    async def emit(t):
        emitted.append((t.sequence, t.status, t.ru_text, t.error))

    tr = FakeTranslator(fail_on={"retry me": 1, "always fails": 99})
    svc = TranslationService(tr, TranslationSettings(), emit)
    svc.start()
    g = ThoughtGrouper("s", TranslationSettings(min_words=1, max_sentences=1))
    for i, text in enumerate(["First sentence.", "Please retry me.", "This always fails.", "Last one."]):
        for t in g.add(seg(i, text, i * 2.0)):
            await svc.submit(t)
    await svc.drain()
    final = [e for e in emitted if e[1] != TranslationStatus.PENDING]
    assert [e[0] for e in final] == [0, 1, 2, 3]
    assert final[1][1] == TranslationStatus.TRANSLATED and final[1][2] == "RU[Please retry me.]"
    assert final[2][1] == TranslationStatus.FAILED and final[2][3] == "simulated failure"
    assert final[3][1] == TranslationStatus.TRANSLATED
    assert svc.completed == 3 and svc.failed == 1


async def test_previous_translations_are_passed_as_context():
    async def emit(_t):
        pass

    class Russian(FakeTranslator):  # a line left in Latin letters never becomes context (live 2026-12-20)
        async def complete(self, messages, max_tokens=512):
            c = await super().complete(messages, max_tokens)
            c.text = {"RU[God is good.]": "Бог благ.", "RU[All the time.]": "Всегда."}.get(c.text, "И всегда.")
            return c

    tr = Russian()
    svc = TranslationService(tr, TranslationSettings(context_segments=2), emit)
    svc.start()
    g = ThoughtGrouper("s", TranslationSettings(min_words=1, max_sentences=1))
    for i, text in enumerate(["God is good.", "All the time.", "And all the time."]):
        for t in g.add(seg(i, text, i * 2.0)):
            await svc.submit(t)
    await svc.drain()
    last_prompt = tr.calls[-1][-1]["content"]
    assert "Бог благ." in last_prompt and "Всегда." in last_prompt


def test_waiting_thought_is_held_while_speech_continues_then_joined():
    """Regression (live test): a contrast split across sentences must reach the translator together."""
    g = ThoughtGrouper("s", TranslationSettings(min_words=12, hold_s=1.5, max_hold_s=8.0))
    assert g.add(seg(0, "This is not an emotional issue, a logical issue.", 0.0, 3.0)) == []
    assert g.tick(5.5, speech_pending=True) == []  # pause elapsed but the preacher is still talking
    out = g.add(seg(1, "It's a theological issue.", 3.5, 5.0))
    assert [t.en_text for t in out] == ["This is not an emotional issue, a logical issue. It's a theological issue."]


def test_hold_is_bounded_even_if_speech_never_stops():
    g = ThoughtGrouper("s", TranslationSettings(min_words=12, hold_s=1.5, max_hold_s=8.0))
    g.add(seg(0, "Amen.", 0.0, 1.0))
    assert g.tick(8.0, speech_pending=True) == []
    assert len(g.tick(9.1, speech_pending=True)) == 1


async def test_looping_output_is_retried():
    from churchtranslate.translation.providers import Completion  # noqa: PLC0415

    class Loopy(FakeTranslator):
        async def complete(self, messages, max_tokens=512):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return Completion("да да да да да да", "", 1, 2, 3, 1, 0, "stop")
            return Completion("Да, это так.", "", 1, 2, 3, 1, 0, "stop")

    out = []

    async def emit(t):
        out.append(t)

    svc = TranslationService(Loopy(), TranslationSettings(), emit)
    svc.start()
    g = ThoughtGrouper("s", TranslationSettings(min_words=1))
    for t in g.add(seg(0, "Yes, that is so.", 0)):
        await svc.submit(t)
    await svc.drain()
    final = out[-1]
    assert final.ru_text == "Да, это так." and final.attempts == 2


class ScriptedPair:
    """TEST FIXTURE: plays translator and reviewer from scripts keyed by English text."""

    name = "scripted"
    model = "fixture"

    def __init__(self, translations, reviews=None):
        self.translations = {k: list(v) for k, v in translations.items()}  # en -> successive outputs
        self.reviews = reviews or {}  # ru -> json verdict string
        self.review_calls = 0
        self.translate_calls = 0

    async def start(self):
        pass

    async def stop(self):
        pass

    async def complete(self, messages, max_tokens=512):
        from churchtranslate.translation.providers import Completion  # noqa: PLC0415

        if messages[0]["content"].startswith("You are a strict reviewer"):
            self.review_calls += 1
            ru = messages[-1]["content"].rsplit("Russian translation:\n", 1)[-1]
            raw = self.reviews.get(ru, '{"verdict": "ok", "problems": []}')
            return Completion(raw, raw, 1, 2, 3, 1, 0, "stop")
        self.translate_calls += 1
        en = messages[1]["content"].rsplit("CURRENT segment to translate:\n", 1)[-1].split("\n")[0]
        outs = self.translations[en]
        text = outs.pop(0) if len(outs) > 1 else outs[0]
        return Completion(text, text, 1, 2, 3, 1, 0, "stop")


async def _run_one(pair, en, mode="balanced"):
    out = []

    async def emit(t):
        out.append(t)

    svc = TranslationService(pair, TranslationSettings(verification_mode=mode), emit)
    svc.start()
    for t in ThoughtGrouper("s", TranslationSettings(min_words=1)).add(seg(0, en, 0)):
        await svc.submit(t)
    await svc.drain()
    return out[-1], svc


async def test_reviewer_meaning_changed_is_flagged_not_auto_applied():
    en = "This is not an emotional issue, a logical issue."
    good = "Это не эмоциональный вопрос, не логический вопрос."
    pair = ScriptedPair(
        {en: [good]},
        {
            good: '{"verdict":"problem","problems":[{"type":"meaning_changed",'
            '"english":"a logical issue","russian":"не логический","explain":"x"}]}'
        },
    )
    t, _svc = await _run_one(pair, en)
    assert t.ru_text == good  # the correct translation is NOT replaced on the reviewer's word
    assert pair.translate_calls == 1 and t.needs_attention
    assert any(f.source == "reviewer" and f.code == "verifier_meaning_changed" for f in t.flags)


async def test_missing_negation_is_retried_with_feedback_and_fixed():
    en = "God did not abandon you."
    pair = ScriptedPair({en: ["Бог оставил вас.", "Бог не оставил вас."]})
    t, svc = await _run_one(pair, en)
    assert t.ru_text == "Бог не оставил вас." and t.verification["kept"] == "retry"
    assert not t.needs_attention and svc.fixed == 1


async def test_worse_retry_is_discarded():
    en = "God did not abandon you in 1990."
    first = "Бог оставил вас в 1990 году."  # negation missing
    pair = ScriptedPair({en: [first, "Бог оставил."]})  # retry is worse: still no negation, number lost
    t, _ = await _run_one(pair, en)
    assert t.ru_text == first and t.verification["kept"] == "first" and t.needs_attention


async def test_fast_mode_never_runs_the_reviewer_and_maximum_reviews_everything():
    en_plain = "We gathered for worship."
    pair = ScriptedPair({en_plain: ["Мы собрались на богослужение."]})
    await _run_one(pair, en_plain, mode="fast")
    assert pair.review_calls == 0
    await _run_one(pair, en_plain, mode="balanced")
    assert pair.review_calls == 0  # low-risk sentence: no review in balanced mode
    await _run_one(pair, en_plain, mode="maximum")
    assert pair.review_calls == 1


async def test_unusable_reviewer_output_never_blocks_translation():
    en = "If you confess, you will be saved."
    ru = "Если исповедуете, будете спасены."
    pair = ScriptedPair({en: [ru]}, {ru: "I think it is fine but"})
    t, _ = await _run_one(pair, en)
    assert t.status == TranslationStatus.TRANSLATED and t.ru_text == ru
    assert t.verification["verdict"] == "unknown" and not t.needs_attention


async def test_review_is_skipped_visibly_when_translations_queue_up():
    import asyncio  # noqa: PLC0415

    sentences = [f"God is faithful in season {i}." for i in range(4)]  # 'God' makes them review-worthy
    pair = ScriptedPair({s: [f"Бог верен в каждом сезоне {i}."] for i, s in enumerate(sentences)})
    out = []

    async def emit(t):
        if t.status != TranslationStatus.PENDING:
            out.append(t)

    svc = TranslationService(pair, TranslationSettings(verification_mode="balanced", review_backlog_limit=1), emit)
    g = ThoughtGrouper("s", TranslationSettings(min_words=1, max_sentences=1))
    for i, s in enumerate(sentences):  # submit all before the worker starts: a backlog exists
        for t in g.add(seg(i, s, i * 2.0)):
            await svc.submit(t)
    svc.start()
    await svc.drain()
    await asyncio.sleep(0)
    skipped = [t for t in out if t.verification.get("review_skipped") == "busy"]
    assert skipped and svc.review_skipped == len(skipped)
    assert out[-1].verification.get("reviewed")  # queue empty again -> review resumes
    assert [t.sequence for t in out] == [0, 1, 2, 3]  # nothing dropped, order kept


class PromptSpy(ScriptedPair):
    """TEST FIXTURE: records the translator prompts."""

    def __init__(self, translations, reviews=None):
        super().__init__(translations, reviews)
        self.prompts: list[str] = []

    async def complete(self, messages, max_tokens=512):
        if not messages[0]["content"].startswith("You are a strict reviewer"):
            self.prompts.append(messages[1]["content"])
        return await super().complete(messages, max_tokens)


async def test_synodal_renumbering_is_given_to_the_translator_and_not_flagged():
    en = "Turn with me to Psalm 68, verse 1."
    pair = PromptSpy({en: ["Откройте со мной Псалом 67, стих 2."]})
    t, _svc = await _run_one(pair, en)
    assert "Synodal «Псалом 67:2»" in pair.prompts[0]
    assert "Да восстанет Бог" in pair.prompts[0]  # verified Synodal text, not model memory
    assert [s.en_ref for s in t.scripture] == ["Psalm 68:1"]
    assert t.scripture[0].syn_ref == "Псалом 67:2" and t.scripture[0].renumbered
    assert not [f for f in t.flags if f.code == "number_missing"]  # 68 -> 67 and 1 -> 2 are correct
    assert pair.translate_calls == 1  # no needless retry


async def test_a_really_missing_number_is_still_flagged_next_to_a_reference():
    en = "Psalm 68 was written by 3 people."
    pair = PromptSpy({en: ["Псалом 67 был написан людьми."]})
    t, _svc = await _run_one(pair, en)
    assert any(f.code == "number_missing" and "3" in f.message for f in t.flags)


async def test_follow_up_verse_uses_the_previous_reference():
    out = []

    async def emit(t):
        out.append(t)

    first, second = "Open your Bibles to Romans chapter 16.", "Look at verse 25."
    pair = PromptSpy({first: ["Откройте Библии на Послании к Римлянам, глава 14."],
                      second: ["Посмотрите на стих 24."]})  # fmt: skip
    svc = TranslationService(pair, TranslationSettings(), emit)
    svc.start()
    g = ThoughtGrouper("s", TranslationSettings(min_words=1))
    for i, en in enumerate((first, second)):
        for t in g.add(seg(i, en, i * 3.0)):
            await svc.submit(t)
    await svc.drain()
    done = [t for t in out if t.status == TranslationStatus.TRANSLATED]
    assert done[1].scripture[0].en_ref == "Romans 16:25"
    assert done[1].scripture[0].syn_ref == "Послание к Римлянам 14:24" and done[1].scripture[0].relative


async def test_no_reference_means_no_scripture_section():
    en = "God is good all the time."
    pair = PromptSpy({en: ["Бог благ всегда."]})
    t, _svc = await _run_one(pair, en)
    assert t.scripture == [] and "Synodal" not in pair.prompts[0]


async def test_an_added_word_is_retried_and_the_faithful_retry_kept():
    """Live test 2026-11-14: 'the fatherless and for orphans' became «сиротах и вдовах» (widows added)."""
    en = "God established laws for the care of the fatherless and for orphans."
    added = "Бог установил законы о заботе о сиротах и вдовах."
    faithful = "Бог установил законы о заботе о лишённых отца и о сиротах."
    pair = ScriptedPair(
        {en: [added, faithful]},
        {
            added: '{"verdict":"problem","problems":[{"type":"addition","english":"",'
            '"russian":"вдовах","explain":"widows is not in the source"}]}'
        },
    )
    t, svc = await _run_one(pair, en)
    assert t.ru_text == faithful and t.verification["kept"] == "retry"
    assert not t.needs_attention and svc.fixed == 1


async def test_added_chto_in_quote_is_retried_and_fixed():
    en = "You would say, well, we worship God."
    bad, good = "Вы бы сказали: «Что мы поклоняемся Богу».", "Вы бы сказали: «Ну, мы поклоняемся Богу»."
    pair = ScriptedPair({en: [bad, good]})
    t, svc = await _run_one(pair, en)
    assert t.ru_text == good and t.verification["kept"] == "retry"
    assert svc.fixed == 1
