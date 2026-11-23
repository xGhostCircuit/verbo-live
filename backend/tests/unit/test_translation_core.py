from churchtranslate.translation.checks import check_translation
from churchtranslate.translation.prompt import SYSTEM_RULES, build_messages, clean_output, load_glossary, relevant_terms


def codes(en, ru):
    return {f.code for f in check_translation(en, ru)}


def test_negation_dropped_is_flagged():
    assert "negation_missing" in codes("God did not abandon you.", "Бог оставил вас.")
    assert "negation_missing" not in codes("God did not abandon you.", "Бог не оставил вас.")
    assert "negation_missing" not in codes("There is nothing we can do.", "Мы ничего не можем сделать.")


def test_numbers_must_survive_including_thousands_separators():
    assert "number_missing" in codes("about 340 ,000 children", "около 34 000 детей")
    assert "number_missing" not in codes("about 340 ,000 children", "около 340 000 детей")
    assert "number_missing" not in codes(
        "The statistic is actually 82 percent.", "На самом деле статистика — 82 процента."
    )


def test_untranslated_english_and_length_flags():
    assert "untranslated_english" in codes("Grace is a gift.", "Grace — это дар.")
    assert "untranslated_english" not in codes("He studied at Harvard.", "Он учился в Гарварде.")
    assert "too_short" in codes("If you confess with your mouth you will be saved by grace", "Спасены.")
    assert codes("", "") == {"empty"}


def test_glossary_prefers_longest_phrase_and_matches_plurals():
    g = load_glossary()
    terms = [t.en for t in relevant_terms("They carried the Ark of the Covenant; we are sinners saved by grace.", g)]
    assert "Ark of the Covenant" in terms and "covenant" not in terms
    assert "grace" in terms and "sinners" in terms


def test_prompt_contains_rules_context_glossary_and_current_segment():
    msgs = build_messages("God so loved the world.", [("Turn to John 3.", "Откройте Иоанна 3.")])
    system, user = msgs[0]["content"], msgs[1]["content"]
    assert "Never summarize" in system and "negation" in system
    assert "do NOT translate again" in user and "Откройте Иоанна 3." in user
    assert user.rstrip().endswith("God so loved the world.")


def test_clean_output_strips_reasoning_and_wrappers_only():
    assert clean_output("<think>hmm</think>\nБог есть любовь.") == "Бог есть любовь."
    assert clean_output("«Бог есть любовь.»") == "Бог есть любовь."
    assert clean_output("Он сказал: «Иди» и ушёл.") == "Он сказал: «Иди» и ушёл."


def test_scaled_number_ranges_are_not_false_alarms():
    assert "number_missing" not in codes("between 12 and 15 ,000 children", "от 12 000 до 15 000 детей")
    assert "number_missing" in codes("Psalm 68", "псалом 67")  # changed reference is still caught


def test_generation_loop_is_detected():
    loop = "Мы хотим, мы хотим по-настоящему по-настоящему по-настоящему по-настоящему по-настоящему любить"
    assert "repetition_loop" in codes("We want to love on them.", loop)
    assert "repetition_loop" not in codes("Holy, holy, holy.", "Свят, свят, свят.")


def test_russian_scale_words_count_as_numbers():
    assert "number_missing" not in codes("about 70 to 100 ,000 waiting", "около 70–100 тысяч ожидают")
    assert "number_missing" not in codes("between 12 and 15 ,000 children", "от 12 до 15 тысяч детей")


def test_quote_starting_with_added_chto_is_flagged():
    en = "If we were to ask you who or what do you worship, you would say, well, we worship God."
    bad = "Если бы мы спросили вас: «Кому или чему вы поклоняетесь?», вы бы сказали: «Что мы поклоняемся Богу»."
    good = "Если бы мы спросили вас: «Кому или чему вы поклоняетесь?», вы бы сказали: «Ну, мы поклоняемся Богу»."
    assert "quote_word_added" in {f.code for f in check_translation("you would say, well, we worship God", bad)}
    assert "quote_word_added" not in {f.code for f in check_translation(en, good)}
    # A real "what" question in the quote is fine.
    assert "quote_word_added" not in {
        f.code for f in check_translation("He asked: what is truth?", "Он спросил: «Что есть истина?»")
    }


def test_prompt_keeps_pronouns_for_people_lowercase_and_no_added_chto():
    assert "Господь взял его" in SYSTEM_RULES and "never add «Что»" in SYSTEM_RULES


def test_reviewer_must_find_a_real_difference_before_meaning_changed():
    # Live Scarlett 2i2 test 2026-11-17: 3 of 4 reviewer flags were faithful sentences (a question kept as a
    # question, a loose spoken phrase, a voiced thought). Measured on 88 labeled cases: false alarms 10 -> 3.
    from churchtranslate.translation.verify import REVIEW_RULES  # noqa: PLC0415

    assert "meaning_changed needs a real difference" in REVIEW_RULES
    assert "a question kept as a question" in REVIEW_RULES
