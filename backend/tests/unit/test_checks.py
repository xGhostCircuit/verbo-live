def test_english_who_left_inside_russian_is_flagged_for_a_retry():
    """Live 2026-12-06 (Precision): «Смотрите, не отвергните Того, Who говорит»."""
    from churchtranslate.translation.checks import check_translation  # noqa: PLC0415

    en = 'Notice he says there in verse 25, "See that you do not refuse Him who speaks."'
    bad = "Обратите внимание, что он говорит там, в стихе 25: «Смотрите, не отвергните Того, Who говорит»."
    good = "Обратите внимание, что он говорит там, в стихе 25: «Смотрите, не отвратитесь от говорящего»."
    assert "english_left" in {f.code for f in check_translation(en, bad)}
    assert "english_left" not in {f.code for f in check_translation(en, good)}
    # a song title kept in English is still only noted, not retried
    en2 = "We sang Amazing Grace."
    assert "english_left" not in {f.code for f in check_translation(en2, "Мы пели «Amazing Grace».")}
