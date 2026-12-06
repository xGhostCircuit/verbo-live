"""Owner 2026-12-06: "can we not translate things like um". Hesitation is removed from the text the translator gets;
the saved English source is never changed (rule 1)."""

from churchtranslate.translation.prompt import build_messages, without_hesitation


def test_hesitation_sounds_are_removed_and_real_words_stay():
    said = "I'm going to read uh a portion of Scripture"
    assert without_hesitation(said) == "I'm going to read a portion of Scripture"
    assert without_hesitation("Um, so we, uh, come to the table. Hmm.") == "so we, come to the table."
    assert without_hesitation("We are summoned, umm, to the table") == "We are summoned, to the table"
    for real in ("Ah, Lord God!", "The umbrella was under the hummingbird", "The Lord is my shepherd", "Hum a hymn"):
        assert without_hesitation(real) == real
    assert without_hesitation("uh") == "uh"  # nothing else to translate: unchanged


def test_translator_gets_the_text_without_um_and_the_rule():
    msgs = build_messages("Okay, let's just double-check, um, the lyrics", [], glossary=[])
    assert "double-check, the lyrics" in msgs[1]["content"] and " um," not in msgs[1]["content"]
    assert "never write «э-э»" in msgs[0]["content"]
