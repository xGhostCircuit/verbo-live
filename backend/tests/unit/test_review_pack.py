"""Manual review pack (step 14, AI3): export, tolerant reply parsing, preview, apply as revisions only."""

from __future__ import annotations

from churchtranslate.contracts import ThoughtTranslation, TranslationStatus
from churchtranslate.sessions.review_pack import AUTHOR, apply, build_pack, parse_reply, preview


def tr(n: int, ru: str | None = "Привет", status=TranslationStatus.TRANSLATED) -> ThoughtTranslation:
    return ThoughtTranslation(thought_id=f"thg_{n}", session_id="s", sequence=n, source_segment_ids=[], start_s=n,
                              end_s=n + 1, en_text=f"Hello {n}", ru_text=ru, status=status)  # fmt: skip


def test_pack_numbers_translated_sentences_and_carries_the_instructions():
    pack = build_pack("Sunday", [tr(1), tr(2, None, TranslationStatus.FAILED), tr(3, "Мир")])
    assert "n=1\nEN: Hello 1\nRU: Привет" in pack and "n=3\nEN: Hello 3\nRU: Мир" in pack
    assert "n=2" not in pack and "Report ONLY items whose Russian is wrong" in pack


def test_reply_parsing_accepts_lines_arrays_and_fences_and_ignores_chatter():
    reply = """Sure! Here are the corrections:
```json
[{"n": 1, "ru": "Здравствуйте", "why": "greeting"}, {"n": 3, "ru": "Мир вам"}]
```
Also {"n": "4", "ru": "x"} and {"note": "not a correction"} and a broken {"n": 5, "ru": """
    found = parse_reply(reply)
    assert [o["n"] for o in found] == [1, 3, "4"]
    assert parse_reply("none") == []


def test_preview_flags_unusable_changes_and_apply_only_adds_revisions():
    thoughts = [tr(1), tr(2, "Мир")]
    reply = "\n".join([
        '{"n": 1, "ru": "Здравствуйте", "why": "more formal"}',
        '{"n": 2, "ru": "Мир"}',  # same as now
        '{"n": 9, "ru": "Нет"}',  # unknown number
        '{"n": 1, "ru": "Дубль"}',  # duplicate
        '{"n": 2, "ru": "  "}',  # empty, but n=2 already seen
    ])  # fmt: skip
    changes = preview(reply, thoughts)
    usable = [c for c in changes if not c.problem]
    assert [(c.n, c.new) for c in usable] == [(1, "Здравствуйте")]
    assert {c.problem for c in changes if c.problem} >= {"Same as the current Russian.",
                                                          "No sentence with this number in the session."}  # fmt: skip
    touched = apply(changes, thoughts)
    assert [t.thought_id for t in touched] == ["thg_1"]
    t = touched[0]
    assert t.ru_text == "Привет" and t.effective_ru == "Здравствуйте"  # model text kept; correction is a revision
    assert t.en_text == "Hello 1"
    assert t.revisions[-1].author == AUTHOR and t.revisions[-1].reason == "Imported review: more formal"
