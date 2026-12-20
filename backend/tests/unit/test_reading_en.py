"""Live 2026-12-20: 11 of 24 Bible readings were paraphrased in Russian. Real words of that service (and of 11-29 and
12-06), without any model: which verse, which part of it, and nothing he did not read. Only the bundled KJV is used
here; with the ESV imported more is found."""

from __future__ import annotations

import time

import pytest

from churchtranslate.bible.english import EnglishBible
from churchtranslate.bible.reading_en import go_on, shared_finder, tokens
from churchtranslate.bible.references import ReferenceTracker, find_references
from churchtranslate.bible.store import SynodalBible
from churchtranslate.contracts import ThoughtTranslation
from churchtranslate.settings.schema import TranslationSettings
from churchtranslate.translation.service import TranslationService


class NoTranslator:
    model = "none"


class Pastor:
    """Says pieces one after another; keeps the service's Bible section for each."""

    def __init__(self) -> None:
        self.svc = TranslationService(NoTranslator(), TranslationSettings(), lambda t: None)  # type: ignore[arg-type]
        self.now, self.n = 0.0, 0

    def says(self, text: str, pause: float = 0.5) -> dict[str, str]:
        """Synodal label -> the words of it given to the translator as read in this piece."""
        self.now += pause
        start, self.now, self.n = self.now, self.now + len(text.split()) / 2.5, self.n + 1
        self.t = ThoughtTranslation(session_id="s", sequence=self.n, source_segment_ids=[], start_s=start,
                                    end_s=self.now, en_text=text)  # fmt: skip
        self.block = self.svc._scripture(self.t)  # noqa: SLF001 - the Bible part alone, no model
        read = [x for x in self.block.split("READING ALOUD")[-1].split("\n") if x.startswith("- ")]
        out = {x[2:].split(" (Russian")[0]: x.split("«", 1)[1].rstrip("»") for x in read if "READING" in self.block}
        assert set(out) == {s.syn_ref for s in self.t.scripture if s.read_aloud}
        return out


GAL, MAT, LUK = "Послание к Галатам", "Евангелие от Матфея", "Евангелие от Луки"


def test_a_passage_read_in_short_pieces_is_found_to_its_end():
    """09:17: verses 4-5 were found, 6-7 right after them paraphrased (a passage was remembered for 3 pieces)."""
    p = Pastor()
    p.says("We're in Galatians 4 this morning.")
    p.says("Start in verse four, but when the fullness of time,")
    assert p.says("of the time had come God sent forth His Son Born of a woman, born under the law to redeem those "
                  "that were under the law.")[f"{GAL} 4:5"] == "чтобы искупить подзаконных,"  # fmt: skip
    assert p.says("That we might receive the adoption as sons.") == {f"{GAL} 4:5": "дабы нам получить усыновление."}
    assert p.says("Because you are sons,") == {f"{GAL} 4:6": "А как вы - сыны,"}
    assert p.says("God has sent forth the Spirit of his Son into your hearts crying out Aber Father") == {
        f"{GAL} 4:6": "то Бог послал в сердца ваши Духа Сына Своего, вопиющего:"
    }
    p.says("Therefore you're no longer a slave but a son.")  # "slave" is only in the ESV, not bundled
    assert p.says("And if a son, then an heir of God Through Christ.")[f"{GAL} 4:7"].endswith(
        "то и наследник Божий через Иисуса Христа."
    )


def test_verse_six_goes_back_to_the_sermon_not_to_a_book_named_in_passing():
    """10:01: "verse six" became Ephesians 1:6, 09:40: "verse two" became Genesis 3:2."""
    p = Pastor()
    for text in ("I want to look at Galatians 4.", "so go back to Galatians 4.", "It says there in Galatians 4:5"):
        p.says(text)
    p.says("And sin entered in the world in Genesis chapter 3?", 200)
    p.says("This was the time appointed by the Father, it even goes with verse two where it says.", 100)
    assert [s.en_ref for s in p.t.scripture] == ["Galatians 4:2"]  # his words tell which verse two
    p.says("Of being a son of God, joint heirs with Jesus Christ, as Ephesians 1 talks about.", 300)
    p.says("we're brought into his family, but it goes on and says in verse six,", 20)
    assert not any("Ephesians" in s.en_ref for s in p.t.scripture) and "Ефес" not in p.block
    assert set(p.says("And because you are sons God has sent forth the Spirit of His Son into your hearts.")) == {
        f"{GAL} 4:6"
    }


def test_the_chapter_he_turned_to_still_wins_when_nothing_else_tells():
    p = Pastor()
    for _ in range(3):
        p.says("as we saw in Galatians 4")
    p.says("If you look at the genealogy of Jesus in Matthew chapter one", 60)
    p.says("You come down to verse sixteen And it reads this.", 5)
    assert [s.en_ref for s in p.t.scripture] == ["Matthew 1:16"]


@pytest.mark.parametrize(
    ("before", "text", "want"),
    [
        ("Matthew chapter 1", "Joseph Son of David, do not be afraid to take to you Mary your wife, for that which is "
         "conceived in her is of the Holy Spirit.", {f"{MAT} 1:20": "Иосиф, сын Давидов! не бойся принять Марию, жену "
                                                     "твою, ибо родившееся в Ней есть от Духа Святаго;"}),
        ("Luke chapter 2", "And wrapped him in swaddling clothes and, or cloths, and laid him in a manger.",
         {f"{LUK} 2:7": "и спеленала Его, и положила Его в ясли,"}),
        ("Matthew chapter 1", "and he will save his people from their sins.",
         {f"{MAT} 1:21": "ибо Он спасет людей Своих от грехов их."}),
        # a misheard last word ("in the inn")
        ("Luke chapter 2", "and laid him in a manger Cause there was no room for them in the end.",
         {f"{LUK} 2:7": "и положила Его в ясли, потому что не было им места в гостинице."}),
        # nothing announced at all: enough of his words are in one verse only
        ("Good morning.", "Now in the sixth month the angel Gabriel was sent by God to a city of Galilee "
         "named Nazareth.",
         {f"{LUK} 1:26": "В шестой же месяц послан был Ангел Гавриил от Бога в город Галилейский, "
                          "называемый Назарет,"}),
        ("First John four,", "That God has sent his only begotten Son into the world that we might live through him.",
         {"1-е послание Иоанна 4:9": "что Бог послал в мир Единородного Сына Своего, чтобы мы получили жизнь через "
                                     "Него."}),
        # psalms keep their Synodal number
        ("let's read Psalm 68", "A father of the fatherless, and a judge of the widows, is God in his holy habitation.",
         {"Псалом 67:6": "Отец сирот и судья вдов Бог во святом Своем жилище."}),
    ],
)  # fmt: skip
def test_only_the_part_he_reads_is_given(before, text, want):
    p = Pastor()
    p.says(before)
    got = p.says(text)
    assert got == want


def test_the_rest_of_the_verse_is_nowhere_in_the_prompt():
    """09:49: Matthew 1:19 was spoken whole before he read it; 09:48: «Мария же сказала Ангелу» inside his quotation."""
    p = Pastor()
    p.says("Romans 5:6 tells us")
    assert set(p.says("Christ died for the ungodly.")) == {"Послание к Римлянам 5:6"}
    p.says("turn to Luke 2:7,")
    p.says("She brought forth her firstborn son")
    assert "и родила Сына своего Первенца," in p.block and "ясли" not in p.block


def test_a_few_words_of_a_verse_inside_his_own_sentence_are_offered_not_demanded():
    p = Pastor()
    p.says("Hebrews 11 verse 10")
    assert p.says("he's looking for a city, whose builder is God")
    assert "Only a few words of it" in p.block and p.svc._read_whole_ru == []  # noqa: SLF001


def test_two_pieces_that_meet_inside_a_clause_do_not_say_it_twice():
    first = "Если те, не послушавши глаголавшего на земле, не избегли наказания,"
    assert go_on("не избегли наказания, то тем более не избежим мы,", first) == "то тем более не избежим мы,"
    assert go_on("не избегли наказания,", first) == "не избегли наказания,"  # nothing else left: he repeats it


@pytest.mark.parametrize(
    "text",
    [
        "The angel gives the announcement Hail Mary, you're, you're highly favored and God's gonna give you this son. "
        "And she says, wait a minute, Gabriel.",  # was taken for Luke 1:34
        "In other words, Joseph, we know you didn't conceive it. The Holy Spirit placed that child there in her womb.",
        "Now, That it could sound like that it's born of Joseph.",
        "Under the law is all of those who were needing to be redeemed.",
        "To redeem us And adopt us as your sons.",
        "Jesus came into this world of sin For all who will receive him.",
        "And he brings them out of Egypt and he establishes the law and, and, and gives them the promised land.",
        "God has Moses Gather the people and give them instruction.",
        "I've brought you through the Red Sea. I, I, I freed you from Pharaoh's grip.",
        "But now this point At Mount Sinai, it's not a fire and it's not smoke and lightnings.",
        "let's stand and sing together, and thank the Lord for this day that he has given us",
    ],
)
def test_his_own_words_about_the_passage_are_not_taken_for_reading(text):
    p = Pastor()
    for chapter in ("Galatians 4", "Romans 5", "Exodus 19", "Matthew chapter 1", "Luke chapter 1 verse 34"):
        p.says(f"in {chapter}")
    p.says("And Jacob begot Joseph the husband of Mary, of whom was born Jesus who is called Christ.")
    assert p.says(text) == {}


def test_a_numbered_book_and_number_words():
    refs = {t: [r.label for r in find_references(t)] for t in (
        "First John four says that he manifested his love", "in Galatians three and verse 24 that the law",
        "In verse 17 of Hebrews 11, we see Abraham", "Luke chapter 1 and verse 34", "Mark two things down",
        "First Peter said to them")}  # fmt: skip
    assert list(refs.values()) == [["1 John 4"], ["Galatians 3:24"], ["Hebrews 11:17"], ["Luke 1:34"], [], []]


def test_chapters_stay_open_side_by_side_for_a_while():
    sc = ReferenceTracker()
    sc.scan("turn to Exodus 19", 0)
    sc.scan("hold your place in Hebrews 12", 60)
    assert sc.open_chapters(70) == [("HEB", 12), ("EXO", 19)]
    assert sc.open_chapters(930) == [("HEB", 12)]  # 15 minutes after it was last named
    # "verse 16" with both open: nothing in this piece tells which, and it is said long after either
    assert [r.sure for r in sc.scan("look at verse 16", 400)] == [False]


def test_the_lookup_is_fast_enough_for_the_live_loop():
    finder = shared_finder(EnglishBible("esv"), SynodalBible())
    finder.build()
    piece = ("but when the fullness of the time had come God sent forth his Son, born of a woman, born under the law "
             "to redeem those that were under the law")  # fmt: skip
    started = time.perf_counter()
    for _ in range(50):
        finder.find(piece, tokens("I want to look at Galatians 4"), open_chapters=[("GAL", 4), ("PSA", 119)])
    assert (time.perf_counter() - started) / 50 < 0.05  # measured 2-6 ms; generous for a busy test computer
