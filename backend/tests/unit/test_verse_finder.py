"""Finding the verse the pastor reads when he gave no usable reference (owner: exact Bible text, review item C).
Sentences are the recognized Russian of the live sermon of 2026-11-18 (ses_35a89ab1d4ef42ba)."""

from __future__ import annotations

import pytest

from churchtranslate.bible.store import SynodalBible
from churchtranslate.bible.verse_finder import VerseFinder

FINDER = VerseFinder(SynodalBible())


@pytest.mark.parametrize(
    ("spoken", "verse"),
    [
        ("Потому что плотские помышления суть вражда против Бога, ибо закону Божьему не покоряется, да и не могут.",
         ("ROM", 8, 7)),  # paraphrased three ways live
        ("Ибо не знавшего греха Он, Бог, сделал для нас жертвуя за грех, чтобы мы в нем сделались праведными пред "
         "Богом.", ("2CO", 5, 21)),  # quoted without a reference
        ("Исход, Иоаннам, 5 -6. никто, да не обольщает вас пустыми словами, ибо за это приходит гнев Божий на сынов "
         "противления.", ("EPH", 5, 6)),  # the book was misheard as "Exodus, John"
        ("Похоть же, зачав, рождает грех. и сделанный грех рождает. смерть.", ("JAS", 1, 15)),
    ],
)  # fmt: skip
def test_a_verse_read_without_its_reference_is_found(spoken, verse):
    found = [(v.book, v.chapter, v.verse) for v, _ in FINDER.find(spoken)]
    assert verse in found


@pytest.mark.parametrize(
    "spoken",
    [  # the pastor's own words around the readings (live 2026-11-18): no verse may be "found" in them
        "Иисус не умер, чтобы ты и я сегодня могли иметь хороший день.",
        "Бог хочет, чтобы ты и я сегодня могли понять цену, которая была уплачена за грехи.",
        "Но когда мы говорим о Боге, надо говорить не только о любви, но и о милости, и о благодати, и о Божьем гневе.",
        "Духовная смерть – это состояние духовного отчуждения от Бога.",
        "Бог есть любовь.",
    ],
)
def test_ordinary_preaching_is_not_taken_for_a_verse(spoken):
    assert FINDER.find(spoken) == []
