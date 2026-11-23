"""Versioned church glossary, Russian -> English (P12 step RE5, owner prompt §19).

Same store as English -> Russian (versions with full snapshots, history, restore, CSV), but its own database and
starter list (data/glossary/ru_en_starter.json): the key is the Russian term and the alternatives are English
("милость" = mercy; or "grace" when ...). Starter terms are suggestions for the translator, "not universal forced
substitutions" (§19).

Russian words change their endings (благодать, благодати, благодатью; Святой Дух, Святого Духа), so a term matches
any form that starts with its stem (see term_pattern).
"""

from __future__ import annotations

import re
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from churchtranslate.glossary.store import CATEGORIES, GlossaryError, GlossaryStore, Term
from churchtranslate.paths import data_dir

STARTER_RU_EN = Path(__file__).resolve().parents[3] / "data" / "glossary" / "ru_en_starter.json"
CSV_FIELDS_RU_EN = ["ru", "en", "category", "notes", "alternatives"]
MAX_LEN = 300
_CYR = re.compile(r"[А-Яа-яЁё]")
_LAT = re.compile(r"[A-Za-z]")
_ENDING = "аеиоуыэюяйь"


class RuEnTerm(Term):
    """ru = the Russian term (key), en = the preferred English; alternatives = [{"en": ..., "when": ...}]."""

    def clean(self) -> RuEnTerm:
        en, ru = " ".join(self.en.split()), " ".join(self.ru.split())
        if not en or not ru:
            raise GlossaryError("Both the Russian term and the English translation are required.")
        if len(en) > MAX_LEN or len(ru) > MAX_LEN or len(self.notes) > 2000:
            raise GlossaryError("A term or its note is too long.")
        if not _CYR.search(ru):
            raise GlossaryError("The Russian term must contain Russian letters.")
        if not _LAT.search(en):
            raise GlossaryError("The English translation must contain English letters.")
        alts = []
        for a in self.alternatives:
            a_en, when = " ".join(str(a.get("en", "")).split()), " ".join(str(a.get("when", "")).split())
            if a_en:
                if not when:
                    raise GlossaryError(f"Say when to use the alternative “{a_en}”.")
                alts.append({"en": a_en, "when": when})
        cat = self.category if self.category in CATEGORIES else "other"
        return RuEnTerm(en, ru, cat, self.notes.strip(), alts, self.id)


class RuEnGlossaryStore(GlossaryStore):
    term_cls = RuEnTerm
    alt_lang = "en"
    csv_fields = CSV_FIELDS_RU_EN
    db_name = "glossary_ru_en.sqlite"

    def __init__(self, db_path: Path | None = None, starter: Path = STARTER_RU_EN) -> None:
        super().__init__(db_path, starter)

    def _key(self, t: Term) -> str:
        return t.ru.lower().replace("ё", "е")

    def _label(self, t: Term) -> str:
        return f"«{t.ru}» = {t.en}"

    def _dup_message(self, t: Term, clash: Term) -> str:
        return f"«{t.ru}» is already in the glossary (= {clash.en}). Edit that term instead."


_store: RuEnGlossaryStore | None = None
_store_path: Path | None = None


def ru_en_store() -> RuEnGlossaryStore:
    global _store, _store_path
    path = data_dir() / RuEnGlossaryStore.db_name
    if _store is None or _store_path != path:
        _store, _store_path = RuEnGlossaryStore(path), path
    return _store


# Case endings a short word may take («вера» -> веры, веру, верой; «грех» -> греха, грехом), so a short stem does not
# match other words that start the same way («верно», "correct", is not «вера»).
_SHORT_ENDINGS = r"(?:а|я|ы|и|е|у|ю|о|ь|ой|ей|ою|ом|ем|ам|ям|ах|ях|ами|ями|ов|ев)?"


def _stem(word: str) -> tuple[str, str]:
    """(stem, what may follow). «благодать» -> «благодат» + up to 3 letters; «вера» -> «вер» + a case ending;
    a short stem of a long word («Божие» -> «бож») + up to 4 («Божьего»)."""
    w = word.lower().replace("ё", "е")
    if len(w) <= 4:
        return (w[:-1] if w[-1] in _ENDING and len(w) > 2 else w), _SHORT_ENDINGS
    cut = 0
    while cut < 2 and w[len(w) - 1 - cut] in _ENDING:
        cut += 1
    stem = w[: len(w) - cut]
    return stem, ("[а-яё]{0,4}" if len(stem) <= 4 else "[а-яё]{0,3}")


@lru_cache(maxsize=4096)
def term_pattern(ru: str) -> re.Pattern[str]:
    parts = []
    for word in ru.split():
        stem, tail = _stem(word)
        parts.append(re.escape(stem).replace("е", "[её]") + tail)
    return re.compile(r"(?<![а-яё])" + r"\s+".join(parts) + r"(?![а-яё])", re.I)


def relevant_terms_ru(text: str, terms: list[Term]) -> list[Term]:
    """Terms whose Russian form occurs in the text; a longer phrase wins over a word inside it
    («Царство Божие» over «Царство»)."""
    found = sorted((t for t in terms if term_pattern(t.ru).search(text)), key=lambda t: -len(t.ru))
    kept: list[Term] = []
    spans: list[tuple[int, int]] = []
    for t in found:
        m = term_pattern(t.ru).search(text)
        assert m is not None
        if not any(m.start() >= a and m.end() <= b for a, b in spans):
            kept.append(t)
            spans.append((m.start(), m.end()))
    return kept


def glossary_block_ru_en(terms: list[Term]) -> str:
    if not terms:
        return ""
    lines = ["Church glossary (the church's preferred English for these Russian terms; use where it fits the "
             "context, the pastor's meaning comes first):"]  # fmt: skip
    for t in terms:
        line = f"- «{t.ru}» = {t.en}"
        if t.alternatives:
            line += "; " + "; ".join(f"or {a['en']} ({a['when']})" for a in t.alternatives)
        if t.notes:
            line += f" — {t.notes}"
        lines.append(line)
    return "\n".join(lines)


_active: tuple[Path, int, list[Term]] | None = None


def active_glossary_ru_en() -> list[Term]:
    """The church's current Russian -> English glossary. Re-read only when the version changes."""
    global _active  # noqa: PLW0603 - small cache keyed by database and version
    store = ru_en_store()
    version = store.version()
    if _active is None or _active[:2] != (store.db_path, version):
        _active = (store.db_path, version, store.current()[1])
    return _active[2]


def as_dict(t: Term) -> dict:
    return asdict(t)
