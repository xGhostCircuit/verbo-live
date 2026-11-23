"""The 66 canonical books: codes, English names/aliases, Russian Synodal names.

Russian names follow the Synodal Bible. Note the Synodal "Kingdoms" numbering:
1-2 Samuel = 1-2 Царств, 1-2 Kings = 3-4 Царств (a frequent interpreter trap).
Full titles (not reference abbreviations) are given to the translator so it can decline them:
«в Евангелии от Иоанна», not «на От Иоанна» (verified with the real model).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Book:
    code: str  # USFM / versification code
    ebible: str  # code used in the eBible.org VPL file
    en: str  # English name
    ru: str  # Russian Synodal book title, nominative («Евангелие от Иоанна», «1-я книга Царств»)
    ru_short: str  # Synodal abbreviation for compact display («Ин», «1 Цар»)
    aliases: tuple[str, ...] = ()  # extra English spellings (lower case); ordinal forms are generated


# (code, ebible, english, russian, russian short, aliases)
_BOOKS: list[tuple[str, str, str, str, str, tuple[str, ...]]] = [
    ("GEN", "GEN", "Genesis", "Бытие", "Быт", ("gen",)),
    ("EXO", "EXO", "Exodus", "Исход", "Исх", ("exod", "ex")),
    ("LEV", "LEV", "Leviticus", "Левит", "Лев", ("lev",)),
    ("NUM", "NUM", "Numbers", "Числа", "Чис", ("num",)),
    ("DEU", "DEU", "Deuteronomy", "Второзаконие", "Втор", ("deut",)),
    ("JOS", "JOS", "Joshua", "Книга Иисуса Навина", "Нав", ("josh",)),
    ("JDG", "JDG", "Judges", "Книга Судей", "Суд", ("judg",)),
    ("RUT", "RUT", "Ruth", "Книга Руфи", "Руф", ()),
    ("1SA", "1SA", "1 Samuel", "1-я книга Царств", "1 Цар", ()),
    ("2SA", "2SA", "2 Samuel", "2-я книга Царств", "2 Цар", ()),
    ("1KI", "1KI", "1 Kings", "3-я книга Царств", "3 Цар", ()),
    ("2KI", "2KI", "2 Kings", "4-я книга Царств", "4 Цар", ()),
    ("1CH", "1CH", "1 Chronicles", "1-я книга Паралипоменон", "1 Пар", ()),
    ("2CH", "2CH", "2 Chronicles", "2-я книга Паралипоменон", "2 Пар", ()),
    ("EZR", "EZR", "Ezra", "Ездра", "Езд", ()),
    ("NEH", "NEH", "Nehemiah", "Неемия", "Неем", ("neh",)),
    ("EST", "EST", "Esther", "Есфирь", "Есф", ()),
    ("JOB", "JOB", "Job", "Иов", "Иов", ()),
    ("PSA", "PSA", "Psalms", "Псалтирь", "Пс", ("psalm", "ps", "psa")),
    ("PRO", "PRO", "Proverbs", "Притчи", "Притч", ("prov", "proverb")),
    ("ECC", "ECC", "Ecclesiastes", "Екклесиаст", "Еккл", ("eccl", "eccles")),
    ("SNG", "SOL", "Song of Solomon", "Песнь песней", "Песн", ("song of songs", "song of sol")),
    ("ISA", "ISA", "Isaiah", "Исаия", "Ис", ("isa",)),
    ("JER", "JER", "Jeremiah", "Иеремия", "Иер", ("jer",)),
    ("LAM", "LAM", "Lamentations", "Плач Иеремии", "Плач", ("lam",)),
    ("EZK", "EZE", "Ezekiel", "Иезекииль", "Иез", ("ezek",)),
    ("DAN", "DAN", "Daniel", "Даниил", "Дан", ("dan",)),
    ("HOS", "HOS", "Hosea", "Осия", "Ос", ("hos",)),
    ("JOL", "JOE", "Joel", "Иоиль", "Иоил", ()),
    ("AMO", "AMO", "Amos", "Амос", "Ам", ()),
    ("OBA", "OBA", "Obadiah", "Авдий", "Авд", ("obad",)),
    ("JON", "JON", "Jonah", "Иона", "Ион", ()),
    ("MIC", "MIC", "Micah", "Михей", "Мих", ("mic",)),
    ("NAM", "NAH", "Nahum", "Наум", "Наум", ("nah",)),
    ("HAB", "HAB", "Habakkuk", "Аввакум", "Авв", ("hab",)),
    ("ZEP", "ZEP", "Zephaniah", "Софония", "Соф", ("zeph",)),
    ("HAG", "HAG", "Haggai", "Аггей", "Агг", ("hag",)),
    ("ZEC", "ZEC", "Zechariah", "Захария", "Зах", ("zech",)),
    ("MAL", "MAL", "Malachi", "Малахия", "Мал", ("mal",)),
    ("MAT", "MAT", "Matthew", "Евангелие от Матфея", "Мф", ("matt", "mat")),
    ("MRK", "MAR", "Mark", "Евангелие от Марка", "Мк", ()),
    ("LUK", "LUK", "Luke", "Евангелие от Луки", "Лк", ()),
    ("JHN", "JOH", "John", "Евангелие от Иоанна", "Ин", ()),
    ("ACT", "ACT", "Acts", "Деяния апостолов", "Деян", ("acts of the apostles",)),
    ("ROM", "ROM", "Romans", "Послание к Римлянам", "Рим", ("rom",)),
    ("1CO", "1CO", "1 Corinthians", "1-е послание к Коринфянам", "1 Кор", ("1 cor",)),
    ("2CO", "2CO", "2 Corinthians", "2-е послание к Коринфянам", "2 Кор", ("2 cor",)),
    ("GAL", "GAL", "Galatians", "Послание к Галатам", "Гал", ("gal",)),
    ("EPH", "EPH", "Ephesians", "Послание к Ефесянам", "Еф", ("eph",)),
    ("PHP", "PHI", "Philippians", "Послание к Филиппийцам", "Флп", ("phil",)),
    ("COL", "COL", "Colossians", "Послание к Колоссянам", "Кол", ("col",)),
    ("1TH", "1TH", "1 Thessalonians", "1-е послание к Фессалоникийцам", "1 Фес", ("1 thess",)),
    ("2TH", "2TH", "2 Thessalonians", "2-е послание к Фессалоникийцам", "2 Фес", ("2 thess",)),
    ("1TI", "1TI", "1 Timothy", "1-е послание к Тимофею", "1 Тим", ("1 tim",)),
    ("2TI", "2TI", "2 Timothy", "2-е послание к Тимофею", "2 Тим", ("2 tim",)),
    ("TIT", "TIT", "Titus", "Послание к Титу", "Тит", ()),
    ("PHM", "PHM", "Philemon", "Послание к Филимону", "Флм", ("philem",)),
    ("HEB", "HEB", "Hebrews", "Послание к Евреям", "Евр", ("heb",)),
    ("JAS", "JAM", "James", "Послание Иакова", "Иак", ()),
    ("1PE", "1PE", "1 Peter", "1-е послание Петра", "1 Пет", ("1 pet",)),
    ("2PE", "2PE", "2 Peter", "2-е послание Петра", "2 Пет", ("2 pet",)),
    ("1JN", "1JO", "1 John", "1-е послание Иоанна", "1 Ин", ()),
    ("2JN", "2JO", "2 John", "2-е послание Иоанна", "2 Ин", ()),
    ("3JN", "3JO", "3 John", "3-е послание Иоанна", "3 Ин", ()),
    ("JUD", "JUD", "Jude", "Послание Иуды", "Иуд", ()),
    ("REV", "REV", "Revelation", "Откровение", "Откр", ("revelations", "rev", "revelation of john")),
]

_ORDINALS = {"1": ("1", "1st", "first", "i"), "2": ("2", "2nd", "second", "ii"), "3": ("3", "3rd", "third", "iii")}

BOOKS: list[Book] = [Book(c, e, en, ru, rs, a) for c, e, en, ru, rs, a in _BOOKS]
BY_CODE: dict[str, Book] = {b.code: b for b in BOOKS}
BY_EBIBLE: dict[str, Book] = {b.ebible: b for b in BOOKS}


# Aliases that are full spoken names. Every other alias is a written abbreviation ("rom", "ex", "dan"),
# which is only trusted when followed by chapter:verse digits ("Rom 8:28") — "Dan 3" may be a person.
FULL_ALIASES = {"psalm", "proverb", "song of songs", "acts of the apostles", "revelations", "revelation of john"}


def _expand(name: str) -> set[str]:
    head, _, rest = name.partition(" ")
    if head in _ORDINALS and rest:
        return {f"{o} {rest}" for o in _ORDINALS[head]}
    return {name}


def english_names(book: Book) -> list[tuple[str, bool]]:
    """(lower-case spelling, is_abbreviation) for every English form, numbered books in all ordinal forms."""
    out: dict[str, bool] = {}
    for n in [book.en.lower(), *book.aliases]:
        abbrev = n != book.en.lower() and n not in FULL_ALIASES
        for form in _expand(n):
            out[form] = out.get(form, True) and abbrev
    return sorted(out.items(), key=lambda kv: len(kv[0]), reverse=True)
