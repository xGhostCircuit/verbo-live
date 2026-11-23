"""Russian text -> text a TTS voice reads correctly (E3, E4).

Only spelling changes, never meaning: digits become words, Scripture "67:2"
becomes «шестьдесят семь, стих два», and pronunciation-dictionary entries are
applied. The subtitle shows the approved Russian text; the voice speaks this
normalized form of the same text (both are stored).

Grammar is approximated with simple, tested rules (case/gender from the
ordinal suffix or the next word). It does not attempt full agreement; the
benchmark measures what the voices actually say.
"""

from __future__ import annotations

import re

from num2words import num2words

_NUM = r"\d{1,3}(?:[  ]\d{3})+|\d+"  # "340 000" (space or no-break space thousands) or plain digits
_ORD_SUFFIX = re.compile(rf"(?<![\w.])({_NUM})-(ый|ий|ой|й|ая|я|ое|ее|е|ого|его|го|ому|ему|му|ым|им|м|ую|ю|ых|их|х)\b")
_VERSE = re.compile(r"(?<![\w:])(\d{1,3}):(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?(?![\w:])")
_YEAR = re.compile(r"(?<!\w)(\d{3,4})\s+(год|года|году|годом)\b")
_CARDINAL = re.compile(rf"(?<![\w.,])({_NUM})(?:[.,](\d+))?(?!\w)")
_FEM_OBLIQUE = re.compile(r"\w+(е|и|ы|ой|ей)$")
_FEM_SOFT = {"церковь", "заповедь", "часть", "вещь", "ночь", "жизнь", "любовь", "мысль", "дверь", "смерть"}

_SUFFIX_FORM = {  # ordinal suffix -> (case, gender, plural)
    "й": ("n", "m", False), "ый": ("n", "m", False), "ий": ("n", "m", False), "ой": ("n", "m", False),
    "я": ("n", "f", False),
    "ая": ("n", "f", False), "е": ("n", "n", False), "ое": ("n", "n", False), "ее": ("n", "n", False),
    "го": ("g", "m", False), "ого": ("g", "m", False), "его": ("g", "m", False), "му": ("d", "m", False),
    "ому": ("d", "m", False), "ему": ("d", "m", False), "м": ("p", "m", False), "ым": ("i", "m", False),
    "им": ("i", "m", False), "ю": ("a", "f", False), "ую": ("a", "f", False), "х": ("p", "m", True),
    "ых": ("p", "m", True), "их": ("p", "m", True),
}  # fmt: skip
_YEAR_CASE = {"год": "n", "года": "g", "году": "p", "годом": "i"}
# «2 Коринфянам» is said «Второе Коринфянам», never «два Коринфянам» (owner, live 2026-11-18). Книга Царств /
# Паралипоменон → feminine («Первая Царств»); the epistles → neuter («Второе Петра»). The Gospel «Иоанна 3:16» has no
# number in front, so only «1–3 Иоанна» (the letters) changes.
_NUMBERED_BOOK_RU = re.compile(
    r"(?<![\w:.,])([1-4])\s+(Царств|Паралипоменон|Коринфянам|Фессалоникийцам|Тимофею|Петра|Иоанна)(?!\w)"
)
_BOOK_ORD_RU = {"f": {"1": "Первая", "2": "Вторая", "3": "Третья", "4": "Четвёртая"},
                "n": {"1": "Первое", "2": "Второе", "3": "Третье"}}  # fmt: skip


def _numbered_books(text: str) -> str:
    def rep(m: re.Match[str]) -> str:
        if re.search(r"(?<!\w)(стих\w*|глав\w*|ст\.|гл\.)\s*$", text[: m.start()], re.IGNORECASE):
            return m[0]  # «в стихе 2 Петра …»: a verse number, not a book
        forms = _BOOK_ORD_RU["f" if m[2] in ("Царств", "Паралипоменон") else "n"]
        return f"{forms[m[1]]} {m[2]}" if m[1] in forms else m[0]

    return _NUMBERED_BOOK_RU.sub(rep, text)


def _int(s: str) -> int:
    return int(re.sub(r"\D", "", s))


def _cardinal(n: int, gender: str = "m") -> str:
    return num2words(n, lang="ru", gender=gender)


def _ordinal(n: int, case: str = "n", gender: str = "m", plural: bool = False) -> str:
    return num2words(n, lang="ru", to="ordinal", case=case, gender=gender, plural=plural)


def _next_word(text: str, end: int) -> str:
    m = re.match(r"\s+([А-Яа-яЁё]+)", text[end:])
    return m.group(1).lower() if m else ""


def _ordinals(text: str) -> str:
    def rep(m: re.Match[str]) -> str:
        suffix = m[2]
        case, gender, plural = _SUFFIX_FORM[suffix]
        if suffix == "й":  # «1-й стих» = первый; «1-й книге» = первой (feminine oblique)
            case, gender = ("g", "f") if _FEM_OBLIQUE.match(_next_word(text, m.end())) else ("n", "m")
        return _ordinal(_int(m[1]), case, gender, plural)

    return _ORD_SUFFIX.sub(rep, text)


def _feminine_after(n: int, word: str) -> bool:
    """1 + feminine nominative («одна книга»), 2 + feminine genitive singular («две главы»)."""
    if n % 100 in (11, 12):
        return False
    if n % 10 == 1:
        return bool(re.search(r"[ая]$", word)) or word in _FEM_SOFT
    if n % 10 == 2:
        return bool(re.search(r"[иы]$", word)) and not word.endswith(("ии", "ы-"))
    return False


def _cardinals(text: str) -> str:
    def rep(m: re.Match[str]) -> str:
        n = _int(m[1])
        if m[2] is not None:  # «2,5» -> «две целых пять десятых»
            frac = {1: "десятых", 2: "сотых", 3: "тысячных"}.get(len(m[2]), "")
            whole = "целая" if n % 10 == 1 and n % 100 != 11 else "целых"
            return f"{_cardinal(n, 'f')} {whole} {_cardinal(int(m[2]), 'f')} {frac}".rstrip()
        return _cardinal(n, "f" if _feminine_after(n, _next_word(text, m.end())) else "m")

    return _CARDINAL.sub(rep, text)


def normalize_for_speech(text: str, dictionary: list[tuple[str, str]] | None = None) -> str:
    """dictionary: (written, spoken) pairs, e.g. ("Иеровоам", "Иерово+ам") — applied as whole words first."""
    out = text
    for written, spoken in dictionary or []:
        out = re.sub(rf"(?<!\w){re.escape(written)}(?!\w)", spoken, out)
    out = _numbered_books(out)
    out = _VERSE.sub(
        lambda m: (
            f"{_cardinal(int(m[1]))}, стих {_cardinal(int(m[2]))}" + (f" — {_cardinal(int(m[3]))}" if m[3] else "")
        ),
        out,
    )
    out = _YEAR.sub(lambda m: f"{_ordinal(int(m[1]), _YEAR_CASE[m[2]])} {m[2]}", out)
    out = _ordinals(out)
    out = _cardinals(out)
    out = out.replace("%", " процентов")
    return re.sub(r"[ \t]{2,}", " ", out).strip()
