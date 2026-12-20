"""Russian text -> text a TTS voice reads correctly (E3, E4).

Only spelling changes, never meaning: digits become words, chapters, verses,
psalms and dates agree with their noun («в седьмой главе», «глава четвёртая,
стих пятый»), words in Latin letters are written in Russian ones, and
pronunciation-dictionary entries are applied. The subtitle shows the approved Russian text; the voice speaks this
normalized form of the same text (both are stored).

Grammar is approximated with simple, tested rules (case/gender from the
ordinal suffix or the next word). It does not attempt full agreement; the
benchmark measures what the voices actually say.
"""

from __future__ import annotations

import re
import unicodedata

from num2words import num2words

_NUM = r"\d{1,3}(?:[  ]\d{3})+|\d+"  # "340 000" (space or no-break space thousands) or plain digits
_ORD_SUFFIX = re.compile(rf"(?<![\w.])({_NUM})-(ый|ий|ой|й|ая|я|ое|ее|е|ого|его|го|ому|ему|му|ым|им|м|ую|ю|ых|их|х)\b")
_VERSE = re.compile(r"(?<![\w:])(\d{1,3}):(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?(?!\w|:\d)")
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
        gender = "f" if m[2] in ("Царств", "Паралипоменон") else "n"
        if m[1] not in _BOOK_ORD_RU[gender]:
            return m[0]
        # «в 1 Иоанна» → «в Первом Иоанна», «из 2 Царств» → «из Второй Царств»
        prep = re.search(r"(?<!\w)(в|во|о|об|из|от|до|с|со|к|ко|по)\s+$", text[: m.start()], re.IGNORECASE)
        if prep is None:
            return f"{_BOOK_ORD_RU[gender][m[1]]} {m[2]}"
        cases = {"из": "g", "от": "g", "до": "g", "с": "g", "со": "g", "к": "d", "ко": "d", "по": "d"}
        case = cases.get(prep[1].lower(), "p")
        return f"{_ordinal(int(m[1]), case, gender).capitalize()} {m[2]}"

    out = _NUMBERED_BOOK_RU.sub(rep, text)
    return re.sub(r"(?<!\w)([Вв]) (?=Втор(?:ом|ой|ое|ая) )", r"\1о ", out)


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


# --- Scripture references and dates (owner, live 2026-12-20: «в семь главе» must be «в седьмой главе», everywhere).
# Chapters, verses, psalms and days are ORDINALS that agree with their noun: «в 7 главе» → «в седьмой главе»,
# «глава 4» → «глава четвёртая», «Галатам 4» → «Галатам, глава четвёртая», «12 декабря» → «двенадцатого декабря».
# Counts stay counts: «5 глав», «3 стиха», «700 лет».
_NOUN: dict[str, tuple[str, str, bool]] = {  # form -> (case, gender, plural)
    "глава": ("n", "f", False), "главу": ("a", "f", False), "главе": ("p", "f", False), "главой": ("i", "f", False),
    "стих": ("n", "m", False), "стихе": ("p", "m", False), "стиху": ("d", "m", False), "стихом": ("i", "m", False),
    "псалом": ("n", "m", False), "псалме": ("p", "m", False), "псалму": ("d", "m", False),
    "псалмом": ("i", "m", False), "псалма": ("g", "m", False),
    "веке": ("p", "m", False), "веку": ("d", "m", False),
    "главы": ("n", "f", True), "главах": ("p", "f", True), "главам": ("d", "f", True), "главами": ("i", "f", True),
    "глав": ("g", "f", True), "стихи": ("n", "m", True), "стихах": ("p", "m", True), "стихам": ("d", "m", True),
    "стихами": ("i", "m", True), "стихов": ("g", "m", True), "стиха": ("g", "m", False),
}  # fmt: skip
_COUNTED = {"глав", "стихов"}  # after one number these are counts: «5 глав», «10 стихов»
_MAYBE_COUNTED = {"главы": ("g", "f"), "стиха": ("g", "m"), "псалма": ("g", "m")}  # «3 стиха», but «из 3 главы»
_GEN_BEFORE = r"(?:из|изо|от|до|с|со|начал[аоеу]|конц[аеу]|конец|стих\w*|середин\w+)"
_N = r"(?<![\w.,:])\d{1,3}"
_DASH = r"\s*[-–—]\s*"
_NOUNS = "|".join(sorted(_NOUN, key=len, reverse=True))
_FROM_TO = re.compile(r"(?<!\w)([Сс]о?)\s+(\d{1,3})\s+по\s+(\d{1,3})(?![\w%]|[.,:]\d)")
_LIST_NOUN = re.compile(rf"{_N}(?:(?:,\s*|\s+и\s+|\s+или\s+|{_DASH})\d{{1,3}})*\s+({_NOUNS})(?!\w)", re.IGNORECASE)
_NOUN_LIST = re.compile(
    rf"(?<!\w)({_NOUNS})\s+(\d{{1,3}}(?:(?:,\s*|\s+и\s+|\s+или\s+|{_DASH})\d{{1,3}})*)(?![\w%]|[.,:]\d)", re.IGNORECASE
)
_MONTH = "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
_D = r"([1-9]|[12]\d|3[01])"
_DAY = re.compile(rf"(?<![\w.,:]){_D}(?:{_DASH}{_D})?\s+({_MONTH})(?!\w)", re.IGNORECASE)
# Book names that are never a counted person or people: a number after them is a chapter.
_BOOK_SAFE = (
    r"Быти[ея]|Бытии|Исход[ае]?|Исходу|Левита?|Левите|Второзакони[еяи]|Псалт[иы]р[ьи]|Притч(?:и|ей|ах)|"
    r"Екклесиаста?|Екклезиаста?|Деяни(?:я|й|ях)|Римлянам|Коринфянам|Галатам|Ефесянам|Филиппийцам|Колоссянам|"
    r"Фессалоникийцам|Евреям|Откровени[еяи]"
)
# The same word is also a person («у Иакова 12 сыновей»): a chapter only with the book named before it or a stop after.
_BOOK_NAME = (
    r"Исаи[яию]|Иереми[яию]|Иезекиил[ья]|Даниила?|Оси[яи]|Иоил[ья]|Амоса?|Ион[аы]|Михе[йя]|Малахи[яи]|Захари[яи]|"
    r"Аггей|Аггея|Аввакума?|Софони[яи]|Наума|Авди[йя]|Есфирь|Есфири|Судей|Матфея|Марка|Луки|Иоанна|Иакова|Петра|Иуды|Тимофею|Титу|Навина|Царств|Паралипоменон|Иова?|Руфь|Руфи|Неемии|Ездры"
)
_BOOK_CH = re.compile(
    rf"(?<!\w)({_BOOK_SAFE}|{_BOOK_NAME}),?\s+(\d{{1,3}})"
    rf"(?::(\d{{1,3}})(?:{_DASH}(\d{{1,3}}))?)?(?![\w%]|[.,:]\d|{_DASH}\d|-\w)(?=(\s+[А-Яа-яЁё]+)?)"
)
_BOOK_WORD = re.compile(r"(?:послани|евангели|книг|пророк|перв|втор|трет|четв[её]рт|[1-4]\s)[^.!?»]*$", re.IGNORECASE)
_COUNT_WORD = re.compile(
    r"\s+(?:раз|лет|год|человек|сын|дет|колен|ученик|брат|дн|ден|месяц|недел|час|минут|процент|тысяч|имен|слов|жен|"
    r"апостол|город|послани|церкв)",
    re.IGNORECASE,
)


_PSALM_VERSE = re.compile(
    rf"(?<!\w)(псал[а-я]+)\s+(\d{{1,3}}):(\d{{1,3}})(?:{_DASH}(\d{{1,3}}))?(?!\w|:\d)", re.IGNORECASE
)
_TIME_BEFORE = re.compile(r"(?<!\w)(?:в|к|до|с|около|после)\s+$", re.IGNORECASE)


# «В Послании к Галатам 4 говорится» → «В Послании к Галатам, в четвёртой главе, говорится»
_IN_BOOK = re.compile(
    r"(?<!\w)во?\s+(?:(?:[1-4]-м|[1-4]-й|перв(?:ом|ой)|втор(?:ом|ой)|треть(?:ем|ей)|четв[её]ртой)\s+)?"
    r"(?:(?:послании|евангелии|книге)\s+(?:апостола\s+)?(?:(?:к|от|пророка)\s+)?)?$",
    re.IGNORECASE,
)
_TWO_CHAPTERS = re.compile(rf"(?<!\w)({_BOOK_SAFE}),?\s+(\d{{1,3}})\s+и\s+(\d{{1,3}})(?=\s*(?:[.;!?»)—–-]|,\s|$))")


def _verse_words(verse: str, end: str | None) -> str:
    return f"стихи {_from_to(int(verse), int(end), 'm')}" if end else f"стих {_ordinal(int(verse))}"


def _ord_list(nums: str, case: str, gender: str) -> str:
    """«4 и 5» → «четвёртом и пятом»; «12–17» → «с двенадцатого по семнадцатый»."""
    r = re.fullmatch(rf"(\d+){_DASH}(\d+)", nums.strip())
    if r:
        return _from_to(int(r[1]), int(r[2]), gender)
    # «4, 5 и 7»: an inanimate masculine accusative is the nominative («третий стих»)
    case = "n" if case == "a" and gender == "m" else case
    out = re.sub(r"\d+", lambda m: _ordinal(int(m[0]), case, gender), nums)
    return re.sub(_DASH, " — ", out)


def _from_to(a: int, b: int, gender: str) -> str:
    end = _ordinal(b, "a", "f") if gender == "f" else _ordinal(b, "n", "m")
    return f"с {_ordinal(a, 'g', gender)} по {end}"


def _references(text: str) -> str:
    def from_to(m: re.Match[str]) -> str:
        if re.match(rf"\s+(?:{_MONTH})(?!\w)", text[m.end() :], re.IGNORECASE):  # «с 24 по 26 декабря»
            return f"{m[1]} {_ordinal(int(m[2]), 'g', 'n')} по {_ordinal(int(m[3]), 'n', 'n')}"
        near = text[max(0, m.start() - 25) : m.start()] + " | " + text[m.end() : m.end() + 12]
        g = re.search(r"(?<!\w)(стих|глав|псал)", near, re.IGNORECASE)
        if not g:
            return m[0]  # «с 6 по 8 вечера»: not Scripture
        return _from_to(int(m[2]), int(m[3]), "f" if g[1].lower() == "глав" else "m")

    def number_first(m: re.Match[str]) -> str:
        noun = m[1].lower()
        nums = m[0][: m.start(1) - m.start()].rstrip()
        case, gender, plural = _NOUN[noun]
        several = not nums.isdigit()
        if re.match(rf"\s+\d{{1,3}}(?!\d|\s+(?:{_NOUNS})(?!\w))", out[m.end() :], re.IGNORECASE) and not plural:
            return m[0]  # «Галатам 4 стих 5»: 4 is the chapter, the verse is 5
        if not several:
            if noun in _COUNTED:
                return m[0]
            if noun in _MAYBE_COUNTED:
                if not re.search(rf"(?<!\w){_GEN_BEFORE}\s+$", out[: m.start()], re.IGNORECASE):
                    return m[0]
                case, gender = _MAYBE_COUNTED[noun]
            elif plural:
                return m[0]
        elif noun in _MAYBE_COUNTED and noun != "главы":
            return m[0]  # «2-3 стиха»: about how many
        elif noun in _COUNTED and not re.search(r"\sи\s", nums):
            return m[0]  # «5–6 глав»: about how many
        return f"{_ord_list(nums, case, gender)} {m[1]}"

    def noun_first(m: re.Match[str]) -> str:
        case, gender, plural = _NOUN[m[1].lower()]
        if plural and m[2].isdigit():  # «в начале главы 12»: one chapter, genitive
            if m[1].lower() != "главы":
                return m[0]
            case = "g"
        if _COUNT_WORD.match(out[m.end() :]):
            return m[0]
        return f"{m[1]} {_ord_list(m[2], case, gender)}"

    def book(m: re.Match[str]) -> str:
        if m[5] and _COUNT_WORD.match(m[5]):
            return m[0]
        if re.fullmatch(_BOOK_NAME, m[1]) and not m[3]:
            stop = re.match(r"\s*(?:[.,;:)!?»]|$|(?:и\s+)?(?:в\s+)?стих)", out[m.end() :])
            stop = stop or re.search(r"(?<!\w)(?:в|во|из)\s+$", out[: m.start()], re.IGNORECASE)  # «в Исаии 53»
            if not stop and not _BOOK_WORD.search(out[: m.start()]):
                return m[0]
        if _IN_BOOK.search(out[: m.start()]):
            s = f"{m[1]}, в {_ordinal(int(m[2]), 'p', 'f')} главе"
            if m[4]:
                s += f", в стихах {_from_to(int(m[3]), int(m[4]), 'm')}"
            elif m[3]:
                s += f", {_ordinal(int(m[3]), 'p', 'm')} стихе"
            return s + ("," if m[5] else "")
        s = f"{m[1]}, глава {_ordinal(int(m[2]), 'n', 'f')}"
        return f"{s}, {_verse_words(m[3], m[4])}" if m[3] else s

    def psalm(m: re.Match[str]) -> str:
        case, gender, plural = _NOUN.get(m[1].lower(), ("n", "m", False))
        return m[0] if plural else f"{m[1]} {_ordinal(int(m[2]), case, gender)}, {_verse_words(m[3], m[4])}"

    def day(m: re.Match[str]) -> str:
        first = _ordinal(int(m[1]), "g", "n")
        return f"{first} — {_ordinal(int(m[2]), 'g', 'n')} {m[3]}" if m[2] else f"{first} {m[3]}"

    out = _FROM_TO.sub(from_to, text)
    out = _DAY.sub(day, out)
    out = _LIST_NOUN.sub(number_first, out)
    out = _PSALM_VERSE.sub(psalm, out)
    out = _NOUN_LIST.sub(noun_first, out)
    out = _TWO_CHAPTERS.sub(
        lambda m: f"{m[1]}, главы {_ordinal(int(m[2]), 'n', 'f')} и {_ordinal(int(m[3]), 'n', 'f')}", out
    )
    return _BOOK_CH.sub(book, out)


# The translator sometimes writes the number as a word: «стихи четыре и пять», «глава четыре» (live 2026-12-20).
# Only next to глава/стих/псалом, and not where it counts something («в этой главе семь обещаний»).
_WORD_NUM = {num2words(n, lang="ru"): n for n in range(1, 177)}
_W = "|".join(sorted(_WORD_NUM, key=len, reverse=True))
_WORD_AFTER = re.compile(
    rf"(?<!\w)({_NOUNS})\s+((?:{_W})(?:(?:,\s*|\s+и\s+|\s+или\s+|{_DASH})(?:{_W}))*)(?!\w)"
    r"(?=\s*(?:[.,;:!?»)—–-]|$)|\s+(?:и|в|во|мы|он|книги|послания|псалма|стих\w*|говорит\w*|написано)(?!\w))",
    re.IGNORECASE,
)
_WORD_BEFORE = re.compile(rf"(?<!\w)({_W})\s+(главе|главу|стихе|псалме)(?!\w)", re.IGNORECASE)


def _number_words(text: str) -> str:
    def digits(s: str) -> str:
        return re.sub(rf"(?<!\w)(?:{_W})(?!\w)", lambda m: str(_WORD_NUM[m[0].lower()]), s, flags=re.IGNORECASE)

    out = _WORD_AFTER.sub(lambda m: f"{m[1]} {digits(m[2])}", text)
    return _WORD_BEFORE.sub(lambda m: f"{digits(m[1])} {m[2]}", out)


_AFTER_GEN = re.compile(
    rf"(?<!\w)(после|около|более|менее|свыше|в течение)\s+({_NUM})(?![\w:%]|[.,]\d|-\w)", re.IGNORECASE
)


def _genitive_counts(text: str) -> str:
    """«после 400 лет» → «после четырёхсот лет»."""

    def rep(m: re.Match[str]) -> str:
        n, nxt = _int(m[2]), _next_word(text, m.end())
        fem = bool(nxt) and (nxt in {"недель", "минут", "глав", "книг", "тысяч", "недели", "минуты", "главы"})
        return f"{m[1]} {num2words(n, lang='ru', case='g', gender='f' if fem else 'm')}"

    return _AFTER_GEN.sub(rep, text)


# Words left in Latin letters (live 2026-12-20: «И tick tock и YouTube, вы», «…старый Ford Bronco II» were never spoken:
# the Russian voice skips Latin letters, and a sentence that comes out too short is refused). Known names by hand, the
# rest by English reading rules: not perfect, but heard, and the Russian around it is never lost.
_KNOWN_LATIN = {
    "youtube": "Ютуб", "tiktok": "Тик-Ток", "tick tock": "Тик-Ток", "facebook": "Фейсбук", "instagram": "Инстаграм",
    "google": "Гугл", "zoom": "Зум", "whatsapp": "Вотсап", "ford": "Форд", "bronco": "Бронко", "time": "Тайм",
    "pax romana": "Пакс Романа", "christmas": "Кристмас", "james": "Джеймс", "george": "Джордж", "king": "Кинг",
    "the": "зе", "church": "Чёрч", "iphone": "Айфон", "apple": "Эппл", "amazon": "Амазон", "netflix": "Нетфликс",
    "mr": "мистер", "mrs": "миссис", "dr": "доктор", "ok": "окей", "okay": "окей", "usa": "Ю-Эс-Эй", "tv": "Ти-Ви",
}  # fmt: skip
_LATIN = re.compile(r"(?<![A-Za-z])[A-Za-zÀ-ɏ]+(?:['’][A-Za-z]+)?")
_ROMAN = re.compile(r"(?<![A-Za-z'’])(?:I{2,3}|IV|VI{0,3}|IX|XI{0,3}|XIV|XV|XVI{0,3})(?![A-Za-z'’])")
_ROMAN_VALUE = {"I": 1, "V": 5, "X": 10}
_LETTERS = [  # longest first; English reading
    ("tion", "шн"), ("sion", "жн"), ("ight", "айт"), ("ough", "о"), ("tch", "ч"), ("sch", "ш"), ("igh", "ай"),
    ("sh", "ш"), ("ch", "ч"), ("th", "т"), ("ph", "ф"), ("wh", "в"), ("ck", "к"), ("qu", "кв"), ("kn", "н"),
    ("ee", "и"), ("ea", "и"), ("oo", "у"), ("ou", "ау"), ("ow", "оу"), ("ai", "ей"), ("ay", "ей"), ("ey", "и"),
    ("oy", "ой"), ("oi", "ой"), ("au", "о"), ("aw", "о"), ("ew", "ью"), ("ie", "и"), ("ce", "се"), ("ci", "си"),
    ("cy", "си"), ("ya", "я"), ("yo", "йо"), ("yu", "ю"),
    *zip("abcdefghijklmnopqrstuvwxyz",
         ["а", "б", "к", "д", "е", "ф", "г", "х", "и", "дж", "к", "л", "м", "н", "о", "п", "к", "р", "с", "т", "у",
          "в", "в", "кс", "и", "з"], strict=True),
]  # fmt: skip


def _russian_letters(word: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFD", word.lower()) if c.isascii() and c.isalpha())
    if len(plain) > 3 and plain.endswith("e") and plain[-2] not in "aeiou":
        plain = plain[:-1]  # silent e
    out, i = "", 0
    while i < len(plain):
        for a, b in _LETTERS:
            if plain.startswith(a, i):
                out += b
                i += len(a)
                break
    out = "э" + out[1:] if out.startswith("е") else out  # «эксегеразо», not «ексегеразо»
    return out.capitalize() if word[:1].isupper() else out


def _latin_words(text: str) -> str:
    def roman(m: re.Match[str]) -> str:
        v = [_ROMAN_VALUE[c] for c in m[0]]
        return _cardinal(sum(-a if a < b else a for a, b in zip(v, [*v[1:], 0], strict=True)))

    def word(m: re.Match[str]) -> str:
        if re.match(r"[А-Яа-яЁё]", text2[m.end() : m.end() + 1]) or re.search(r"[А-Яа-яЁё]$", text2[: m.start()]):
            return _russian_letters(m[0]).lower()  # «plecháh» half in Russian: keep it one word
        return _KNOWN_LATIN.get(m[0].lower()) or _russian_letters(m[0])

    if not re.search(r"[A-Za-z]", text):
        return text
    text2 = _ROMAN.sub(roman, text)
    for k in ("tick tock", "pax romana"):
        text2 = re.sub(rf"(?<!\w){k}(?!\w)", _KNOWN_LATIN[k], text2, flags=re.IGNORECASE)
    return _LATIN.sub(word, text2)


# The translator leaves a book's name undeclined («в Бытие», «из Исаия», live 2026-12-20).
_BOOK_CASES = {  # name -> (genitive, dative, prepositional)
    "Бытие": ("Бытия", "Бытию", "Бытии"), "Исаия": ("Исаии", "Исаии", "Исаии"),
    "Иеремия": ("Иеремии", "Иеремии", "Иеремии"), "Второзаконие": ("Второзакония", "Второзаконию", "Второзаконии"),
    "Откровение": ("Откровения", "Откровению", "Откровении"), "Исход": ("Исхода", "Исходу", "Исходе"),
    "Деяния": ("Деяний", "Деяниям", "Деяниях"), "Притчи": ("Притчей", "Притчам", "Притчах"),
    "Малахия": ("Малахии", "Малахии", "Малахии"), "Захария": ("Захарии", "Захарии", "Захарии"),
}  # fmt: skip
_BOOK_AFTER = re.compile(rf"(?<!\w)(в|во|из|к)\s+({'|'.join(_BOOK_CASES)})"
                         r"(?=,?\s+(?:\d|в\s+\w+\s+глав|глав)|[.,;:)]|$)", re.I)  # fmt: skip


def _book_cases(text: str) -> str:
    def rep(m: re.Match[str]) -> str:
        forms = next((f for b, f in _BOOK_CASES.items() if b == m[2]), None)
        if forms is None:
            return m[0]
        return f"{m[1]} {forms[{'из': 0, 'к': 1}.get(m[1].lower(), 2)]}"

    return _BOOK_AFTER.sub(rep, text)


def _bare_verse(m: re.Match[str]) -> str:
    """«3:16» with no book in front: chapter and verse, unless it looks like a time («в 10:30»: as before)."""
    if _TIME_BEFORE.search(m.string[: m.start()]):
        return f"{_cardinal(int(m[1]))}, стих {_cardinal(int(m[2]))}" + (f" — {_cardinal(int(m[3]))}" if m[3] else "")
    return f"глава {_ordinal(int(m[1]), 'n', 'f')}, {_verse_words(m[2], m[3])}"


def normalize_for_speech(text: str, dictionary: list[tuple[str, str]] | None = None) -> str:
    """dictionary: (written, spoken) pairs, e.g. ("Иеровоам", "Иерово+ам") — applied as whole words first."""
    out = text
    for written, spoken in dictionary or []:
        out = re.sub(rf"(?<!\w){re.escape(written)}(?!\w)", spoken, out)
    out = _references(_numbered_books(_number_words(_book_cases(_latin_words(out)))))
    out = _VERSE.sub(_bare_verse, out)
    out = _YEAR.sub(lambda m: f"{_ordinal(int(m[1]), _YEAR_CASE[m[2]])} {m[2]}", out)
    out = _ordinals(out)
    out = _genitive_counts(out)
    out = _cardinals(out)
    out = out.replace("%", " процентов")
    return re.sub(r"[ \t]{2,}", " ", out).strip()
