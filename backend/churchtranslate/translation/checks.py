"""Deterministic translation checks (step 7, v2).

Each check returns a machine code, a human message and a severity:
  high   — meaning is probably wrong (omission, reversed negation, changed number, invented name)
  medium — should be looked at
  low    — information only
Flags never silently drop or rewrite a translation; they drive retries and the
operator attention list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EN_NEG = re.compile(r"\b(not|never|no|nobody|nothing|none|neither|nor|without|cannot)\b|n't\b", re.I)
RU_NEG = re.compile(
    r"(?<![а-яё])(не|ни|нет|никогда|ничего|ничто|никто|никого|никакой|никакого|без|нельзя)(?![а-яё])", re.I
)
EN_NUM = re.compile(r"\d[\d,\s]*\d|\d")
LATIN_WORD = re.compile(r"\b[A-Za-z]{3,}\b")
WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "hundred": 100, "thousand": 1000,
}  # fmt: skip


@dataclass
class Flag:
    code: str
    message: str
    severity: str = "medium"  # high | medium | low


# Russian uses «не» in polite requests and fixed phrases that are not negations:
# «Не могли бы вы…?» = "Would you…?", «не так ли?» = "isn't it?", «не только» = "not only" (EN has "not").
RU_POLITE_NE = re.compile(
    r"(?<![а-яё])не (могли|мог|могла|можете|хотите|хотел|хотела|хотели|желаете|правда|так|только|"
    r"раз|сколько)(?![а-яё])",
    re.I,
)
EN_COND = re.compile(r"\b(if|unless|whether|provided that|in case)\b", re.I)
RU_COND = re.compile(r"(?<![а-яё])(если|ли|бы|б|разве|ежели|коли|пока не|в случае|будь то|при условии)(?![а-яё])", re.I)

# A quotation that opens with «Что» although the English has no "what": an added word that changes the quote.
QUOTE_CHTO = re.compile(r"[:,—-]\s*[«\"„“]\s*Что(?![а-яё])")
EN_WHAT = re.compile(r"\bwhat\b", re.I)

_RU_SCALE = re.compile(r"\s*(тысяч\w*|тыс\.?|миллион\w*|млн\.?)", re.I)


def _numbers(text: str) -> set[str]:
    out = set()
    for m in EN_NUM.finditer(text):
        digits = re.sub(r"[,\s]", "", m.group())
        if not digits:
            continue
        n = int(digits)
        out.add(str(n))
        scale = _RU_SCALE.match(text, m.end())  # "100 тысяч" == 100000, "2 млн" == 2000000
        if scale:
            out.add(str(n * (1_000_000 if scale.group(1).lower().startswith(("милл", "млн")) else 1000)))
    return out


def looks_like_loop(text: str, min_repeats: int = 4) -> bool:
    """True if a 1-3 word phrase repeats back-to-back min_repeats times (generation loop)."""
    words = re.findall(r"\w+", text.lower())
    for n in (1, 2, 3):
        run = 1
        for i in range(n, len(words) - n + 1, n):
            run = run + 1 if words[i : i + n] == words[i - n : i] else 1
            if run >= min_repeats:
                return True
    return False


def max_tokens_for(en: str) -> int:
    """Generous cap: Russian is ~1.3x English words, ~2-3 tokens per word. Stops runaway loops early."""
    return min(600, 40 + 6 * len(en.split()))


EN_FUNCTION_WORDS = {"the", "to", "that", "every", "each", "and", "of", "for", "with", "is", "are", "was", "they", "we",
                     "you", "this", "these", "those", "have", "has", "not", "but", "our", "your",
                     # live 2026-12-06 «Того, Who говорит», «тем, who служат Ему»: in 2205 lines these words fired
                     # only on those two
                     "who", "whom", "which", "what", "when", "where", "why", "him", "his", "her", "he", "she", "them",
                     "their", "will", "would", "shall", "should", "be", "been", "in", "on", "at", "from", "by", "if",
                     "so", "do", "does", "did", "it", "me", "my", "us", "were", "or", "than", "then", "there",
                     "here"}  # fmt: skip


def check_translation(
    en: str,
    ru: str,
    allowed_latin: set[str] | None = None,
    *,
    finish_reason: str | None = None,
    previous: tuple[str, str] | None = None,
    number_equivalents: dict[str, set[str]] | None = None,
) -> list[Flag]:
    """number_equivalents: English number -> Russian numbers that correctly render it
    (Bible references renumbered to the Synodal Bible: "Psalm 68" -> «Псалом 67»)."""
    flags: list[Flag] = []
    if not ru.strip():
        return [Flag("empty", "Translation is empty.", "high")]
    if "<think" in ru or "</think>" in ru:
        flags.append(Flag("reasoning_leak", "Model reasoning text leaked into the translation.", "high"))
    if finish_reason == "length":
        flags.append(Flag("truncated", "The translation was cut off before it finished.", "high"))

    en_neg, ru_neg = len(EN_NEG.findall(en)), len(RU_NEG.findall(ru))
    if en_neg > 0 and ru_neg == 0:
        flags.append(Flag("negation_missing", f"English has {en_neg} negation(s); Russian has none.", "high"))
    elif en_neg == 0 and ru_neg > len(RU_POLITE_NE.findall(ru)):
        flags.append(Flag("negation_added", "Russian contains a negation the English does not have.", "medium"))

    if EN_COND.search(en) and not RU_COND.search(ru):
        flags.append(
            Flag("condition_missing", "English has a condition (if/unless/whether); Russian has none.", "high")
        )
    if "?" in en and "?" not in ru:
        flags.append(Flag("question_lost", "English asks a question; the Russian is not a question.", "medium"))

    ru_nums = _numbers(ru)
    # "between 12 and 15,000" is correctly rendered "от 12 000 до 15 000": accept the shared scale.
    eq = number_equivalents or {}
    missing = [
        n
        for n in sorted(_numbers(en))
        if n not in ru_nums and str(int(n) * 1000) not in ru_nums and not (eq.get(n, set()) & ru_nums)
    ]
    if missing:
        flags.append(Flag("number_missing", f"Numbers missing or changed in Russian: {', '.join(missing)}", "high"))
    # A Bible reference must use Synodal numbers (owner decision): "Psalm 51:10" -> «Псалом 50:12», not «стих 10».
    kept_english = [(n, alts) for n, alts in eq.items() if n not in alts and n in ru_nums and not (alts & ru_nums)]
    if kept_english:
        flags.append(
            Flag(
                "scripture_numbering",
                "Bible reference uses English numbering; Synodal is: "
                + "; ".join(f"{n} -> {'/'.join(sorted(a, key=int))}" for n, a in kept_english),
                "medium",
            )
        )

    allowed = {w.lower() for w in (allowed_latin or set())}
    en_words_l = {w.lower() for w in re.findall(r"[A-Za-z']+", en)}
    latin = [w for w in LATIN_WORD.findall(ru) if w.lower() not in allowed]
    invented = [w for w in latin if w.lower().rstrip("s").rstrip("'") not in en_words_l and w.lower() not in en_words_l]
    kept = [w for w in latin if w not in invented]
    if invented:
        flags.append(Flag("invented_name", f"Words that are not in the English: {', '.join(invented[:6])}", "high"))
    # a lower-case English word is never a name («natural человеком», «склонны romanticize», live 2026-12-20), unless he
    # is talking about the word itself («то есть profane», «слово — exegerazo»)
    named = {w.lower() for w in _WORD_ITSELF.findall(ru)}
    left = [w for w in kept if w.lower() in EN_FUNCTION_WORDS or (w.islower() and w.lower() not in named)]
    if not_russian(ru):
        flags.append(Flag("not_translated", "The answer is still in English; write it in Russian.", "high"))
    if _MIXED.search(ru):
        flags.append(Flag("broken_word", "A word mixes Latin and Russian letters; write it in Russian.", "high"))
    if "Ты, Тебя" in ru:
        flags.append(Flag("rule_spoken", "Words of these instructions are in the translation; remove them.", "high"))
    if _RU_NOBODY.search(ru) and en_neg and not _EN_NOBODY.search(en):
        flags.append(Flag("negation_moved", "Russian says nobody/never/nothing; the English does not. Keep the "
                          "negation on the word it belongs to.", "high"))  # fmt: skip
    # «устранить every препятствие» (2026-11-29): a name or a quoted word is fine, these never are
    if left and len(re.findall(r"[а-яё]+", ru.lower())) > len(latin):
        flags.append(Flag("english_left", f"English words left in the translation: {', '.join(left[:6])}", "medium"))
    if kept:
        flags.append(Flag("untranslated_english", f"English words kept as-is: {', '.join(kept[:6])}", "low"))

    en_words, ru_words = len(en.split()), len(ru.split())
    if looks_like_loop(ru):
        flags.append(Flag("repetition_loop", "The model got stuck repeating words.", "high"))
    if en_words >= 6 and ru_words < 0.55 * en_words:
        flags.append(
            Flag("too_short", f"Possible omission: {ru_words} Russian words for {en_words} English words.", "high")
        )
    if en_words >= 4 and ru_words > 2.2 * en_words:
        flags.append(
            Flag("too_long", f"Possible addition: {ru_words} Russian words for {en_words} English words.", "medium")
        )
    # Live test 2026-11-14: "you would say, well, we worship God" -> «вы бы сказали: «Что мы поклоняемся Богу»».
    if QUOTE_CHTO.search(ru) and not EN_WHAT.search(en):
        flags.append(
            Flag(
                "quote_word_added",
                "The quotation starts with «Что», which the English does not say; remove it.",
                "high",
            )
        )
    if previous and previous[1].strip() == ru.strip() and previous[0].strip() != en.strip():
        flags.append(Flag("duplicate_previous", "Same Russian as the previous segment for different English.", "high"))
    return flags


_MIXED = re.compile(r"[A-Za-z][а-яёА-ЯЁ]|[а-яёА-ЯЁ][A-Za-zÀ-ɏ]|[A-Za-z]+[À-ɏ]|[А-Яа-яЁё]*\ufffd+[А-Яа-яЁё]*")
_CYR = re.compile(r"[А-Яа-яЁё]+")
# «никто … не верил» for "everyone … believed" (live 2026-12-20): a "nobody/never/nothing" the English never said
_RU_NOBODY = re.compile(r"(?<![а-яё])(никто|никого|никому|никогда|ничто|ничего|ничему)(?![а-яё])", re.I)
_EN_NOBODY = re.compile(r"\b(no|nobody|nothing|none|never|any\w*|ever|neither|nor|without|not a\w*)\b", re.I)


_WORD_ITSELF = re.compile(r"(?:то есть|слово|означает|[«“\"(—–:])\s*([A-Za-z]+)(?![A-Za-z\s]*[A-Za-z])", re.IGNORECASE)


def not_russian(text: str) -> bool:
    """The "translation" is still English (live 2026-12-20: "the They ability of mass media." was never spoken)."""
    latin = re.findall(r"[A-Za-z]{2,}", text)
    return len(latin) >= 3 and len(latin) > 2 * len(_CYR.findall(text))


def worst(flags: list[Flag]) -> str | None:
    order = {"high": 3, "medium": 2, "low": 1}
    return max((f.severity for f in flags), key=order.__getitem__, default=None)
