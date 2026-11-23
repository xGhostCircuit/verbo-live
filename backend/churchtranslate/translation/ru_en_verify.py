"""Russian → English translation checking (P12, step RE3): automatic checks + a meaning reviewer.

Mirrors translation/checks.py and translation/verify.py (English → Russian), which it does not change. Flags never
drop or rewrite a translation: they drive one automatic re-translation and the operator's attention list.

Speech-recognition errors in the Russian (a missed «не», a garbled phrase) cannot be fixed by the translator: the
reviewer reports them as `source_unclear` so the operator sees them; nothing is changed automatically.
"""

from __future__ import annotations

import json
import re
import time

from churchtranslate.translation.checks import EN_NEG, RU_NEG, RU_POLITE_NE, Flag, _numbers, looks_like_loop
from churchtranslate.translation.providers import Translator
from churchtranslate.translation.verify import REVIEW_MAX_TOKENS, VerifierResult

RU_COND_STRONG = re.compile(r"(?<![а-яё])(если|ежели|разве|в случае|при условии|пока не)(?![а-яё])", re.I)
EN_COND_RU = re.compile(r"\b(if|unless|whether|provided that|in case|would|could|were|until)\b", re.I)  # «если бы»
# English negation incl. words that carry «не» without "not" («не смог» = "was unable", «не прошел» = "failed")
EN_NEG_WIDE = re.compile(EN_NEG.pattern + r"|\b(unable|fail|fails|failed|failure|refuse|refused|refuses|lack|lacked|"
                         r"lacking|instead|no longer|nowhere|neither|hardly|unless)\b", re.I)  # fmt: skip
EN_NOT_ONLY = re.compile(r"\bnot only\b", re.I)
# A negation inside a Russian word: «незнавшего», «неверующий», «несправедливость», «бессмысленно», «ничем»
RU_NEG_INSIDE = re.compile(r"(?<![а-яё])(не|ни|без|бес)(?!бо|бес|сколько|сколь|сти|су|сл|мец|мц|деля)[а-яё]{4,}", re.I)
DIVINE = re.compile(r"\b(god|lord|jesus|christ|father|son|spirit|holy spirit|messiah|savior|saviour)\b", re.I)
# Spoken Russian filler that English drops naturally («вот здесь мы с вами видим» = "here we see")
RU_FILLER = re.compile(
    r"(?<![а-яё])(вот|ну|же|ведь|вами|знаете|значит|так сказать|как бы|то есть|там|это самое)(?![а-яё])", re.I
)
_CYRILLIC = re.compile(r"[А-Яа-яЁё]{2,}")

PROBLEM_TYPES = {"omission", "addition", "meaning_changed", "wrong_number", "wrong_name", "pronoun_error",
                 "grammar_error", "source_unclear"}  # fmt: skip

REVIEW_RULES_RU_EN = """You are a strict reviewer of Russian-to-English translations of Christian sermons.
Compare the MEANING of the English translation with the Russian source, as an English-speaking listener would understand it.

Problem types:
- omission: something said in the Russian is missing in the English (also one item of a list)
- addition: the English states something the Russian does not say (an added event, doctrine, name or explanation)
- meaning_changed: a listener would understand something different — e.g. a negation or contrast reversed, a condition or question turned into a statement, who did what changed
- wrong_number: a number, date, chapter or verse differs
- wrong_name: a person, place or Bible book differs or was invented
- pronoun_error: He, Him, His, Himself capitalized for a human being (Adam, Eve, Abraham, the pastor, a listener). Capitals are only for God (Father, Son, Holy Spirit). Speech recognition sometimes capitalizes «Он» for a person; judge from context who is meant.
- grammar_error: the English is ungrammatical in a way a listener would notice
- source_unclear: the RUSSIAN itself looks like a speech-recognition error — a garbled or non-existent word, a sentence cut off in the middle, or a sentence that contradicts its own context (e.g. a missing «не»). Report it even if the translation follows the Russian faithfully. Put the doubtful Russian words in "russian". When the translation renders such a passage sensibly, that is NOT meaning_changed or omission.

Severity:
- "major": a listener would understand something different, false, or confusing
- "minor": nuance or word choice only; the meaning is still carried

Rules:
- Standard English equivalents and near-synonyms are correct, not problems. Idiomatic renderings («друзья» -> "friends", «знаете» -> "you know") are correct.
- Spoken filler left out of the English is correct, not an omission: «ну», «вот», «так сказать», «как бы», «там», «это самое», «знаете» as filler, a tag «да?», and «то есть» that only restarts the sentence.
- The Russian comes from speech recognition: it may lack punctuation and contain stutters or self-corrections («Адама, простите, Адама») that may be translated once.
- Do NOT report style, word order, punctuation or formality. Lowercase he/him for God is a style choice, not a problem.
- Standard English forms of Bible names and places are correct even when they look different from the Russian transliteration (e.g. Иаков = Jacob, Илия = Elijah, Иегова = Jehovah, Вефиль = Bethel). «мы с вами» = "we" (with you is not needed).
- Comparisons such as «как и X, Y …» ("just as X, Y …") keep their meaning; do not report them unless the English reverses who did what.
- Before you answer "problem", check the Russian again: if the word or item you think is missing or added is actually there, it is not a problem.
- source_unclear is always "minor" unless the translation states something clearly false because of it; then "major".
- Report only problems in THIS Russian segment.

Answer with compact JSON only, no other text. Keep "russian" and "english" to at most 8 words each and "explain" to at most 12 words:
{"verdict": "ok" | "problem", "problems": [{"type": "...", "severity": "major" | "minor", "russian": "...", "english": "...", "explain": "..."}]}
Use "ok" when there are no major problems."""

_RISKY_RU = re.compile(
    r"(?<![а-яё])(бог\w*|господ\w*|иисус\w*|христ\w*|дух\w*|отц\w*|отец|сын\w*|глав\w*|стих\w*|псал\w*|"
    r"сказал\w*|написан\w*|грех\w*|греш\w*|благодат\w*|спасен\w*|писани\w*|евангели\w*)(?![а-яё])",
    re.I,
)
_CAP_PRONOUN_RU = re.compile(r"(?<![А-Яа-яЁё])(Он|Его|Него|Ему|Нему|Им|Ним|Нём|Сам|Свой|Своего|Своей)(?![а-яё])")
LONG_SENTENCE_WORDS_RU = 16  # Russian has fewer, longer words than English


# Russian has no thousands comma: «5, 8» and «5 ,14» are chapter and verse; «2,5» (a decimal, no space) stays
_RU_LIST_COMMA = re.compile(r"(\d)(?:\s+,\s*|,\s+)(?=\d)")


def check_ru_en(
    ru: str,
    en: str,
    *,
    finish_reason: str | None = None,
    previous: tuple[str, str] | None = None,
    equivalents: dict[str, set[str]] | None = None,
) -> list[Flag]:
    """Automatic checks of one Russian → English translation. `previous` = (russian, english) of the last thought.
    `equivalents`: Russian Bible numbers and the English numbers that correctly render them («Псалом 22» = Psalm 23)."""
    if not en.strip():
        return [Flag("empty", "Translation is empty.", "high")]
    flags: list[Flag] = []
    if re.search(r"\[[^\]]*\]", en) and "[" not in ru:  # live 2026-11-18: "People do not use [other gods'] names"
        flags.append(Flag("bracket_added", "Words in [brackets] were added that the pastor did not say; remove them.",
                          "high"))  # fmt: skip
    if "<think" in en or "</think>" in en:
        flags.append(Flag("reasoning_leak", "Model reasoning text leaked into the translation.", "high"))
    if finish_reason == "length":
        flags.append(Flag("truncated", "The translation was cut off before it finished.", "high"))

    ru_neg = len(RU_NEG.findall(ru)) - len(RU_POLITE_NE.findall(ru))  # polite «не могли бы» = "would you"
    en_neg = len(EN_NEG_WIDE.findall(en))
    # False alarms seen live 2026-11-18 (owner: review G): «не только» -> "not only" is no added negation;
    # «незнавшего греха» -> "who knew no sin", «неверующий» -> "who does not believe" carry «не» inside the word;
    # English the pastor said himself (no Russian letters) is passed through and has nothing to compare.
    en_neg_added = en_neg - len(EN_NOT_ONLY.findall(en))
    if ru_neg > 0 and en_neg == 0:
        flags.append(Flag("negation_missing", f"Russian has {ru_neg} negation(s); English has none.", "high"))
    elif (ru_neg <= 0 and en_neg_added > 0 and _CYRILLIC.search(ru)
          and not RU_NEG_INSIDE.search(ru)):  # fmt: skip
        flags.append(Flag("negation_added", "English contains a negation the Russian does not have.", "medium"))
    if RU_COND_STRONG.search(ru) and not EN_COND_RU.search(en):
        flags.append(Flag("condition_missing", "Russian has a condition (если/разве); English has none.", "high"))
    if "?" in ru and "?" not in en:
        flags.append(Flag("question_lost", "Russian asks a question; the English is not a question.", "medium"))

    en_nums = _numbers(en)
    eq = equivalents or {}
    ru_for_numbers = _RU_LIST_COMMA.sub(r"\1; ", ru)  # «Евреям 5, 8» is chapter 5, verse 8 — not 58
    missing = [n for n in sorted(_numbers(ru_for_numbers)) if n not in en_nums and not (eq.get(n, set()) & en_nums)]
    if missing:
        flags.append(Flag("number_missing", f"Numbers missing or changed in English: {', '.join(missing)}", "high"))
    left = _CYRILLIC.findall(en)
    if left:
        flags.append(Flag("untranslated", f"Russian words left in the English: {', '.join(left[:6])}", "high"))

    ru_words, en_words = len(RU_FILLER.sub(" ", ru).split()), len(en.split())  # filler is not omitted content
    if looks_like_loop(en):
        flags.append(Flag("repetition_loop", "The model got stuck repeating words.", "high"))
    if ru_words >= 6 and en_words < 0.7 * ru_words:  # English is normally 1.1-1.5x the Russian word count
        flags.append(
            Flag("too_short", f"Possible omission: {en_words} English words for {ru_words} Russian words.", "high")
        )
    if ru_words >= 4 and en_words > 2.6 * ru_words:
        flags.append(
            Flag("too_long", f"Possible addition: {en_words} English words for {ru_words} Russian words.", "medium")
        )
    if previous and previous[1].strip() == en.strip() and previous[0].strip() != ru.strip():
        flags.append(Flag("duplicate_previous", "Same English as the previous thought for different Russian.", "high"))
    return flags


def is_high_risk_ru(ru: str, flags: list[Flag]) -> bool:
    """Balanced mode: review the Russian sentences where an error would change meaning most."""
    return bool(
        RU_NEG.search(ru) or RU_COND_STRONG.search(ru) or re.search(r"\d", ru) or "?" in ru
        or _RISKY_RU.search(ru) or _CAP_PRONOUN_RU.search(ru) or len(ru.split()) >= LONG_SENTENCE_WORDS_RU
        or any(f.severity in ("high", "medium") for f in flags)
    )  # fmt: skip


_MID_CAP_PRONOUN = re.compile(r"(?<![.!?…:;\"“‘(]\s)(?<![.!?…:;\"“‘(])(?<!^)\b(He|Him|His|Himself)\b")

PRONOUN_RULES = """You resolve pronouns in an English translation of a Christian sermon.
Each marked pronoun looks like [1:he]. Using the Russian source and the earlier context, say who or what each marked pronoun refers to: a short name such as "God", "Christ", "the Holy Spirit", "Adam", "Eve", "Abraham", "the pastor", "a listener".
Answer with compact JSON only, no other text: {"1": "...", "2": "..."}"""


def mark_capital_pronouns(en: str) -> tuple[str, list[str]]:
    """Lower-case every mid-sentence capital He/Him/His/Himself and number it ([1:he]), so the capital itself can't
    tell the model who is meant. Returns (marked text, the original words in order)."""
    words: list[str] = []

    def mark(m: re.Match[str]) -> str:
        words.append(m.group(1))
        return f"[{len(words)}:{m.group(1).lower()}]"

    return _MID_CAP_PRONOUN.sub(mark, en.strip()), words


def pronoun_problems(raw: str, words: list[str]) -> list[dict]:
    """Capitals only for God: decided by this rule from the model's resolution, not by the model's verdict."""
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL), flags=re.DOTALL)
    try:
        who = json.loads(m.group()) if m else {}
    except json.JSONDecodeError:
        return []
    out = []
    for i, word in enumerate(words, 1):
        ref = str(who.get(str(i)) or "")
        if ref and not DIVINE.search(ref):
            out.append({"type": "pronoun_error", "severity": "major", "russian": word, "source": "",
                        "explain": f"“{word}” capitalized, but it means {ref[:30]} (capitals only for God)"})  # fmt: skip
    return out


def _parse(raw: str) -> VerifierResult:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return VerifierResult("unknown", raw=raw)
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError:
        return VerifierResult("unknown", raw=raw)
    problems = [p for p in data.get("problems") or [] if isinstance(p, dict) and p.get("type") in PROBLEM_TYPES]
    for p in problems:  # the English → Russian flag text shows p["russian"]; here the translation is p["english"]
        p["russian"], p["source"] = p.get("english", ""), p.get("russian", "")
    if data.get("verdict") not in ("ok", "problem") or (data.get("verdict") == "problem" and not problems):
        return VerifierResult("unknown", raw=raw)
    major = [p for p in problems if p.get("severity", "major") == "major"]
    return VerifierResult("problem" if major else "ok", problems, raw=raw)


class RuEnVerifier:
    """Meaning reviewer for Russian → English. Reuses the loaded translation model (no extra memory)."""

    def __init__(self, translator: Translator) -> None:
        self.translator = translator

    async def verify(self, ru: str, en: str, context_ru: str = "", glossary: str = "") -> VerifierResult:
        """glossary: the church's preferred terms for this thought (RE5) — using them is correct, not a problem."""
        user = (
            (f"Earlier context (do not review):\n{context_ru}\n\n" if context_ru else "")
            + (f"{glossary}\n\n" if glossary else "")
            + f"Russian source:\n{ru}\n\nEnglish translation:\n{en}"
        )
        t0 = time.perf_counter()
        c = await self.translator.complete(
            [{"role": "system", "content": REVIEW_RULES_RU_EN}, {"role": "user", "content": user}],
            max_tokens=REVIEW_MAX_TOKENS,
        )
        r = _parse(c.raw or c.text)
        marked, words = mark_capital_pronouns(en)
        if words:  # a capital He/Him mid-sentence: who is meant? (Whisper capitalizes «Он» for Adam)
            ctx = f"Earlier context:\n{context_ru}\n\n" if context_ru else ""
            c2 = await self.translator.complete(
                [{"role": "system", "content": PRONOUN_RULES},
                 {"role": "user", "content": f"{ctx}Russian source:\n{ru}\n\nEnglish with marked pronouns:\n{marked}"}],
                max_tokens=60,
            )  # fmt: skip
            found = pronoun_problems(c2.raw or c2.text, words)
            if found:
                r.problems = [p for p in r.problems if p.get("type") != "pronoun_error"] + found
                r.verdict = "problem"
        r.ms = round((time.perf_counter() - t0) * 1000, 1)
        return r
