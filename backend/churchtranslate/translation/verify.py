"""Semantic verification of a translation by a local model (V3).

The reviewer compares meaning only and answers in JSON. It reuses the loaded
translation model (no extra memory). A reviewer is fallible: its verdict
drives a retry or an operator flag, never silent deletion or rewriting.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from churchtranslate.translation.checks import EN_COND, EN_NEG, EN_NUM, Flag
from churchtranslate.translation.prompt import active_glossary, glossary_block, relevant_terms
from churchtranslate.translation.providers import Translator

REVIEW_MAX_TOKENS = 220  # short answers: every generated token costs time on a shared GPU

PROBLEM_TYPES = {"omission", "addition", "meaning_changed", "wrong_number", "wrong_name", "grammar_error"}

REVIEW_RULES = """You are a strict reviewer of English-to-Russian translations of Christian sermons.
Compare the MEANING of the Russian translation with the English source, as a Russian-speaking listener would understand it.

Problem types:
- omission: something said in the English is missing in the Russian
- addition: the Russian states something the English does not say
- meaning_changed: a listener would understand something different — e.g. a negation or contrast reversed, a condition or question turned into a statement, who did what changed
- wrong_number: a number, date, chapter or verse differs
- wrong_name: a person, place, organization or Bible book differs or was invented
- grammar_error: the Russian is ungrammatical in a way a listener would notice (e.g. wrong verb agreement)

Severity:
- "major": a listener would understand something different, false, or confusing
- "minor": nuance or word choice only; the meaning is still carried

Rules:
- Standard Russian equivalents and near-synonyms are correct, not problems.
- The English comes from speech recognition: it may lack punctuation and contain stutters ("the the", "I could I could") that may be translated once. In spoken lists like "not X, a Y, it's Z", the negation continues across the list: it means "not X, not Y, it is Z". So «не X, не Y, это Z» is correct, while «не X, а Y» ("not X BUT Y") reverses the meaning and is a major meaning_changed problem.
- Do NOT report style, word order, punctuation or formality.
- meaning_changed needs a real difference: re-read the English first. If the Russian says what the English itself says — even a loose spoken phrase (e.g. "the world wants your Sundays" -> «мир хочет ваши воскресенья»), a thought the pastor voices aloud ("it's not about, well, I failed, so I quit" -> «речь не о том, что, ну, я провалился, значит, бросаю»), or a question kept as a question («…?») — it is correct.

- Terms from the church glossary (if given) are correct by definition.
- Bible references renumbered to the Russian Synodal Bible as listed (e.g. English Psalm 68 = Синодальный Псалом 67) are correct, not wrong_number; Synodal wording for words the pastor actually read is correct.
- Report only problems in THIS English segment; the Russian must not contain text the English does not say (for example, more of a Bible verse than was spoken is an "addition").

Answer with compact JSON only, no other text. Keep "english" and "russian" to at most 8 words each and "explain" to at most 12 words:
{"verdict": "ok" | "problem", "problems": [{"type": "...", "severity": "major" | "minor", "english": "...", "russian": "...", "explain": "..."}]}
Use "ok" when there are no major problems."""

_RISKY_WORDS = re.compile(
    r"\b(psalm|psalms|chapter|verse|john|matthew|mark|luke|romans|genesis|exodus|isaiah|lord|jesus|christ|"
    r"god|spirit|says|said|quote|written|let|shall|thee|thou|thy|unto|blessed|holy|sin|grace|saved|salvation)\b|\?",
    re.I,
)
LONG_SENTENCE_WORDS = 20  # long sentences carry the most meaning: always reviewed in balanced mode


@dataclass
class VerifierResult:
    verdict: str  # ok | problem | unknown (reviewer output unusable)
    problems: list[dict] = field(default_factory=list)
    ms: float = 0.0
    raw: str = ""

    def as_flags(self) -> list[Flag]:
        # Only major problems are high severity (operator attention); minor ones are information.
        return [
            Flag(f"verifier_{p.get('type', 'problem')}",
                 (p.get("explain") or p.get("type", "problem")) + (f" — «{p['russian']}»" if p.get("russian") else ""),
                 "high" if p.get("severity", "major") == "major" else "low")
            for p in self.problems
        ]  # fmt: skip


def is_high_risk(en: str, flags: list[Flag]) -> bool:
    """Balanced mode: verify sentences where an error would change meaning most."""
    return bool(
        EN_NEG.search(en) or EN_COND.search(en) or EN_NUM.search(en) or _RISKY_WORDS.search(en)
        or len(en.split()) >= LONG_SENTENCE_WORDS or any(f.severity in ("high", "medium") for f in flags)
    )  # fmt: skip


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
    verdict = data.get("verdict")
    if verdict not in ("ok", "problem"):
        return VerifierResult("unknown", raw=raw)
    if verdict == "problem" and not problems:
        return VerifierResult("unknown", raw=raw)
    major = [p for p in problems if p.get("severity", "major") == "major"]
    return VerifierResult("problem" if major else "ok", problems, raw=raw)


class SemanticVerifier:
    def __init__(self, translator: Translator) -> None:
        self.translator = translator

    async def verify(self, en: str, ru: str, context_en: str = "", scripture: str = "") -> VerifierResult:
        terms = glossary_block(relevant_terms(en, active_glossary()))
        user = (
            (f"Earlier context (do not review):\n{context_en}\n\n" if context_en else "")
            + (f"Church {terms}\n\n" if terms else "")
            + (f"{scripture}\n\n" if scripture else "")
            + f"English source:\n{en}\n\nRussian translation:\n{ru}"
        )
        t0 = time.perf_counter()
        c = await self.translator.complete(
            [{"role": "system", "content": REVIEW_RULES}, {"role": "user", "content": user}],
            max_tokens=REVIEW_MAX_TOKENS,
        )
        r = _parse(c.raw or c.text)
        r.ms = round((time.perf_counter() - t0) * 1000, 1)
        return r
