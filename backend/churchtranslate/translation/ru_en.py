"""Russian → English translation (P12, step RE2). Beside the English → Russian code, which it does not change.

Same guarantees as translation/service.py (tested): every finalized Russian segment lands in exactly one thought,
thoughts are translated and emitted in order, a failed translation is retried once and then shown as FAILED with the
Russian text — never skipped. Reuses TranslationService's queue, ordering, retry and drain; only the prompt and the
per-thought work differ.

Checking (step RE3): translation/ru_en_verify.py — automatic checks and a meaning reviewer, same flow as English →
Russian. Bible (step RE4): Russian references (Synodal numbers) are detected (bible/references_ru.py), converted to
English numbers and given to the translator with the English verse text (ESV by default, KJV when ESV is not
imported on this computer; bible/context_ru_en.py). The Synodal lookup in TranslationService is never called here.
Glossary (step RE5): the church's Russian -> English terms found in the thought (glossary/ru_en.py) go to the
translator and the reviewer as preferences, never forced substitutions.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from churchtranslate.bible.context_ru_en import (
    READ_AHEAD_VERSES,
    EnglishContext,
    build_context_ru_en,
    number_equivalents_ru_en,
    scripture_block_ru_en,
)
from churchtranslate.bible.english import EDITIONS, EnglishBible
from churchtranslate.bible.read_aloud import READ_SHARE, READ_WHOLE, quoted, read_share, stems, unread_edges
from churchtranslate.bible.references_ru import RuRef, RuReferenceTracker
from churchtranslate.bible.store import SynodalBible
from churchtranslate.bible.verse_finder import VerseFinder
from churchtranslate.contracts import (
    FinalTranscriptSegment,
    ScriptureInfo,
    ThoughtTranslation,
    TranslationFlag,
    TranslationStatus,
)
from churchtranslate.glossary.ru_en import active_glossary_ru_en, glossary_block_ru_en, relevant_terms_ru
from churchtranslate.translation.checks import Flag, looks_like_loop
from churchtranslate.translation.providers import Completion
from churchtranslate.translation.ru_en_verify import RuEnVerifier, check_ru_en, is_high_risk_ru
from churchtranslate.translation.service import RECENT_PASSAGE_THOUGHTS, ThoughtGrouper, TranslationService, _score, log
from churchtranslate.translation.verify import VerifierResult

REVIEW_CONTEXT_THOUGHTS = 4  # who «он» is: Adam was often named 3-4 short thoughts earlier (live pace)
# One automatic re-translation for clear-cut, checkable problems (as English → Russian, service.py).
AUTO_FIX_CODES_RU_EN = {"negation_missing", "number_missing", "too_short", "repetition_loop", "condition_missing",
                        "truncated", "duplicate_previous", "empty", "untranslated",
                        "scripture_not_quoted", "bracket_added"}  # fmt: skip
AUTO_FIX_REVIEWER_RU_EN = {"verifier_omission", "verifier_addition", "verifier_wrong_number", "verifier_wrong_name",
                           "verifier_pronoun_error", "verifier_grammar_error"}  # fmt: skip

# A "meaning changed" finding is retried only when it is dangerous (owner 2026-11-19, review A): the meaning reversed
# («Не влезай — убьёт» -> "it will not kill you") or a wrong Bible reference (James 1:13 -> "1 Chronicles 13").
# Retrying every "meaning changed" (1 in 6 sentences live, many false) would add delay to the voice.
UNREAD_SHARE = 0.5  # a part of a verse with less than this share of its words spoken was not read


def not_read(part: str, spoken: str) -> bool:
    """True when this part of a verse was NOT read (fewer than UNREAD_SHARE of its words spoken)."""
    w = stems(part)
    return bool(w) and len(w & stems(spoken)) / len(w) < UNREAD_SHARE


_DANGER = re.compile(r"opposite|revers|negat|contradict|flip|\b(book|reference|chapter)\b", re.I)


def dangerous_meaning_change(f: Flag) -> bool:
    return f.code == "verifier_meaning_changed" and bool(_DANGER.search(f.message))


SYSTEM_RULES_RU_EN = """You are a professional simultaneous interpreter for a Christian church. You translate the pastor's sermon from Russian into English for English-speaking listeners.

Translate the CURRENT segment completely and faithfully:
- Translate every statement, name, number, statistic, place, question and example. Never summarize, shorten, skip, or merge away content.
- Never add explanations, commentary, greetings or anything the pastor did not say. Never change doctrinal meaning.
- Keep every negation (не, ни, нет, никогда, ничего, нельзя) and every condition (если, если бы, разве, хотя) exactly.
- Keep questions as questions and rhetorical questions as rhetorical.
- Keep who is speaking: quotations, Scripture quoted by the pastor, and words attributed to others.
- Keep numbers as digits (82 процента -> 82 percent; 340 000 -> 340,000).
- Keep every Bible reference (book, chapter, verse) as spoken; use the standard English book names (Бытие -> Genesis, Исход -> Exodus, Второзаконие -> Deuteronomy, Исаия -> Isaiah, Деяния -> Acts, Римлянам -> Romans, Евреям -> Hebrews, Откровение -> Revelation). Russian Bibles number the books of Samuel and Kings together: 1-я книга Царств -> 1 Samuel, 2-я книга Царств -> 2 Samuel, 3-я книга Царств -> 1 Kings, 4-я книга Царств -> 2 Kings (so «Первая книга Царств, 17 глава» is 1 Samuel 17, never "First Kings").
- When the pastor quotes or paraphrases Scripture, translate his actual words; do not replace them with a different verse.
- Write natural, clear spoken American English. Translate idioms and Russian church expressions by their meaning (друзья -> friends; братья и сестры -> brothers and sisters; аминь -> amen).
- Keep the pastor's direct address to the congregation ("you", "friends", "dear church").
- Spoken filler is not content and is left out (owner 2026-11-18; it made the English 16% longer than the Russian and the voice fell 46 s behind): «ну», «вот», «так сказать», «как бы», «там», «это самое», «знаете» / «вы знаете» used only as filler, a tag «да?» / «да,» asking for agreement, and «то есть» when it only restarts or continues the sentence. Keep these words when they carry meaning: «вот этот человек» -> "this man", «да» as an answer -> "yes", «знаете, почему?» -> "do you know why?", «то есть» introducing a real explanation -> "that is" / "in other words". Leave out nothing else: every statement, address («друзья», «братья и сестры») and example stays.
- Intentional repetition for emphasis must be kept. Accidental stutters from speech recognition (e.g. "вот вот", "если бы, если бы") may be translated once.
- The speech-recognition text may lack punctuation; punctuate the English naturally.
- The Russian comes from speech recognition. If a phrase is garbled or unclear, translate the words that are there as closely as you can; never guess or add content (no theology, events or names the pastor did not say). A single garbled word whose meaning is not clear from the context is left out — never replaced by a guess (a garbled «но варизвачен» must not become "but he was faithful").
- Speech recognition often mishears Bible names. When a garbled word is clearly a Bible person or place from the story being told, write the standard English Bible name: «херонии» / «Хевроне» -> Hebron, «Ави Солома» / «Авессалома» -> Absalom, «Иерусавии» / «Вирсавии» -> Bathsheba, «на фан» / «Нафан» -> Nathan, «саморенен» / «самарянин» -> Samaritan, «Галиаф» -> Goliath, «Исей» -> Jesse. Never turn one name into two people, and never into a city.
- Never add words in [brackets] or (parentheses) that the pastor did not say.
- Never soften, censor or replace words the pastor quotes as an example, even an oath or exclamation he is condemning: «о май гад» / «О Боже мой» used as an example of taking God's name in vain -> "Oh my God" (never "oh man"). Words he says in English stay exactly as he said them.
- When the pastor corrects himself or searches for a word, translate only his final choice (owner 2026-11-19): «Ефесянам, Фессалоникийцам, 2 Фессалоникийцам 1, 9» -> "2 Thessalonians 1:9"; «на обрыве погибшим, погибшем, погибающем» -> "over the abyss of destruction" (one word); «был один такой... было одно такое преступление» -> "there was a crime". Only false starts and self-corrections — a repetition for emphasis («справедливость, справедливость») stays.
- Never add a detail the Russian does not give: «дитя» / «ребёнок» -> "child" (not "son" or "daughter" unless the pastor says which); «оно» for a child -> "the child", never "it". Count words keep their noun: «40 ударов» / «40 раз» about lashes -> "40 lashes", not "40 times".
- Russian word order in questions becomes natural English: «Это делает тебя кем?» -> "What does that make you?"; «Вы видели?» -> "Did you notice?".
- In spoken Russian «как не …», «сколько не …», «что не …» in a "no matter how" clause means «как ни …»: «как мы не хотели, все равно не разрешили» = "no matter how much we wanted to, they still did not allow it" (not "didn't want"). Every item in a list must be kept (e.g. «Авраама, Исаака и Иакова» -> "Abraham, Isaac and Jacob").
- Capitalize He, Him, His only for God (Father, Son, Holy Spirit). Speech recognition sometimes capitalizes «Он» for a person: decide from context. A person (Adam, Eve, Abraham, the pastor, a listener) is always he, him, his, even when the Russian has «Он», «Него», «Его» capitalized.

- A very long sentence can arrive in parts: the CURRENT segment may end with a comma (the rest comes next) or start in lowercase (it continues the previous segment). Translate exactly that part so it joins the previous and next English parts: keep the comma at the end, never finish, begin or complete the sentence with words that are not in this part. Start with a capital letter whenever the Russian starts with one; use lowercase only when the Russian starts in lowercase.

Output ONLY the English translation of the CURRENT segment. No quotes, no notes, no Russian."""

_SENTENCE_END_RU = re.compile(r"[.?!…][\"'”’»)\]]*$")  # Russian quotes close with »
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def build_messages_ru_en(
    current_ru: str, history: list[tuple[str, str]], topic: str | None = None, scripture: str = "", glossary: str = ""
) -> list[dict[str, str]]:
    """history: recent (russian, english) pairs, oldest first. Context only — not to be re-translated."""
    parts = []
    if topic:
        parts.append(f"Sermon topic: {topic}")
    if glossary:
        parts.append(glossary)
    if scripture:
        parts.append(scripture)
    if history:
        ctx = "\n".join(f"RU: {r}\nEN: {e}" for r, e in history)
        parts.append(f"Previous segments (context only, already translated — do NOT translate again):\n{ctx}")
    parts.append(f"CURRENT segment to translate:\n{current_ru}")
    return [{"role": "system", "content": SYSTEM_RULES_RU_EN}, {"role": "user", "content": "\n\n".join(parts)}]


def clean_output_en(text: str) -> str:
    """Strip reasoning blocks / labels a model may emit. Never alters the translation itself."""
    text = _THINK.sub("", text).strip()
    for prefix in ("EN:", "English:", "Translation:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    if len(text) >= 2 and text[0] == text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()
    return text


def max_tokens_ru_en(ru: str) -> int:
    """Generous cap: English is ~1.3x Russian words, ~1.3 tokens per word. Stops runaway loops early."""
    return min(600, 40 + 4 * len(ru.split()))


_HEARD_REF = re.compile(r"((?:[^\W\d]+[,.]?\s+){0,3})(\d{1,3})\s*[-–:,. ]\s*(\d{1,3})\b")


def misheard_reference(spoken: str, chapter: int, verse: int) -> str | None:
    """The words before a verse he reads in full, when they hold ITS chapter and verse numbers but no reference was
    found (live 2026-11-18: «Исход, Иоаннам, 5 -6. никто, да не обольщает вас…» = Ephesians 5:6, spoken as "Exodus,
    John 5-6"). Owner 2026-11-19: the Russian text stays as heard; the translator is told the real reference."""
    for m in _HEARD_REF.finditer(spoken):
        if (int(m[2]), int(m[3])) == (chapter, verse):
            return m.group().strip()
    return None


class RuThoughtGrouper(ThoughtGrouper):
    """The step-6 fixed grouping, with Russian sentence ends (» closes a quote). Thoughts carry their languages."""

    def add(self, seg: FinalTranscriptSegment) -> list[ThoughtTranslation]:
        out: list[ThoughtTranslation] = []
        if seg.paragraph_start and self.pending and (t := self._release("long pause", seg.start_s)) is not None:
            out.append(t)
        self.pending.append(seg)
        words = sum(len(s.verbatim_text.split()) for s in self.pending)
        complete = bool(_SENTENCE_END_RU.search(seg.verbatim_text.strip()))
        full = len(self.pending) >= self.s.max_sentences or (complete and words >= self.s.min_words)
        if full and (t := self._release("full" if len(self.pending) >= self.s.max_sentences else "complete",
                                         seg.end_s)) is not None:  # fmt: skip
            out.append(t)
        return out

    def _release(self, reason: str = "", now_s: float | None = None) -> ThoughtTranslation | None:
        t = super()._release(reason, now_s)
        if t is not None:
            t.source_language, t.target_language = "ru", "en"
        return t


class RuEnTranslationService(TranslationService):
    """Ordered Russian → English translation. `en_text` holds the Russian source and `ru_text` the English
    translation (field names kept so stored sessions and the English → Russian screens stay unchanged; the thought's
    source_language / target_language say which is which)."""

    reads_english = False

    def __init__(self, translator, settings, emit, english_bible: EnglishBible | None = None,
                 review: bool = True) -> None:  # fmt: skip
        super().__init__(translator, settings, emit, review=review)
        self.ru_verifier = RuEnVerifier(translator)
        self.english_bible = english_bible if english_bible is not None else EnglishBible("esv")
        self.ru_references = RuReferenceTracker()
        self._recent_en: list[EnglishContext] = []
        self._recent_en_left = 0
        self._numbers_eq_en: dict[str, set[str]] = {}
        self._glossary_text = ""
        self._synodal: SynodalBible | None = None
        self._finder: VerseFinder | None = None
        self._read_whole: list[tuple[str, str]] = []  # (English label, Bible text) read completely in this thought
        self._unread: dict[str, list[str]] = {}  # English label -> parts of the Russian verse he did NOT read
        self._misheard: list[tuple[str, str, str]] = []  # (words as heard, English label, Russian label) of his verse

    def _read_aloud(self, spoken: str, refs: list[RuRef]) -> list[tuple[EnglishContext, float]]:
        """Verses of the current/recent passage that the pastor is reading aloud now (owner 2026-11-18): each with
        its English context (ESV text) and the share of its Russian words he spoke."""
        if self._synodal is None:
            self._synodal = SynodalBible()
        seen: set[tuple[str, int, int]] = set()
        out: list[tuple[EnglishContext, float]] = []
        for r in refs:
            if r.verse_start is None:
                continue
            last = (r.verse_end or r.verse_start) + READ_AHEAD_VERSES
            for v in range(r.verse_start, last + 1):
                if (r.book, r.chapter, v) in seen:
                    continue
                seen.add((r.book, r.chapter, v))
                verse = self._synodal.verse(r.book, r.chapter, v)
                share = read_share(verse.text, spoken) if verse else 0.0
                if verse and share >= READ_SHARE:
                    one = RuRef(r.book, r.chapter, v, v, r.spoken, r.relative)
                    found = [(c, share) for c in build_context_ru_en([one], self.english_bible) if c.verses]
                    self._note_unread(found, verse.text, spoken)
                    out += found
        # A verse read WITHOUT a usable reference (live 2026-11-18: Romans 8:7 paraphrased three ways, 2 Corinthians
        # 5:21 twice, "Exodus, John 5-6" for Ephesians 5:6): found from his words in the whole Synodal Bible.
        if self._finder is None:
            self._finder = VerseFinder(self._synodal)
        for verse, share in self._finder.find(spoken):
            if (verse.book, verse.chapter, verse.verse) in seen:
                continue
            seen.add((verse.book, verse.chapter, verse.verse))
            one = RuRef(verse.book, verse.chapter, verse.verse, verse.verse, "")
            found = [(c, share) for c in build_context_ru_en([one], self.english_bible) if c.verses]
            self._note_unread(found, verse.text, spoken)
            if share >= READ_WHOLE and found and (heard := misheard_reference(spoken, verse.chapter, verse.verse)):
                short = re.sub(r"^(?:Послание к|Евангелие от)\s+", "", one.label_ru)  # «Ефесянам 5:6», as said
                self._misheard.append((heard, found[0][0].en_label, short))
            out += found
        return out

    def _marked_source(self, ru: str) -> str:
        """The text the translator sees: a misheard reference is given as the verse he reads («Исход, Иоаннам, 5 -6»
        → «Ефесянам 5:6»). Real model 2026-11-19: a note in the Bible section, a note right after the words and a
        rule exception were all ignored — it still wrote "Exodus, John, 5-6". The stored Russian (t.en_text) is
        never changed, and the swap is recorded on the sentence (verification.misheard_reference)."""
        for heard, _label, ru_label in self._misheard:
            ru = ru.replace(heard, ru_label, 1)
        return ru

    def _note_unread(self, found: list[tuple[EnglishContext, float]], verse_ru: str, spoken: str) -> None:
        """Parts of the verse he skipped (real model 2026-11-19: he read only the second half of John 3:36 and the
        ESV's first half, "Whoever believes in the Son has eternal life", was added — words he never said)."""
        unread = [p for p in re.split(r"(?<=[,;:.])\s+", verse_ru) if len(stems(p)) >= 2 and not_read(p, spoken)]
        for edge in unread_edges(verse_ru, spoken):  # an unread start or end inside a clause (Acts 20:20, 2026-11-22)
            if edge and not any(edge in p or p.strip(" ,;:.") in edge for p in unread):
                unread.append(edge)
        for c, _ in found:
            if unread:
                self._unread[c.en_label] = unread

    def _glossary_ru_en(self, ru: str, context: list[tuple[str, str]]) -> str:
        """Church terms in this thought (and the previous one, as English -> Russian does). Never blocks."""
        try:
            text = ru + " " + " ".join(r for r, _ in context[-1:])
            return glossary_block_ru_en(relevant_terms_ru(text, active_glossary_ru_en()))
        except Exception as exc:  # noqa: BLE001 - a broken glossary must never stop translation
            log.warning("Glossary lookup failed: %s", exc)
            return ""

    def _scripture_ru_en(self, t: ThoughtTranslation) -> str:
        """Detect Russian references, look up the English Bible (local, offline) and record them on the thought."""
        edition = "kjv"
        try:
            edition = self.english_bible.active
            refs = self.ru_references.scan(t.en_text)
            contexts = build_context_ru_en(refs, self.english_bible)
            ahead = build_context_ru_en(refs, self.english_bible, ahead=READ_AHEAD_VERSES) if refs else []
        except Exception as exc:  # noqa: BLE001 - Bible lookup must never block translation
            log.warning("Scripture lookup failed: %s", exc)
            contexts, ahead = [], []
        recent: list[EnglishContext] = []
        if contexts:
            self._recent_en, self._recent_en_left = ahead, RECENT_PASSAGE_THOUGHTS
        elif self._recent_en_left > 0:
            recent, self._recent_en_left = self._recent_en, self._recent_en_left - 1
        self._numbers_eq_en = number_equivalents_ru_en(contexts)
        read: list[tuple[EnglishContext, float]] = []
        self._unread = {}
        self._misheard = []
        try:
            read = self._read_aloud(t.en_text, [c.ref for c in (contexts or recent)])
        except Exception as exc:  # noqa: BLE001 - never blocks translation
            log.warning("Read-aloud check failed: %s", exc)
        read_labels = {c.en_label for c, _ in read}
        t.scripture = [
            ScriptureInfo(en_ref=c.en_label, syn_ref=c.ref.label_ru, renumbered=c.renumbered, relative=c.ref.relative,
                          english_text=[f"{v.chapter}:{v.verse} {v.text}" for v in c.verses], english_edition=edition,
                          read_aloud=c.en_label in read_labels)
            for c in contexts
        ]  # fmt: skip
        shown = {s.en_ref for s in t.scripture}
        t.scripture += [
            ScriptureInfo(en_ref=c.en_label, syn_ref=c.ref.label_ru, renumbered=c.renumbered, relative=c.ref.relative,
                          english_text=[f"{v.chapter}:{v.verse} {v.text}" for v in c.verses], english_edition=edition,
                          read_aloud=True)
            for c, _ in read if c.en_label not in shown
        ]  # fmt: skip
        self._read_whole = [
            (c.en_label, " ".join(v.text for v in c.verses)) for c, share in read if share >= READ_WHOLE
        ]
        block = scripture_block_ru_en(contexts, edition, recent)
        if read:
            short = EDITIONS[edition]["short"]
            lines = ["The pastor is READING ALOUD in the CURRENT segment (his words match the Russian Bible):"]
            for c, _ in read:
                # without its last comma: "…from house to house," made Claude add a second translation after it
                lines.append(f'- {c.en_label} ({short}): "{" ".join(v.text for v in c.verses).rstrip(" ,;:")}"')
                if c.en_label in self._unread:
                    skipped = " / ".join(f"«{p}»" for p in self._unread[c.en_label])
                    lines.append(f"  He does NOT read these words of it, so leave out their English: {skipped}")
                for heard, label, _ru in self._misheard:
                    if label == c.en_label:
                        lines.append(
                            f"  Speech recognition MISHEARD its reference as «{heard}» (the numbers match this "
                            f'verse, the book name does not): write the reference as "{label}".'
                        )
            # Live 2026-11-22 (Acts 20:20): 7 of 10 answers gave the ESV verse AND a second translation of the same words
            # ("…house to house," no matter how I did not miss anything…" / "..." / the Russian). With this line 0 of 12.
            lines.append(f"For the words where he reads it, write exactly this {short} text (only the part he reads), "
                         "with its reference as he says it. These Bible words REPLACE your own translation of the "
                         "words he reads: write them once and add nothing for those words (no second translation, "
                         'no "...", no reference or edition after them). Translate his own comments around it normally. '
                         "Speech recognition often mishears book names: if the book he names does not match the verse "
                         "he reads, use the book and numbers of this verse.")  # fmt: skip
            block = "\n".join([b for b in (block, *lines) if b])
        return block

    async def _translate(self, t: ThoughtTranslation) -> None:
        """Same flow as English → Russian (TranslationService._translate): checks, meaning review of risky
        thoughts (balanced) or all (maximum), one re-translation naming the problems, kept only if better."""
        t.source_language, t.target_language = "ru", "en"
        started = time.perf_counter()
        mode = self.s.verification_mode
        context = self.history[-self.s.context_segments :] if self.s.context_segments else []
        self._glossary_text = self._glossary_ru_en(t.en_text, context)
        scripture = self._scripture_ru_en(t)
        msgs = build_messages_ru_en(self._marked_source(t.en_text), context, topic=self.s.topic or None,
                                    scripture=scripture, glossary=self._glossary_text)  # fmt: skip
        en, err, c = await self._generate_en(msgs, t)
        if en is None or c is None:
            t.status, t.error = TranslationStatus.FAILED, err
            return
        t.latency_ms["translate"] = round(c.total_ms, 1)
        if c.first_token_ms is not None:
            t.latency_ms["first_token"] = round(c.first_token_ms, 1)
        flags = self._checks_ru_en(t.en_text, en, c.finish_reason)
        info: dict[str, Any] = {"mode": mode, "reviewed": False, "retried": False, "kept": "first"}

        review = None
        wants_review = mode == "maximum" or (mode == "balanced" and is_high_risk_ru(t.en_text, flags))
        if wants_review and not self.review:
            wants_review = False
            info["review_skipped"] = "off"  # paid option B (owner 2026-11-19); recorded, never silent
        busy = self.s.review_backlog_limit > 0 and self.backlog >= self.s.review_backlog_limit
        suspicious = any(f.severity in ("high", "medium") for f in flags)
        if wants_review and busy and not suspicious:
            info["review_skipped"] = "busy"  # recorded and shown, never silent
            self.review_skipped += 1
        elif wants_review:
            review = await self._review_ru_en(t.en_text, en, context)
            info |= {"reviewed": True, "verdict": review.verdict, "review_ms": review.ms,
                     "review_problems": review.problems}  # fmt: skip

        fixable = [f for f in flags if f.code in AUTO_FIX_CODES_RU_EN] + [
            f
            for f in (review.as_flags() if review else [])
            if f.severity == "high" and (f.code in AUTO_FIX_REVIEWER_RU_EN or dangerous_meaning_change(f))
        ]  # only serious reviewer problems: a minor remark once turned «мы с вами видим» into "we see with you"
        if fixable and mode != "fast":
            info["retried"] = True
            retry_msgs = [
                *msgs,
                {"role": "assistant", "content": en},
                {"role": "user", "content": "A reviewer found these problems in your translation:\n"
                 + "\n".join(f"- {f.message}" for f in fixable)
                 + "\nTranslate the CURRENT segment again, fixing only these problems and keeping everything else."},
            ]  # fmt: skip
            en2, _err2, c2 = await self._generate_en(retry_msgs, t)
            if en2 is not None and c2 is not None:
                flags2 = self._checks_ru_en(t.en_text, en2, c2.finish_reason)
                review2 = await self._review_ru_en(t.en_text, en2, context) if review is not None else None
                info["retry_text"] = en2  # kept for the record even when the first translation stays
                if _score(flags2, review2) < _score(flags, review):
                    en, flags, review, info["kept"] = en2, flags2, review2, "retry"
                    t.latency_ms["retry"] = round(c2.total_ms, 1)

        all_flags = flags + (review.as_flags() if review else [])
        for f in all_flags:
            if f.code == "verifier_source_unclear" and f.severity == "low":
                f.severity = "medium"  # a likely recognition error: shown to the operator, never auto-changed
                f.message = "Recognition may have misheard the Russian: " + f.message
        t.ru_text = en
        t.status = TranslationStatus.TRANSLATED
        t.model = self.translator.model
        t.flags = [TranslationFlag(code=f.code, message=f.message, severity=f.severity,
                                   source="reviewer" if f.code.startswith("verifier_") else "check")
                   for f in all_flags]  # fmt: skip
        t.needs_attention = any(f.severity == "high" for f in all_flags)
        if self._misheard:  # recorded on the sentence, never silent (rule 1: the Russian text stays as heard)
            info["misheard_reference"] = [
                {"heard": h, "verse": label, "given_as": ru} for h, label, ru in self._misheard
            ]
        t.verification = info
        t.latency_ms["processing"] = round((time.perf_counter() - started) * 1000, 1)  # translate + checks + review
        self.history.append((t.en_text, en))
        self.reviewed += int(info["reviewed"])
        self.retried += int(info["retried"])
        self.fixed += int(info["kept"] == "retry")
        self.attention += int(t.needs_attention)

    def _checks_ru_en(self, ru: str, en: str, finish_reason: str | None) -> list[Flag]:
        flags = check_ru_en(ru, en, finish_reason=finish_reason, previous=self.history[-1] if self.history else None,
                            equivalents=self._numbers_eq_en)  # fmt: skip
        for label, text in self._read_whole:
            if not quoted(text, en):
                flags.append(Flag("scripture_not_quoted",
                                  f'The pastor read {label} aloud; use the Bible wording exactly: "{text}"'))  # fmt: skip
        return flags

    async def _review_ru_en(self, ru: str, en: str, context: list[tuple[str, str]]) -> VerifierResult:
        try:
            return await asyncio.wait_for(
                self.ru_verifier.verify(
                    ru, en, " ".join(r for r, _ in self.history[-REVIEW_CONTEXT_THOUGHTS:]), self._glossary_text
                ),
                self.s.timeout_s,
            )
        except Exception:  # noqa: BLE001 - a broken review never blocks the translation
            return VerifierResult("unknown")

    async def _generate_en(
        self, msgs: list[dict[str, str]], t: ThoughtTranslation
    ) -> tuple[str | None, str, Completion | None]:
        """Same retry rules as TranslationService._generate, with the English output cleaned and its own token cap."""
        last_error = ""
        for attempt in range(2):
            t.attempts += 1
            try:
                c = await asyncio.wait_for(
                    self.translator.complete(msgs, max_tokens=max_tokens_ru_en(t.en_text)), self.s.timeout_s
                )
            except Exception as exc:  # noqa: BLE001 - retry once, then report visibly
                last_error = str(exc) or type(exc).__name__
                continue
            text = clean_output_en(c.text)
            if not text:
                last_error = "empty translation"
                continue
            if (looks_like_loop(text) or c.finish_reason == "length") and attempt == 0:
                last_error = "model repeated itself"
                continue
            return text, "", c
        return None, last_error, None
