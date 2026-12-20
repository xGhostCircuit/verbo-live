"""Option B: cloud hearing -> Claude with the church glossary and exact Bible verses -> OUR voices (owner 2026-11-19).

    pastor -> OpenAI hears (church-word list) -> app's TranslationService with Claude (glossary, Synodal/ESV verses,
    checks, retry) -> the normal speech service (Ксения / Kokoro) and the phones

The free local AI keeps running exactly as before: hot standby (same rule as option A, bridge.py). While option B
is "live", the local translations of speech B heard are kept but not spoken. Rule 1 (never omit speech):
- B lost (internet, refused key, Claude failing, spending limit, operator): the local voice speaks the local
  translations of everything after the last sentence B delivered, then onwards. The voice is the same, so no
  waiting for another voice is needed.
- B back: at once (owner: "switch right away"), from the next piece of speech it hears.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from typing import TYPE_CHECKING, Any

from churchtranslate.bible.read_aloud import READ_SHARE, unread_edges
from churchtranslate.contracts import ThoughtTranslation, TranslationStatus
from churchtranslate.paid.claude import ClaudeTranslator, is_translation
from churchtranslate.paid.cloud_hearing import LONG_PIECE_S, CloudHearing
from churchtranslate.paid.openai_text import OpenAiTextTranslator
from churchtranslate.paid.second_hearing import second_hearing
from churchtranslate.paid.usage import Usage
from churchtranslate.paths import data_dir
from churchtranslate.translation.checks import not_russian
from churchtranslate.translation.providers import Completion
from churchtranslate.translation.ru_en import RuEnTranslationService
from churchtranslate.translation.service import TranslationService

if TYPE_CHECKING:
    from churchtranslate.engine import SessionManager

log = logging.getLogger(__name__)
ENGINE_ID = "cloud-chain"
BOOKS_EN = ["Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth", "Samuel",
            "Kings", "Chronicles", "Nehemiah", "Esther", "Job", "Psalms", "Proverbs", "Ecclesiastes", "Isaiah",
            "Jeremiah", "Lamentations", "Ezekiel", "Daniel", "Hosea", "Micah", "Malachi", "Matthew", "Mark", "Luke",
            "John", "Acts", "Romans", "Corinthians", "Galatians", "Ephesians", "Philippians", "Colossians",
            "Thessalonians", "Timothy", "Titus", "Hebrews", "James", "Peter", "Jude", "Revelation"]  # fmt: skip
BOOKS_RU = ["Бытие", "Исход", "Левит", "Числа", "Второзаконие", "Иисус Навин", "Судей", "Руфь", "Царств",
            "Паралипоменон", "Неемия", "Есфирь", "Иов", "Псалтирь", "Притчи", "Екклесиаст", "Исаия", "Иеремия",
            "Плач Иеремии", "Иезекииль", "Даниил", "Осия", "Михей", "Малахия", "Матфея", "Марка", "Луки", "Иоанна",
            "Деяния", "Римлянам", "Коринфянам", "Галатам", "Ефесянам", "Филиппийцам", "Колоссянам",
            "Фессалоникийцам", "Тимофею", "Титу", "Евреям", "Иакова", "Петра", "Иуды", "Откровение"]  # fmt: skip
SENTENCE_END = re.compile(r"[.?!…][\"'”’»)\]]*$")
# Russian → English: pieces are joined into whole sentences. Measured 2026-11-21 (W-sXrb2466g): the hearing cuts every
# 8 s, so a full stop usually falls INSIDE a piece; only checking the piece's end made 20 s blocks and 5-10 s silences.
# Live 2026-11-22: a 17 s sentence with one comma and no full stop left the voice silent 7-10 s while it
# waited (10 s / 6 s). With pieces now ending at real pauses (cloud_hearing voice line), 7 s / 4 s keeps sentences
# mostly whole and caps the wait at about 4-5 s.
WHOLE_SENTENCE_MAX_S = 7.0  # never wait longer than this for a sentence end
COMMA_AFTER_S = 4.0  # no sentence end yet after this long: send up to the last comma
# English → Russian (live 2026-11-29): pieces went to Claude one by one, 54 % of them not ending a sentence: "so much of
# God | that we may miss" was spoken as "so that we do NOT miss Him", prayer clauses became commands. Now joined like
# Russian. Replayed (10 min of that sermon): whole sentences 46 -> 77 %, wait for the piece 4.7 -> 5.2 s on average,
# 8.0 -> 7.8 s at p90. An unfinished sentence goes once he has been silent for IDLE_FLUSH_S.
EN_SENTENCE_MAX_S = 5.5
EN_COMMA_AFTER_S = 3.5
IDLE_FLUSH_S = 1.6
_INNER_END = re.compile(r"[.?!…][\"'”’»)\]]*(?=\s)")
_INNER_COMMA = re.compile(r"[,;:—](?=\s)")
# Live 2026-11-22 (11:29:12): «там видно, | что это человек…» was cut at the comma; Claude ended the first part "you
# can see that," and began the second "that this is a man" - "that" twice (the pastor said «что» once). A comma that
# opens a «что / чтобы / который / ли» clause is not a place to cut.
_NO_CUT_BEFORE = re.compile(r"\s*(?:что|чтобы|котор\w*|чей|чья|чь[её]|чьи|ли)\b", re.I)
# Russian → English voice reserve (live 2026-11-22, B: 3-12 s silences while the pastor kept talking). The voice used
# to start each sentence as soon as it was translated, caught up to ~2 s behind short sentences, then waited out the
# whole next long one. Now a sentence never starts earlier than this after the pastor BEGAN it, so the silence the
# English leaves (it is ~15 % shorter than the Russian) falls between sentences like his own pauses. Replay of the
# 11:20-11:36 sermon (re-heard by OpenAI, real Claude): silences over 4 s 8 -> 3, over 6 s 2 -> 0, longest 7.3 -> 5.9 s;
# median delay from the start of his sentence 9.2 -> 10.3 s.
RESERVE_S = 10.0
# A Bible verse read across two pieces (live 2026-11-22, Acts 20:20: «…и чему не учил бы вас. | Всенародный по
# домам.»): the first part got the WHOLE ESV verse and the second said "publicly and from house to house" again. When
# a piece holds a verse whose last words were not yet read, it waits for the next piece (once, at most this long).
VERSE_HOLD_S = 4.0
# Claude did not translate a piece (error or empty answer): the free local model translates that same piece, so it is
# spoken once, in B's own place (live 2026-11-22: the switch to the local voice said "Here I already, this word …
# brothers" twice and lost "What does he say here?" on the way back). After this many failures in a row Claude rests
# for CLAUDE_REST_S and the local model translates directly (no 6 s wait per sentence).
CLAUDE_FAILS_TO_REST = 2
CLAUDE_REST_S = 30.0


# English → Russian (owner 2026-12-20: unfinished pieces were spoken: "To, | to glorify" -> «То, | чтобы прославить»,
# "saw the | glory"). A piece never ends on one of these words, and a comma after fewer than 4 words is no place to
# cut; the unfinished words start the next piece.
EN_HARD_MAX_S = 9.0  # nothing but unfinished words for this long: send them anyway
MIN_WORDS_BEFORE_COMMA = 4
LEFTOVER_GAP_S = 6.0  # words left waiting from before a song are never joined to what comes after it
_UNFINISHED_WORDS = (
    "a an the this these my your his her its our their to of in on at by for from with into onto upon about "
    "through over under between among against without within and or but nor because if when while as than that "
    "which who whom whose where why how is are was were be been being am has have had do does did will would "
    "shall should can could may might must not very i we he she they it's i'm we're they're you're i've we've "
    "they've uh um so just like don't doesn't didn't let's every each some any no "
)
_DANGLING = set(_UNFINISHED_WORDS.split())
_WORD_END = re.compile(r"[^\w']+$")


def _is_dangling(word: str) -> bool:
    return _WORD_END.sub("", word).lower().replace("’", "'") in _DANGLING


def _without_dangling(text: str) -> int:
    """Where to cut so that the piece does not end on unfinished words (0 = nothing else in it)."""
    words = list(re.finditer(r"\S+", text))
    while words and _is_dangling(words[-1][0]):
        words.pop()
    return words[-1].end() if words else 0


def split_joined(parts: list[tuple[float, float, str]], max_s: float | None = None,
                 comma_after_s: float | None = None, whole_phrases: bool = False
                 ) -> tuple[tuple[float, float, str] | None, list[tuple[float, float, str]]]:  # fmt: skip
    """Russian → English: what of the joined pieces is ready to translate, and what waits for its sentence end.
    Ready = up to the last sentence end (also inside a piece); after COMMA_AFTER_S up to the last comma; after
    WHOLE_SENTENCE_MAX_S everything. A cut inside a piece gets its time by the share of characters.
    whole_phrases (English → Russian): never end on an article, preposition, "and" …"""
    if not parts:
        return None, []
    max_s = WHOLE_SENTENCE_MAX_S if max_s is None else max_s
    comma_after_s = COMMA_AFTER_S if comma_after_s is None else comma_after_s
    start, end = parts[0][0], parts[-1][1]
    text = " ".join(p[2] for p in parts)
    if SENTENCE_END.search(text):
        return (start, end, text), []
    cut = None
    for rx, after in ((_INNER_END, 0.0), (_INNER_COMMA, comma_after_s)):
        if end - start >= after:
            found = [m.end() for m in rx.finditer(text) if rx is _INNER_END or not _NO_CUT_BEFORE.match(text, m.end())]
            if whole_phrases and rx is _INNER_COMMA:
                found = [c for c in found if len(text[:c].split()) >= MIN_WORDS_BEFORE_COMMA
                         and not _is_dangling(text[:c].split()[-1])]  # fmt: skip
            if found:
                cut = found[-1]
                break
    if cut is None:
        if end - start < max_s:
            return None, parts
        cut = _without_dangling(text) if whole_phrases and end - start < EN_HARD_MAX_S else len(text)
        if cut == 0:
            return None, parts
        if cut >= len(text):
            return (start, end, text), []
    # time of the cut: inside the piece it falls in, by the share of characters
    pos = 0
    for i, (s0, e0, t0) in enumerate(parts):
        if cut <= pos + len(t0):
            k = (cut - pos) / max(1, len(t0))
            at = s0 + (e0 - s0) * k
            rest = t0[cut - pos :].strip()
            tail = ([(at, e0, rest)] if rest else []) + parts[i + 1 :]
            return (start, at, text[:cut].strip()), tail
        pos += len(t0) + 1
    return (start, end, text), []


def church_keywords(direction: str = "en-ru") -> list[str]:
    """The church glossary's source-language words + Bible books, for the recognizer's word list (fixes
    "fatherless" / «Исход»)."""
    if direction == "ru-en":
        from churchtranslate.glossary.ru_en import active_glossary_ru_en  # noqa: PLC0415

        ru = [t.ru for t in active_glossary_ru_en() if len(t.ru) <= 40]
        return [*sorted(ru, key=len, reverse=True)[:100], *BOOKS_RU]
    from churchtranslate.translation.prompt import active_glossary  # noqa: PLC0415

    words = [g.en for g in active_glossary() if len(g.en) <= 40]
    return [*sorted(words, key=len, reverse=True)[:100], *BOOKS_EN]


class _NotRussian(Exception):
    pass


class WithLocalBackup:
    """Claude (or OpenAI) translates; a piece it cannot translate (error, empty or cut-off answer) is translated by the
    free local model with the same prompt, so B still speaks it once, in its own place. Which model wrote each
    sentence is recorded on it (t.model)."""

    def __init__(self, main: Any, backup: Any, to_russian: bool = False) -> None:
        self.to_russian = to_russian
        self.main, self._backup = main, backup
        self.name, self.model = main.name, main.model
        self.fails = 0
        self.rest_until = 0.0
        self.backup_used = 0

    @property
    def cost_usd(self) -> float:
        return float(self.main.cost_usd)

    @property
    def resting(self) -> bool:
        return time.monotonic() < self.rest_until

    def backup(self) -> Any:
        return self._backup() if callable(self._backup) else self._backup

    async def start(self) -> None:
        await self.main.start()

    async def stop(self) -> None:
        await self.main.stop()

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Completion:
        backup = self.backup()
        if backup is None:  # paid AI only: nothing local loaded; the service retries, then B hands over
            self.model = self.main.model
            return await self.main.complete(messages, max_tokens)
        why = "resting after failures"
        if not self.resting:
            try:
                c = await self.main.complete(messages, max_tokens)
                if c.text.strip():
                    self.model, self.fails = self.main.model, 0
                    if not (self.to_russian and is_translation(messages[0]["content"]) and not_russian(c.text)):
                        return c
                    why = "answered in English"  # live 2026-12-20: the voice cannot say it, the line was lost
                    raise _NotRussian
                why = f"empty answer ({c.finish_reason})"
            except _NotRussian:
                self.fails = -1  # Claude is well: never a reason to rest it
            except Exception as exc:  # noqa: BLE001 - any failure: the local model translates this piece
                why = str(exc) or type(exc).__name__
            self.fails += 1
            if self.fails >= CLAUDE_FAILS_TO_REST:
                self.rest_until = time.monotonic() + CLAUDE_REST_S
        log.warning("Precision: %s did not translate (%s); the free local model translates this piece", self.name,
                    why)  # fmt: skip
        c = await backup.complete(messages, max_tokens)
        self.model = getattr(backup, "model", "local")
        self.backup_used += 1
        return c


class CloudChain:
    def __init__(self, sm: SessionManager, usage: Usage, openai_key: str, claude_key: str | None,
                 hearing_kwargs: dict[str, Any] | None = None, claude_client: Any = None,
                 openai_client: Any = None) -> None:  # fmt: skip
        self.sm = sm
        self.usage = usage
        self.live_from_s: float | None = None  # pieces starting here or later are B's (None = the local AI speaks)
        self.delivered_until_s = 0.0  # end of the last sentence B delivered to the voice
        self.standby: dict[str, ThoughtTranslation] = {}
        self.closing = False
        self.seq = 0
        self.claude_ok = True
        self.hearing_state = "off"
        self.claude: ClaudeTranslator | OpenAiTextTranslator
        if sm.settings.settings.paid_ai.b_translator == "openai":
            self.claude = OpenAiTextTranslator(openai_key, usage, client=openai_client)
        else:
            assert claude_key is not None
            self.claude = ClaudeTranslator(claude_key, usage, client=claude_client)
        local = sm.translation  # None when the free local AI is off (paid AI only, owner 2026-11-20)
        self.translator = WithLocalBackup(self.claude, lambda: getattr(self.sm.translation, "translator", None),
                                          to_russian=(sm.session or {}).get("direction") != "ru-en")  # fmt: skip
        # no meaning review in B (owner 2026-11-19): it added 1.7-2.7 s on "high-risk" sentences and fixed nothing in
        # the e2e; the checks and their one automatic retry stay
        self.direction = "ru-en" if (sm.session or {}).get("direction") == "ru-en" else "en-ru"
        tcfg = sm.settings.settings.translation
        self.service: TranslationService
        if self.direction == "ru-en":
            # Russian → English: the local Russian → English service (its prompt, glossary, ESV/KJV verses, checks)
            english = getattr(local, "english_bible", None)
            if english is None:
                from churchtranslate.bible.english import EnglishBible  # noqa: PLC0415

                english = EnglishBible(sm.settings.settings.languages.english_bible)
            self.service = RuEnTranslationService(self.translator, tcfg, self._emit, english, review=False)
        else:
            self.service = TranslationService(self.translator, tcfg, self._emit, bible=getattr(local, "bible", None),
                                              review=False)  # fmt: skip
        self._last_piece: tuple[str, float, float] = ("", 0.0, 0.0)
        self._joined: list[tuple[float, float, str]] = []  # Russian pieces waiting for the end of their sentence
        self._held_once: float | None = None  # start of the sentence held for the rest of its Bible verse
        self._hold_task: asyncio.Task[None] | None = None
        self._finder: Any = None
        self.holes: list[tuple[float, float]] = []  # pieces B's hearing lost: the local voice says them
        self.local_said: list[str] = []  # local translations released for a lost piece
        sid = (sm.session or {}).get("session_id", "session")
        lang = "ru" if self.direction == "ru-en" else "en"
        hk: dict[str, Any] = {"on_gap": self._gap, "on_live": self._show_live}
        if self.direction == "ru-en":
            hk["long_piece_s"] = LONG_PIECE_S  # shorter pieces: sentence ends reach the voice sooner
        else:  # live 2026-11-29: cut at real pauses, also in a noisy room, instead of mid-word at the 8 s cap
            hk["long_piece_s"], hk["noisy_room"] = LONG_PIECE_S, True
            self.service.second_hearing = self._second_hearing
        hk.update(hearing_kwargs or {})
        self.hearing = CloudHearing(openai_key, lang, church_keywords(self.direction), sm._audio_now, self._heard,  # noqa: SLF001
                                    usage,
                                    lambda: sm.settings.settings.paid_ai.monthly_limit_usd, self._on_hearing,
                                    data_dir() / "paid_logs" / f"{sid}-cloud.jsonl", **hk)  # fmt: skip
        self.on_change: Any = None  # bridge: publish the status

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        self.service.start()
        self.hearing.start()

    def feed(self, mono16: Any) -> None:
        self.hearing.feed(mono16)

    async def stop(self) -> None:
        """End of the service: B finishes what it heard and translates it; then everything closes."""
        self.closing = True
        await self.hearing.stop()
        if self._hold_task is not None:
            self._hold_task.cancel()
        await self._submit_joined()
        with contextlib.suppress(Exception):
            await self.service.drain(30.0)
        await self.claude.stop()

    async def switch_off(self, why: str) -> None:
        """Operator: "Switch to free local". The local voice takes over at once; B stops."""
        await self.fail_over(why)
        self.closing = True
        await self.hearing.stop()
        self.service.queue.put_nowait(None)
        await self.claude.stop()

    # ------------------------------------------------------------------ state
    @property
    def live(self) -> bool:
        return self.live_from_s is not None

    def state(self) -> str:
        if self.hearing_state == "live" and not self.claude_ok:
            return "offline"
        return self.hearing_state

    def error(self) -> str | None:
        if self.hearing.status.error:
            return self.hearing.status.error
        who = "OpenAI" if self.claude.name == "openai" else "Claude"
        down = not self.claude_ok or self.translator.resting
        return f"{who} is not answering (translation); the free local AI is speaking." if down else None

    async def _on_hearing(self, state: str) -> None:
        self.hearing_state = state
        if state == "live":
            self.claude_ok = True
            await self._go_live()
        elif self.live and not self.closing:
            await self.fail_over(state)
        await self._changed()

    async def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    async def _go_live(self) -> None:
        if self.live or self.closing:
            return
        # the next piece B hears is its first; on the first connection B also heard the start of the service
        start, self.hearing.heard_from = getattr(self.hearing, "heard_from", None), None
        self.live_from_s = start if start is not None else self.sm._audio_now()  # noqa: SLF001
        log.info("Precision (cloud + church words) speaking from %.1f s", self.live_from_s)

    async def fail_over(self, why: str) -> None:
        sm = self.sm
        if not self.live:
            return
        cutoff = self.delivered_until_s
        self.live_from_s = None
        waiting = sorted(self.standby.values(), key=lambda t: t.sequence)
        self.standby = {}
        log.warning("Precision %s: the local voice takes over after %.1f s", why, cutoff)
        for t in waiting:
            if t.end_s > cutoff + 0.3 and t.status != TranslationStatus.PENDING:
                t.release = {k: v for k, v in t.release.items() if k != "standby"}
                await sm._publish_translation(t)  # noqa: SLF001

    def covers(self, t: ThoughtTranslation) -> bool:
        """True: B is speaking this stretch, so the local translation is kept but not spoken or shown."""
        if t.thought_id in self.standby:
            self.standby[t.thought_id] = t
            return True
        # a sentence that began before B was hearing stays with the local voice (B heard only its end): a few words
        # may be said twice at the switch, never lost
        if self.live_from_s is None or t.start_s < self.live_from_s:
            return False
        if any(t.start_s < e and t.end_s > s for s, e in self.holes):
            self.local_said.append(t.thought_id)
            return False  # B's hearing lost part of this stretch: the local voice says it (rule 1)
        t.release = {**t.release, "standby": ENGINE_ID}
        self.standby[t.thought_id] = t
        return True

    # ------------------------------------------------------------------ pieces
    async def _gap(self, start_s: float, end_s: float) -> None:
        """B's hearing lost a piece (never answered, or OpenAI could not transcribe it). Live 2026-11-22 (11:38:16):
        «Когда прощены нам грехи» was lost — later pieces had moved the hand-over point past it, so neither voice said
        it. The local translations of that stretch are spoken (some words may be said twice, none lost)."""
        log.warning("Precision lost a piece of hearing (%.1f-%.1f s); the local voice says it", start_s, end_s)
        if self.direction != "ru-en":
            await self._submit_joined()  # a sentence is never joined across the hole
        self.holes.append((start_s, end_s))
        del self.holes[:-20]
        if not self.live:
            return
        for tid, t in sorted(self.standby.items(), key=lambda x: x[1].sequence):
            if t.start_s < end_s and t.end_s > start_s and t.status != TranslationStatus.PENDING:
                del self.standby[tid]
                t.release = {k: v for k, v in t.release.items() if k != "standby"}
                self.local_said.append(tid)
                await self.sm._publish_translation(t)  # noqa: SLF001

    def _verse_unfinished(self, text: str) -> bool:
        """A Bible verse is being read in `text` and its last words have not been said yet."""
        try:
            if self._finder is None:
                from churchtranslate.bible.store import SynodalBible  # noqa: PLC0415
                from churchtranslate.bible.verse_finder import VerseFinder  # noqa: PLC0415

                self._finder = getattr(self.service, "_finder", None) or VerseFinder(SynodalBible())
                if isinstance(self.service, RuEnTranslationService) and self.service._finder is None:  # noqa: SLF001
                    self.service._finder = self._finder  # noqa: SLF001 - one index in memory
            found = self._finder.find(text)
            if found and found[-1][1] >= READ_SHARE:
                return bool(unread_edges(found[-1][0].text, text)[1])
            return self._finder.reading(text) is not None
        except Exception:  # the Bible lookup never blocks speech
            log.warning("Verse check failed", exc_info=True)
            return False

    async def _release_held(self, start_s: float) -> None:
        await asyncio.sleep(VERSE_HOLD_S)
        if self._joined and self._joined[0][0] == start_s and not self.closing:
            ready, self._joined = self._joined[0], self._joined[1:]
            await self._submit(*ready)

    async def _heard(self, start_s: float, end_s: float, text: str) -> None:
        if self.sm.session is None or (self.closing and self.hearing_state == "stopped"):
            return
        if self.direction != "ru-en":
            if self._joined and start_s - self._joined[-1][1] > LEFTOVER_GAP_S:
                await self._submit_joined()  # live 2026-12-20: «Марк» + «Ангелы в церкви», 2 minutes apart
            self._joined.append((start_s, end_s, text))
            ready, self._joined = split_joined(self._joined, EN_SENTENCE_MAX_S, EN_COMMA_AFTER_S,
                                               whole_phrases=True)  # fmt: skip
            if ready is not None:
                await self._submit(*ready)
            if self._joined and (self._hold_task is None or self._hold_task.done()):
                self._hold_task = asyncio.create_task(self._release_when_silent(), name="precision-idle")
            return
        # Russian → English: whole sentences only (owner: continuous English voice, whole sentences, delay OK)
        self._joined.append((start_s, end_s, text))
        ready, self._joined = split_joined(self._joined)
        if ready is None:
            return
        if self._held_once != ready[0] and self._verse_unfinished(ready[2]):
            self._held_once = ready[0]  # held once: the next piece joins it, or it goes after VERSE_HOLD_S
            self._joined = [ready, *self._joined]
            self._hold_task = asyncio.create_task(self._release_held(ready[0]), name="precision-verse-hold")
            return
        await self._submit(*ready)

    async def _release_when_silent(self) -> None:
        """English → Russian: he stopped inside a sentence. What was heard goes to the voice, it never waits for him."""
        while self._joined and not self.closing:
            await asyncio.sleep(0.2)
            if self.hearing.quiet_for(self.sm._audio_now()) >= IDLE_FLUSH_S:  # noqa: SLF001
                await self._submit_joined()

    def _second_hearing(self, t: ThoughtTranslation) -> str | None:
        """What the free local recognizer heard for the same stretch, if it differs (paid AI only: nothing local)."""
        tr = getattr(self.sm, "transcriber", None)
        if tr is None:
            return None
        words = [(w.text, w.start, w.end) for w in [*tr.stab.committed[-150:], *tr.stab.provisional]]
        before, self._last_piece = self._last_piece, (t.en_text, t.start_s, t.end_s)
        # most pieces overlap by 0.03-0.06 s: at "0 <=" 380 of 550 seams were never compared (2026-12-20)
        near = before if -0.5 <= t.start_s - before[2] < 3.0 else ("", 0.0, 0.0)  # not the piece before: aligned alone
        return second_hearing(t.en_text, t.start_s, t.end_s, words, near[:2])

    def _show_live(self) -> None:
        """Paid AI only: live words = heard pieces waiting for their sentence end + what is being said now."""
        show = getattr(self.sm, "cloud_live", None)
        if show is not None:
            show(" ".join([*(p[2] for p in self._joined), self.hearing.live_text]))

    async def _submit_joined(self) -> None:
        if self._joined:
            parts, self._joined = self._joined, []
            await self._submit(parts[0][0], parts[-1][1], " ".join(p[2] for p in parts))

    async def _submit(self, start_s: float, end_s: float, text: str) -> None:
        sm = self.sm
        if sm.session is None:
            return
        src, tgt = ("ru", "en") if self.direction == "ru-en" else ("en", "ru")
        g = sm.grouper
        if g is not None:
            seq = g.sequence
            g.sequence += 1  # one numbering with the local translations (sessions.db: unique per session)
        else:  # paid AI only: no local numbering
            self.seq += 1
            seq = self.seq
        ids: list[str] = []
        if sm.session.get("paid_only"):  # OpenAI's hearing IS the session's record (nothing local heard it)
            seg_id = sm.cloud_source(start_s, end_s, text, "openai", "gpt-live-transcribe")
            if seg_id is not None:
                ids.append(seg_id)
            self._show_live()  # these words are a finished line now
        t = ThoughtTranslation(session_id=sm.session["session_id"], sequence=seq, source_segment_ids=ids,
                               start_s=start_s, end_s=end_s, en_text=text, source_language=src,
                               target_language=tgt, release={"engine": ENGINE_ID})  # fmt: skip
        await self.service.submit(t)

    async def _emit(self, t: ThoughtTranslation) -> None:
        sm = self.sm
        # a sentence B heard across the switch back (it began before and ends after) is B's: the local voice said only
        # what began before (live 2026-11-22: "What does he say here?" was lost by skipping it)
        frm = self.live_from_s
        mine = frm is not None and (t.start_s >= frm - 0.5 or t.end_s > frm + 0.5)
        if t.status == TranslationStatus.PENDING:
            if mine:
                sm.bus.publish("translation.segment", t)
            return
        if t.status == TranslationStatus.FAILED and not self.closing:
            self.claude_ok = False
            log.warning("Precision: Claude did not translate (%s)", t.error)
            await self.fail_over("Claude failed")
            await self._changed()
            if sm.settings.settings.recording.save_transcripts:
                sm.store.upsert_translation(t)
            return
        if t.status == TranslationStatus.TRANSLATED and not self.claude_ok and self.hearing_state == "live":
            self.claude_ok = True  # Claude answers again: back at once, from the next piece
            await self._go_live()
            await self._changed()
            if sm.settings.settings.recording.save_transcripts:
                sm.store.upsert_translation(t)
            return
        if mine:
            self.delivered_until_s = max(self.delivered_until_s, t.end_s)
            if self.direction == "ru-en" and t.status == TranslationStatus.TRANSLATED:
                t.release = {**t.release, "speak_from_s": round(t.start_s + RESERVE_S, 2)}
            pair = getattr(getattr(sm, "paid", None), "pair", None)
            if pair is not None:  # side by side: the transcript sentences this piece renders (owner 2026-11-19)
                pair(t, t.start_s, t.end_s)
            await sm._publish_translation(t)  # noqa: SLF001 - our voice + phones
        elif sm.settings.settings.recording.save_transcripts:
            sm.store.upsert_translation(t)  # heard while the local AI spoke: kept for the logs only

    def status(self) -> dict[str, Any]:
        h = self.hearing.status
        return {"state": self.state(), "error": self.error(), "reconnects": h.reconnects,
                "session_cost_usd": round(h.session_cost_usd + self.claude.cost_usd, 3),
                "waiting_s": float(self.service.backlog), "local_translated": self.translator.backup_used}  # fmt: skip
