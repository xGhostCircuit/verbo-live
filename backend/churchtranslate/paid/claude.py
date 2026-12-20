"""Claude as the translator of option B (owner 2026-11-19: "Claude 2nd").

It plugs into the app's own TranslationService exactly like the local model does (translation.providers.Translator),
so option B keeps everything the free local AI has: the church glossary, exact Synodal/ESV verses, the checks and
the automatic retry. Only the model that writes the sentence changes.

Translations are asked for as JSON with ONE field (structured output). Measured 2026-11-19 outside the app: 2 of 88
plain-text answers contained notes to the reader ("Wait, …", "Exodus here is …") that the voice would have spoken.
The meaning review (verify.py) keeps its own plain answer format.
"""

from __future__ import annotations

import json
import time
from typing import Any

import anthropic

from churchtranslate.paid.second_hearing import marked
from churchtranslate.paid.usage import Usage
from churchtranslate.translation.prompt import SYSTEM_RULES
from churchtranslate.translation.providers import Completion, TranslatorError
from churchtranslate.translation.ru_en import SYSTEM_RULES_RU_EN

MODEL = "claude-haiku-5-5"  # fast and cheap; measured 0.9 s median per sentence (2026-11-19)
ONLY_TRANSLATION = (
    '\n\nAnswer with the translation only, in the JSON field "translation". Never add notes, explanations, '
    "questions or comments about the source, even when it is unclear: translate the words as they stand."
)
# English → Russian only (live 2026-11-29, wrong meanings spoken), paid translators only: the local model is unchanged.
EN_RU_RULES = (
    "\n\n- The CURRENT segment may begin or end in the middle of a sentence. Continue the previous Russian. Translate "
    "only the words that are there: never invent an ending, and never turn a clause that continues the previous "
    'segment into a command, a question or a new statement ("so that you would | walk in love" -> «ходили в любви», '
    "not «Ходите в любви»).\n"
    "- When the speaker prays, address God in the singular with a capital letter, never «вы»: "
    '"would you help us" -> «помоги нам». Keep who does what: '
    '"Lord, we love you" -> «Господь, мы любим Тебя».\n'
    "- Never add words of a Bible verse that the speaker did not say, even if you know how the verse continues.\n"
    '- Keep a negation on the word it belongs to: "Why not then, when wickedness is abounding?" -> «Почему не тогда, '
    'когда беззаконие умножалось?»; "it doesn\'t take long to realize that everyone believed" -> «нетрудно понять, '
    "что все верили».\n"
    "- Write every word in Russian letters, also names, brands and titles: YouTube -> «Ютуб», TikTok -> «Тик-Ток», "
    "Ford -> «Форд», Time magazine -> «журнал Тайм». Give a song title in Russian.\n"
    "- When he starts a phrase over by accident, say it once. Keep a repetition he makes on purpose.\n"
    "- Words a woman says about herself are feminine: Mary says «я не была с мужчиной»."
)
CHOOSE_RULE = (
    "\n\n{A / B} in the CURRENT segment marks words that two recognizers heard differently. Choose the one the pastor "
    'must have said, from the sense of the whole sentence and the previous segments ("he bought a {Lord / Ford} and '
    'drove home" is a car). First write the English you chose in the JSON field "english" (no braces), then '
    "translate exactly that. Never write braces or both versions."
)
# Live 2026-11-22 (Romans 12:1 read aloud): Claude answered with NO text twice in a row (stop reason
# max_tokens) and the voice switched to the local AI. With a verse in the prompt Haiku thinks first (adaptive thinking,
# 640-900 tokens measured on that sentence) and the old cap (2 x the English estimate, there 304) ended the answer
# inside its thinking. Thinking is kept (turned off it added "(Acts 20:20)" or dropped "Paul says" on verse
# sentences, 5 of 6 runs); the cap only stops a runaway answer, and unused tokens cost nothing.
TRANSLATION_MIN_TOKENS = 2048
SCHEMA = {
    "type": "object",
    "properties": {"translation": {"type": "string"}},
    "required": ["translation"],
    "additionalProperties": False,
}

# With {A / B} marks (second_hearing.py) the answer first says which English it takes. Asked for the translation alone,
# Haiku copied the braces into the Russian in 10 of 10 tries. Only "translation" is ever spoken.
CHOOSING_SCHEMA = {
    "type": "object",
    "properties": {"english": {"type": "string"}, "translation": {"type": "string"}},
    "required": ["english", "translation"],
    "additionalProperties": False,
}


def schema_for(system: str, chat: list[dict[str, str]]) -> dict[str, Any]:
    if system == SYSTEM_RULES and chat and marked(chat[-1]["content"].rsplit("CURRENT segment", 1)[-1]):
        return CHOOSING_SCHEMA
    return SCHEMA


def is_translation(system: str) -> bool:
    """A translation request (JSON answer) — not the meaning review, which keeps its own format."""
    return system in (SYSTEM_RULES, SYSTEM_RULES_RU_EN)


def extra_rules(system: str) -> str:
    return (EN_RU_RULES if system == SYSTEM_RULES else "") + ONLY_TRANSLATION


class ClaudeTranslator:
    name = "claude"

    def __init__(self, key: str, usage: Usage, model: str = MODEL, client: Any = None, timeout_s: float = 6.0) -> None:
        self.model = model
        self.usage = usage
        self.cost_usd = 0.0
        self.calls = 0
        self.failures = 0
        self._client = client or anthropic.AsyncAnthropic(api_key=key, timeout=timeout_s, max_retries=0)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await close()

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Completion:
        system, chat = "", []
        for m in messages:
            if m["role"] == "system":
                system += m["content"]
            else:
                chat.append({"role": m["role"], "content": m["content"]})
        translating = is_translation(system)
        kw: dict[str, Any] = {"output_config": {"effort": "low"}}
        cap = max(256, max_tokens * 2)
        if translating:
            cap = max(cap, TRANSLATION_MIN_TOKENS)
            schema = schema_for(system, chat)
            if schema is CHOOSING_SCHEMA:  # only here: as a general rule it put braces into ordinary sentences
                chat[-1] = {**chat[-1], "content": chat[-1]["content"] + CHOOSE_RULE}
            system += extra_rules(system)
            kw["output_config"] = {"effort": "low", "format": {"type": "json_schema", "schema": schema}}
        t0 = time.perf_counter()
        try:
            r = await self._client.messages.create(
                model=self.model, max_tokens=cap,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=chat, **kw)  # fmt: skip
        except anthropic.APIError as exc:
            self.failures += 1
            raise TranslatorError(_friendly(exc)) from exc
        ms = (time.perf_counter() - t0) * 1000
        self.calls += 1
        u = r.usage
        cached = (u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0)
        self.cost_usd += self.usage.add_claude(u.input_tokens or 0, u.output_tokens or 0, *cached)
        raw = "".join(b.text for b in r.content if b.type == "text").strip()
        text = raw
        if translating:
            try:
                text = str(json.loads(raw)["translation"]).strip()
            except (ValueError, KeyError, TypeError):
                text = ""  # never speak a malformed answer: the service retries, then reports it
        finish = {"max_tokens": "length", "end_turn": "stop"}.get(r.stop_reason or "", r.stop_reason)
        if r.stop_reason == "refusal":
            text = ""
        return Completion(text=text, raw=raw, first_token_ms=None, total_ms=ms,
                          generation_tokens=u.output_tokens, generation_tps=None, peak_memory_gb=None,
                          finish_reason=finish)  # fmt: skip


def _friendly(exc: BaseException) -> str:
    if isinstance(exc, anthropic.AuthenticationError):
        return "Claude did not accept the API key."
    if isinstance(exc, anthropic.RateLimitError):
        return "Claude says the account is over its limit."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Claude could not be reached (internet?)."
    if isinstance(exc, anthropic.APIStatusError):
        return f"Claude error {exc.status_code}."
    return str(exc)[:200]
