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

from churchtranslate.paid.usage import Usage
from churchtranslate.translation.prompt import SYSTEM_RULES
from churchtranslate.translation.providers import Completion, TranslatorError
from churchtranslate.translation.ru_en import SYSTEM_RULES_RU_EN

MODEL = "claude-haiku-5-5"  # fast and cheap; measured 0.9 s median per sentence (2026-11-19)
ONLY_TRANSLATION = (
    '\n\nAnswer with the translation only, in the JSON field "translation". Never add notes, explanations, '
    "questions or comments about the source, even when it is unclear: translate the words as they stand."
)
# Live 2026-11-22 (partner church, Romans 12:1 read aloud): Claude answered with NO text twice in a row (stop reason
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


def is_translation(system: str) -> bool:
    """A translation request (JSON answer) — not the meaning review, which keeps its own format."""
    return system in (SYSTEM_RULES, SYSTEM_RULES_RU_EN)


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
            system += ONLY_TRANSLATION
            kw["output_config"] = {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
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
