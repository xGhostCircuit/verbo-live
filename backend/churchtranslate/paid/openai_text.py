"""OpenAI as the translator of option B (owner 2026-11-19: choose OpenAI or Claude inside B).

Same place as Claude (paid/claude.py): it plugs into the app's own TranslationService, so the glossary, exact
verses, checks and retry stay. JSON-only answers for translations (notes are never spoken). Model gpt-6-luna:
cheapest fast OpenAI text model; tried 2026-11-19 on one sentence, 1.6-2.5 s (not a benchmark).
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from churchtranslate.paid.claude import CHOOSE_RULE, CHOOSING_SCHEMA, extra_rules, is_translation, schema_for
from churchtranslate.paid.usage import OPENAI_TEXT_PER_M, Usage
from churchtranslate.translation.providers import Completion, TranslatorError

URL = "https://api.openai.com/v1/chat/completions"
MODEL = "gpt-6-luna"


class OpenAiTextTranslator:
    name = "openai"

    def __init__(self, key: str, usage: Usage, model: str = MODEL, client: Any = None, timeout_s: float = 6.0) -> None:
        self.model = model
        self.usage = usage
        self.cost_usd = 0.0
        self.calls = 0
        self.failures = 0
        self._key = key
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        await self._client.aclose()

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Completion:
        system = "".join(m["content"] for m in messages if m["role"] == "system")
        chat = [m for m in messages if m["role"] != "system"]
        translating = is_translation(system)
        sys_text = system + (extra_rules(system) if translating else "")
        schema_body = schema_for(system, chat)
        if schema_body is CHOOSING_SCHEMA:
            chat[-1] = {**chat[-1], "content": chat[-1]["content"] + CHOOSE_RULE}
        body: dict[str, Any] = {
            "model": self.model,
            "max_completion_tokens": max(400, max_tokens * 3),
            "reasoning_effort": "low",
            "messages": [{"role": "system", "content": sys_text}, *chat],
        }
        if translating:
            schema = {"name": "translation", "strict": True, "schema": schema_body}
            body["response_format"] = {"type": "json_schema", "json_schema": schema}
        t0 = time.perf_counter()
        try:
            r = await self._client.post(URL, json=body, headers={"Authorization": f"Bearer {self._key}"})
        except httpx.HTTPError as exc:
            self.failures += 1
            raise TranslatorError("OpenAI could not be reached (internet?).") from exc
        if r.status_code != 200:
            self.failures += 1
            known = {401: "OpenAI did not accept the API key.", 429: "OpenAI says the account is over its limit."}
            raise TranslatorError(known.get(r.status_code, f"OpenAI error {r.status_code}."))
        ms = (time.perf_counter() - t0) * 1000
        d = r.json()
        self.calls += 1
        u = d.get("usage") or {}
        cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        prompt = int(u.get("prompt_tokens") or 0)
        out = int(u.get("completion_tokens") or 0)
        self.cost_usd += self.usage.add_text("openai_text_usd", OPENAI_TEXT_PER_M, prompt - cached, out, cached)
        choice = (d.get("choices") or [{}])[0]
        raw = ((choice.get("message") or {}).get("content") or "").strip()
        text = raw
        if translating:
            try:
                text = str(json.loads(raw)["translation"]).strip()
            except (ValueError, KeyError, TypeError):
                text = ""  # never speak a malformed answer: the service retries, then reports it
        finish = choice.get("finish_reason")
        if (choice.get("message") or {}).get("refusal"):
            text = ""
        return Completion(text=text, raw=raw, first_token_ms=None, total_ms=ms, generation_tokens=out,
                          generation_tps=None, peak_memory_gb=None, finish_reason=finish)  # fmt: skip
