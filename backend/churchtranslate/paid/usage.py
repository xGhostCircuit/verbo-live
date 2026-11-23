"""Spending meter for the paid engines (owner 2026-11-19: spending limit starts at $0).

Cost is counted from what the app itself sent (seconds of audio x the published price), per calendar month, in a
small file in the app data folder. It is the app's own estimate: the provider's bill is the truth, and the provider
account should have its own budget too. The limit is checked before a paid session starts and while it runs; at
the limit the service switches to the free local AI (never silence).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from churchtranslate.paths import data_dir

# Published prices (USD), checked 2026-11-19 on developers.openai.com
OPENAI_TRANSLATE_PER_MIN = 0.034  # gpt-realtime-translate, per minute of audio sent
OPENAI_LIVE_PER_MIN = 0.05  # gpt-live-1.1 (option A since 2026-11-19 evening), per active minute
OPENAI_TRANSCRIBE_PER_MIN = 0.017  # gpt-live-transcribe (option B), per minute of audio sent
# Claude Haiku 5.5 per 1M tokens (Anthropic, prompts under 100k): input, output, cache read, cache write (5 min)
CLAUDE_PER_M = {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125}
# OpenAI gpt-6-luna per 1M tokens (option B with OpenAI translating), checked 2026-11-19 on developers.openai.com
OPENAI_TEXT_PER_M = {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.10}


def month_key(t: float | None = None) -> str:
    return time.strftime("%Y-%m", time.localtime(t if t is not None else time.time()))


class Usage:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or data_dir() / "paid_usage.json"
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, float]] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except (OSError, ValueError):
                self._data = {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=1))
        tmp.replace(self.path)

    def add_openai_audio(self, seconds: float, per_min: float = OPENAI_TRANSLATE_PER_MIN) -> None:
        if seconds <= 0:
            return
        with self._lock:
            m = self._data.setdefault(month_key(), {"openai_audio_s": 0.0, "usd": 0.0})
            m["openai_audio_s"] = round(m.get("openai_audio_s", 0.0) + seconds, 2)
            m["usd"] = round(m.get("usd", 0.0) + seconds / 60 * per_min, 4)
            self._save()

    def add_claude(self, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
        """Claude tokens of one call (option B). Returns its cost in USD."""
        return self.add_text("claude_usd", CLAUDE_PER_M, input_tokens, output_tokens, cache_read, cache_write)

    def add_text(self, field: str, prices: dict[str, float], input_tokens: int, output_tokens: int,
                 cache_read: int = 0, cache_write: int = 0) -> float:  # fmt: skip
        """Text-model tokens of one call (option B: Claude or OpenAI). Returns its cost in USD."""
        usd = (input_tokens * prices["input"] + output_tokens * prices["output"]
               + cache_read * prices["cache_read"] + cache_write * prices["cache_write"]) / 1e6  # fmt: skip
        if usd <= 0:
            return 0.0
        with self._lock:
            m = self._data.setdefault(month_key(), {"openai_audio_s": 0.0, "usd": 0.0})
            m[field] = round(m.get(field, 0.0) + usd, 6)
            m["usd"] = round(m.get("usd", 0.0) + usd, 6)
            self._save()
        return usd

    def this_month_usd(self) -> float:
        with self._lock:
            return float(self._data.get(month_key(), {}).get("usd", 0.0))

    def summary(self) -> dict[str, object]:
        with self._lock:
            m = self._data.get(month_key(), {})
            return {"month": month_key(), "usd": round(float(m.get("usd", 0.0)), 2),
                    "openai_minutes": round(float(m.get("openai_audio_s", 0.0)) / 60, 1)}  # fmt: skip


def within_limit(usage: Usage, limit_usd: float) -> bool:
    return limit_usd > 0 and usage.this_month_usd() < limit_usd
