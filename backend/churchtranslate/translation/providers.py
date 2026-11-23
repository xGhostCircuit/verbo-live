"""Translation providers.

LocalWorkerTranslator: runs the LLM in a separate local process
(`mlx_worker`, Apple Silicon). Verified on M2 Max.
OpenAICompatibleTranslator: talks to a LOCAL OpenAI-compatible server
(llama.cpp `llama-server`, Ollama, LM Studio) — the Windows/NVIDIA path.
Code only until run on Windows hardware. Only localhost URLs are accepted:
no cloud inference.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from churchtranslate.asr.providers import resolve_model_files
from churchtranslate.translation.prompt import clean_output

log = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parents[2]


@dataclass
class Completion:
    text: str
    raw: str
    first_token_ms: float | None
    total_ms: float
    generation_tokens: int | None
    generation_tps: float | None
    peak_memory_gb: float | None
    finish_reason: str | None


class TranslatorError(RuntimeError):
    pass


class Translator(Protocol):
    name: str
    model: str

    async def start(self) -> None: ...
    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Completion: ...
    async def stop(self) -> None: ...


class LocalWorkerTranslator:
    name = "mlx_lm"

    def __init__(self, model: str, timeout_s: float = 60.0) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self.load_ms: float | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()  # one request at a time, in order

    async def start(self) -> None:
        if self._proc and self._proc.returncode is None:
            return
        path, _downloaded = await asyncio.to_thread(resolve_model_files, self.model)
        self._proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "churchtranslate.translation.mlx_worker", "--model", path,
            cwd=str(BACKEND_DIR), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=16 * 1024 * 1024,
        )  # fmt: skip
        ready = await self._readline(timeout=600)
        if not ready.get("ready"):
            raise TranslatorError(f"Translation model failed to load: {ready}")
        self.load_ms = ready.get("load_ms")

    async def _readline(self, timeout: float) -> dict[str, Any]:
        assert self._proc and self._proc.stdout
        try:
            line = await asyncio.wait_for(self._proc.stdout.readline(), timeout)
        except TimeoutError as exc:
            raise TranslatorError("Translation model did not respond in time.") from exc
        if not line:
            raise TranslatorError("Translation process exited unexpectedly.")
        return json.loads(line)

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Completion:
        async with self._lock:
            if not self._proc or self._proc.returncode is not None:
                log.warning("Translation worker not running; restarting")
                await self.start()
            assert self._proc and self._proc.stdin
            rid = uuid.uuid4().hex
            payload = json.dumps({"id": rid, "messages": messages, "max_tokens": max_tokens}, ensure_ascii=False)
            try:
                self._proc.stdin.write(payload.encode() + b"\n")
                await self._proc.stdin.drain()
                resp = await self._readline(self.timeout_s)
                if resp.get("id") != rid:
                    raise TranslatorError("Out-of-order response from translation worker.")
            except (TranslatorError, OSError, ValueError) as exc:
                # A late answer would otherwise be read as the NEXT sentence's translation (step 17, test_worker_
                # recovery): a worker that missed its deadline or got out of step is replaced, not reused.
                log.warning("Translation worker restarted: %s", exc)
                await self.stop()
                if isinstance(exc, TranslatorError):
                    raise
                raise TranslatorError(f"Translation process failed: {exc}") from exc
            if "error" in resp:
                raise TranslatorError(resp["error"])
            return Completion(
                text=clean_output(resp["text"]), raw=resp["text"], first_token_ms=resp.get("first_token_ms"),
                total_ms=resp["total_ms"], generation_tokens=resp.get("generation_tokens"),
                generation_tps=resp.get("generation_tps"), peak_memory_gb=resp.get("peak_memory_gb"),
                finish_reason=resp.get("finish_reason"),
            )  # fmt: skip

    async def stop(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), 10)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        self._proc = None


class OpenAICompatibleTranslator:
    """Local llama.cpp / Ollama / LM Studio server. Refuses non-local hosts."""

    name = "openai_compatible_local"

    def __init__(self, base_url: str, model: str, timeout_s: float = 60.0) -> None:
        host = urlparse(base_url).hostname
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Only a local inference server on this computer is allowed (no cloud).")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.extra: dict[str, Any] = {}  # extra request fields (e.g. llama.cpp chat_template_kwargs)

    async def start(self) -> None:
        return None

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 512) -> Completion:
        import httpx  # noqa: PLC0415

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as c:
            r = await c.post(f"{self.base_url}/v1/chat/completions", json={
                "model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, **self.extra,
            })  # fmt: skip
        r.raise_for_status()
        data = r.json()
        raw = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        finish = data["choices"][0].get("finish_reason")
        elapsed = (time.perf_counter() - t0) * 1000
        timings = data.get("timings") or {}  # llama.cpp: prompt_ms ~ time to first token, predicted_per_second
        return Completion(clean_output(raw), raw, timings.get("prompt_ms"), elapsed, usage.get("completion_tokens"),
                          timings.get("predicted_per_second"), None, finish)  # fmt: skip

    async def stop(self) -> None:
        return None
