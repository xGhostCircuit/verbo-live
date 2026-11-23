"""Isolated translation worker process (Apple Silicon, MLX-LM).

Runs one LLM in its own process so it cannot destabilize speech recognition.
Protocol: JSON lines on stdin/stdout.
  -> {"id": "...", "messages": [...], "max_tokens": 512}
  <- {"id": "...", "text": "...", "prompt_tokens": n, "generation_tokens": n,
      "first_token_ms": x, "total_ms": x, "generation_tps": x, "peak_memory_gb": x}
  <- {"ready": true, "model": "...", "load_ms": x}   (once, after loading)
Errors are reported as {"id": ..., "error": "..."}; the process keeps running.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time


def render(tokenizer, messages: list[dict]) -> list[int]:
    return list(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                              enable_thinking=False))  # fmt: skip


class PrefixCache:
    """Reuse the model state for the fixed instructions (system prompt).

    The rules are identical for every sentence; processing them once and
    copying the cached state saves most of the time-to-first-token. Output is
    identical to uncached generation (same tokens, greedy decoding).
    """

    def __init__(self, model, tokenizer) -> None:
        self.model, self.tokenizer = model, tokenizer
        self.system: str | None = None
        self.tokens: list[int] = []
        self.cache = None

    def _build(self, system: str) -> None:
        import mlx.core as mx  # noqa: PLC0415
        from mlx_lm.models.cache import make_prompt_cache  # noqa: PLC0415

        a = render(self.tokenizer, [{"role": "system", "content": system}, {"role": "user", "content": "A"}])
        b = render(self.tokenizer, [{"role": "system", "content": system}, {"role": "user", "content": "Z z"}])
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        self.tokens = a[:n]
        self.cache = make_prompt_cache(self.model)
        self.model(mx.array(self.tokens)[None], cache=self.cache)
        mx.eval([c.state for c in self.cache])
        self.system = system

    def split(self, messages: list[dict], tokens: list[int]):
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else None
        if system is None:
            return tokens, None
        if system != self.system:
            self._build(system)
        n = len(self.tokens)
        if n == 0 or tokens[:n] != self.tokens or len(tokens) <= n:
            return tokens, None
        return tokens[n:], copy.deepcopy(self.cache)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local directory of an MLX model")
    args = ap.parse_args()

    from mlx_lm import load, stream_generate  # noqa: PLC0415
    from mlx_lm.sample_utils import make_sampler  # noqa: PLC0415

    t0 = time.perf_counter()
    loaded = load(args.model)
    model, tokenizer = loaded[0], loaded[1]
    sampler = make_sampler(temp=0.0)  # deterministic: same input -> same translation
    prefix = PrefixCache(model, tokenizer)
    print(json.dumps({"ready": True, "model": args.model, "load_ms": (time.perf_counter() - t0) * 1000}), flush=True)

    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            tokens = render(tokenizer, req["messages"])
            t_start = time.perf_counter()
            first = None
            text = ""
            last = None
            rest, cache = prefix.split(req["messages"], tokens)
            for resp in stream_generate(model, tokenizer, rest, max_tokens=int(req.get("max_tokens", 512)),
                                        sampler=sampler, prompt_cache=cache):  # fmt: skip
                if first is None:
                    first = time.perf_counter()
                text += resp.text
                last = resp
            total = time.perf_counter() - t_start
            out = {
                "id": rid,
                "text": text,
                "prompt_tokens": getattr(last, "prompt_tokens", None),
                "generation_tokens": getattr(last, "generation_tokens", None),
                "first_token_ms": round(((first or t_start) - t_start) * 1000, 1),
                "total_ms": round(total * 1000, 1),
                "generation_tps": round(getattr(last, "generation_tps", 0.0) or 0.0, 1),
                "peak_memory_gb": round(getattr(last, "peak_memory", 0.0) or 0.0, 2),
                "finish_reason": getattr(last, "finish_reason", None),
            }
        except Exception as exc:  # noqa: BLE001 - report and keep serving
            out = {"id": rid, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
