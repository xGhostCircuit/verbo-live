"""The MLX translation worker must recover cleanly after a timeout or a crash (step 17).

FAKE worker process (a tiny Python script speaking the same JSON-lines protocol), so this runs without a model."""

from __future__ import annotations

import asyncio
import sys

import pytest

from churchtranslate.translation import providers as P

FAKE = r"""
import json, sys, time
print(json.dumps({"ready": True, "load_ms": 1}), flush=True)
n = 0
for line in sys.stdin:
    req = json.loads(line); n += 1
    if "slow" in req["messages"][-1]["content"]:
        time.sleep(1.5)  # longer than the translator's timeout
    if "crash" in req["messages"][-1]["content"]:
        sys.exit(3)
    print(json.dumps({"id": req["id"], "text": "ok " + req["messages"][-1]["content"], "total_ms": 1}), flush=True)
"""


@pytest.fixture
def fake_worker(tmp_path, monkeypatch):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE)
    real = asyncio.create_subprocess_exec

    async def spawn(*_args, **kw):
        kw.pop("cwd", None)
        return await real(sys.executable, str(script), **kw)

    monkeypatch.setattr(P.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(P, "resolve_model_files", lambda m: (m, False))


def msg(text):
    return [{"role": "user", "content": text}]


async def test_after_a_timeout_the_next_sentence_gets_its_own_answer(fake_worker):
    tr = P.LocalWorkerTranslator("fake", timeout_s=0.5)
    await tr.start()
    with pytest.raises(P.TranslatorError, match="in time"):
        await tr.complete(msg("slow one"))
    c = await tr.complete(msg("next"))  # must not receive the late answer to "slow one"
    assert c.text == "ok next"
    c = await tr.complete(msg("third"))
    assert c.text == "ok third"
    await tr.stop()


async def test_after_a_crash_the_worker_is_restarted(fake_worker):
    tr = P.LocalWorkerTranslator("fake", timeout_s=2)
    await tr.start()
    with pytest.raises(P.TranslatorError):
        await tr.complete(msg("crash"))
    assert (await tr.complete(msg("after"))).text == "ok after"
    await tr.stop()
