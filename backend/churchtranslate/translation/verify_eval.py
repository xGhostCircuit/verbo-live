"""Measure the verifier on the labeled set (tests/fixtures/verification_cases.json).

python -m churchtranslate verify-eval --model mlx-community/Qwen3.6-35B-A3B-4bit
"""

from __future__ import annotations

import json
from pathlib import Path

from churchtranslate.translation.bench import ALLOWED_LATIN
from churchtranslate.translation.checks import check_translation, worst
from churchtranslate.translation.llama_cpp import build_translator, has_nvidia
from churchtranslate.translation.verify import SemanticVerifier


async def run(model: str, fixture: Path, out: Path | None = None) -> dict:
    cases = json.loads(fixture.read_text())["cases"]
    tr = build_translator(model, has_nvidia=has_nvidia(), timeout_s=120)
    await tr.start()
    v = SemanticVerifier(tr)
    rows = []
    for c in cases:
        flags = check_translation(c["en"], c["ru"], ALLOWED_LATIN)
        r = await v.verify(c["en"], c["ru"])
        rows.append({**c, "det": worst(flags) in ("high", "medium"), "det_flags": [f.code for f in flags],
                     "sem": r.verdict, "sem_problems": r.problems, "sem_ms": r.ms})  # fmt: skip
    await tr.stop()
    err = [r for r in rows if r["label"] == "error"]
    ok = [r for r in rows if r["label"] == "ok"]
    summary = {
        "model": model,
        "errors": len(err), "ok": len(ok),
        "caught_by_checks": sum(r["det"] for r in err),
        "caught_by_reviewer": sum(r["sem"] == "problem" for r in err),
        "minor_only_on_ok": sum(r["sem"] == "ok" and bool(r["sem_problems"]) for r in ok),
        "caught_by_either": sum(r["det"] or r["sem"] == "problem" for r in err),
        "false_alarms_checks": sum(r["det"] for r in ok),
        "false_alarms_reviewer": sum(r["sem"] == "problem" for r in ok),
        "reviewer_unusable": sum(r["sem"] == "unknown" for r in rows),
        "reviewer_ms_median": sorted(r["sem_ms"] for r in rows)[len(rows) // 2],
    }  # fmt: skip
    if out:
        out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    return {"summary": summary, "rows": rows}
