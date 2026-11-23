"""Bilingual human review of translation benchmarks (D6).

Blind: options are shown as A-E in a per-sentence shuffled order; model names
are revealed only in the summary. Answers are saved next to the benchmark so
they can become the reference (gold) set for automatic evaluation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

EVAL_DIR = Path(__file__).resolve().parents[3] / "data" / "eval"
ISSUES = ["omission", "addition", "meaning_changed", "wrong_term", "unnatural"]


class OptionAnswer(BaseModel):
    issues: list[str] = Field(default_factory=list)


class SentenceAnswer(BaseModel):
    best: str | None = None  # option key "A".."E"
    options: dict[str, OptionAnswer] = Field(default_factory=dict)
    reference: str = Field(default="", max_length=3000)  # reviewer's own correct translation
    note: str = Field(default="", max_length=2000)


class Answers(BaseModel):
    reviewer: str = Field(default="", max_length=120)
    sentences: dict[str, SentenceAnswer] = Field(default_factory=dict)


def _sets() -> list[Path]:
    return sorted(p for p in EVAL_DIR.glob("translation_review_*") if (p / "results.json").exists())


def _load(name: str) -> tuple[Path, list[dict]]:
    path = EVAL_DIR / name
    if path not in _sets():
        raise HTTPException(404, "Review set not found")
    return path, json.loads((path / "results.json").read_text())


def _order(i: int, n: int) -> list[int]:
    idx = list(range(n))
    random.Random(1000 + i).shuffle(idx)  # deterministic per sentence, different across sentences
    return idx


router = APIRouter()


@router.get("/api/review")
async def list_sets() -> Any:
    return {"sets": [p.name for p in _sets()]}


@router.get("/api/review/{name}")
async def get_set(name: str) -> Any:
    path, results = _load(name)
    rows0 = results[0]["rows"]
    keys = "ABCDEFGH"
    sentences = []
    for i, r in enumerate(rows0):
        order = _order(i, len(results))
        sentences.append({
            "id": str(i), "passage": r["passage"], "en": r["en"],
            "options": [{"key": keys[k], "ru": results[m]["rows"][i]["ru"]} for k, m in enumerate(order)],
        })  # fmt: skip
    answers_path = path / "answers.json"
    answers = json.loads(answers_path.read_text()) if answers_path.exists() else Answers().model_dump()
    return {"name": name, "issues": ISSUES, "sentences": sentences, "answers": answers}


@router.put("/api/review/{name}/answers")
async def save_answers(name: str, body: Answers) -> Any:
    path, _ = _load(name)
    tmp = path / "answers.json.tmp"
    tmp.write_text(body.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(path / "answers.json")
    return {"saved": len(body.sentences)}


@router.get("/api/review/{name}/summary")
async def summary(name: str) -> Any:
    """Reveal: per model, how often it was chosen best and how many issues it got."""
    path, results = _load(name)
    answers_path = path / "answers.json"
    if not answers_path.exists():
        return {"reviewed": 0, "models": []}
    ans = Answers.model_validate_json(answers_path.read_text())
    keys = "ABCDEFGH"
    stats = [{"model": r["model"].split("/")[-1], "best": 0, "issues": dict.fromkeys(ISSUES, 0)} for r in results]
    reviewed = 0
    for sid, a in ans.sentences.items():
        order = _order(int(sid), len(results))
        key_to_model = {keys[k]: m for k, m in enumerate(order)}
        if a.best or a.options:
            reviewed += 1
        if a.best in key_to_model:
            stats[key_to_model[a.best]]["best"] += 1
        for k, oa in a.options.items():
            for issue in oa.issues:
                if k in key_to_model and issue in ISSUES:
                    stats[key_to_model[k]]["issues"][issue] += 1
    return {"reviewed": reviewed, "total": len(results[0]["rows"]), "models": stats}
