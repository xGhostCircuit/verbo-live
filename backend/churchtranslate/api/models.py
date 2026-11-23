"""Model manager API (step 14): list downloads with status, download / pause / remove, offline readiness."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()


class ItemRef(BaseModel):
    id: str = Field(max_length=300)


def needed(request: Request) -> tuple[set[str], set[str], dict[str, str]]:
    """(in use now, recommended for this computer, role -> provided id) as catalog entry / voice ids."""
    from churchtranslate.models.catalog import find_by_repo, variant_for  # noqa: PLC0415
    from churchtranslate.models.manager import LLAMA_ENGINE  # noqa: PLC0415
    from churchtranslate.models.recommend import recommend  # noqa: PLC0415
    from churchtranslate.tts.voices import default_voice, fallback_for, resolve_voice  # noqa: PLC0415
    from churchtranslate.tts.voices_en import default_voice_en, fallback_for_en, resolve_voice_en  # noqa: PLC0415

    sessions = request.app.state.sessions
    s = request.app.state.settings.settings
    roles: dict[str, str] = {}
    # Paid AI only (owner 2026-11-20): no local speech recognition or translation is used, only the voice
    paid_only = s.paid_ai.engine != "local" and not s.paid_ai.local_backup
    if not paid_only and (e := find_by_repo(sessions.resolve_asr()[1])) is not None:
        roles["speech recognition"] = e.id
    if (
        not paid_only
        and s.translation.enabled
        and (e := find_by_repo(sessions.resolve_translation_model())) is not None
    ):
        roles["translation"] = e.id
        v = variant_for(e)
        if v is not None and v.runtime == "llama_cpp":
            roles["translation engine"] = LLAMA_ENGINE
    english = s.languages.direction == "ru-en"  # Russian → English speaks with an English voice (RE6)
    try:
        voice = resolve_voice_en(s.speech.english_voice) if english else resolve_voice(s.speech.voice)
    except KeyError:
        voice = default_voice_en() if english else default_voice()
    if s.speech.enabled:
        roles["voice"] = voice.id
        if (b := (fallback_for_en if english else fallback_for)(voice)) is not None:
            roles["backup voice"] = b.id
    rec = recommend(request.app.state.hardware, s.performance.profile).as_dict()
    recommended = {default_voice_en().id if english else default_voice().id}
    for key in ("translation", "asr"):
        repo = (rec.get(key) or {}).get("repo")
        if repo and (e := find_by_repo(repo)) is not None:
            recommended.add(e.id)
    return set(roles.values()), recommended, roles


def readiness(request: Request, listing: dict[str, Any]) -> dict[str, Any]:
    _in_use, _rec, roles = needed(request)
    by_provides = {p: it for it in listing["items"] for p in it["provides"]}
    parts = []
    for role, pid in roles.items():
        it = by_provides.get(pid)
        ok = bool(it and it["state"] in ("installed", "built_in"))
        parts.append({"role": role, "provides": pid, "item": it["id"] if it else None,
                      "name": it["name"] if it else pid, "ready": ok})  # fmt: skip
    return {"ready_offline": all(p["ready"] for p in parts), "parts": parts}


@router.get("/api/models/manager")
async def list_models(request: Request) -> dict[str, Any]:
    mgr = request.app.state.models
    in_use, rec, _roles = needed(request)
    listing = await asyncio.to_thread(mgr.describe, in_use, rec)
    return listing | {"readiness": readiness(request, listing)}


@router.post("/api/models/download")
async def download(ref: ItemRef, request: Request) -> dict[str, Any]:
    try:
        job = await request.app.state.models.start(ref.id)
    except KeyError:
        raise HTTPException(404, "Unknown model.") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"ok": True, "job": job.__dict__}


@router.post("/api/models/pause")
async def pause(ref: ItemRef, request: Request) -> dict[str, Any]:
    await request.app.state.models.pause(ref.id)
    return {"ok": True}


@router.post("/api/models/remove")
async def remove(ref: ItemRef, request: Request) -> dict[str, Any]:
    in_use, _rec, _roles = needed(request)
    try:
        await asyncio.to_thread(request.app.state.models.remove, ref.id, in_use)
    except KeyError:
        raise HTTPException(404, "Unknown model.") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"ok": True}
