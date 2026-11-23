"""Setup wizard (step 14): one readiness report built from the real state, reopenable at any time.

Each step is "ok", "todo" or "optional" (may be skipped: the voice, the internet). Nothing here changes settings;
the wizard page edits them through the normal settings / audio / models routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Request

from churchtranslate.api.models import needed, readiness

router = APIRouter()
PHONES = "Phones on the church Wi-Fi"


def _step(sid: str, title: str, state: str, detail: str, required: bool = True) -> dict[str, Any]:
    return {"id": sid, "title": title, "state": state, "detail": detail, "required": required}


@router.get("/api/setup")
async def setup_report(request: Request) -> dict[str, Any]:
    st = request.app.state
    s = st.settings.settings
    steps = []

    devices = {d.device_id: d for d in st.registry.devices() if d.max_input_channels > 0}
    dev = devices.get(s.audio_routing.device_id or "")
    if dev and dev.connected:
        steps.append(_step("audio", "Sound input", "ok", f"{dev.name}, channel(s) "
                           + ", ".join(str(c + 1) for c in s.audio_routing.selected_channels)))  # fmt: skip
    elif s.audio_routing.device_id:
        steps.append(_step("audio", "Sound input", "todo", f"“{s.audio_routing.device_name}” is not connected."))
    else:
        steps.append(_step("audio", "Sound input", "todo", "Choose the mixer or microphone the sermon comes from."))

    in_use, rec, _roles = needed(request)
    listing = await asyncio.to_thread(st.models.describe, in_use, rec)
    ready = readiness(request, listing)
    missing = [p["name"] for p in ready["parts"] if not p["ready"]]
    steps.append(_step("models", "AI models on this computer", "ok" if not missing else "todo",
                       ("Paid AI only (Settings → Paid AI): no speech recognition or translation models are needed."
                        if s.paid_ai.engine != "local" and not s.paid_ai.local_backup
                        else "Everything needed is downloaded; works without internet.") if not missing
                       else "Download: " + ", ".join(missing)))  # fmt: skip

    from churchtranslate.languages import directions  # noqa: PLC0415

    direction = directions.get(s.languages.direction)
    if direction.id == "en-ru":  # unchanged English → Russian checklist
        steps.append(_step("translation", "Russian translation", "ok" if s.translation.enabled else "todo",
                           "On" if s.translation.enabled else "Translation is turned off."))  # fmt: skip
        if s.speech.enabled:
            steps.append(_step("voice", "Russian voice", "ok", "On", required=False))
        else:
            steps.append(_step("voice", "Russian voice", "optional", "Off: phones show text only.", required=False))
    else:
        for part in direction.parts:
            if part.id == "translation" and part.built:
                steps.append(_step("translation", part.label, "ok" if s.translation.enabled else "todo",
                                   "On" if s.translation.enabled else "Translation is turned off."))  # fmt: skip
            elif part.id == "bible" and part.built:  # English Bible for quoted verses (RE4, RE10)
                from churchtranslate.bible.english import EDITIONS, EnglishBible  # noqa: PLC0415

                eb = EnglishBible(s.languages.english_bible)
                name = EDITIONS[eb.active]["name"]
                if s.languages.english_bible == "esv" and eb.active != "esv":
                    steps.append(_step("bible", "English Bible", "optional",
                                       f"ESV not imported on this computer: quotes use the {name}. Put “ESV Bible.pdf” "
                                       "next to the app or import it in Settings → Languages & direction.",
                                       required=False))  # fmt: skip
                else:
                    steps.append(_step("bible", "English Bible", "ok", f"{name}", required=False))
            elif part.id == "voice" and part.built:  # English voice (RE6)
                steps.append(_step("voice", part.label, "ok" if s.speech.enabled else "optional",
                                   "On" if s.speech.enabled else "Off: phones show text only.",
                                   required=False))  # fmt: skip
            elif part.id in ("translation", "voice") and not part.built:
                what = "the live Russian transcript and its English text" if direction.built("translation") \
                    else "the live Russian transcript only"  # fmt: skip
                steps.append(_step(part.id, part.label, "optional",
                                   f"{direction.title} is in development: {part.note}. "
                                   f"Sessions show {what}.", required=False))  # fmt: skip

    ls = st.listener_status()
    if not s.listener.enabled:
        steps.append(_step("phones", PHONES, "todo", "Turn on the phone page."))
    elif ls["state"] != "running":
        steps.append(_step("phones", PHONES, "todo", ls["error"] or "The phone page is not running."))
    elif ls["no_network"]:
        steps.append(_step("phones", PHONES, "todo", "This computer is not on a network."))
    else:
        n = ls["listeners"]["local"]
        steps.append(_step("phones", PHONES, "ok",
                           f"{ls['urls'][0]['url']} · {n} phone(s) connected now"))  # fmt: skip

    remote = ls["remote"]
    if not remote["enabled"]:
        steps.append(_step("internet", "Listening over the internet", "optional", "Off (optional).", required=False))
    elif remote["state"] == "connected":
        steps.append(_step("internet", "Listening over the internet", "ok", remote["url"] or "", required=False))
    else:
        steps.append(_step("internet", "Listening over the internet", "todo",
                           remote["error"] or f"Tunnel is {remote['state']}.", required=False))  # fmt: skip

    required_ok = all(x["state"] == "ok" for x in steps if x["required"])
    return {"steps": steps, "ready": required_ok, "completed": s.general.setup_completed}


@router.get("/api/languages")
async def languages(request: Request) -> dict[str, Any]:
    from churchtranslate.languages.registry import describe  # noqa: PLC0415

    st = request.app.state
    in_use, rec, _roles = needed(request)
    listing = await asyncio.to_thread(st.models.describe, in_use, rec)
    from churchtranslate.languages import directions  # noqa: PLC0415

    return {"languages": describe(listing, st.settings.settings.speech.enabled),
            **directions.describe(st.settings.settings.languages.direction),
            "note": "Other languages are added together with a tested translation, voice and Bible text."}  # fmt: skip
