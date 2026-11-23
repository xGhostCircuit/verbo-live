"""Plugins API (step 14): list with checks, use a data plugin, read the log. No plugin code ever runs."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from churchtranslate.glossary.store import GlossaryError
from churchtranslate.plugins.registry import PERMISSIONS, discover, log, plugins_dir, read_log, use

router = APIRouter()


class PluginRef(BaseModel):
    id: str = Field(max_length=64)


@router.get("/api/plugins")
async def list_plugins() -> dict[str, Any]:
    return {"plugins": await asyncio.to_thread(discover), "folder": str(plugins_dir()), "permissions": PERMISSIONS,
            "log": read_log(50)}  # fmt: skip


@router.post("/api/plugins/use")
async def use_plugin(ref: PluginRef) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(use, ref.id)
    except KeyError:
        raise HTTPException(404, "Plugin not found.") from None
    except (ValueError, GlossaryError) as exc:
        await asyncio.to_thread(log, "refused", ref.id, str(exc)[:300])
        raise HTTPException(409, str(exc)[:600]) from None
