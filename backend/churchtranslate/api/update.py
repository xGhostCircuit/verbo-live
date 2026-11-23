"""Updates API (owner 2026-11-20): version, check, install beside the running version, restart, go back.
Downloading, installing, restarting and going back are refused while a service runs (409)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from churchtranslate.update import UpdateError, Updater

router = APIRouter()


class Auto(BaseModel):
    on: bool


def _u(request: Request) -> Updater:
    return request.app.state.updater


@router.get("/api/update/status")
async def status(request: Request) -> dict[str, Any]:
    return _u(request).status()


@router.post("/api/update/check")
async def check(request: Request) -> dict[str, Any]:
    return await asyncio.to_thread(_u(request).check)


async def _act(fn: Any) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(fn)
    except UpdateError as exc:
        raise HTTPException(409, str(exc)) from None


@router.post("/api/update/install")
async def install(request: Request) -> dict[str, Any]:
    return await _act(_u(request).install)


@router.post("/api/update/go-back")
async def go_back(request: Request) -> dict[str, Any]:
    return await _act(_u(request).go_back)


@router.post("/api/update/restart")
async def restart(request: Request) -> dict[str, Any]:
    u = _u(request)
    try:
        u.restart()
    except UpdateError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"restarting": True}


@router.post("/api/update/auto")
async def auto(request: Request, body: Auto) -> dict[str, Any]:
    _u(request).set_auto(body.on)
    return _u(request).status()
