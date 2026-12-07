"""Public listener app (L1): a separate FastAPI app on its own port with read-only, listener-only routes.

It shares nothing with the operator app except the ListenerHub. There are no settings, session, file or control
routes here, so the operator interface can never be reached through this port (or a tunnel pointing at it).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import os
import re
import socket
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from churchtranslate.listener.hub import MP3_RATE, Client, ListenerHub, encode_mp3

STATIC = Path(__file__).parent / "static"
HEARTBEAT_S = 10.0
AUDIO_ID = re.compile(r"^\d{1,6}-[0-9a-f]{8}$")
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")  # fmt: skip


# "Port in use": macOS 48, Linux 98, Windows 10048; Windows says 10013 (access denied) when another program holds
# the port for exclusive use, or Windows has reserved it.
PORT_IN_USE_ERRNOS = (48, 98, 10048, 10013)


def create_listener_app(hub: ListenerHub) -> FastAPI:
    app = FastAPI(title="ChurchTranslate listener", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def headers(request: Request, call_next: Any) -> Any:
        resp = await call_next(request)
        resp.headers.update({"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
                             "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY"})  # fmt: skip
        return resp

    def page(name: str, media: str) -> FileResponse:
        return FileResponse(STATIC / name, media_type=media, headers={"Cache-Control": "no-cache"})

    @app.get("/")
    async def index() -> FileResponse:
        return page("index.html", "text/html; charset=utf-8")

    @app.get("/listen.js")
    async def script() -> FileResponse:
        return page("listen.js", "text/javascript; charset=utf-8")

    @app.get("/listen.css")
    async def style() -> FileResponse:
        return page("listen.css", "text/css; charset=utf-8")

    @app.get("/version")
    async def version() -> Response:
        """Changes whenever the phone page's files change (also without a restart): open phones then offer an update
        (live 2026-11-22: every listener had to refresh by hand to get the fixes)."""
        parts = [f"{f.name}:{st.st_mtime_ns}:{st.st_size}" for f in sorted(STATIC.iterdir()) if f.is_file()
                 for st in [f.stat()]]  # fmt: skip
        v = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
        return JSONResponse({"v": v}, headers={"Cache-Control": "no-store"})

    silence = encode_mp3(np.zeros(MP3_RATE // 10, dtype=np.float32), MP3_RATE)

    @app.get("/silence.mp3")
    async def silent() -> Response:
        """Played on the Start tap so phones allow the later sentences to play."""
        return Response(silence, media_type="audio/mpeg", headers={"Cache-Control": "max-age=86400"})

    @app.get("/healthz")
    async def healthz(request: Request, probe: str = "") -> dict[str, Any]:
        if probe and hmac.compare_digest(probe, hub.probe_secret) and _via_tunnel(request.client, request.headers):
            hub.church_public_ip = request.headers.get("cf-connecting-ip") or None
        return {"ok": True}

    @app.get("/api/state")
    async def state() -> JSONResponse:
        return JSONResponse(hub.snapshot(), headers={"Cache-Control": "no-store"})

    @app.get("/audio/{aid}.mp3")
    async def audio(aid: str) -> Response:
        if not AUDIO_ID.match(aid) or aid not in hub.audio:
            raise HTTPException(404, "This sentence's audio is no longer available.")
        data = hub.audio[aid]
        hub.served_bytes += len(data)
        return Response(data, media_type="audio/mpeg", headers={"Cache-Control": "private, max-age=600"})

    @app.get("/stream.mp3")
    async def stream(request: Request) -> Response:
        """Screen-off mode (owner 2026-12-06): the church voice as one endless MP3, like internet radio, so a phone
        browser keeps playing with the screen off. Same timeline as the clips; silence between sentences."""
        client = hub.stream.connect("remote" if _via_tunnel(request.client, request.headers) else "local")
        if client is None:
            raise HTTPException(503, "Too many listeners")

        async def body() -> AsyncIterator[bytes]:
            try:
                while True:
                    chunk = await client.queue.get()
                    if chunk is None:
                        return
                    hub.served_bytes += len(chunk)
                    yield chunk
            finally:
                hub.stream.disconnect(client)

        # plain chunked HTTP: works through the Cloudflare tunnel; never cached or transformed on the way
        return StreamingResponse(body(), media_type="audio/mpeg",
                                 headers={"Cache-Control": "no-cache, no-store, no-transform",
                                          "X-Accel-Buffering": "no", "Accept-Ranges": "none"})  # fmt: skip

    @app.websocket("/ws")
    async def ws(socket_: WebSocket) -> None:
        client = hub.connect(path_of(socket_))
        if client is None:
            await socket_.close(code=1013, reason="Too many listeners")
            return
        await socket_.accept()
        try:
            hello: dict[str, Any] = {"path": client.kind}
            ip, local = socket_.headers.get("cf-connecting-ip"), hub.local_url()
            if client.kind == "remote" and ip and ip == hub.church_public_ip and local:
                hello.update(same_network=True, local_url=local)  # offer, never force: Wi-Fi may isolate phones
            await socket_.send_text(json.dumps({"type": "hello", "data": hello}))
            after = int(socket_.query_params.get("after", "-1"))
            same = socket_.query_params.get("session") == (hub.session or {}).get("id")
            missed = hub.since(after) if same and after >= 0 else None
            if missed is None:
                await socket_.send_text(json.dumps({"type": "snapshot", "data": hub.snapshot(), "seq": hub.seq}))
            else:
                client.reconnects = 1
                for ev in missed:
                    await socket_.send_text(json.dumps(hub.public(ev)))
            reader = asyncio.create_task(_read_pongs(socket_, client))
            while not reader.done():
                try:
                    ev = await asyncio.wait_for(client.queue.get(), HEARTBEAT_S)
                except TimeoutError:
                    ev = {"type": "ping", "seq": hub.seq, "t": time.time() * 1000}
                if ev is None:
                    break
                if ev["type"] == "reset":
                    ev = {"type": "snapshot", "data": hub.snapshot(), "seq": hub.seq}
                await socket_.send_text(json.dumps(hub.public(ev)))
            reader.cancel()
        except (WebSocketDisconnect, RuntimeError, ValueError):
            pass
        finally:
            hub.disconnect(client)

    return app


def path_of(socket_: WebSocket) -> str:
    """'remote' = came through Cloudflare: cloudflared connects from this computer and adds CF headers. A phone on
    the LAN connects from its own address, so it cannot pass itself off as remote (or the reverse)."""
    return "remote" if _via_tunnel(socket_.client, socket_.headers) else "local"


def _via_tunnel(client: Any, headers: Any) -> bool:
    peer = client.host if client else ""
    via_cf = "cf-ray" in headers or "cf-connecting-ip" in headers
    return via_cf and peer in ("127.0.0.1", "::1")


async def _read_pongs(socket_: WebSocket, client: Client) -> None:
    """Phones only answer pings (round-trip time); reading also notices a closed connection promptly."""
    with contextlib.suppress(WebSocketDisconnect, RuntimeError):
        while True:
            msg = await socket_.receive()
            if msg["type"] == "websocket.disconnect":
                return
            try:
                data = json.loads(msg.get("text") or "{}")
                rtt = time.time() * 1000 - float(data["t"]) if data.get("type") == "pong" else None
            except (ValueError, KeyError, TypeError):
                continue
            if rtt is not None and 0 <= rtt < 60_000:
                client.rtt_ms.append(rtt)


class _QuietServer(uvicorn.Server):
    """Runs inside the operator process: the operator server owns Ctrl+C / signals."""

    @contextlib.contextmanager
    def capture_signals(self):  # type: ignore[override]
        yield


class ListenerServer:
    """Starts/stops the listener app on 0.0.0.0:<port> to match settings."""

    def __init__(self, hub: ListenerHub, host: str | None = None) -> None:
        # All interfaces: phones on the LAN must reach it. CT_LISTENER_HOST=127.0.0.1 keeps tests off the network.
        self.hub = hub
        self.default_host = self.host = host or os.environ.get("CT_LISTENER_HOST", "0.0.0.0")
        self.app = create_listener_app(hub)
        self.state = "off"  # off | running | error
        self.error: str | None = None
        self.port: int | None = None
        self._server: _QuietServer | None = None
        self._task: asyncio.Task[None] | None = None

    async def apply(self, enabled: bool, port: int, lan: bool = True) -> None:
        """lan=False (internet listeners only): listen on this computer only, for cloudflared."""
        host = self.default_host if lan else "127.0.0.1"
        if self._server and (not enabled or port != self.port or host != self.host):
            await self.stop()
        self.host = host
        if enabled and not self._server:
            await self.start(port)
        if not enabled:
            self.state, self.error = "off", None

    async def start(self, port: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform == "win32":
            # On Windows SO_REUSEADDR lets two programs share one port; exclusive use is the safe equivalent.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)  # type: ignore[attr-defined]
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.host, port))
        except OSError as exc:
            sock.close()
            self.state, self.port = "error", port
            self.error = f"Port {port} is already in use on this computer. Choose another port." \
                if exc.errno in PORT_IN_USE_ERRNOS else f"Could not open port {port}: {exc.strerror}"  # fmt: skip
            return
        sock.listen(128)
        sock.setblocking(False)
        # log_config=None: the operator server already set up logging, including the filter that hides the
        # operator token. A second dictConfig here would silently remove that filter.
        config = uvicorn.Config(
            self.app,
            log_config=None,
            lifespan="off",
            ws_ping_interval=20,
            access_log=False,
            # The real socket peer: cloudflared = 127.0.0.1. Forwarded headers would replace it
            # with the phone's internet address (which we neither need nor keep).
            proxy_headers=False,
        )
        self._server = _QuietServer(config)
        self._task = asyncio.create_task(self._server.serve(sockets=[sock]), name="listener-server")
        self.state, self.error, self.port = "running", None, port
        for _ in range(100):
            if self._server.started or self._task.done():
                break
            await asyncio.sleep(0.02)

    async def stop(self) -> None:
        if self._server:
            for c in list(self.hub.clients.values()):
                with contextlib.suppress(asyncio.QueueFull):
                    c.queue.put_nowait(None)
            self.hub.stream.close_all()
            self._server.should_exit = True
            if self._task:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._task, 5)
        self._server, self._task = None, None
        self.state = "off"
