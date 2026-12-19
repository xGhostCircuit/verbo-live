"""Operator API (private). Binds to 127.0.0.1 by default and requires the
operator token on every request. The public listener service (churchtranslate.listener)
is a *separate* app on its own port, so it can never reach these routes."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import io
import json
import logging
import os
import secrets
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from churchtranslate._version import __version__
from churchtranslate.audio.auto import AutoInput
from churchtranslate.audio.devices import DeviceRegistry
from churchtranslate.audio.routing import RoutingError
from churchtranslate.contracts import AudioRoutingProfile, PipelineError, Revision
from churchtranslate.engine import AudioEngine, DeviceMonitor, EventBus, SessionManager
from churchtranslate.hardware.detect import detect_hardware
from churchtranslate.install import web_dir
from churchtranslate.listener.app import ListenerServer
from churchtranslate.listener.network import listener_urls
from churchtranslate.listener.tunnel import Tunnel, clear_token, save_token
from churchtranslate.models.manager import ModelManager
from churchtranslate.monitoring.connectivity import ConnectivityMonitor
from churchtranslate.monitoring.resources import ResourceMonitor
from churchtranslate.paid import keys as paid_keys
from churchtranslate.paths import data_dir
from churchtranslate.sessions.export import export_session
from churchtranslate.sessions.store import SessionStore
from churchtranslate.settings.schema import AppSettings
from churchtranslate.settings.store import SettingsStore
from churchtranslate.tts.player import check_tone
from churchtranslate.tts.voices import VOICES, default_voice, resolve_voice
from churchtranslate.tts.voices_en import BY_ID_EN, ENGLISH_VOICES, default_voice_en, resolve_voice_en
from churchtranslate.update import CHECK_EVERY_S, CONFIRM_AFTER_S, Updater

ENGLISH_PREVIEW = 'Good morning! Today we open Psalm 23:1: "The LORD is my shepherd; I shall not want."'

log = logging.getLogger(__name__)
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
WEB_DIST = web_dir() or Path(__file__).resolve().parents[3] / "apps" / "web" / "dist"  # installed: CT_RESOURCES


def operator_token() -> str:
    """The operator token, created private (0600) in one step: never readable by others, even for a moment."""
    p = data_dir() / "operator.token"
    with contextlib.suppress(FileExistsError):
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32))
    with contextlib.suppress(OSError):
        p.chmod(0o600)  # a file made by an older version is locked down too (no effect on Windows)
    return p.read_text().strip()


class StartSession(BaseModel):
    name: str = Field(default="", max_length=120)
    source: Literal["device", "file"] = "device"
    file_path: str | None = None
    realtime: bool = True


class Correction(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    reason: str = Field(default="", max_length=300)


class Acknowledge(BaseModel):
    note: str = Field(default="", max_length=300)


class Preview(BaseModel):
    voice: str = Field(min_length=1, max_length=80)
    text: str = Field(
        default="Здравствуйте! Сегодня мы откроем Псалом 22, стих 1: «Господь — Пастырь мой».",
        min_length=1,
        max_length=400,
    )


class TunnelToken(BaseModel):
    token: str = Field(min_length=20, max_length=4000, pattern=r"^[A-Za-z0-9_\-=+/.]+$")


class PaidKey(BaseModel):
    provider: Literal["openai", "anthropic"]
    key: str = Field(min_length=20, max_length=300, pattern=r"^[A-Za-z0-9_\-]+$")


class UseEngine(BaseModel):
    engine: Literal["local", "openai_voice", "cloud_chain"]


class StartMonitor(BaseModel):
    device_id: str
    routing: AudioRoutingProfile | None = None


class TestOutput(BaseModel):
    device_id: str | None = Field(default=None, description="None = the system default output.")


class Listen(BaseModel):
    channel: int | None = Field(default=None, description="Input channel (0-based); None = what goes to recognition.")
    volume: float = Field(default=1.0, ge=0.0, le=2.0)


class TestRecognition(BaseModel):
    seconds: float = Field(default=8.0, ge=3.0, le=20.0)


class ReviewReply(BaseModel):
    reply: str = Field(max_length=500_000)
    apply: bool = False


class RestoreBody(BaseModel):
    name: str = Field(max_length=200)


def create_app(token: str | None = None, start_background: bool = True) -> FastAPI:
    from churchtranslate import logsafe  # noqa: PLC0415

    logsafe.install()
    token = token or operator_token()
    registry = DeviceRegistry()
    bus = EventBus()
    settings = SettingsStore()
    store = SessionStore()
    hardware = detect_hardware()
    engine = AudioEngine(registry, bus, settings)
    sessions = SessionManager(engine, store, settings, bus, hardware)
    auto_input = AutoInput(engine, registry, settings, bus, is_live=lambda: sessions.session is not None)
    connectivity = ConnectivityMonitor([])
    listener = ListenerServer(sessions.listeners)
    tunnel = Tunnel(on_change=lambda: bus.publish("listener.state", listener_status()),
                    probe_secret=sessions.listeners.probe_secret)  # fmt: skip
    model_manager = ModelManager(on_change=lambda job: bus.publish("models.job", job))

    def primary_local_url() -> str | None:
        if not settings.settings.listener.enabled:
            return None
        ips = [u for u in phone_urls() if u["kind"] == "ip"]
        return ips[0]["url"] if ips else None

    sessions.listeners.local_url = primary_local_url
    urls_cache: dict[str, Any] = {"at": 0.0, "port": None, "urls": []}

    def phone_urls() -> list[dict[str, Any]]:
        port = listener.port or settings.settings.listener.port
        if time.monotonic() - urls_cache["at"] > 5 or urls_cache["port"] != port:  # interfaces change rarely
            urls_cache.update(at=time.monotonic(), port=port, urls=listener_urls(port))
        return urls_cache["urls"]

    def listener_status() -> dict[str, Any]:
        cfg = settings.settings.listener
        urls = phone_urls() if cfg.enabled else []
        return {"enabled": cfg.enabled, "state": listener.state, "error": listener.error, "port": cfg.port,
                "urls": urls, "listeners": sessions.listeners.stats(), "show_english": cfg.show_english,
                "no_network": cfg.enabled and not any(u["kind"] == "ip" for u in urls),
                "remote": {"enabled": settings.settings.remote.enabled, **tunnel.status()}}  # fmt: skip

    async def apply_listeners() -> None:
        """The listener app runs if phones on the Wi-Fi OR on the internet may listen. Internet-only: it listens
        on this computer only (cloudflared connects locally); the tunnel always targets the listener port."""
        lcfg, rcfg = settings.settings.listener, settings.settings.remote
        await listener.apply(lcfg.enabled or rcfg.enabled, lcfg.port, lan=lcfg.enabled)
        running = listener.state == "running"
        await tunnel.apply(rcfg.enabled and running, rcfg.mode, rcfg.hostname, lcfg.port)

    updater = Updater(is_busy=lambda: "A service is running: update after you stop the session."
                      if sessions.session is not None else None)  # fmt: skip

    async def update_loop() -> None:
        """Owner 2026-11-20: confirm this version started well, then look for updates 30 s after start and daily."""
        await asyncio.to_thread(updater.cleanup)
        await asyncio.sleep(CONFIRM_AFTER_S)
        await asyncio.to_thread(updater.confirm_started)
        while True:
            if updater.state.get("auto_check", True):
                await asyncio.to_thread(updater.check)
            await asyncio.sleep(CHECK_EVERY_S)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(registry.refresh, True)
        await apply_listeners()
        tasks = []
        if start_background:
            await auto_input.startup()
            from churchtranslate.bible.importer import auto_import_esv  # noqa: PLC0415

            tasks.append(asyncio.create_task(asyncio.to_thread(auto_import_esv)))  # RE4: church's own ESV, once
            tasks.append(asyncio.create_task(DeviceMonitor(registry, bus, auto=auto_input).run()))
            tasks.append(asyncio.create_task(status_loop()))
            tasks.append(asyncio.create_task(connectivity_loop()))
            tasks.append(asyncio.create_task(resource_loop()))
            tasks.append(asyncio.create_task(update_loop()))
        yield
        for t in tasks:
            t.cancel()
        await sessions.stop(status="ended")
        await tunnel.stop()
        await model_manager.close()
        await auto_input.close()
        await listener.stop()
        await sessions.shutdown()
        await engine.stop()
        store.close()

    app = FastAPI(title="ChurchTranslate Pro — Operator API", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.engine, app.state.sessions, app.state.bus, app.state.settings = engine, sessions, bus, settings
    app.state.models, app.state.hardware = model_manager, hardware
    app.state.updater = updater
    app.state.listener, app.state.registry = listener, registry
    app.state.auto_input = auto_input
    app.state.listener_status = listener_status

    def full_status() -> dict[str, Any]:
        return {
            "audio": engine.describe(),
            "internet": connectivity.status.as_dict(),
            **sessions.status(),
            "listener": listener_status(),
        }

    async def status_loop() -> None:
        while True:
            await asyncio.sleep(1.0)
            bus.publish("status", full_status())
            try:
                sessions.check_audio_flow()
            except Exception:
                log.exception("audio flow check failed")

    resources = ResourceMonitor(
        warn=lambda msg: bus.publish("error", PipelineError(stage="resources", message=msg, recoverable=True))
    )
    app.state.resources = resources

    async def resource_loop() -> None:
        while True:
            await asyncio.sleep(60.0)
            try:
                await asyncio.to_thread(resources.check)
            except Exception:
                log.exception("resource check failed")

    async def connectivity_loop() -> None:
        while True:
            net = settings.settings.network
            if not net.internet_check_enabled:
                if connectivity.status.state != "disabled":
                    connectivity.disable()
                    bus.publish("internet", connectivity.status.as_dict())
                await asyncio.sleep(5.0)
                continue
            connectivity.targets = [(h, int(p)) for h, p in (t.rsplit(":", 1) for t in net.internet_check_targets)]
            status, changed = await connectivity.check_once()
            if changed:
                bus.publish("internet", status.as_dict())
            await asyncio.sleep(net.internet_check_interval_s)

    @app.middleware("http")
    async def host_guard(request: Request, call_next: Any) -> Any:
        host = (request.headers.get("host") or "").rsplit(":", 1)[0]
        if host not in ALLOWED_HOSTS:
            return JSONResponse({"detail": "Operator interface is only available on this computer."}, 403)
        return await call_next(request)

    def auth(request: Request) -> None:
        supplied = request.headers.get("x-operator-token", "")
        if not hmac.compare_digest(supplied, token):
            raise HTTPException(401, "Operator token required")

    api = Depends(auth)

    from churchtranslate.api.library import router as library_router  # noqa: PLC0415
    from churchtranslate.api.models import router as models_router  # noqa: PLC0415
    from churchtranslate.api.plugins import router as plugins_router  # noqa: PLC0415
    from churchtranslate.api.review import router as review_router  # noqa: PLC0415
    from churchtranslate.api.setup import router as setup_router  # noqa: PLC0415
    from churchtranslate.api.update import router as update_router  # noqa: PLC0415

    app.include_router(review_router, dependencies=[api])
    app.include_router(library_router, dependencies=[api])
    app.include_router(models_router, dependencies=[api])
    app.include_router(setup_router, dependencies=[api])
    app.include_router(plugins_router, dependencies=[api])
    app.include_router(update_router, dependencies=[api])

    # ------------------------------------------------------------ system
    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/api/models", dependencies=[api])
    async def models() -> Any:
        """All models for both tasks, ranked best first, with fit/installed status for THIS computer."""
        from churchtranslate.models.catalog import describe, platform_key  # noqa: PLC0415
        from churchtranslate.models.recommend import recommend  # noqa: PLC0415

        rec = recommend(hardware, settings.settings.performance.profile)
        budget = rec.memory_budget_gb
        rec_tr = (rec.as_dict()["translation"] or {}).get("repo")
        rec_asr = rec.as_dict()["asr"]["repo"]
        return {
            "platform": platform_key(),
            "memory_budget_gb": budget,
            "recommendation": rec.as_dict(),
            "selected": {"translation": sessions.resolve_translation_model(), "asr": sessions.resolve_asr()[1]},
            "translation": await asyncio.to_thread(describe, "translation", budget, rec_tr),
            "asr": await asyncio.to_thread(describe, "asr", budget, rec_asr),
        }

    @app.get("/api/hardware", dependencies=[api])
    async def get_hardware() -> Any:
        provider, model = sessions.resolve_asr()
        return {"hardware": hardware.model_dump(mode="json"), "asr_default": {"provider": provider, "model": model}}

    # ------------------------------------------------------------ settings
    @app.get("/api/settings", dependencies=[api])
    async def get_settings() -> Any:
        return {"settings": settings.settings.model_dump(mode="json"),
                "recovered_from_corruption": settings.recovered_from_corruption}  # fmt: skip

    @app.patch("/api/settings", dependencies=[api])
    async def patch_settings(patch: dict[str, Any]) -> Any:
        if "languages" in patch and sessions.session is not None:
            want = (patch.get("languages") or {}).get("direction", settings.settings.languages.direction)
            if want != settings.settings.languages.direction:
                raise HTTPException(409, "The interpretation direction cannot change during a live session. "
                                         "Stop the session first.")  # fmt: skip
        try:
            new = settings.update(patch)
        except ValidationError as exc:
            raise HTTPException(422, json.loads(exc.json())) from exc
        if "audio_routing" in patch and engine.state == "running" and engine.device \
                and engine.device.device_id == new.audio_routing.device_id:  # fmt: skip
            try:
                engine.update_routing(new.audio_routing)
            except RoutingError as exc:
                raise HTTPException(422, str(exc)) from exc
        if "audio_routing" in patch and new.audio_routing.device_id:
            auto_input.operator_chose(new.audio_routing)
        await after_settings_change(set(patch))
        return {"settings": new.model_dump(mode="json")}

    background: set[asyncio.Task[Any]] = set()

    def _report_voice_failure(task: asyncio.Task[Any]) -> None:
        # the session start loads the voice again and shows the error to the operator; here it is only logged
        if not task.cancelled() and task.exception() is not None:
            log.warning("Voice for the new direction could not be prepared: %s", task.exception())

    async def after_settings_change(sections: set[str]) -> None:
        if "speech" in sections:
            await sessions.ensure_speech()
        elif "languages" in sections:
            # the direction decides which language the voice speaks (RE6); switching starts the other voice in the
            # background so saving the direction never waits for a voice model to load
            task = asyncio.create_task(sessions.ensure_speech(), name="voice-for-direction")
            background.add(task)
            task.add_done_callback(background.discard)
            task.add_done_callback(_report_voice_failure)
        if sections & {"listener", "remote"}:
            await apply_listeners()
            bus.publish("listener.state", listener_status())

    ALL_SECTIONS = set(AppSettings.model_fields)

    @app.get("/api/settings/export", dependencies=[api])
    async def export_settings() -> Any:
        name = f"churchtranslate-settings-{time.strftime('%Y%m%d')}.json"
        return JSONResponse(settings.export(), headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/api/settings/backups", dependencies=[api])
    async def list_backups() -> Any:
        return {"backups": settings.list_backups()}

    @app.post("/api/settings/backups", dependencies=[api])
    async def backup_now() -> Any:
        return {"name": settings.snapshot("manual"), "backups": settings.list_backups()}

    @app.post("/api/settings/restore", dependencies=[api])
    async def restore_settings(body: RestoreBody) -> Any:
        if sessions.session:
            raise HTTPException(409, "Stop the live session before restoring settings.")
        try:
            new, before = settings.restore(body.name)
        except FileNotFoundError:
            raise HTTPException(404, "Backup not found.") from None
        except (ValueError, ValidationError) as exc:
            raise HTTPException(422, f"This backup cannot be used: {exc}"[:400]) from exc
        await after_settings_change(ALL_SECTIONS)
        return {"settings": new.model_dump(mode="json"), "backup_of_previous": before}

    @app.post("/api/settings/import", dependencies=[api])
    async def import_settings(doc: dict[str, Any]) -> Any:
        if sessions.session:
            raise HTTPException(409, "Stop the live session before importing settings.")
        try:
            new, before = settings.replace_all(doc, "import")
        except (ValueError, ValidationError) as exc:
            raise HTTPException(422, f"This file cannot be imported: {exc}"[:400]) from exc
        await after_settings_change(ALL_SECTIONS)
        return {"settings": new.model_dump(mode="json"), "backup_of_previous": before}

    @app.post("/api/settings/reset", dependencies=[api])
    async def reset_settings(section: str | None = None) -> Any:
        if section is None:
            settings.snapshot("before-reset")
        try:
            new = settings.reset(section)
        except KeyError as exc:
            raise HTTPException(404, f"Unknown settings section {section}") from exc
        await after_settings_change(ALL_SECTIONS if section is None else {section})
        return {"settings": new.model_dump(mode="json")}

    # ------------------------------------------------------------ audio
    @app.get("/api/audio/devices", dependencies=[api])
    async def devices() -> Any:
        return {"devices": [d.model_dump(mode="json") for d in registry.devices()],
                "refresh_blocked_by_open_stream": registry.streams_open > 0}  # fmt: skip

    @app.post("/api/audio/devices/refresh", dependencies=[api])
    async def refresh_devices() -> Any:
        events = await asyncio.to_thread(registry.refresh, True)
        if events is None:
            raise HTTPException(409, "Stop audio monitoring to rescan devices (PortAudio limitation).")
        return {"devices": [d.model_dump(mode="json") for d in registry.devices()],
                "events": [e.model_dump(mode="json") for e in events]}  # fmt: skip

    @app.get("/api/audio/outputs", dependencies=[api])
    async def audio_outputs() -> Any:
        """Where the voice can play (Audio Studio > Audio output)."""
        chosen = settings.settings.speech.output_device_id
        return {"outputs": [o.model_dump(mode="json") for o in registry.outputs(chosen)], "chosen": chosen}

    @app.post("/api/audio/outputs/test", dependencies=[api])
    async def test_output(body: TestOutput) -> Any:
        """Three soft notes on one output, to check the cable and the transmitter before a service."""
        if sessions.session:
            raise HTTPException(409, "Stop the live session before playing the test sound.")
        out = registry.output(body.device_id) if body.device_id else None
        if body.device_id and out is None:
            raise HTTPException(404, "The chosen speaker/output is not connected.")
        player = sessions.make_player(out.index if out else None)
        try:
            await asyncio.to_thread(player.play, check_tone(), 48000, 1.0)
        except Exception as exc:
            log.warning("Test sound failed", exc_info=True)
            raise HTTPException(503, f"This output could not be opened: {exc}"[:300]) from exc
        return {"played": True}

    @app.post("/api/audio/monitor/start", dependencies=[api])
    async def monitor_start(body: StartMonitor) -> Any:
        if sessions.session:
            raise HTTPException(409, "Stop the live session before changing the input device.")
        routing = body.routing or settings.settings.audio_routing
        routing = routing.model_copy(update={"device_id": body.device_id})
        dev = registry.get(body.device_id)
        if dev and not (len(routing.selected_channels) > 0 and max(routing.selected_channels) < dev.max_input_channels):
            routing = routing.model_copy(update={"selected_channels": [0], "mode": "single"})
        try:
            await engine.start_device(body.device_id, routing)
        except (LookupError, RoutingError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, f"Could not open the device: {exc}") from exc
        return engine.describe()

    @app.post("/api/audio/monitor/stop", dependencies=[api])
    async def monitor_stop() -> Any:
        if sessions.session:
            raise HTTPException(409, "A live session is using the input.")
        await engine.stop()
        return engine.describe()

    @app.post("/api/audio/listen", dependencies=[api])
    async def listen(body: Listen) -> Any:
        try:
            engine.listen(body.channel, body.volume)  # opening an output takes milliseconds; bus is loop-only
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except RoutingError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, f"Could not open the headphones/speaker output: {exc}") from exc
        return engine.describe()

    @app.post("/api/audio/listen/stop", dependencies=[api])
    async def listen_stop() -> Any:
        engine.stop_listening()
        return engine.describe()

    @app.post("/api/audio/test-recognition", dependencies=[api])
    async def test_recognition(body: TestRecognition) -> Any:
        try:
            return await sessions.test_recognition(body.seconds)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, str(exc)) from exc

    @app.get("/api/audio/status", dependencies=[api])
    async def audio_status() -> Any:
        return {
            **engine.describe(),
            "levels": engine.last_levels.model_dump(mode="json") if engine.last_levels else None,
        }

    @app.get("/api/audio/activity", dependencies=[api])
    async def activity() -> Any:
        if not engine.activity:
            raise HTTPException(409, "Start monitoring an input first.")
        r = settings.settings.audio_routing
        labels = {c.channel: c.label for c in r.channel_configs if c.label}
        return {"suggestions": [s.model_dump(mode="json") for s in engine.activity.suggestions(labels)]}

    # ------------------------------------------------------------ sessions
    @app.post("/api/session/start", dependencies=[api])
    async def session_start(body: StartSession) -> Any:
        name = body.name.strip() or settings.settings.general.default_session_name
        try:
            return await sessions.start(name, body.source, body.file_path, body.realtime)
        except (RuntimeError, LookupError, FileNotFoundError, RoutingError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/session/stop", dependencies=[api])
    async def session_stop() -> Any:
        await sessions.stop()
        return {"ok": True}

    @app.get("/api/session", dependencies=[api])
    async def session_status() -> Any:
        return sessions.status()

    @app.get("/api/sessions", dependencies=[api])
    async def list_sessions() -> Any:
        return {"sessions": store.list_sessions()}

    @app.get("/api/sessions/{session_id}/segments", dependencies=[api])
    async def session_segments(session_id: str) -> Any:
        return {"segments": [s.model_dump(mode="json") | {"effective_text": s.effective_text}
                             for s in store.segments(session_id)]}  # fmt: skip

    @app.get("/api/sessions/{session_id}/translations", dependencies=[api])
    async def session_translations(session_id: str) -> Any:
        return {"translations": [t.model_dump(mode="json") | {"effective_ru": t.effective_ru}
                                 for t in store.translations(session_id)]}  # fmt: skip

    def _translation_or_404(session_id: str, thought_id: str) -> Any:
        t = store.translation(session_id, thought_id)
        if t is None:
            raise HTTPException(404, "Translation not found in this session.")
        return t

    async def _publish_translation(t: Any) -> dict:
        store.upsert_translation(t)
        bus.publish("translation.segment", t)
        await sessions.translation_updated(t)
        return {"translation": t.model_dump(mode="json") | {"effective_ru": t.effective_ru}}

    @app.post("/api/sessions/{session_id}/translations/{thought_id}/revisions", dependencies=[api])
    async def correct_translation(session_id: str, thought_id: str, body: Correction) -> Any:
        """Operator corrects the Russian. The model's text is kept; the correction is a revision."""
        t = _translation_or_404(session_id, thought_id)
        new = " ".join(body.text.split())
        if new == (t.effective_ru or ""):
            raise HTTPException(422, "The correction is identical to the current text.")
        t.revisions.append(Revision(author="operator", field="ru_text", old=t.effective_ru or "", new=new,
                                    reason=body.reason))  # fmt: skip
        t.needs_attention = False
        return await _publish_translation(t)

    @app.post("/api/sessions/{session_id}/translations/{thought_id}/acknowledge", dependencies=[api])
    async def acknowledge_translation(session_id: str, thought_id: str, body: Acknowledge) -> Any:
        """Operator checked a flagged translation and accepts it as correct."""
        t = _translation_or_404(session_id, thought_id)
        t.needs_attention = False
        t.verification = {**t.verification, "operator_accepted": True, "operator_note": body.note}
        return await _publish_translation(t)

    @app.post("/api/sessions/{session_id}/segments/{segment_id}/revisions", dependencies=[api])
    async def correct_segment(session_id: str, segment_id: str, body: Correction) -> Any:
        """Operator correction. The original recognized text is kept; this adds a revision."""
        seg = store.segment(session_id, segment_id)
        if seg is None:
            raise HTTPException(404, "Segment not found in this session.")
        new = " ".join(body.text.split())
        if new == seg.effective_text:
            raise HTTPException(422, "The correction is identical to the current text.")
        rev = Revision(author="operator", field="readable_text", old=seg.effective_text, new=new, reason=body.reason)
        store.add_revision(segment_id, rev)
        seg.revisions.append(rev)
        bus.publish("transcript.revised", {"session_id": session_id, "segment_id": segment_id,
                                           "revision": rev.model_dump(mode="json")})  # fmt: skip
        return {"segment": seg.model_dump(mode="json") | {"effective_text": seg.effective_text}}

    @app.get("/api/sessions/{session_id}/speech", dependencies=[api])
    async def session_speech(session_id: str) -> Any:
        """What the Russian voice said and when (subtitle timeline)."""
        return {"speech": [s.model_dump(mode="json") for s in store.speech(session_id)]}

    # ------------------------------------------------------------ Russian voice
    @app.get("/api/speech/voices", dependencies=[api])
    async def speech_voices(language: Literal["ru", "en"] = "ru") -> Any:
        """Russian voices (default, unchanged) or the English voices for Russian → English (RE6)."""
        cfg = settings.settings.speech
        if language == "en":
            return {"voices": [v.public() for v in sorted(ENGLISH_VOICES, key=lambda v: v.rank)],
                    "selected": resolve_voice_en(cfg.english_voice).id, "auto": default_voice_en().id}  # fmt: skip
        return {"voices": [v.public() for v in sorted(VOICES, key=lambda v: v.rank)],
                "selected": resolve_voice(cfg.voice).id, "auto": default_voice().id}  # fmt: skip

    @app.get("/api/speech/status", dependencies=[api])
    async def speech_status() -> Any:
        return sessions.speech_status()

    # ------------------------------------------------------------ phones on the church Wi-Fi (step 10)
    @app.get("/api/listener/status", dependencies=[api])
    async def get_listener_status() -> Any:
        return listener_status()

    @app.get("/api/listener/qr.svg", dependencies=[api])
    async def listener_qr(i: int = 0, remote: bool = False) -> Any:
        """QR code for one of THIS computer's listener addresses or its tunnel address (never an arbitrary URL).
        No credentials are ever in a QR: listener pages need none."""
        import segno  # noqa: PLC0415

        if remote:
            if not settings.settings.remote.enabled or not tunnel.url:
                raise HTTPException(404, "Internet listening is off or has no address yet.")
            target = tunnel.url
        else:
            urls = phone_urls()
            if not settings.settings.listener.enabled or not 0 <= i < len(urls):
                raise HTTPException(404, "Phone listening is off or that address is gone.")
            target = urls[i]["url"]
        buf = io.BytesIO()
        segno.make(target, error="m").save(buf, kind="svg", scale=8, border=2, dark="#000", light="#fff")
        return Response(buf.getvalue(), media_type="image/svg+xml", headers={"Cache-Control": "no-store"})

    @app.put("/api/remote/token", dependencies=[api])
    async def put_tunnel_token(body: TunnelToken) -> Any:
        """Write-only: the named-tunnel token is stored in a private file and never sent back."""
        save_token(body.token)
        await apply_listeners()
        return listener_status()

    @app.delete("/api/remote/token", dependencies=[api])
    async def delete_tunnel_token() -> Any:
        clear_token()
        await apply_listeners()
        return listener_status()

    # ------------------------------------------------------------ paid AI (optional, owner 2026-11-19)
    def paid_info() -> dict[str, Any]:
        return {"keys": {p: paid_keys.describe(p) for p in ("openai", "anthropic")}, "status": sessions.paid.status()}

    @app.get("/api/paid", dependencies=[api])
    async def paid_get() -> Any:
        return await asyncio.to_thread(paid_info)

    @app.put("/api/paid/key", dependencies=[api])
    async def paid_put_key(body: PaidKey) -> Any:
        """Write-only: the key goes to this computer's Keychain (or private file) and is never sent back."""
        try:
            await asyncio.to_thread(paid_keys.save, body.provider, body.key)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return await asyncio.to_thread(paid_info)

    @app.delete("/api/paid/key/{provider}", dependencies=[api])
    async def paid_delete_key(provider: Literal["openai", "anthropic"]) -> Any:
        await asyncio.to_thread(paid_keys.remove, provider)
        return await asyncio.to_thread(paid_info)

    @app.post("/api/paid/check", dependencies=[api])
    async def paid_check() -> Any:
        """Free check that OpenAI accepts the saved key and offers the live translator (no audio, no charge)."""
        import httpx  # noqa: PLC0415

        key = await asyncio.to_thread(paid_keys.load, "openai")
        if key is None:
            return {"ok": False, "message": "No OpenAI key saved on this computer."}
        live = settings.settings.paid_ai.a_model == "gpt-live"
        model = "gpt-live-1.1" if live else "gpt-realtime-translate"
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(f"https://api.openai.com/v1/models/{model}",
                                     headers={"Authorization": f"Bearer {key}"})  # fmt: skip
        except httpx.HTTPError:
            return {"ok": False, "message": "Could not reach OpenAI. Check the internet connection."}
        if r.status_code == 200:
            return {"ok": True, "message": "OpenAI accepted the key; the live translator is available."}
        if r.status_code == 401:
            return {"ok": False, "message": "OpenAI did not accept this key."}
        if r.status_code in (403, 404):
            return {"ok": False, "message": f"This key's project cannot use {model} (allowed models)."}
        return {"ok": False, "message": f"OpenAI answered {r.status_code}."}

    @app.post("/api/paid/check/anthropic", dependencies=[api])
    async def paid_check_claude() -> Any:
        """Free check that Anthropic accepts the saved Claude key (model info only, no translation, no charge)."""
        import httpx  # noqa: PLC0415

        from churchtranslate.paid.claude import MODEL as CLAUDE_MODEL  # noqa: PLC0415

        key = await asyncio.to_thread(paid_keys.load, "anthropic")
        if key is None:
            return {"ok": False, "message": "No Claude key saved on this computer."}
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(f"https://api.anthropic.com/v1/models/{CLAUDE_MODEL}",
                                     headers={"x-api-key": key, "anthropic-version": "2023-06-01"})  # fmt: skip
        except httpx.HTTPError:
            return {"ok": False, "message": "Could not reach Anthropic. Check the internet connection."}
        if r.status_code == 200:
            return {"ok": True, "message": "Anthropic accepted the key; Claude Haiku is available."}
        if r.status_code == 401:
            return {"ok": False, "message": "Anthropic did not accept this key."}
        return {"ok": False, "message": f"Anthropic answered {r.status_code}."}

    @app.post("/api/session/engine", dependencies=[api])
    async def session_engine(body: UseEngine) -> Any:
        """Live Studio: switch the live service to the free local AI, or back to OpenAI."""
        try:
            return await sessions.paid.use(body.engine)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/speech/preview", dependencies=[api])
    async def speech_preview(body: Preview) -> Any:
        """Synthesize a sample for the operator's browser (never played on the church speakers)."""
        try:
            text = body.text
            if body.voice in BY_ID_EN and "text" not in body.model_fields_set:
                text = ENGLISH_PREVIEW  # English voices (RE6) read an English sample
            audio = await sessions.preview(body.voice, text)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, f"This voice could not be started: {exc}"[:300]) from exc
        return Response(audio, media_type="audio/wav")

    @app.post("/api/speech/{action}", dependencies=[api])
    async def speech_control(action: Literal["pause", "resume", "mute", "unmute", "listen", "unlisten"]) -> Any:
        svc = sessions.speech
        if action in ("mute", "unmute"):  # Mute all: works before Start session too (owner 2026-12-06)
            sessions.set_mute_all(action == "mute")
            status = sessions.speech_status()
            bus.publish("speech.state", status)
            return status
        if svc is None:
            raise HTTPException(409, "The voice is off.")
        if action in ("listen", "unlisten"):  # "Hear on this computer" (owner 2026-11-18)
            if action == "listen" and sessions.output_route.computer_index is None:
                raise HTTPException(409, "No speakers or headphones found on this computer.")
            sessions.set_listen_here(action == "listen")
        elif action == "pause":
            svc.pause()
        elif action == "resume":
            svc.resume()
        status = sessions.speech_status()
        bus.publish("speech.state", status)
        return status

    @app.get("/api/sessions/{session_id}/export.{fmt}", dependencies=[api])
    async def session_export(
        session_id: str, fmt: Literal["txt", "json", "srt", "vtt"], lang: Literal["en", "ru", "both"] = "en"
    ) -> Any:
        segs = store.segments(session_id)
        body, media = export_session(segs, fmt, store.translations(session_id), lang)
        headers = {"Content-Disposition": f'attachment; filename="{session_id}-{lang}.{fmt}"'}
        return PlainTextResponse(body, media_type=media, headers=headers)

    # ------------------------------------------------------------ manual review (AI Accounts, step 14)
    @app.get("/api/sessions/{session_id}/review-pack.txt", dependencies=[api])
    async def review_pack(session_id: str) -> Any:
        from churchtranslate.sessions.review_pack import build_pack  # noqa: PLC0415

        info = next((s for s in store.list_sessions(1000) if s["session_id"] == session_id), None)
        if info is None:
            raise HTTPException(404, "Session not found.")
        body = build_pack(info["name"], store.translations(session_id))
        headers = {"Content-Disposition": f'attachment; filename="{session_id}-review-pack.txt"'}
        return PlainTextResponse(body, headers=headers)

    @app.post("/api/sessions/{session_id}/review-import", dependencies=[api])
    async def review_import(session_id: str, body: ReviewReply) -> Any:
        """Preview (apply=false) or apply a pasted review reply. Only the Russian changes, as revisions."""
        from churchtranslate.sessions.review_pack import apply, preview  # noqa: PLC0415

        thoughts = store.translations(session_id)
        if not thoughts:
            raise HTTPException(404, "This session has no translations.")
        changes = preview(body.reply, thoughts)
        applied = 0
        if body.apply:
            for t in apply(changes, thoughts):
                await _publish_translation(t)
                applied += 1
        return {"changes": [c.as_dict() for c in changes], "applied": applied,
                "usable": sum(1 for c in changes if not c.problem)}  # fmt: skip

    # ------------------------------------------------------------ realtime
    @app.websocket("/ws/operator")
    async def ws_operator(ws: WebSocket) -> None:
        host = (ws.headers.get("host") or "").rsplit(":", 1)[0]
        if host not in ALLOWED_HOSTS or not hmac.compare_digest(ws.query_params.get("token", ""), token):
            await ws.close(code=4401)
            return
        await ws.accept()
        q = bus.subscribe()
        try:
            await ws.send_json({"type": "hello", "data": full_status()})
            while True:
                await ws.send_json(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            bus.unsubscribe(q)

    # ------------------------------------------------------------ UI
    if WEB_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str) -> Any:
            if path.startswith(("api/", "ws/")) or path in {"api", "ws"}:
                return JSONResponse({"detail": "Not found"}, 404)  # never answer unknown API calls with the page
            f = (WEB_DIST / path).resolve()
            if path and f.is_file() and WEB_DIST in f.parents:
                return FileResponse(f)
            # always revalidated: after an update the app window otherwise kept the old screens (2026-11-18: the new
            # English highlight did not appear). The hashed files in /assets/ never change, so they may be cached.
            return FileResponse(WEB_DIST / "index.html", headers={"Cache-Control": "no-cache"})

    return app
