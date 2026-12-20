"""Runtime core: event bus, audio engine (capture → routing → 16 kHz feed),
device hot-plug monitor, and live session manager (audio → ASR → history)."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
import wave
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soxr

from churchtranslate.asr.base import ASR_SAMPLE_RATE
from churchtranslate.asr.providers import build_provider
from churchtranslate.asr.streaming import StreamingTranscriber
from churchtranslate.audio import ASIO_HOST
from churchtranslate.audio.auto import first_routing, ignorable_name
from churchtranslate.audio.boost import InputBoost
from churchtranslate.audio.devices import PORTAUDIO, DeviceRegistry, OutputRoute, route_outputs
from churchtranslate.audio.dsp import SpeechCleanup
from churchtranslate.audio.listen import ChannelListener
from churchtranslate.audio.routing import (
    SILENCE_DBFS,
    ActivityTracker,
    HighPass,
    RecognitionLevel,
    RoutingError,
    channel_levels,
    route_to_mono,
    to_dbfs,
    validate_routing,
)
from churchtranslate.audio.song_watch import SongWatch
from churchtranslate.audio.sources import DeviceLostError, DeviceSource, FileSource
from churchtranslate.audio.watch import InputWatch
from churchtranslate.bible.english import EnglishBible
from churchtranslate.contracts import (
    AudioDeviceInfo,
    AudioLevelMeasurement,
    AudioRoutingProfile,
    FinalTranscriptSegment,
    HardwareProfile,
    PipelineError,
    RoutingMode,
    SpeechSegment,
    ThoughtTranslation,
    TranscriptDelta,
    TranscriptWord,
    new_id,
)
from churchtranslate.glossary.ru_en import active_glossary_ru_en
from churchtranslate.hardware.detect import default_asr, default_translation_model
from churchtranslate.languages import directions
from churchtranslate.listener.hub import ListenerHub
from churchtranslate.paid.bridge import PaidBridge
from churchtranslate.paths import data_dir
from churchtranslate.prosody.analyze import AudioRing, Baseline, Features, analyze
from churchtranslate.prosody.planner import SpeechPlan, plan_speech
from churchtranslate.prosody.planner_en import plan_speech_en
from churchtranslate.sessions.store import SessionStore
from churchtranslate.settings.store import SettingsStore
from churchtranslate.translation.adaptive import AdaptiveGrouper
from churchtranslate.translation.adaptive_ru import RuAdaptiveGrouper
from churchtranslate.translation.llama_cpp import build_translator
from churchtranslate.translation.prompt import active_glossary
from churchtranslate.translation.ru_en import RuEnTranslationService, RuThoughtGrouper
from churchtranslate.translation.service import ThoughtGrouper, TranslationService
from churchtranslate.tts.engines import SpeechEngine
from churchtranslate.tts.normalize import normalize_for_speech
from churchtranslate.tts.player import Player, RoutedPlayer, SoundDevicePlayer
from churchtranslate.tts.service import SpeechService, wav_bytes
from churchtranslate.tts.voices import Voice, build_engine, fallback_for, resolve_voice
from churchtranslate.tts.voices_en import (
    BY_ID_EN,
    build_engine_en,
    fallback_for_en,
    normalize_en,
    resolve_voice_en,
)

STOP_BACKUP_WAIT_S = 1.0  # Stop with paid AI speaking: the unspoken local backup gets this long to finish
AUDIO_STALL_S = 2.0  # no sound arriving this long during a live session: red warning (live 2026-12-06)
RECONNECT_S = 2.0  # how often the lost input is tried again
# Backup microphone (owner 2026-12-20: the USB mixer dropped off for 176 s in a service)
BACKUP_AFTER_S = 3.0  # silence from the lost input before the backup is used (capture watchdog 2 s + 1)
BACKUP_CHECK_S = 0.2  # sound the backup must deliver before it counts as working
MAIN_POLL_S = 1.0  # how often the main input is looked for while the backup is in use
MAIN_STEADY_S = 5.0  # the main input must be plugged in this long ...
MAIN_CHECK_S = 2.0  # ... and then deliver sound this long, with the backup still in use, before the app goes back
MAIN_STEADY_MAX_S = 60.0  # a main input that keeps dropping must be steady longer each time, up to this
MAIN_SETTLED_S = 60.0  # back this long without dropping: the next loss starts at MAIN_STEADY_S again
MAIN_RETRY_S, MAIN_RETRY_MAX_S = 5.0, 60.0  # waits between failed tries to go back
RESCAN_WAIT_S = 15.0  # wait this long for a moment without the voice playing (PortAudio can rescan only then)
log = logging.getLogger(__name__)
# Auto-mute for songs: the classifier says "song" ~3.5 s after the music began (live 2026-12-20: 10:33:43 → 10:33:46.5)
SONG_HEARD_AFTER_S = 3.0
SONG_FINISH_MIN_S = 3.0  # wait this long for a last translation still on its way
SONG_FINISH_MAX_S = 25.0  # never talk over the song longer than this
RETIRE_MAX_S = 180.0  # longest the previous direction's voice may keep talking after a direction switch


class EventBus:
    """Fan-out of JSON-able events to subscribers with bounded queues."""

    def __init__(self, queue_size: int = 2000) -> None:
        self._subs: set[asyncio.Queue[dict[str, Any]]] = set()
        self.queue_size = queue_size

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(self.queue_size)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subs.discard(q)

    def publish(self, type_: str, data: Any) -> None:
        if hasattr(data, "model_dump"):
            data = data.model_dump(mode="json")
        event = {"type": type_, "data": data, "at": time.time()}
        for q in list(self._subs):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # Slow UI client: tell it to resync from the REST API instead of silently diverging.
                q.get_nowait()
                q.put_nowait({"type": "resync", "data": None, "at": time.time()})


Sink = Callable[[np.ndarray], Awaitable[None]]


@dataclass
class MainInput:
    """The operator's input while the backup microphone stands in for it."""

    device: AudioDeviceInfo
    routing: AudioRoutingProfile
    saved: AudioRoutingProfile  # the saved live input at that moment (tells if the operator changed channels since)


class AudioEngine:
    def __init__(self, registry: DeviceRegistry, bus: EventBus, settings: SettingsStore) -> None:
        self.registry = registry
        self.bus = bus
        self.settings = settings
        self.state = "idle"  # idle | running | device_lost
        self.source: DeviceSource | FileSource | None = None
        self.routing: AudioRoutingProfile | None = None
        self.device: AudioDeviceInfo | None = None
        self.sinks: list[Sink] = []
        self.on_end: Callable[[], Awaitable[None]] | None = None
        self.activity: ActivityTracker | None = None
        self.last_levels: AudioLevelMeasurement | None = None
        self.reconnects = 0
        self._task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        # Backup microphone: only during a live session (the session manager sets is_live)
        self.main: MainInput | None = None  # set while the backup is in use; self.device is then the backup
        self.is_live: Callable[[], bool] = lambda: False
        self.lost_at: float | None = None  # when the operator's input stopped (monotonic)
        self.stalled_at: float | None = None  # when sound stopped arriving in a live session (check_audio_flow)
        self.make_watch: Callable[[], InputWatch] = InputWatch
        # after a rescan the outputs may have new numbers; before one, a voice that never pauses is asked to let go
        self.outputs_moved: Callable[[], Awaitable[None]] | None = None
        self.free_outputs: Callable[[], None] | None = None
        self._steady_s = MAIN_STEADY_S
        self._main_back_at: float | None = None
        self.listener: ChannelListener | None = None  # solo/monitor on headphones (step 15)

    # ---------------------------------------------------------------- control
    async def start_device(self, device_id: str, routing: AudioRoutingProfile) -> None:
        dev = self.registry.get(device_id)
        if dev is None:
            await self.stop()
            await asyncio.to_thread(self.registry.refresh, False)  # never on the event loop
            dev = self.registry.get(device_id)
        if dev is None:
            raise LookupError("The selected audio device is not connected.")
        validate_routing(routing, dev.max_input_channels)
        rate = routing.preferred_sample_rate or int(dev.default_sample_rate)
        await self.stop()
        self.device = dev
        src = DeviceSource(self.registry, dev.index, dev.device_id, dev.max_input_channels, rate)
        await self._start(src, routing)

    async def start_file(self, path: Path, realtime: bool) -> None:
        await self.stop()
        src = FileSource(path, realtime=realtime)
        routing = AudioRoutingProfile(
            name="File replay",
            mode=RoutingMode.SINGLE if src.channels == 1 else RoutingMode.STEREO_PAIR,
            selected_channels=[0] if src.channels == 1 else [0, 1],
        )
        self.device = None
        await self._start(src, routing)

    async def _start(self, src: DeviceSource | FileSource, routing: AudioRoutingProfile) -> None:
        src.start()
        self.source, self.routing = src, routing
        self.activity = ActivityTracker(src.channels)
        self.state = "running"
        self._steady_s, self._main_back_at = MAIN_STEADY_S, None
        self._task = asyncio.create_task(self._run(src, routing), name="audio-engine")
        self.bus.publish("audio.started", self.describe())

    def listen(self, channel: int | None, volume: float = 1.0) -> None:
        """Solo/monitor: hear `channel` (or, with None, what goes to recognition) on this computer's output."""
        src = self.source
        if src is None:
            raise RuntimeError("Start monitoring an input first.")
        if channel is not None and not 0 <= channel < src.channels:
            raise RoutingError(f"Channel {channel + 1} does not exist; the device exposes {src.channels}.")
        self.stop_listening()
        listener = ChannelListener(src.sample_rate, channel, volume)
        listener.start()
        self.listener = listener
        self.bus.publish("audio.listening", self.describe())

    def stop_listening(self) -> None:
        listener, self.listener = self.listener, None
        if listener:
            listener.stop()
            self.bus.publish("audio.listening", self.describe())

    async def stop(self) -> None:
        self.stop_listening()
        task, self._reconnect_task = self._reconnect_task, None
        if task:
            task.cancel()
            await asyncio.wait({task})  # it may be trying an input right now: that one is closed first
        self.main = self.lost_at = self.stalled_at = None
        if self.source:
            self.source.stop()
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        self._task, self.source = None, None
        if self.state != "idle":
            self.state = "idle"
            self.bus.publish("audio.stopped", None)

    def update_routing(self, routing: AudioRoutingProfile) -> None:
        """Live re-route without restarting capture (channel selection/gain changes)."""
        if self.source is None:
            return
        validate_routing(routing, self.source.channels)
        self.routing = routing

    def _backup_id(self, main: AudioDeviceInfo | None, routing: AudioRoutingProfile) -> str | None:
        """The backup microphone the operator chose for this input, or None. Never any other one."""
        if main is None:
            return None
        saved = self.settings.settings.audio_routing
        chosen = (saved if saved.device_id == main.device_id else routing).failover_device_id
        return chosen if chosen != main.device_id else None

    def describe(self) -> dict[str, Any]:
        src = self.source
        now = time.monotonic()
        main = self.main.device if self.main else self.device
        routing = self.main.routing if self.main else self.routing
        return {
            "state": self.state,
            "device": self.device.model_dump(mode="json") if self.device else None,
            "source": src.device_id if src else None,
            "sample_rate": getattr(src, "sample_rate", None),
            "channels": getattr(src, "channels", None),
            "routing": self.routing.model_dump(mode="json") if self.routing else None,
            "dropped_blocks": getattr(src, "dropped_blocks", 0),
            "reconnects": self.reconnects,
            # Warning "MIXER DISCONNECTED": the operator's input, for how long, and whether the backup stands in
            "main_device_name": main.name if main else None,
            "on_backup": self.main is not None,
            "backup_chosen": bool(routing and self._backup_id(main, routing)),
            "lost_for_s": None if self.lost_at is None else round(now - self.lost_at, 1),
            "stalled_for_s": None if self.stalled_at is None else round(now - self.stalled_at, 1),
            "listening": (
                None if self.listener is None else {"channel": self.listener.channel, "volume": self.listener.volume}
            ),
        }

    # ---------------------------------------------------------------- loop
    async def _run(self, src: DeviceSource | FileSource, routing: AudioRoutingProfile) -> None:
        proc = self.settings.settings.audio_processing
        resampler = (
            soxr.ResampleStream(src.sample_rate, ASR_SAMPLE_RATE, 1, dtype="float32", quality="HQ")
            if src.sample_rate != ASR_SAMPLE_RATE
            else None
        )
        hp = HighPass(proc.high_pass_hz, src.sample_rate) if proc.high_pass_hz and not proc.raw_bypass else None
        cleanup = SpeechCleanup(proc.noise_suppression and not proc.raw_bypass,
                                proc.auto_gain and not proc.raw_bypass, proc.speech_gate_dbfs)  # fmt: skip
        last_meter = 0.0
        heard = RecognitionLevel(proc.speech_gate_dbfs)
        boost = InputBoost(src.sample_rate)
        try:
            async for frame in src.frames():
                routing = self.routing or routing
                wanted_db = self.settings.settings.audio_processing.device_boost_db.get(src.device_id, 0.0)
                data = boost.process(frame.data, wanted_db)  # very quiet mixer; 0 = untouched
                levels = channel_levels(data, proc.speech_gate_dbfs)
                assert self.activity is not None
                self.activity.update(levels)
                mono = route_to_mono(data, routing)
                if hp:
                    mono = hp.process(mono)
                if self.listener:
                    self.listener.feed(data, mono)
                mono16 = resampler.resample_chunk(mono) if resampler else mono
                if cleanup.active:
                    mono16 = cleanup.process(mono16)
                heard.update(mono16)  # what the recognizer gets
                # A fresh resampler (after a switch of inputs) may give nothing for its first block
                for sink in list(self.sinks) if len(mono16) else []:
                    await sink(mono16)
                now = time.monotonic()
                if now - last_meter >= 0.1:
                    last_meter = now
                    routed_peak = to_dbfs(float(np.max(np.abs(mono)))) if len(mono) else -120.0
                    self.last_levels = AudioLevelMeasurement(
                        device_id=src.device_id,
                        sample_rate=src.sample_rate,
                        channels=levels,
                        routed_peak_dbfs=round(routed_peak, 1),
                        speech_detected=heard.speech,
                        too_quiet=heard.too_quiet,
                        dropped_blocks=src.dropped_blocks,
                    )
                    self.bus.publish("audio.levels", self.last_levels)
            if resampler:
                tail = resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True)
                for sink in list(self.sinks):
                    await sink(tail)
            self.state = "idle"
            self.source = None
            self.bus.publish("audio.ended", None)
            if self.on_end:
                await self.on_end()
        except DeviceLostError as exc:
            src.stop()
            self._input_lost(str(exc), routing, src.watchdog_s if isinstance(src, DeviceSource) else 0.0)

    def _input_lost(self, why: str, routing: AudioRoutingProfile, silent_s: float) -> None:
        if self.main is not None:  # the backup stopped as well: back to waiting for the operator's input
            self.device, routing, self.main = self.main.device, self._main_routing(self.main), None
            self.routing = routing
            self.stop_listening()
            self.activity = ActivityTracker(self.device.max_input_channels)
        now = time.monotonic()
        if self.lost_at is None:
            self.lost_at = now - silent_s
            if self._main_back_at is not None and now - self._main_back_at < MAIN_SETTLED_S:
                self._steady_s = min(self._steady_s * 2, MAIN_STEADY_MAX_S)  # it keeps dropping: no to and fro
            else:
                self._steady_s = MAIN_STEADY_S
        self.state = "device_lost"
        self.bus.publish("error", PipelineError(stage="audio_capture", message=why))
        self.bus.publish("audio.device_lost", self.describe())
        old = self._reconnect_task
        if old is not None and old is not asyncio.current_task():
            old.cancel()  # was looking for the main input while the backup ran
        self._reconnect_task = asyncio.create_task(self._reconnect(routing))

    async def _reconnect(self, routing: AudioRoutingProfile) -> None:
        """Wait for the same device to return. During a live session the backup microphone the operator chose (if any)
        is used meanwhile. Never switches to an unapproved device."""
        wait = RECONNECT_S
        if self.is_live() and self._backup_id(self.device, routing) and self.lost_at is not None:
            wait = max(0.0, self.lost_at + BACKUP_AFTER_S - time.monotonic())
        while self.state == "device_lost":
            await asyncio.sleep(wait)
            wait = RECONNECT_S
            fresh = await asyncio.to_thread(self.registry.refresh, False) is not None
            backup = self._backup_id(self.device, routing) if self.is_live() else None
            if backup and await self._use_backup(backup, routing, fresh):
                return
            dev = self.registry.get(self.device.device_id) if self.device else None
            if dev is None:
                continue
            try:
                validate_routing(routing, dev.max_input_channels)
            except ValueError as exc:
                self.bus.publish("error", PipelineError(stage="audio_capture", message=f"{dev.name}: {exc}"))
                continue
            self.device = dev
            try:
                src = self._open(dev, routing)
            except Exception as exc:  # noqa: BLE001 - device may still be initializing
                log.info("Reconnect attempt failed: %s", exc)
                continue
            if backup:
                await self._outputs_moved()
            self.reconnects += 1
            self.lost_at, self._main_back_at = None, time.monotonic()
            self.source, self.state = src, "running"
            self._task = asyncio.create_task(self._run(src, routing))
            self.bus.publish("audio.reconnected", self.describe())
            return

    # ---------------------------------------------------------------- backup microphone
    def _open(self, dev: AudioDeviceInfo, routing: AudioRoutingProfile) -> DeviceSource:
        src = DeviceSource(self.registry, dev.index, dev.device_id, dev.max_input_channels,
                           routing.preferred_sample_rate or int(dev.default_sample_rate))  # fmt: skip
        src.start()
        return src

    async def _open_checked(
        self, device_id: str, routing: AudioRoutingProfile | None, seconds: float, fresh: bool
    ) -> tuple[AudioDeviceInfo, AudioRoutingProfile, DeviceSource] | None:
        """Open this input and keep it only if sound really arrives from it for `seconds`. routing None: the channels
        remembered for it (or all of a 1-2 channel input, or channel 1)."""
        dev = self.registry.get(device_id)
        if dev is None:
            return None
        if not fresh and dev.host_api == "MME":
            return None  # Windows MME renumbers inputs when one is unplugged: an old number may be another microphone
        r = routing or first_routing(dev, self.settings.settings.audio_auto.remembered)[0]
        try:
            validate_routing(r, dev.max_input_channels)
            src = self._open(dev, r)
        except Exception as exc:  # noqa: BLE001 - not there, or still starting
            log.info("%s did not open: %s", dev.name, exc)
            return None
        ok = False
        try:
            current = self.registry.get(device_id)
            if current is not None and current.index == src.device_index:  # no rescan renumbered it meanwhile
                ok = await self._delivers(src, seconds)
        finally:
            if not ok:
                src.stop()
        return (dev, r, src) if ok else None

    @staticmethod
    async def _delivers(src: DeviceSource, seconds: float) -> bool:
        got, limit = 0, time.monotonic() + seconds + 1.5
        try:
            async for frame in src.frames():
                got += len(frame.data)
                if got >= seconds * src.sample_rate:
                    return True
                if time.monotonic() > limit:
                    return False
        except DeviceLostError:
            pass
        return False

    def _adopt(self, dev: AudioDeviceInfo, routing: AudioRoutingProfile, src: DeviceSource) -> None:
        """Feed the same sinks from another input: the session, its clock and its recognizers go on as they are."""
        self.stop_listening()  # solo was set up for the other input's channels and sample rate
        self.device, self.routing, self.source, self.state = dev, routing, src, "running"
        self.activity = ActivityTracker(src.channels)
        self._task = asyncio.create_task(self._run(src, routing), name="audio-engine")

    async def _use_backup(self, device_id: str, routing: AudioRoutingProfile, fresh: bool) -> bool:
        main = self.device
        assert main is not None
        opened = await self._open_checked(device_id, None, BACKUP_CHECK_S, fresh)
        if opened is None:
            return False
        dev, backup_routing, src = opened
        self.main = MainInput(main, routing, self.settings.settings.audio_routing)
        self._adopt(dev, backup_routing.model_copy(update={"failover_device_id": None}), src)
        log.warning("%s is lost: using the backup microphone %s", main.name, dev.name)
        self.bus.publish("audio.failover", self.describe())
        self._reconnect_task = asyncio.create_task(self._watch_main(self.main), name="main-input-watch")
        await self._outputs_moved()
        return True

    def _main_routing(self, main: MainInput) -> AudioRoutingProfile:
        """The main input's channels; if the operator saved others for it meanwhile, those."""
        now = self.settings.settings.audio_routing
        if now != main.saved and now.device_id == main.device.device_id:
            try:
                validate_routing(now, main.device.max_input_channels)
                return now
            except ValueError:
                log.warning("The newly saved channels do not fit %s", main.device.name)
        return main.routing

    async def _watch_main(self, main: MainInput) -> None:
        """While the backup is in use: go back to the main input once it is there and steady."""
        watch = self.make_watch()
        seen: float | None = None
        retry_at, wait = 0.0, MAIN_RETRY_S
        try:
            while self.main is main:
                await asyncio.sleep(MAIN_POLL_S)
                here = await watch.has(main.device.host_api, main.device.name)
                now = time.monotonic()
                if here is False:
                    seen, retry_at, wait = None, 0.0, MAIN_RETRY_S
                    continue
                if here is None:  # cannot tell (ASIO): try, but seldom, as a try may interrupt the backup briefly
                    wait = MAIN_RETRY_MAX_S
                seen = now if seen is None else seen
                if now - seen < self._steady_s or now < retry_at:
                    continue
                if await self._return_to_main(main):
                    return
                retry_at = time.monotonic() + wait
                wait = min(wait * 2, MAIN_RETRY_MAX_S)
        finally:
            await watch.close()

    async def _return_to_main(self, main: MainInput) -> bool:
        did = main.device.device_id
        # First next to the running backup, so nothing is missed; if PortAudio does not know it yet, rescan and again
        opened = await self._open_checked(did, self._main_routing(main), MAIN_CHECK_S, fresh=False)
        if opened is None:
            if not await self._rescan_on_backup():
                return False
            opened = await self._open_checked(did, self._main_routing(main), MAIN_CHECK_S, fresh=True)
        if opened is None:
            return False
        dev, routing, src = opened
        try:
            await self._end_run()
        except BaseException:
            src.stop()
            raise
        self.main = self.lost_at = None
        self._main_back_at = time.monotonic()
        self.reconnects += 1
        self._adopt(dev, routing, src)
        log.warning("%s is back and steady: using it again", dev.name)
        self.bus.publish("audio.reconnected", self.describe())
        return True

    async def _end_run(self) -> None:
        """End the current input's loop and close it, without ending the session."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.wait({task})
        if self.source is not None:
            self.source.stop()

    async def _rescan_on_backup(self) -> bool:
        """PortAudio sees a re-plugged input only after a rescan, and that needs every stream closed: the backup is
        closed for the moment it takes (well under a second), between two sentences of the voice."""
        limit, asked = time.monotonic() + RESCAN_WAIT_S, False
        try:
            while PORTAUDIO.outputs_open > 0:
                if time.monotonic() > limit:
                    if asked or self.free_outputs is None:
                        return False
                    self.free_outputs()
                    asked, limit = True, time.monotonic() + 1.0
                await asyncio.sleep(0.02)
            dev, routing = self.device, self.routing
            assert dev is not None and routing is not None
            await self._end_run()
            done = await asyncio.to_thread(self.registry.refresh, False) is not None
            again = self.registry.get(dev.device_id)
            try:
                if again is None:
                    raise LookupError("it is no longer connected")
                src = self._open(again, routing)
            except Exception as exc:  # noqa: BLE001 - whatever the reason, wait for either input again
                self._input_lost(f"The backup microphone {dev.name} did not open again: {exc}", routing, 0.0)
                return False
            self.device, self.source = again, src
            self._task = asyncio.create_task(self._run(src, routing), name="audio-engine")
            return done
        finally:
            await self._outputs_moved()

    async def _outputs_moved(self) -> None:
        if self.outputs_moved is not None:
            try:
                await self.outputs_moved()
            except Exception:
                log.exception("Could not find the voice outputs again")


class DeviceMonitor:
    """Polls for hot-plugged devices while no stream is open (PortAudio limitation)."""

    def __init__(self, registry: DeviceRegistry, bus: EventBus, interval_s: float = 3.0, auto: Any = None) -> None:
        self.registry, self.bus, self.interval_s, self.auto = registry, bus, interval_s, auto

    async def run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            try:
                await self.step()
            except Exception:
                log.exception("Device check failed")

    async def step(self) -> None:
        auto = self.auto
        if auto is not None and auto.enabled and not auto.is_live() and getattr(auto.engine, "main", None) is not None:
            await auto.tick()  # the session ended on the backup microphone: choose the input as without a session
            return
        events = await asyncio.to_thread(self.registry.refresh, False)
        reopen = None
        if events is None and auto is not None and auto.enabled and not auto.is_live():
            # an input is open: a separate process watches for plugged-in devices (PortAudio limitation)
            names = await auto.watch_names()
            # the watcher never loads ASIO, so ASIO devices are not compared
            known = {(d.host_api, d.name) for d in self.registry.devices() if d.host_api != ASIO_HOST}
            new = {n for n in (names or set()) - known if not ignorable_name(n[1])}
            gone = {n for n in known - names if not ignorable_name(n[1])} if names is not None else set()
            if new or gone:
                reopen = (auto.engine.device, auto.engine.routing)
                await auto.engine.stop()  # only while not live; reopened at once (new choice or the same input)
                events = await asyncio.to_thread(self.registry.refresh, False)
        elif auto is not None and auto.is_live():
            await auto.close()
        for ev in events or []:
            self.bus.publish(f"audio.device_{ev.kind}", ev)
        if auto is not None:
            if events:
                await auto.on_events(events, was_using=reopen[0] if reopen else None)
            dev, routing = reopen or (None, None)
            if (
                dev is not None
                and routing is not None
                and auto.engine.state == "idle"
                and self.registry.get(dev.device_id)
            ):
                await auto.engine.start_device(dev.device_id, routing)  # nothing better appeared: same input again
            await auto.tick()


class SessionManager:
    def __init__(
        self,
        engine: AudioEngine,
        store: SessionStore,
        settings: SettingsStore,
        bus: EventBus,
        hardware: HardwareProfile,
    ) -> None:
        self.engine, self.store, self.settings, self.bus, self.hw = engine, store, settings, bus, hardware
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")  # one model, one thread
        self._providers: dict[tuple[str, str, str], Any] = {}  # (provider, model, language)
        self.session: dict[str, Any] | None = None
        engine.is_live = lambda: self.session is not None  # the backup microphone is for live sessions only
        engine.outputs_moved, engine.free_outputs = self._outputs_moved, self._free_outputs
        self.transcriber: StreamingTranscriber | None = None
        self._cloud_seq = 0  # paid AI only: numbering of the paid AI's transcript pieces (the session's record)
        self._asr_task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._recorder: wave.Wave_write | None = None
        self._stopping = False
        self._translators: dict[str, Any] = {}
        self.grouper: ThoughtGrouper | AdaptiveGrouper | None = None
        self.translation: TranslationService | None = None
        self.translation_state = "off"  # off | loading | ready | error
        self._last_translation: dict[str, Any] = {}  # stats of the last finished session, kept for the UI
        self.speech: SpeechService | None = None
        self.speech_state = "off"  # off | loading | ready | error
        self.speech_error: str | None = None
        self._speech_key: tuple[str, str | None, int | None] | None = None
        self._speech_lang: str | None = None  # language of self.speech's voice ("en" | "ru")
        # The previous direction's voice, finishing the sentences it already had (owner 2026-11-18: switching
        # direction lost the last English sentences and had the English voice read Russian)
        self.retiring: SpeechService | None = None
        self._retire_task: asyncio.Task[None] | None = None
        # Off at every Start session (owner 2026-11-18): the computer stays silent unless the operator asks
        self.listen_here = False
        self.route_outputs: Callable[[int | None], OutputRoute] = route_outputs  # tests: no real devices
        self.output_route = OutputRoute()
        self._voice_system: str | None = None  # the sound system output the voice was started on
        self._speech_lock = asyncio.Lock()
        self.make_player: Callable[[int | None], Player] = SoundDevicePlayer  # tests use a silent ClockPlayer
        self._preview: SpeechEngine | None = None
        self._preview_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-preview")
        # Phones follow the same timeline as the church voice (step 10).
        self.listeners = ListenerHub(lambda: self.settings.settings.listener.show_english)
        # Mute all (owner 2026-12-06, songs): one switch for this computer, the sound system and phones; it can be
        # turned on before Start session and carries into the session's voice
        self.mute_all = False
        self._song_finish: asyncio.Task[None] | None = None  # a song began: finishing the last words, then mute
        self.auto_muted = False  # Mute all was turned on by a song (song_auto_mute), not by the operator
        self._flow: dict[str, Any] | None = None  # sound-flow watch (check_audio_flow)
        self._song: SongWatch | None = None  # song hint (suggest only)
        self.silenced = False  # Stop session pressed: voice and phones silent while the session finishes saving
        self.listeners.muted = lambda: self.mute_all or self.silenced
        # Expressive speech (step 13): the pastor's delivery per English sentence, measured in its own thread.
        self.prosody_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prosody")
        self.ring = AudioRing()
        self.baseline = Baseline()
        self.prosody: dict[str, asyncio.Future[Features | None]] = {}
        self._seg_times: dict[str, tuple[float, float]] = {}
        # Paid option A (owner 2026-11-19): OpenAI live voice, with this local AI as hot standby (paid/bridge.py)
        self.paid = PaidBridge(self)

    def resolve_asr(self) -> tuple[str, str]:
        s = self.settings.settings.asr
        default_provider, default_model = default_asr(self.hw, self.settings.settings.performance.profile)
        provider = default_provider if s.provider == "auto" else str(s.provider)
        model = default_model if s.model == "auto" else s.model
        return provider, model

    async def get_provider(self, provider: str, model: str) -> Any:
        language = directions.get(self.settings.settings.languages.direction).source
        key = (provider, model, language)
        if key not in self._providers:
            p = build_provider(provider, model, language)
            self.bus.publish("asr.loading", {"provider": provider, "model": model})
            await asyncio.get_running_loop().run_in_executor(self.executor, p.load)
            self._providers[key] = p
            self.bus.publish("asr.ready", {"provider": provider, "model": model})
        return self._providers[key]

    async def test_recognition(self, seconds: float = 8.0) -> dict[str, Any]:
        """Mixer wizard (step 15, A11 steps 9-10): record a few seconds of what goes to recognition, transcribe it
        with the session's model and language, and check it is in the expected language. Not during a service."""
        if self.session:
            raise RuntimeError("A live session is running.")
        if self.engine.state != "running":
            raise RuntimeError("Start monitoring an input first.")
        need = int(seconds * ASR_SAMPLE_RATE)
        got: list[np.ndarray] = []
        done = asyncio.Event()

        async def sink(x: np.ndarray) -> None:
            got.append(x.copy())
            if sum(len(c) for c in got) >= need:
                done.set()

        self.engine.sinks.append(sink)
        try:
            await asyncio.wait_for(done.wait(), timeout=seconds + 5)
        except TimeoutError as exc:
            raise RuntimeError("The input stopped sending audio.") from exc
        finally:
            if sink in self.engine.sinks:
                self.engine.sinks.remove(sink)
        audio = np.concatenate(got)[:need].astype(np.float32)
        language = directions.get(self.settings.settings.languages.direction).source
        provider_name, model = self.resolve_asr()
        provider = await self.get_provider(provider_name, model)
        peak = to_dbfs(float(np.max(np.abs(audio)))) if len(audio) else SILENCE_DBFS
        gate = self.settings.settings.audio_processing.speech_gate_dbfs
        blocks = audio[: len(audio) // 800 * 800].reshape(-1, 800)
        speech_share = float(np.mean(20 * np.log10(np.sqrt(np.mean(blocks**2, axis=1)) + 1e-9) > gate))
        words = await asyncio.get_running_loop().run_in_executor(self.executor, provider.transcribe, audio, None)
        text = " ".join(w.text.strip() for w in words).strip()
        letters = [c for c in text if c.isalpha()]
        cyrillic = sum("\u0400" <= c <= "\u04ff" for c in letters) / len(letters) if letters else 0.0
        in_language = bool(letters) and (cyrillic > 0.8 if language == "ru" else cyrillic < 0.2)
        return {
            "seconds": seconds, "language": language, "model": model, "text": text, "words": len(words),
            "in_expected_language": in_language, "peak_dbfs": round(peak, 1),
            "speech_share": round(speech_share, 2), "clipping": bool(peak >= -0.1),
        }  # fmt: skip

    def resolve_translation_model(self) -> str:
        m = self.settings.settings.translation.model
        return default_translation_model(self.hw, self.settings.settings.performance.profile) if m == "auto" else m

    async def get_translator(self, model: str) -> Any:
        if model not in self._translators:
            tr = build_translator(
                model,
                has_nvidia=any(g.backend == "cuda" for g in self.hw.gpus),
                timeout_s=self.settings.settings.translation.timeout_s,
            )
            self.translation_state = "loading"
            self.bus.publish("translation.loading", {"model": model})
            try:
                await tr.start()
            except Exception:
                self.translation_state = "error"
                raise
            self._translators[model] = tr
        self.translation_state = "ready"
        self.bus.publish("translation.ready", {"model": model})
        return self._translators[model]

    def _audio_now(self) -> float:
        if self.transcriber:
            return self.transcriber.received_s
        return self.ring.total / ASR_SAMPLE_RATE  # paid AI only (backup off): no local recognizer keeps the time

    def _analyze(self, seg: FinalTranscriptSegment) -> None:
        """Measure how the pastor said this sentence (only while an expressive style is chosen)."""
        self._seg_times[seg.segment_id] = (seg.start_s, seg.end_s)
        cfg = self.settings.settings.speech
        if not cfg.enabled or cfg.style == "natural" or not seg.words:
            return
        audio = self.ring.slice(max(0.0, seg.start_s - 0.05), seg.end_s + 0.05)
        if audio is None:
            return
        words = [(w.text, w.start_s, w.end_s) for w in seg.words]
        start = max(0.0, seg.start_s - 0.05)

        def work() -> Features | None:
            try:
                return self.baseline.apply(analyze(audio, start, words, seg.segment_id))
            except Exception:
                log.exception("Prosody analysis failed")
                return None

        self.prosody[seg.segment_id] = asyncio.get_running_loop().run_in_executor(self.prosody_thread, work)

    async def _plan_en(self, t: ThoughtTranslation, text: str, behind: bool) -> SpeechPlan:
        """Russian → English (RE9): the English voice follows the Russian pastor's delivery (planner_en.py)."""
        feats: list[Features | None] = []
        for sid in t.source_segment_ids:
            fut = self.prosody.get(sid)
            try:
                feats.append(await asyncio.wait_for(asyncio.shield(fut), 1.0) if fut else None)
            except TimeoutError:
                feats.append(None)
        times = [self._seg_times.get(s) for s in t.source_segment_ids]
        gaps = [b[0] - a[1] for a, b in itertools.pairwise(times) if a and b]
        return plan_speech_en(self.settings.settings.speech.style, text, feats, gaps, behind, active_glossary_ru_en())

    async def _plan(self, t: ThoughtTranslation, text: str, behind: bool) -> SpeechPlan:
        feats: list[Features | None] = []
        for sid in t.source_segment_ids:
            fut = self.prosody.get(sid)
            try:
                feats.append(await asyncio.wait_for(asyncio.shield(fut), 1.0) if fut else None)
            except TimeoutError:
                feats.append(None)
        times = [self._seg_times.get(s) for s in t.source_segment_ids]
        gaps = [b[0] - a[1] for a, b in itertools.pairwise(times) if a and b]
        style = self.settings.settings.speech.style
        return plan_speech(style, text, feats, gaps, behind, active_glossary())

    def _voice_waiting(self) -> bool:
        sp = self.speech
        return bool(sp and self.settings.settings.speech.enabled and not sp.paused and sp.queued > 0)

    def _english_voice(self) -> bool:
        """Russian → English speaks English (step RE6); English → Russian keeps its Russian voice unchanged."""
        return self.settings.settings.languages.direction == "ru-en"

    def current_voice(self) -> Voice:
        cfg = self.settings.settings.speech
        return resolve_voice_en(cfg.english_voice) if self._english_voice() else resolve_voice(cfg.voice)

    async def ensure_speech(self) -> SpeechService | None:
        """Start (or switch) the voice to match settings. Errors are reported, never fatal. One at a time: a
        direction switch starts the voice in the background (RE6) while the operator may change voice settings."""
        async with self._speech_lock:
            return await self._ensure_speech()

    async def _ensure_speech(self) -> SpeechService | None:
        cfg = self.settings.settings.speech
        if not cfg.enabled:
            await self.close_speech()
            return None
        voice = self.current_voice()
        device = self.engine.registry.output(cfg.output_device_id) if cfg.output_device_id else None
        key = (voice.id, cfg.output_device_id, device.index if device else None)  # a rescan may renumber the outputs
        if self.speech and self._speech_key == key:
            self.speech.s = cfg
            return self.speech
        if self.speech and self._speech_lang is not None and self._speech_lang != voice.language:
            # Direction switch: the old voice finishes ITS sentences in its own language; the new one waits for it
            old, self.speech, self._speech_key = self.speech, None, None
            carry = []
            self._retire(old)
        else:
            carry = list(self.speech.order) if self.speech else []
            await self.close_speech()
        if cfg.output_device_id and device is None:
            self.speech_state, self.speech_error = "error", "The chosen speaker/output is not connected."
            self.bus.publish("speech.state", self.speech_status())
            return None
        try:  # sound system vs this computer's own speakers (silent unless "Hear on this computer")
            route = await asyncio.to_thread(self.route_outputs, device.index if device else None)
        except Exception:
            log.warning("Could not list the outputs", exc_info=True)
            route = OutputRoute(device.index, device.name) if device else OutputRoute()
        self.output_route, self._voice_system = route, route.system_name
        player = RoutedPlayer(self.make_player, route.system_index, route.computer_index, lambda: self.listen_here)
        if voice.language == "en":
            # English voice (RE6); expressive styles follow the Russian pastor's delivery (RE9)
            backup = fallback_for_en(voice)
            svc = SpeechService(build_engine_en(voice), cfg, self._on_speech, player, self._audio_now,
                                fallback=build_engine_en(backup) if backup else None, planner=self._plan_en,
                                normalize=normalize_en,
                                target_name="English", source_name="Russian", rate_setting="english_rate",
                                trim_silence=True)  # fmt: skip
        else:
            backup = fallback_for(voice)
            svc = SpeechService(build_engine(voice), cfg, self._on_speech, player, self._audio_now,
                                fallback=build_engine(backup) if backup else None, planner=self._plan)  # fmt: skip
        self.speech_state, self.speech_error = "loading", None
        self.bus.publish("speech.state", self.speech_status())
        try:
            await svc.start()
        except Exception as exc:
            log.exception("Voice failed to start")
            await svc.close()
            self.speech_state, self.speech_error = "error", str(exc)[:300]
            self.bus.publish("speech.state", self.speech_status())
            return None
        svc.set_muted(self.mute_all)
        self.speech, self._speech_key, self.speech_state = svc, key, "ready"
        self._speech_lang = voice.language
        if self.retiring is not None:
            svc.gate.clear()  # opened by _retire when the previous voice is done
        for item in carry:  # a voice change mid-service keeps everything not yet spoken
            item.seg.voice_id = voice.id
            item.ready.clear()
            svc.items[item.seg.thought_id] = item
            svc.order.append(item)
        svc._wake.set()  # noqa: SLF001
        self.bus.publish("speech.state", self.speech_status())
        return svc

    def _free_outputs(self) -> None:
        """OpenAI's live voice (Instant) keeps its output open all the time: let go of it for the rescan that brings
        the main input back (_outputs_moved gives it back). The local voice closes its output after each sentence."""
        player = self.speech.player if self.speech else None
        instant = self.paid.voice is not None and self.settings.settings.paid_ai.engine != "cloud_chain"
        if isinstance(player, RoutedPlayer) and instant:
            player.system = player.computer = None

    async def _outputs_moved(self) -> None:
        """Inputs were rescanned during a live session: the outputs may have new numbers. Same outputs as before, by
        name; an output that is gone (the mixer's own) is silent until it is back. Phones are not affected."""
        svc = self.speech
        player = svc.player if svc else None
        if svc is None or not isinstance(player, RoutedPlayer):
            return
        chosen = self.settings.settings.speech.output_device_id
        device = self.engine.registry.output(chosen) if chosen else None
        route = await asyncio.to_thread(self.route_outputs, device.index if device else None)
        wanted = self._voice_system
        if chosen and device is None:
            route = OutputRoute(None, None, route.computer_index, route.computer_name)
        elif not chosen and route.system_name != wanted:  # the system default moved: never to another loudspeaker
            index = next((o.index for o in self.engine.registry.outputs() if o.name == wanted), None)
            name = wanted if index is not None else None
            route = OutputRoute(index, name, route.computer_index, route.computer_name)
        self.output_route = route
        player.system, player.computer = route.system_index, route.computer_index
        if self.speech is svc and self._speech_key is not None:
            self._speech_key = (self._speech_key[0], chosen, device.index if device else None)

    async def preview(self, voice_id: str, text: str) -> bytes:
        """Sample audio for the Voice screen. Reuses the live voice when it is the same one."""
        english = voice_id in BY_ID_EN
        voice = BY_ID_EN[voice_id] if english else resolve_voice(voice_id)
        prepare = normalize_en if english else normalize_for_speech
        sp = self.settings.settings.speech
        rate = sp.english_rate if english else sp.rate
        loop = asyncio.get_running_loop()
        if self.speech and self.speech.engine.voice_id == voice.id:
            svc = self.speech
            spoken = prepare(text)
            audio, sr = await loop.run_in_executor(svc.voice_thread, svc.engine.synthesize, spoken,
                                                   rate)  # fmt: skip
            return wav_bytes(audio, sr)
        if self._preview is None or self._preview.voice_id != voice.id:
            old, self._preview = self._preview, None
            close = getattr(old, "close", None)
            if close:
                close()
            eng = build_engine_en(voice) if english else build_engine(voice)
            await loop.run_in_executor(self._preview_thread, eng.load)
            self._preview = eng
        eng = self._preview
        audio, sr = await loop.run_in_executor(self._preview_thread, eng.synthesize, prepare(text),
                                               rate)  # fmt: skip
        return wav_bytes(audio, sr)

    def _retire(self, old: SpeechService) -> None:
        if self.retiring is not None:  # switched twice quickly: the older one stops now
            prev, self.retiring = self.retiring, None
            asyncio.get_running_loop().create_task(self._close_service(prev))
        self.retiring = old

        async def finish() -> None:
            try:
                await old.idle(timeout_s=RETIRE_MAX_S)
            finally:
                if self.retiring is old:
                    self.retiring = None
                await self._close_service(old)
                if self.speech is not None:
                    self.speech.gate.set()
                self.bus.publish("speech.state", self.speech_status())

        self._retire_task = asyncio.get_running_loop().create_task(finish(), name="tts-retire")

    async def _close_service(self, svc: SpeechService) -> None:
        await svc.close()
        close = getattr(svc.engine, "close", None)
        if close:
            close()

    async def close_speech(self) -> None:
        if self.speech:
            await self.speech.close()
            close = getattr(self.speech.engine, "close", None)
            if close:
                close()
        self.speech, self._speech_key = None, None
        if self.speech_state != "error":
            self.speech_state = "off"

    def set_mute_all(self, on: bool, auto: bool = False) -> None:
        self._end_song_finish()
        self.mute_all, self.auto_muted = on, on and auto
        if self.speech:
            self.speech.set_muted(on)
        if not on:
            self.listeners.unmuted()

    def set_listen_here(self, on: bool) -> None:
        """The operator's "Hear on this computer" button."""
        self.listen_here = on
        player = self.speech.player if self.speech else None
        if not on and isinstance(player, RoutedPlayer):
            player.silence_computer()

    def speech_status(self) -> dict[str, Any]:
        cfg = self.settings.settings.speech
        r = self.output_route
        base = {"state": self.speech_state if cfg.enabled else "off", "error": self.speech_error,
                "enabled": cfg.enabled, "listen_here": self.listen_here, "output_name": r.system_name,
                "computer_name": r.computer_name, "auto_muted": self.auto_muted,
                "muted_by_hand": self.mute_all and not self.auto_muted}  # fmt: skip
        if self.speech:
            st = {**base, **self.speech.status()}
        else:
            st = {**base, "voice": self.current_voice().id, "paused": False, "muted": self.mute_all, "queued": 0,
                  "spoken": 0, "not_spoken": 0, "lag_s": None, "current": None}  # fmt: skip
        overlay = self.paid.speech_overlay()  # option A speaking: its phrase and its delay, not the silent local voice
        return {**st, **overlay} if overlay else st

    async def _on_speech(self, seg: SpeechSegment) -> None:
        if self.settings.settings.recording.save_transcripts and seg.status.value in (
            "spoken",
            "not_spoken",
            "interrupted",
        ):
            self.store.upsert_speech(seg)
        self.bus.publish("speech.segment", seg)
        svc = next((x for x in (self.speech, self.retiring) if x and seg.thought_id in x.items), None)
        item = svc.items.get(seg.thought_id) if svc else None
        audio = item.audio if item and seg.status.value == "playing" else None
        await self.listeners.speech(seg, audio, item.sample_rate if item else 0)

    async def translation_updated(self, t: ThoughtTranslation) -> None:
        """Operator corrected a translation: the voice uses the correction if not yet spoken."""
        if self.session and t.session_id == self.session["session_id"]:  # both directions (RE6/RE7)
            self.listeners.translation(t)
            if self.speech:
                await self.speech.submit(t)

    async def shutdown(self) -> None:
        await self.close_speech()
        close = getattr(self._preview, "close", None)
        if close:
            close()
        for tr in self._translators.values():
            await tr.stop()
        self._translators.clear()

    def status(self) -> dict[str, Any]:
        t = self.transcriber
        ts = self.translation
        direction = directions.get(self.settings.settings.languages.direction)
        enabled = self.settings.settings.translation.enabled and direction.built("translation")
        if ts:
            tr_status = {"model": ts.translator.model, "backlog": ts.backlog, "completed": ts.completed,
                         "failed": ts.failed, "last_latency_ms": ts.last_latency_ms, "live": True,
                         "mode": ts.s.verification_mode, "reviewed": ts.reviewed, "retried": ts.retried,
                         "fixed": ts.fixed, "attention": ts.attention,
                         "review_skipped": ts.review_skipped}  # fmt: skip
        else:
            tr_status = {"model": self.resolve_translation_model(), "backlog": 0, "completed": 0, "failed": 0,
                         "last_latency_ms": None, **self._last_translation, "live": False}  # fmt: skip
        return {
            "translation": {"state": self.translation_state if enabled else "off", **tr_status},
            "speech": self.speech_status(),
            "session": self.session,
            "paid": self.paid.status(),
            "asr": {
                "stats": vars(t.stats) if t else None,
                "received_s": round(t.received_s, 2) if t else 0,
                "provisional": [w.text for w in t.stab.provisional] if t else [],
            },
        }

    async def start(self, name: str, source: str, file_path: str | None = None, realtime: bool = True) -> dict:
        if self.session:
            raise RuntimeError("A session is already running.")
        provider_name, model = self.resolve_asr()
        tcfg = self.settings.settings.translation
        direction = directions.get(self.settings.settings.languages.direction)
        # Paid AI only (owner 2026-11-20: "Free local AI as backup" off): nothing local is loaded or used.
        paid_only = self.paid.paid_only()
        backup_missing: str | None = None  # paid AI wanted, local backup could not load: paid AI runs alone
        provider: Any = None
        translator: Any = None
        if paid_only:
            why = self.paid.why_not_paid_only(direction.id, realtime)
            if why:
                raise RuntimeError(why)
            b = self.settings.settings.paid_ai.engine == "cloud_chain"
            provider_name, model = "openai", ("gpt-live-transcribe" if b else "gpt-live")
        # Only parts built for this direction run: Russian speech is never sent to the English → Russian translator.
        elif tcfg.enabled and direction.built("translation"):
            try:
                provider, translator = await asyncio.gather(
                    self.get_provider(provider_name, model), self.get_translator(self.resolve_translation_model())
                )
            except Exception as exc:
                # Owner 2026-12-07: paid AI (Precision / Instant) is the main translation; a missing or broken local
                # backup must not stop the service. Run paid AI alone and say why, instead of refusing to start.
                if not self.paid.wanted() or self.paid.why_not_paid_only(direction.id, realtime) is not None:
                    raise
                log.warning("Local backup not ready (%s); paid AI runs alone", exc)
                backup_missing = str(exc)
                paid_only, provider, translator = True, None, None
                b = self.settings.settings.paid_ai.engine == "cloud_chain"
                provider_name, model = "openai", ("gpt-live-transcribe" if b else "gpt-live")
        else:
            provider, translator = await self.get_provider(provider_name, model), None
        sid = new_id("ses")
        cfg = self.settings.settings
        self.set_listen_here(False)  # every session starts with this computer silent
        self.silenced = False
        if self.speech:
            self.speech.start_again()
            self.speech.set_muted(self.mute_all)
        src_label = f"file:{Path(file_path).name}" if source == "file" and file_path else "device"
        self.store.create_session(sid, name, src_label, provider_name, model)
        self.session = {"session_id": sid, "name": name, "source": src_label, "started": time.time(),
                        "asr_provider": provider_name, "asr_model": model, "realtime": realtime,
                        "direction": direction.id, "source_language": direction.source,
                        "target_language": direction.target, "paid_only": paid_only}  # fmt: skip
        self.ring, self.baseline, self.prosody, self._seg_times = AudioRing(), Baseline(), {}, {}
        self._cloud_seq = 0
        if provider is not None:
            asr_cfg = cfg.asr.model_copy(update={"language": direction.source})
            self.transcriber = StreamingTranscriber(
                provider, asr_cfg, sid, cfg.audio_processing.speech_gate_dbfs,
                self._on_delta, self._on_segment, self.executor,
            )  # fmt: skip
        if paid_only:
            await self.ensure_speech()  # B speaks with this computer's voice; A plays through the same outputs
        elif translator is not None and direction.id == "ru-en":
            # Russian → English (step RE2): its own prompt and fixed sentence grouping, and the English voice (RE6).
            self.translation = RuEnTranslationService(
                translator, tcfg, self._on_translation, EnglishBible(cfg.languages.english_bible)
            )
            ru_svc = self.translation
            # Adaptive timing (RE8): Russian grammar rules; groups while the translator or the English voice is busy
            self.grouper = (RuAdaptiveGrouper(sid, tcfg, busy=lambda: ru_svc.busy or self._voice_waiting())
                            if tcfg.timing == "adaptive" else RuThoughtGrouper(sid, tcfg))  # fmt: skip
            self.translation.start()
            await self.ensure_speech()
        elif translator is not None:
            svc = TranslationService(translator, tcfg, self._on_translation)
            self.translation = svc
            # Adaptive timing: group while the translator is working OR sentences are still waiting to be spoken
            # (waiting then costs the listener nothing and the translator gets the whole thought).
            self.grouper = (AdaptiveGrouper(sid, tcfg, busy=lambda: svc.busy or self._voice_waiting())
                            if tcfg.timing == "adaptive" else ThoughtGrouper(sid, tcfg))  # fmt: skip
            self.translation.start()
            await self.ensure_speech()
        self.paid.reset()
        if paid_only:
            self.paid.note = "Paid AI only: the free local AI is off (Settings → Paid AI)."
            if backup_missing:
                self.paid.note = (f"Paid AI only: the free local backup is not ready ({backup_missing}). "
                                  "If the internet drops, nothing translates until it is back.")  # fmt: skip
                self._problem("translation", f"Free local backup not ready, paid AI runs alone: {backup_missing}")
            self.paid.start(sid)
        elif self.paid.wanted():
            why = self.paid.can_start(direction.id, realtime, self.translation is not None)
            self.paid.note = why
            if why is None:
                self.paid.start(sid)
        if cfg.recording.record_source_audio:
            d = data_dir() / "recordings"
            d.mkdir(exist_ok=True)
            self._recorder = wave.open(str(d / f"{sid}.wav"), "wb")  # noqa: SIM115 - lives for the session; closed in _teardown
            self._recorder.setnchannels(1)
            self._recorder.setsampwidth(2)
            self._recorder.setframerate(ASR_SAMPLE_RATE)
        inline = source == "file" and not realtime
        self.engine.sinks = [self._sink_inline if inline else self._sink]
        if source != "file" and cfg.audio_processing.song_hint:
            self._start_song_hint()
        self.engine.on_end = self._on_audio_end
        if not inline and self.transcriber is not None:
            self._asr_task = asyncio.create_task(self._asr_loop(), name="asr-loop")
        try:
            if source == "file":
                if not file_path or not Path(file_path).is_file():
                    raise FileNotFoundError("Recording not found.")
                await self.engine.start_file(Path(file_path), realtime)
            else:
                r = cfg.audio_routing
                if not r.device_id:
                    raise LookupError("No input device configured. Choose one in Audio Studio.")
                running_same = self.engine.state == "running" and self.engine.device and \
                    self.engine.device.device_id == r.device_id  # fmt: skip
                if not running_same:
                    await self.engine.start_device(r.device_id, r)
        except Exception:
            await self._teardown("failed")
            raise
        self.listeners.session_started(sid, name, direction.target)
        self.bus.publish("session.started", self.session)
        return self.session

    async def _sink(self, mono16: np.ndarray) -> None:
        self.paid.feed(mono16)
        if self.transcriber is not None:  # None: paid AI only
            self.transcriber.feed(mono16)
        self.ring.append(mono16)
        self._record(mono16)
        self._wake.set()

    async def _sink_inline(self, mono16: np.ndarray) -> None:
        assert self.transcriber
        self.transcriber.feed(mono16)
        self.ring.append(mono16)
        self._record(mono16)
        while self.transcriber.due():
            await self.transcriber.step()
            await self._tick()

    def _record(self, mono16: np.ndarray) -> None:
        if self._recorder:
            self._recorder.writeframes((np.clip(mono16, -1, 1) * 32767).astype("<i2").tobytes())

    async def _asr_loop(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            t = self.transcriber
            if t is None:
                return
            try:
                if t.due():
                    await t.step()
                    await self._tick()
            except Exception as exc:
                log.exception("ASR pass failed")
                err = PipelineError(session_id=t.session_id, stage="asr", message=str(exc))
                self.store.add_error(err)
                self.bus.publish("error", err)

    async def _tick(self) -> None:
        if self.grouper and self.translation and self.transcriber:
            speech_pending = bool(self.transcriber.stab.provisional or self.transcriber.segmenter.current)
            for thought in self.grouper.tick(self.transcriber.received_s, speech_pending):
                await self.translation.submit(thought)

    async def _on_translation(self, t: ThoughtTranslation) -> None:
        if self.paid.covers(t):  # OpenAI's voice is speaking this: kept (saved), not spoken or shown
            if self.settings.settings.recording.save_transcripts:
                self.store.upsert_translation(t)
            return
        await self._publish_translation(t)

    async def _publish_translation(self, t: ThoughtTranslation) -> None:
        if self.settings.settings.recording.save_transcripts:
            self.store.upsert_translation(t)
        self.bus.publish("translation.segment", t)
        # both directions: English → Russian, and Russian → English (English voice RE6, English phone page RE7)
        self.listeners.translation(t)
        if self.speech:
            await self.speech.submit(t)

    async def _on_delta(self, delta: TranscriptDelta) -> None:
        self.bus.publish("transcript.delta", delta)
        self.listeners.live_delta(delta)  # phones: live source words, marked not final (owner 2026-11-19)

    async def _on_segment(self, seg: FinalTranscriptSegment) -> None:
        self._analyze(seg)
        if self.settings.settings.recording.save_transcripts:
            self.store.add_segment(seg)
        self.bus.publish("transcript.segment", seg)
        self.listeners.live_segment(seg)
        self.paid.source_segment(seg)  # GPT-Live phrases pair with the transcript blocks they render
        if self.grouper and self.translation:
            for thought in self.grouper.add(seg):
                await self.translation.submit(thought)

    def cloud_source(self, start_s: float, end_s: float, text: str, provider: str, model: str) -> str | None:
        """Paid AI only: the paid AI's transcript of the speaker is the session's record (rule 1: saved append-only,
        shown in Live Studio and on the phones like the local transcript). Word times are spread over the piece."""
        if self.session is None or not text.strip():
            return None
        words = text.split()
        span = max(0.0, end_s - start_s) / len(words)
        seg = FinalTranscriptSegment(
            session_id=self.session["session_id"], sequence=self._cloud_seq, start_s=start_s, end_s=end_s,
            verbatim_text=text.strip(), readable_text=text.strip(), asr_provider=provider, asr_model=model,
            words=[TranscriptWord(text=w, start_s=start_s + i * span, end_s=start_s + (i + 1) * span)
                   for i, w in enumerate(words)])  # fmt: skip
        self._cloud_seq += 1
        if self.settings.settings.recording.save_transcripts:
            self.store.add_segment(seg)
        self.bus.publish("transcript.segment", seg)
        self.listeners.live_segment(seg)
        return seg.segment_id

    def cloud_live(self, text: str) -> None:
        """Paid AI only: the words OpenAI hears while the pastor is still speaking (not final, never saved), shown in
        Live Studio and on the phones where the local recognizer's live words are otherwise shown."""
        if self.session is None or not self.session.get("paid_only"):
            return
        at = self._audio_now()
        words = [TranscriptWord(text=w, start_s=at, end_s=at) for w in text.split()]
        delta = TranscriptDelta(session_id=self.session["session_id"], committed=[], provisional=words)
        self.bus.publish("transcript.delta", delta)
        self.listeners.live_delta(delta)

    def check_audio_flow(self, now: float | None = None) -> None:
        """Called every second during a live session (owner 2026-12-06: "why audio keeps disconnecting"). Live that day
        41 s of the pastor never reached the app (the mixer's USB stopped sending, no device change, no warning).
        Sound that stops arriving for AUDIO_STALL_S raises a red warning now; when it is back, the seconds lost are
        shown and kept with the session (Problems)."""
        now = time.monotonic() if now is None else now
        tr = self.transcriber
        if self.session is None or self.session["source"].startswith("file"):
            self._flow = self.engine.stalled_at = None
            return
        received = tr.received_s if tr is not None else self._audio_now()  # None: paid AI only
        f = self._flow
        if f is None or f["sid"] != self.session["session_id"]:
            self._flow = {"sid": self.session["session_id"], "recv": received, "at": now, "told": False}
            return
        if received > f["recv"] + 0.05:  # sound is arriving
            if f["told"]:
                stalled = now - f["at"]
                missing = max(0.0, stalled - (received - f["recv"]))  # what arrived late in a burst is not lost
                msg = (f"Sound is back after {stalled:.0f} s. {missing:.0f} s of sound never reached the app: the "
                       "pastor's words in that time were not heard or translated.")  # fmt: skip
                log.warning("Audio flow resumed: %s", msg)
                self.bus.publish("audio.resumed", {"stalled_s": round(stalled, 1), "lost_s": round(missing, 1)})
                if missing >= 1.0:  # sound that only came late (in a burst) lost nothing
                    self._problem("audio", msg)
            f.update(recv=received, at=now, told=False)
            self.engine.stalled_at = None
        elif not f["told"] and now - f["at"] >= AUDIO_STALL_S:
            dev = getattr(self.engine, "device", None)
            name = dev.name if dev is not None else "the input"
            log.warning("No sound has arrived from %s for %.0f s", name, now - f["at"])
            self.bus.publish("audio.stalled", {"device": name, "since_s": round(now - f["at"], 1)})
            f["told"] = True
            self.engine.stalled_at = f["at"]

    def _start_song_hint(self) -> None:
        """Song hint, suggest only (audio/song_watch.py): Live Studio shows "Song?"; nothing is muted or held."""
        loop = asyncio.get_running_loop()

        def changed(song: bool, info: dict[str, float | str]) -> None:
            loop.call_soon_threadsafe(self._song_changed, song, info)

        watch = SongWatch(changed)
        if not watch.start():
            return
        self._song = watch

        async def feed(x: np.ndarray) -> None:
            watch.feed(x)

        self.engine.sinks.append(feed)

    def _song_changed(self, song: bool, info: dict[str, float | str]) -> None:
        """A song started or ended. With song_auto_mute (owner 2026-12-20) it works the Mute all button: on for a song,
        off when someone speaks. What the operator pressed wins: their mute stays until they unmute, and after their
        unmute this song is not muted again."""
        self.bus.publish("music.state", {"song": song, **info})
        if self.silenced or self._song is None:
            return
        if song and not self.mute_all and self.settings.settings.audio_processing.song_auto_mute:
            if self.speech is not None:  # finish what was said before the song, then mute
                self.speech.mute_from = self.listeners.mute_from = self.speech.audio_now() - SONG_HEARD_AFTER_S
                self._song_finish = asyncio.create_task(self._mute_after_speech(), name="song-mute")
                return
            self.set_mute_all(True, auto=True)
        elif not song and self._song_finish is not None:  # speaking again before the mute came: never mind
            self._end_song_finish()
            return
        elif not song and self.auto_muted:
            self.set_mute_all(False)
        else:
            return
        log.info("Song: Mute all turned %s by itself", "ON" if self.mute_all else "OFF")
        self.bus.publish("speech.state", self.speech_status())

    async def _mute_after_speech(self) -> None:
        """Auto-mute (owner 2026-12-20: "it needs to finish, then pause"). Sentences that began before the song are
        spoken to the end; the song's own words are silent from the start. Then Mute all turns on."""
        speech = self.speech
        assert speech is not None
        t0 = time.monotonic()
        while (waited := time.monotonic() - t0) < SONG_FINISH_MAX_S:
            # the last sentence may still be on its way from the translator
            done = speech.paused or not speech.finishing()
            if waited >= SONG_FINISH_MIN_S and done and not self.listeners.stream.pending_s:
                break
            await asyncio.sleep(0.1)
        self._song_finish = None  # this task: not to be cancelled by set_mute_all
        self.set_mute_all(True, auto=True)
        log.info("Song: Mute all turned ON by itself (finished the last words in %.1f s)", time.monotonic() - t0)
        self.bus.publish("speech.state", self.speech_status())

    def _end_song_finish(self) -> None:
        task, self._song_finish = self._song_finish, None
        if task is not None:
            task.cancel()
        self.listeners.mute_from = None
        if self.speech is not None:
            self.speech.mute_from = None

    def _stop_song_hint(self) -> None:
        self._end_song_finish()
        if self.auto_muted:  # the session is ending: the next one starts unmuted (the voice itself is silenced already)
            self.mute_all = self.auto_muted = False
        if self._song is not None:
            self._song.stop()
            self._song = None
            self.bus.publish("music.state", {"song": False})

    def _problem(self, stage: str, message: str) -> None:
        if self.session is None:
            return
        err = PipelineError(session_id=self.session["session_id"], stage=stage, message=message)
        self.store.add_error(err)
        self.bus.publish("error", err)

    def paid_gap(self, message: str) -> None:
        """Paid AI only: the connection was lost (or is back). Shown in Live Studio's Problems and kept with the
        session, so missed speech is never silent."""
        if self.session is None:
            return
        err = PipelineError(session_id=self.session["session_id"], stage="paid", message=message)
        self.store.add_error(err)
        self.bus.publish("error", err)

    async def _on_audio_end(self) -> None:
        if self.session and not self._stopping:
            await self.stop(status="ended")

    async def stop(self, status: str = "ended") -> None:
        if not self.session or self._stopping:
            return
        self._stopping = True
        # Owner 2026-12-06: "when I press stop session it needs to stop right away" (reverses 11-18: the voice used
        # to finish its queue). Voice and phones go silent now; hearing and translation still finish and are saved.
        self.silenced = True
        if self.speech:
            self.speech.set_muted(True)  # also silences Instant's live voice (it follows this switch)
            await self.speech.stop_now()
        try:
            if self.session["source"].startswith("file") and self.engine.source is not None:
                self.engine.on_end = None
                await self.engine.stop()
            self.engine.sinks = []
            self._stop_song_hint()
            if self._asr_task:
                self._asr_task.cancel()
                self._asr_task = None
            await self.paid.stop()  # OpenAI finishes what it heard; the local copies of it stay unspoken
            if self.transcriber:
                await self.transcriber.finish()
            if self.grouper and self.translation:
                for thought in self.grouper.flush():
                    await self.translation.submit(thought)
                # Owner 2026-12-07: when paid AI was speaking, the local translations are only an unspoken backup:
                # Stop does not wait for them (8.7 s on an 8 GB Windows card). What is unfinished is saved as such.
                await self.translation.drain(STOP_BACKUP_WAIT_S if self.paid.ended_live else 300.0)
            await self._teardown(status)
        finally:
            self._stopping = False

    async def _teardown(self, status: str) -> None:
        if self.paid.voice is not None:  # failed start
            await self.paid.stop()
        self.engine.sinks = []
        self._stop_song_hint()
        self.engine.on_end = None
        if self._asr_task:
            self._asr_task.cancel()
            self._asr_task = None
        if self._recorder:
            self._recorder.close()
            self._recorder = None
        if self.session:
            self.store.end_session(self.session["session_id"], status)
            self.bus.publish("session.stopped", {**self.session, "status": status})
            self.listeners.session_ended()
        if self.translation:
            ts = self.translation
            self._last_translation = {"model": ts.translator.model, "completed": ts.completed, "failed": ts.failed,
                                      "last_latency_ms": ts.last_latency_ms}  # fmt: skip
        if self.translation and self.translation._task and not self.translation._task.done():  # noqa: SLF001
            self.translation._task.cancel()  # noqa: SLF001 - only on failed start; normal stop drains first
        self.session, self.transcriber = None, None
        self.grouper, self.translation = None, None
