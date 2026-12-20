"""Automatic input (step 15): plug the mixer's USB cable in and the app uses it.

Policy (only while NO live session runs — during a service the input never changes by itself):
- Choosing a device: a mixer / audio interface > another external input > the built-in microphone; between two of
  the same kind, the one used here before. Virtual devices (BlackHole, Zoom, Teams, the iPhone "Continuity"
  mic…) are never picked automatically.
- Channels: a device used before gets its remembered channels. Otherwise 1 channel = that channel, 2 channels = both
  (a mixer's USB main mix is left + right), more = channel 1 until someone speaks; then the channel that clearly
  carries the speech is picked (a 2-channel device with speech on only one side switches to that side).
  The operator can change it at any time; that choice is remembered for this device.
- Unplugged before the service: falls back to the best remaining input; plugged back in: returns to it.
Everything it does is announced ("audio.auto") so the operator sees it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from typing import Any

from churchtranslate.contracts import AudioDeviceEvent, AudioDeviceInfo, AudioRoutingProfile, RoutingMode

log = logging.getLogger(__name__)

BUILT_IN = ("macbook", "built-in", "builtin", "imac", "mac mini", "mac studio", "studio display", "internal",
            "microphone array", "realtek")  # fmt: skip
VIRTUAL = ("blackhole", "zoomaudio", "zoom audio", "teams", "loopback", "soundflower", "aggregate", "multi-output",
           "virtual", "obs ", "krisp", "iphone", "continuity", "ipad", "voicemeeter", "cable output",
           "steam streaming", "nvidia broadcast", "stereo mix")  # fmt: skip

OPEN_TRIES, OPEN_RETRY_S = 4, 1.5
PICK_MIN_SCORE = 0.3  # share of the last ~5 s with speech on the best channel
PICK_DOMINANCE = 0.5  # the next channel has at most half as much
PICK_AFTER_S = 3.0


# never picked automatically: phones/headphones over Bluetooth (AirPods connecting would steal the input)
WIRELESS = ("airpods", "beats", "bluetooth", "hands-free", "handsfree", "hfp", "galaxy buds", "wh-1000", "wf-1000",
            "bose", "jabra elite", "pixel buds", "powerbeats")  # fmt: skip
# real but poor sermon inputs: rank them with the built-in microphone
WEAK = ("camera", "webcam", "facetime", "c920", "c922", "brio", "display audio", "headset", "earpods")
# OS-reported connection (macOS): what each means for us
TRANSPORT_KIND = {"builtin": "built_in", "bluetooth": "virtual", "bluetoothle": "virtual", "virtual": "virtual",
                  "aggregate": "virtual", "airplay": "virtual", "continuity": "virtual", "hdmi": "built_in",
                  "displayport": "built_in"}  # fmt: skip
# Windows lists one device under several drivers; MME also cuts names and channels. Prefer the best one.
HOST_RANK = {"ASIO": 4, "Windows WASAPI": 3, "Windows WDM-KS": 2, "Windows DirectSound": 1, "MME": 0}


def ignorable_name(name: str) -> bool:
    """A device that appearing never warrants interrupting the open input (virtual, phone, Bluetooth)."""
    n = name.lower()
    return any(v in n for v in VIRTUAL) or any(w in n for w in WIRELESS)


def kind(dev: AudioDeviceInfo) -> str:
    """mixer | external | built_in | virtual (= never automatic)."""
    n = dev.name.lower()
    t = TRANSPORT_KIND.get(dev.transport)
    if t == "virtual" or any(v in n for v in VIRTUAL) or any(w in n for w in WIRELESS):
        return "virtual"
    if dev.likely_mixer_or_interface:
        return "mixer"
    if t == "built_in" or any(b in n for b in BUILT_IN) or any(w in n for w in WEAK):
        return "built_in"
    return "external"  # USB / Thunderbolt / unknown external input (e.g. a small mixer's "USB Audio CODEC")


def _order(dev: AudioDeviceInfo, remembered: set[str]) -> tuple:
    return (score(dev, remembered), HOST_RANK.get(dev.host_api, 3), dev.max_input_channels, dev.is_default_input)


def score(dev: AudioDeviceInfo, remembered: set[str]) -> int:
    k = kind(dev)
    if k == "virtual":
        return -1
    # the kind of device decides; "used here before" only breaks ties (a used built-in mic never beats a mixer)
    return {"mixer": 30, "external": 20, "built_in": 10}[k] + (1 if dev.device_id in remembered else 0)


def best_device(devices: list[AudioDeviceInfo], remembered: set[str]) -> AudioDeviceInfo | None:
    ok = [d for d in devices if d.connected and d.max_input_channels > 0 and score(d, remembered) >= 0]
    return max(ok, key=lambda d: _order(d, remembered), default=None)


def same_input(devices: list[AudioDeviceInfo], dev: AudioDeviceInfo, remembered: set[str]) -> list[AudioDeviceInfo]:
    """`dev`, then the other inputs of its kind, best first. Windows lists one interface once per driver and not every
    driver opens (2026-12-19, a Windows PC: the Scarlett failed on WASAPI and ASIO, worked on DirectSound)."""
    rest = [d for d in devices if d.device_id != dev.device_id and d.connected and d.max_input_channels > 0
            and kind(d) == kind(dev) and d.host_api != dev.host_api]  # fmt: skip
    return [dev, *sorted(rest, key=lambda d: _order(d, remembered), reverse=True)]


def first_routing(dev: AudioDeviceInfo, remembered: dict[str, AudioRoutingProfile]) -> tuple[AudioRoutingProfile, bool]:
    """(routing, still needs a channel pick)."""
    r = remembered.get(dev.device_id)
    if r and r.selected_channels and max(r.selected_channels) < dev.max_input_channels:
        return r.model_copy(
            update={"device_id": dev.device_id, "device_name": dev.name, "host_api": dev.host_api}
        ), False

    def make(mode: RoutingMode, channels: list[int]) -> AudioRoutingProfile:
        return AudioRoutingProfile(name=f"{dev.name} (automatic)", device_id=dev.device_id, device_name=dev.name,
                                   host_api=dev.host_api, mode=mode, selected_channels=channels)  # fmt: skip

    if dev.max_input_channels == 1:
        return make(RoutingMode.SINGLE, [0]), False
    if dev.max_input_channels == 2:
        return make(RoutingMode.STEREO_PAIR, [0, 1]), True
    return make(RoutingMode.SINGLE, [0]), True


SPEECH_MIN = 0.5  # share of the last ~10 s that looked like speech
BLEED_DB = 10.0  # the same voice >10 dB quieter on another mic = it leaks in there; not that mic's own sound


def channel_choice(tracker: Any, channels: int) -> tuple[str, int | None]:
    """("wait" | "pick" | "both" | "music", channel) from the activity tracker (audio/routing.py).

    Only channels that look like someone TALKING count (not music, singing or drums). If the same speech is on
    several channels (a mic channel and the main mix that contains it), the first of them is used: on mixers the
    individual inputs come before the main-mix channels. Two different people talking: keep listening."""
    act = {s.channel: s.activity_score for s in tracker.suggestions({})}
    speech = tracker.speech_scores()
    talking = [c for c in range(channels) if act.get(c, 0) >= PICK_MIN_SCORE and speech[c] >= SPEECH_MIN]
    if not talking:
        busy = [c for c in range(channels) if act.get(c, 0) >= PICK_MIN_SCORE]
        return ("music", None) if busy else ("wait", None)
    top = max(talking, key=lambda c: (speech[c], act[c]))
    group = [c for c in talking if c == top or tracker.same_signal(top, c)]
    if any(c not in group and act[c] >= act[top] * PICK_DOMINANCE for c in talking):
        return "wait", None  # two different voices at once
    loudest = max(tracker.level_db(c) for c in group)
    group = [c for c in group if tracker.level_db(c) >= loudest - BLEED_DB]  # drop mics that only pick up bleed
    if channels == 2 and set(group) == {0, 1}:
        return "both", None  # the same speech on left and right: a stereo main mix
    return "pick", min(group)


class AutoInput:
    def __init__(self, engine: Any, registry: Any, settings: Any, bus: Any, is_live: Callable[[], bool]) -> None:
        self.engine, self.registry, self.settings, self.bus, self.is_live = engine, registry, settings, bus, is_live
        self.pick_pending = False
        self.follow = False  # keep following the speech (only after an automatic pick, only before the service)
        self._said_music = False
        self._moved_to, self._moved_votes = -1, 0
        self._hint_ch, self._hint_votes = -1, 0
        self._hint_at: dict[int, float] = {}
        self.started_at = 0.0
        self._lock = asyncio.Lock()
        self._watch: asyncio.subprocess.Process | None = None

    @property
    def enabled(self) -> bool:
        return self.settings.settings.audio_auto.enabled

    def remembered(self) -> dict[str, AudioRoutingProfile]:
        return dict(self.settings.settings.audio_auto.remembered)

    def remember(self, routing: AudioRoutingProfile) -> None:
        """Called for automatic AND operator choices: next time this device gets these channels."""
        if not routing.device_id:
            return
        mem = {k: v.model_dump(mode="json") for k, v in self.remembered().items()}
        mem[routing.device_id] = routing.model_dump(mode="json")
        self.settings.update({"audio_auto": {"remembered": mem}})

    def say(self, message: str, dev: AudioDeviceInfo | None = None) -> None:
        log.info("auto input: %s", message)
        self.bus.publish("audio.auto", {"message": message, "device": dev.model_dump(mode="json") if dev else None})

    # ------------------------------------------------------------ choosing a device
    async def use_best(self, dev: AudioDeviceInfo, why: str) -> None:
        """Use `dev`; if it does not open, the same interface through the next Windows driver."""
        for d in same_input(self.registry.devices(), dev, set(self.remembered())):
            if await self.use(d, why):
                return

    async def use(self, dev: AudioDeviceInfo, why: str) -> bool:
        routing, pending = first_routing(dev, self.remembered())
        for attempt in range(OPEN_TRIES):
            try:
                await self.engine.start_device(dev.device_id, routing)
                break
            except Exception as exc:  # noqa: BLE001 - a just-plugged USB device is often not ready for a second
                if attempt == OPEN_TRIES - 1:
                    self.say(f"Found {dev.name} but could not open it: {exc}", dev)
                    return False
                await asyncio.sleep(OPEN_RETRY_S)
        self.settings.update({"audio_routing": routing.model_dump(mode="json")})
        self.remember(routing)
        self.pick_pending, self.started_at, self._said_music = pending, time.monotonic(), False
        self.follow = pending
        chans = ", ".join(str(c + 1) for c in routing.selected_channels)
        more = " Speak into the speaker's microphone and the right channel is picked." if pending and \
            dev.max_input_channels > 2 else ""  # fmt: skip
        self.say(f"{why}: using {dev.name} (channel {chans}).{more}", dev)
        return True

    async def startup(self) -> None:
        if not self.enabled or self.is_live() or self.engine.state == "running":
            return
        async with self._lock:
            dev = best_device(self.registry.devices(), set(self.remembered()))
            if dev is not None:
                await self.use_best(dev, "Sound input chosen automatically")

    async def on_events(self, events: list[AudioDeviceEvent], was_using: AudioDeviceInfo | None = None) -> None:
        """was_using: the input that was open before the caller had to close it to rescan."""
        if not self.enabled or self.is_live() or not events:
            return
        async with self._lock:
            remembered = set(self.remembered())
            current = was_using or (self.engine.device if self.engine.state in ("running", "device_lost") else None)
            added = [e.device for e in events if e.kind == "added" and score(e.device, remembered) >= 20]
            if added:
                dev = max(added, key=lambda d: _order(d, remembered))
                if current is None or score(dev, remembered) >= score(current, remembered):
                    await self.use_best(dev, "New input plugged in")
                    return
            lost = current is not None and any(e.kind == "removed" and e.device.device_id == current.device_id
                                               for e in events)  # fmt: skip
            if lost:
                dev = best_device(self.registry.devices(), remembered)
                if dev is not None:
                    await self.use_best(dev, f"{current.name if current else 'Input'} was unplugged")

    # ------------------------------------------------------------ channel pick + unplugged while monitoring
    async def tick(self) -> None:
        if not self.enabled:
            return
        if self.is_live():
            self._hint_while_live()
            return
        main = getattr(self.engine, "main", None)  # the session ended while the backup microphone stood in for it
        if self.engine.state == "device_lost" or main is not None:
            await self.engine.stop()  # stop waiting for it; a refresh now sees the remaining devices
            events = await asyncio.to_thread(self.registry.refresh, False) or []
            gone = main.device if main is not None else self.engine.device
            if gone is not None and not any(
                e.kind == "removed" and e.device.device_id == gone.device_id for e in events
            ):
                events.append(AudioDeviceEvent(kind="removed", device=gone))
            await self.on_events(events, was_using=gone)
            return
        if self.engine.state != "running" or self.engine.activity is None or self.engine.routing is None:
            return
        if time.monotonic() - self.started_at < PICK_AFTER_S:
            return
        n = self.engine.source.channels if self.engine.source else 0
        if n < 2:
            return
        action, ch = channel_choice(self.engine.activity, n)
        if self.pick_pending:
            if action == "music" and not self._said_music:
                self.say("Hearing music; the channel will be picked when someone speaks.", self.engine.device)
                self._said_music = True
            if action == "pick" and ch is not None:
                self._use_channel(ch, f"Speech heard on channel {ch + 1}: using channel {ch + 1}.")
            elif action == "both":
                self.say("Speech on both channels (main mix): using left + right.", self.engine.device)
                self.pick_pending = False
            return
        # already picked automatically: follow the speech until the service starts (worship leader, then pastor)
        if self.follow and action == "pick" and ch is not None and not self._selected_is_talking():
            self._moved_votes = self._moved_votes + 1 if ch == self._moved_to else 1
            self._moved_to = ch
            if self._moved_votes >= 2:  # seen twice in a row (~6 s): not a cough or a word
                self._use_channel(ch, f"Speech moved to channel {ch + 1}: using channel {ch + 1}.")
        else:
            self._moved_votes = 0

    def _selected_is_talking(self) -> bool:
        r, act = self.engine.routing, self.engine.activity
        if r is None or act is None or r.mode != RoutingMode.SINGLE:
            return True  # stereo / custom mix: not ours to second-guess
        return bool(act.speech_scores()[r.selected_channels[0]] >= 0.2)

    def _use_channel(self, ch: int, message: str) -> None:
        assert self.engine.routing is not None
        routing = self.engine.routing.model_copy(update={"mode": RoutingMode.SINGLE, "selected_channels": [ch]})
        self.engine.update_routing(routing)
        self.settings.update({"audio_routing": routing.model_dump(mode="json")})
        self.remember(routing)
        self.say(message, self.engine.device)
        self.pick_pending, self.follow, self._moved_votes = False, True, 0

    def _hint_while_live(self) -> None:
        """During a service nothing changes by itself; if the speech is clearly on another channel, ASK."""
        if self.engine.state != "running" or self.engine.activity is None or self.engine.source is None:
            return
        if getattr(self.engine, "main", None) is not None:
            return  # the backup microphone is in use: its channels must not be saved as the live input
        action, ch = channel_choice(self.engine.activity, self.engine.source.channels)
        if action != "pick" or ch is None or self._selected_is_talking():
            self._hint_votes = 0
            return
        self._hint_votes = self._hint_votes + 1 if ch == self._hint_ch else 1
        self._hint_ch = ch
        now = time.monotonic()
        if self._hint_votes >= 2 and now - self._hint_at.get(ch, -1e9) > 60:
            self._hint_at[ch] = now
            r = self.engine.routing
            cur = r.selected_channels[0] + 1 if r and r.selected_channels else "?"
            self.bus.publish("audio.channel_hint", {
                "channel": ch, "message": f"Speech is on channel {ch + 1}, but channel {cur} is in use and quiet.",
                "routing": r.model_copy(update={"mode": RoutingMode.SINGLE, "selected_channels": [ch]}).model_dump(
                    mode="json") if r else None,
            })  # fmt: skip

    def operator_chose(self, routing: AudioRoutingProfile) -> None:
        """The operator picked channels by hand: never override them, and remember them for this device."""
        self.pick_pending = self.follow = False
        self.remember(routing)

    # ------------------------------------------------------------ watching for new devices while a stream is open
    async def watch_names(self) -> set[tuple[str, str]] | None:
        """Latest device list from the watcher child, or None if nothing new arrived."""
        if self._watch is None or self._watch.returncode is not None:
            self._watch = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "churchtranslate.audio.watch", "2",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                env={**os.environ, "CT_AUDIO_WATCHER": "1"},  # no ASIO in the watcher (one program per driver)
            )  # fmt: skip
        assert self._watch.stdout is not None
        latest = None
        while True:
            try:
                line = await asyncio.wait_for(self._watch.stdout.readline(), timeout=0.05)
            except TimeoutError:
                break
            if not line:
                break
            latest = line
        if latest is None:
            return None
        return {(h, n) for h, n, _c in json.loads(latest)}

    async def close(self) -> None:
        if self._watch and self._watch.returncode is None:
            self._watch.terminate()
            await self._watch.wait()
