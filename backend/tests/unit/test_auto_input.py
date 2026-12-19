"""Automatic input (step 15). FAKE devices and a fake audio engine: no real mixer, no sound."""

from __future__ import annotations

import time

import numpy as np
import pytest

from churchtranslate.audio import auto as A
from churchtranslate.contracts import AudioDeviceEvent, AudioDeviceInfo, ChannelActivitySuggestion, RoutingMode
from churchtranslate.engine import DeviceMonitor
from churchtranslate.settings.store import SettingsStore


def dev(name, ch=1, mixer=False, default=False):
    return AudioDeviceInfo(device_id=f"dev_{name}", index=0, name=name, host_api="Core Audio",
                           max_input_channels=ch, max_output_channels=0, default_sample_rate=48000,
                           is_default_input=default, likely_mixer_or_interface=mixer or ch > 2)  # fmt: skip


MAC = dev("MacBook Pro Microphone", default=True)
XR18 = dev("X18/XR18", ch=18, mixer=True)
MG10 = dev("USB Audio CODEC", ch=2)
PHONE = dev("iPhone Microphone")


def sug(*scores):
    return [ChannelActivitySuggestion(channel=c, label="", activity_score=s, rms_dbfs=-20) for c, s in scores]


class FakeSource:
    def __init__(self, channels):
        self.channels = channels


class FakeActivity:
    """FAKE tracker: activity + speech scores set by the test (the real one is tested in test_speech_channel.py)."""

    def __init__(self, channels=18):
        self.s = []
        self.speech = np.zeros(channels)

    def set(self, n, **talk):  # talk: {"6": 0.9}
        self.speech = np.zeros(n)
        for c, v in talk.items():
            self.speech[int(c[1:])] = v
        self.s = sug(*[(int(c[1:]), v) for c, v in talk.items()])

    def suggestions(self, _labels):
        return self.s

    def speech_scores(self):
        return self.speech

    def same_signal(self, _a, _b):
        return False

    def level_db(self, _c):
        return -20.0


class FakeEngine:
    fail_opens = 0  # a just-plugged device that is not ready yet

    def __init__(self, registry):
        self.registry, self.state, self.device, self.routing, self.source = registry, "idle", None, None, None
        self.activity = FakeActivity()
        self.opened = []

    async def start_device(self, device_id, routing):
        if self.fail_opens:
            self.fail_opens -= 1
            raise RuntimeError("device busy")
        d = self.registry.get(device_id)
        assert d is not None
        self.state, self.device, self.routing, self.source = "running", d, routing, FakeSource(d.max_input_channels)
        self.activity = FakeActivity(d.max_input_channels)
        self.opened.append(d.name)

    async def stop(self):
        self.state, self.source = "idle", None

    def update_routing(self, routing):
        self.routing = routing


class FakeRegistry:
    def __init__(self, *devs):
        self.devs = list(devs)
        self.known = list(devs)
        self.engine: FakeEngine | None = None

    def devices(self):
        return list(self.known)

    def get(self, did):
        return next((d for d in self.known if d.device_id == did), None)

    def refresh(self, _probe=False):
        if self.engine is not None and self.engine.state == "running":
            return None  # like PortAudio: no rescan while a stream is open
        old, self.known = {d.device_id for d in self.known}, list(self.devs)
        new = {d.device_id for d in self.known}
        ev = [AudioDeviceEvent(kind="added", device=d) for d in self.known if d.device_id not in old]
        return ev + [AudioDeviceEvent(kind="removed", device=dev(i[4:])) for i in old - new]


class Bus:
    def __init__(self):
        self.msgs = []

    def publish(self, t, d):
        if t == "audio.auto":
            self.msgs.append(d["message"])


@pytest.fixture
def rig(tmp_path):
    def make(*devs, live=False):
        reg = FakeRegistry(*devs)
        eng = FakeEngine(reg)
        reg.engine = eng
        bus = Bus()
        st = SettingsStore(tmp_path / "settings.json")
        auto = A.AutoInput(eng, reg, st, bus, is_live=lambda: live)

        async def fake_watch():  # FAKE watcher child: reports the plugged-in devices
            return {(d.host_api, d.name) for d in reg.devs}

        auto.watch_names = fake_watch
        return auto, eng, reg, bus, st

    return make


def test_device_kinds_and_choice():
    assert A.kind(PHONE) == "virtual" and A.kind(XR18) == "mixer" and A.kind(MAC) == "built_in"
    assert A.kind(MG10) == "external"
    assert A.best_device([MAC, PHONE, XR18], set()) == XR18
    assert A.best_device([MAC, PHONE], set()) == MAC
    assert A.best_device([PHONE], set()) is None  # never a virtual / iPhone microphone by itself
    assert A.best_device([XR18, MG10], {MG10.device_id}) == XR18  # a mixer beats a 2-channel input
    other = dev("Scarlett 18i20", ch=18, mixer=True)
    assert A.best_device([XR18, other], {other.device_id}) == other  # same kind: the one used before
    assert A.best_device([MAC, XR18], {MAC.device_id}) == XR18  # a used built-in mic never beats a mixer


def test_first_routing_per_channel_count():
    r, pending = A.first_routing(MAC, {})
    assert r.selected_channels == [0] and not pending
    r, pending = A.first_routing(MG10, {})
    assert r.mode == RoutingMode.STEREO_PAIR and r.selected_channels == [0, 1] and pending
    r, pending = A.first_routing(XR18, {})
    assert r.selected_channels == [0] and pending
    mem = r.model_copy(update={"selected_channels": [4]})
    r, pending = A.first_routing(XR18, {XR18.device_id: mem})
    assert r.selected_channels == [4] and not pending


async def test_plugging_in_a_mixer_switches_to_it_and_picks_the_speech_channel(rig):
    auto, eng, reg, bus, st = rig(MAC)
    await auto.startup()
    assert eng.device == MAC and "Sound input chosen automatically" in bus.msgs[-1]
    reg.devs.append(XR18)
    await DeviceMonitor(reg, bus, auto=auto).step()  # stream open: the watcher reports the new device
    assert eng.device == XR18 and eng.routing.selected_channels == [0]
    assert "New input plugged in: using X18/XR18" in bus.msgs[-1] and "Speak into" in bus.msgs[-1]
    eng.activity.set(18, c6=0.9)
    auto.started_at = time.monotonic() - 10
    await auto.tick()
    assert eng.routing.selected_channels == [6] and "channel 7" in bus.msgs[-1]
    assert st.settings.audio_routing.selected_channels == [6]
    assert st.settings.audio_auto.remembered[XR18.device_id].selected_channels == [6]


async def test_unplugged_falls_back_and_returns_with_remembered_channels(rig):
    auto, eng, reg, bus, _st = rig(MAC, XR18)
    await auto.startup()
    assert eng.device == XR18
    auto.operator_chose(eng.routing.model_copy(update={"selected_channels": [3]}))
    reg.devs.remove(XR18)
    eng.state = "device_lost"  # the capture stream reported the device gone
    await auto.tick()
    assert eng.device == MAC and "X18/XR18 was unplugged" in bus.msgs[-1]
    reg.devs.append(XR18)
    await DeviceMonitor(reg, bus, auto=auto).step()
    assert eng.device == XR18 and eng.routing.selected_channels == [3] and not auto.pick_pending


async def test_nothing_changes_during_a_live_session_or_when_turned_off(rig):
    auto, eng, _reg, bus, _st = rig(MAC, live=True)
    await auto.startup()
    await auto.on_events([AudioDeviceEvent(kind="added", device=XR18)])
    assert eng.opened == [] and bus.msgs == []
    auto, eng, _reg, bus, st = rig(MAC)
    st.update({"audio_auto": {"enabled": False}})
    await auto.startup()
    assert eng.opened == []


async def test_a_new_virtual_device_does_not_interrupt_the_input(rig):
    auto, eng, reg, bus, _st = rig(MAC)
    await auto.startup()
    reg.devs.append(PHONE)
    await DeviceMonitor(reg, bus, auto=auto).step()
    assert eng.device == MAC and eng.opened == ["MacBook Pro Microphone"]


def test_bluetooth_webcams_and_windows_drivers():
    airpods = dev("AirPods Pro")
    cam = dev("Logitech BRIO")
    usb = dev("USB Audio CODEC", ch=2)
    assert A.kind(airpods) == "virtual" and A.kind(cam) == "built_in" and A.kind(usb) == "external"
    assert A.best_device([MAC, airpods], set()) == MAC
    bt = MAC.model_copy(update={"name": "Some Headphones", "device_id": "x", "transport": "bluetooth"})
    assert A.kind(bt) == "virtual"
    mme = XR18.model_copy(update={"host_api": "MME", "device_id": "a", "max_input_channels": 2})
    wasapi = XR18.model_copy(update={"host_api": "Windows WASAPI", "device_id": "b"})
    assert A.best_device([mme, wasapi, MAC], set()) == wasapi


async def test_follows_the_speech_before_the_service_then_only_suggests_during_it(rig):
    auto, eng, _reg, bus, _st = rig(XR18)
    await auto.startup()
    auto.started_at = time.monotonic() - 10
    eng.activity.set(18, c2=0.9)  # worship leader talks first
    await auto.tick()
    assert eng.routing.selected_channels == [2]
    eng.activity.set(18, c6=0.9)  # now the pastor; channel 3 quiet
    await auto.tick()
    assert eng.routing.selected_channels == [2]  # one sighting is not enough
    await auto.tick()
    assert eng.routing.selected_channels == [6] and "Speech moved to channel 7" in bus.msgs[-1]

    live = {"on": True}
    auto.is_live = lambda: live["on"]
    hints = []
    bus.publish = lambda t, d: hints.append(d) if t == "audio.channel_hint" else None
    eng.activity.set(18, c9=0.9)
    await auto.tick()
    await auto.tick()
    assert eng.routing.selected_channels == [6]  # never changed during the service
    assert hints and hints[0]["channel"] == 9 and hints[0]["routing"]["selected_channels"] == [9]
    await auto.tick()
    assert len(hints) == 1  # not repeated every few seconds


async def test_operator_choice_is_never_overridden(rig):
    auto, eng, _reg, _bus, _st = rig(XR18)
    await auto.startup()
    auto.operator_chose(eng.routing.model_copy(update={"selected_channels": [3]}))
    eng.routing = eng.routing.model_copy(update={"selected_channels": [3]})
    auto.started_at = time.monotonic() - 10
    eng.activity.set(18, c6=0.9)
    for _ in range(3):
        await auto.tick()
    assert eng.routing.selected_channels == [3]


async def test_a_device_that_is_not_ready_yet_is_retried(rig, monkeypatch):
    monkeypatch.setattr(A, "OPEN_RETRY_S", 0)
    auto, eng, _reg, bus, _st = rig(XR18)
    eng.fail_opens = 2
    await auto.startup()
    assert eng.device == XR18 and "using X18/XR18" in bus.msgs[-1]


async def test_at_startup_an_interface_that_does_not_open_is_tried_through_the_next_windows_driver(rig, monkeypatch):
    """2026-12-19: the Scarlett did not open through WASAPI; the app gave up instead of using DirectSound."""
    monkeypatch.setattr(A, "OPEN_RETRY_S", 0.0)
    name = "Analogue 1 + 2 (Focusrite USB Audio)"
    wasapi = dev(name, ch=2, mixer=True).model_copy(update={"device_id": "w", "host_api": "Windows WASAPI"})
    direct = dev(name, ch=4, mixer=True).model_copy(update={"device_id": "d", "host_api": "Windows DirectSound"})
    auto, eng, *_ = rig(MAC, direct, wasapi)
    opened = eng.start_device

    async def start_device(device_id, routing):
        if device_id == "w":
            raise RuntimeError("Unanticipated host error")
        await opened(device_id, routing)

    eng.start_device = start_device
    await auto.startup()
    assert eng.state == "running" and eng.device.device_id == "d"
    assert auto.settings.settings.audio_routing.device_id == "d"
