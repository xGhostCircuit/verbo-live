"""Backup microphone (owner 2026-12-20: the USB mixer dropped off for 176 s in a live service).

TEST FIXTURES: fake inputs, a fake device list and a fake watcher; no audio device is opened, no real hardware result.
Each fake input plays a constant level, so the audio that reaches the session shows which input it came from."""

# ruff: noqa: SLF001
from __future__ import annotations

import asyncio
import itertools
import time
from types import SimpleNamespace

import numpy as np
import pytest

import churchtranslate.engine as E
from churchtranslate.audio.auto import AutoInput
from churchtranslate.audio.devices import PORTAUDIO, OutputRoute
from churchtranslate.audio.sources import AudioFrame, DeviceLostError
from churchtranslate.contracts import AudioRoutingProfile
from churchtranslate.hardware.detect import detect_hardware
from churchtranslate.sessions.store import SessionStore
from churchtranslate.settings.store import SettingsStore
from churchtranslate.tts.player import ClockPlayer, RoutedPlayer
from tests.unit.test_auto_input import dev

MIXER = dev("USB Audio CODEC", ch=2)
BACKUP = dev("MacBook Pro Microphone").model_copy(update={"default_sample_rate": 16000})
OTHER = dev("Other Microphone", ch=1)
LEVEL = {MIXER.device_id: 0.1, BACKUP.device_id: 0.02, OTHER.device_id: 0.5}


class World:
    """FAKE hardware: what is plugged in, what PortAudio knows, and every input opened."""

    def __init__(self, *devs):
        self.plugged = {d.device_id for d in devs}
        self.all = {d.device_id: d for d in devs}
        self.known = dict(self.all)
        self.silent: set[str] = set()  # opens, but delivers nothing
        self.sources: list[FakeSource] = []
        self.streams_open = 0
        self.rescans = 0

    def replug(self, d):
        """A re-plugged device: PortAudio's old number for it no longer works until a rescan."""
        self.all[d.device_id] = d.model_copy(update={"index": self.all[d.device_id].index + 1})
        self.plugged.add(d.device_id)

    # registry
    def get(self, did):
        return self.known.get(did)

    def refresh(self, _probe=False):
        if self.streams_open or PORTAUDIO.outputs_open:
            return None
        self.rescans += 1
        self.known = {k: d for k, d in self.all.items() if k in self.plugged}
        return []

    def output(self, _did):
        return None

    def outputs(self, _chosen=None):
        return []

    def opened(self):
        return [s.device_id for s in self.sources]


class FakeSource:
    """FAKE input: 10 ms blocks of a constant level in real time while plugged in."""

    watchdog_s = 0.1

    def __init__(self, world, index, device_id, channels, sample_rate):
        self.world, self.device_index, self.device_id = world, index, device_id
        self.channels, self.sample_rate, self.dropped_blocks = channels, sample_rate, 0
        self.stopped = True

    def start(self):
        w = self.world
        if self.device_id not in w.plugged or w.all[self.device_id].index != self.device_index:
            raise RuntimeError("Invalid device")
        self.stopped = False
        w.streams_open += 1
        w.sources.append(self)

    def stop(self):
        if not self.stopped:
            self.stopped = True
            self.world.streams_open -= 1

    async def frames(self):
        n = self.sample_rate // 100
        while not self.stopped:
            await asyncio.sleep(0.01)
            if self.device_id not in self.world.plugged or self.device_id in self.world.silent:
                await asyncio.sleep(self.watchdog_s)
                raise DeviceLostError("No audio from the input device (FAKE)")
            data = np.full((n, self.channels), LEVEL[self.device_id], np.float32)
            yield AudioFrame(data, 0, self.sample_rate, time.monotonic())


class FakeWatch:
    closed = 0

    def __init__(self, world):
        self.world = world

    async def has(self, _api, name):
        return any(d.name == name and k in self.world.plugged for k, d in self.world.all.items())

    async def close(self):
        FakeWatch.closed += 1


class Bus(E.EventBus):
    def __init__(self):
        super().__init__()
        self.kinds: list[str] = []

    def publish(self, type_, data):
        if type_ not in ("audio.levels", "error"):
            self.kinds.append(type_)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    for name, value in {"RECONNECT_S": 0.1, "BACKUP_AFTER_S": 0.15, "BACKUP_CHECK_S": 0.02, "MAIN_POLL_S": 0.02,
                        "MAIN_STEADY_S": 0.15, "MAIN_CHECK_S": 0.05, "MAIN_RETRY_S": 0.1,
                        "RESCAN_WAIT_S": 0.3}.items():  # fmt: skip
        monkeypatch.setattr(E, name, value)
    monkeypatch.setattr(E, "DeviceSource", FakeSource)
    made = []

    def make(*devs, backup: str | None = BACKUP.device_id, live=True):
        world = World(*devs)
        st = SettingsStore(tmp_path / "settings.json")
        routing = AudioRoutingProfile(device_id=MIXER.device_id, device_name=MIXER.name, selected_channels=[1],
                                      failover_device_id=backup)  # fmt: skip
        st.update({"audio_routing": routing.model_dump(mode="json"), "audio_processing": {"high_pass_hz": None}})
        eng = E.AudioEngine(world, Bus(), st)  # type: ignore[arg-type]
        eng.is_live = lambda: live
        eng.make_watch = lambda: FakeWatch(world)  # type: ignore[assignment,return-value]
        eng.heard = []  # type: ignore[attr-defined]

        async def sink(x):
            eng.heard.append(x.copy())  # type: ignore[attr-defined]

        eng.sinks = [sink]
        made.append(eng)
        return eng, world, st

    yield make
    for e in made:
        for t in (e._task, e._reconnect_task):
            if t and not t.done():
                t.get_loop().is_closed() or t.cancel()


async def until(cond, s=3.0):
    end = time.monotonic() + s
    while not cond():
        assert time.monotonic() < end, "did not happen in time"
        await asyncio.sleep(0.005)


async def start(eng, st):
    await eng.start_device(MIXER.device_id, st.settings.audio_routing)
    await until(lambda: len(eng.heard) > 5)


def level(eng):
    return float(np.mean(eng.heard[-1])) if len(eng.heard[-1]) else 0.0


async def test_loss_then_backup_then_back_to_the_mixer(rig):
    eng, world, st = rig(MIXER, BACKUP, OTHER)
    ended = []

    async def on_end():
        ended.append(1)

    eng.on_end = on_end
    await start(eng, st)
    saved = st.settings.audio_routing
    sinks = eng.sinks
    world.plugged.discard(MIXER.device_id)
    t0 = time.monotonic()
    await until(lambda: eng.main is not None)
    assert 0.1 <= time.monotonic() - t0 < 1.0
    d = eng.describe()
    assert d["state"] == "running" and d["on_backup"] and d["device"]["name"] == BACKUP.name
    assert d["main_device_name"] == MIXER.name and d["lost_for_s"] is not None and d["backup_chosen"]
    n = len(eng.heard)
    await until(lambda: len(eng.heard) > n + 8)
    assert level(eng) == pytest.approx(0.02, abs=0.005)  # the backup's sound, channel 1 of a 1-channel input
    assert st.settings.audio_routing == saved  # the backup is never saved as the live input
    world.replug(MIXER)
    await until(lambda: eng.main is None)
    n = len(eng.heard)
    await until(lambda: len(eng.heard) > n + 8)
    assert level(eng) == pytest.approx(0.1, abs=0.01)
    d = eng.describe()
    assert d["device"]["name"] == MIXER.name and d["lost_for_s"] is None and not d["on_backup"]
    assert eng.routing.selected_channels == [1]  # the mixer's own channels
    assert eng.bus.kinds == ["audio.started", "audio.device_lost", "audio.failover", "audio.reconnected"]
    assert OTHER.device_id not in world.opened()  # never a microphone the operator did not pick
    assert not ended and eng.sinks is sinks  # same session, same recognizers
    assert world.streams_open == 1
    await eng.stop()
    assert world.streams_open == 0 and eng.state == "idle"


async def test_nothing_is_missed_when_the_mixer_can_be_opened_next_to_the_backup(rig):
    eng, world, st = rig(MIXER, BACKUP)
    await start(eng, st)
    world.silent.add(MIXER.device_id)  # the mixer stays listed but sends nothing
    await until(lambda: eng.main is not None)
    rescans = world.rescans
    await asyncio.sleep(0.4)
    assert eng.main is not None  # plugged in but silent: not steady, the backup stays
    world.silent.clear()
    await until(lambda: eng.main is None)
    backup_sources = [s for s in world.sources if s.device_id == BACKUP.device_id]
    assert world.rescans >= rescans and backup_sources[-1].stopped
    await eng.stop()


async def test_a_dropping_mixer_does_not_switch_to_and_fro(rig):
    eng, world, st = rig(MIXER, BACKUP)
    await start(eng, st)
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.main is not None)
    for _ in range(6):  # comes and goes faster than the steady time
        world.replug(MIXER)
        await asyncio.sleep(0.06)
        world.plugged.discard(MIXER.device_id)
        await asyncio.sleep(0.06)
    assert eng.main is not None and eng.bus.kinds.count("audio.reconnected") == 0
    world.replug(MIXER)
    await until(lambda: eng.main is None)
    assert eng._steady_s == pytest.approx(0.15)
    world.plugged.discard(MIXER.device_id)  # drops again soon after it came back: it must be steady twice as long
    await until(lambda: eng.main is not None)
    assert eng._steady_s == pytest.approx(0.30)
    await eng.stop()


async def test_backup_missing_waits_for_the_mixer_as_before(rig):
    eng, world, st = rig(MIXER, OTHER)  # the chosen backup is not plugged in
    await start(eng, st)
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.state == "device_lost")
    await asyncio.sleep(0.4)
    d = eng.describe()
    assert d["state"] == "device_lost" and d["backup_chosen"] and not d["on_backup"]
    assert world.opened() == [MIXER.device_id]
    world.replug(MIXER)
    await until(lambda: eng.state == "running")
    assert eng.device.device_id == MIXER.device_id and eng.describe()["lost_for_s"] is None
    await eng.stop()


async def test_backup_lost_too_then_the_mixer_returns(rig):
    eng, world, st = rig(MIXER, BACKUP)
    await start(eng, st)
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.main is not None)
    lost_at = eng.lost_at
    world.plugged.discard(BACKUP.device_id)
    await until(lambda: eng.state == "device_lost")
    d = eng.describe()
    assert d["device"]["name"] == MIXER.name and not d["on_backup"] and eng.lost_at == lost_at
    world.replug(MIXER)
    n = len(eng.heard)
    await until(lambda: eng.state == "running" and len(eng.heard) > n + 8)
    assert eng.device.device_id == MIXER.device_id and eng.routing.selected_channels == [1]
    await eng.stop()


@pytest.mark.parametrize("live,backup", [(True, None), (False, BACKUP.device_id)])
async def test_no_backup_chosen_or_no_session_only_waits(rig, live, backup):
    eng, world, st = rig(MIXER, BACKUP, OTHER, backup=backup, live=live)
    await start(eng, st)
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.state == "device_lost")
    await asyncio.sleep(0.4)
    assert eng.state == "device_lost" and world.opened() == [MIXER.device_id]
    world.replug(MIXER)
    await until(lambda: eng.state == "running")
    assert eng.bus.kinds == ["audio.started", "audio.device_lost", "audio.reconnected"] and eng.reconnects == 1
    await eng.stop()


async def test_stop_while_switching_leaves_nothing_open(rig):
    eng, world, st = rig(MIXER, BACKUP)
    for wait in (0.05, 0.16, 0.2, 0.3, 0.45, 0.6):
        world.replug(MIXER)
        world.refresh()
        eng.heard.clear()
        await start(eng, st)
        world.plugged.discard(MIXER.device_id)
        await asyncio.sleep(wait / 2)
        world.replug(MIXER)
        await asyncio.sleep(wait / 2)
        await eng.stop()
        await asyncio.sleep(0.05)
        assert world.streams_open == 0 and eng.state == "idle" and eng.main is None


async def test_boost_follows_the_input_in_use(rig):
    eng, world, st = rig(MIXER, BACKUP)
    st.update({"audio_processing": {"device_boost_db": {MIXER.device_id: 6.0, BACKUP.device_id: 20.0}}})
    await start(eng, st)
    assert level(eng) == pytest.approx(0.2, abs=0.02)  # 0.1 + 6 dB
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.main is not None)
    n = len(eng.heard)
    await until(lambda: len(eng.heard) > n + 8)
    assert level(eng) == pytest.approx(0.2, abs=0.02)  # 0.02 + 20 dB: the backup's own boost
    await eng.stop()


async def test_windows_mme_is_not_opened_by_an_old_number(rig):
    """CODE ONLY (not run on Windows): MME renumbers inputs, so without a rescan another microphone could open."""
    mme = BACKUP.model_copy(update={"host_api": "MME"})
    eng, world, st = rig(MIXER, mme)
    await start(eng, st)
    PORTAUDIO.outputs_open += 1  # the voice is playing: no rescan possible
    try:
        world.plugged.discard(MIXER.device_id)
        await until(lambda: eng.state == "device_lost")
        await asyncio.sleep(0.3)
        assert world.opened() == [MIXER.device_id]
    finally:
        PORTAUDIO.outputs_open -= 1
    await until(lambda: eng.main is not None)
    await eng.stop()


async def test_the_voice_is_not_cut_for_the_rescan_and_a_nonstop_voice_is_asked_to_let_go(rig):
    eng, world, st = rig(MIXER, BACKUP)
    asked = []
    await start(eng, st)
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.main is not None)
    PORTAUDIO.outputs_open += 1

    def free():
        asked.append(1)
        PORTAUDIO.outputs_open -= 1

    eng.free_outputs = free
    before = world.rescans
    world.replug(MIXER)
    await asyncio.sleep(0.35)
    assert world.rescans == before and not asked  # still playing: wait
    await until(lambda: eng.main is None)
    assert asked == [1] and PORTAUDIO.outputs_open == 0
    await eng.stop()


async def test_operator_channel_change_for_the_mixer_is_used_when_it_returns(rig):
    eng, world, st = rig(MIXER, BACKUP)
    await start(eng, st)
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.main is not None)
    st.update({"audio_routing": {"selected_channels": [0]}})
    world.replug(MIXER)
    await until(lambda: eng.main is None)
    assert eng.routing.selected_channels == [0]
    await eng.stop()


async def test_session_ended_on_the_backup_goes_back_to_the_normal_choice(rig):
    eng, world, st = rig(MIXER, BACKUP)
    live = {"on": True}
    auto = AutoInput(eng, world, st, eng.bus, is_live=lambda: live["on"])
    world.devices = lambda: list(world.known.values())  # type: ignore[attr-defined]
    await start(eng, st)
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.main is not None)
    auto._hint_while_live()  # never offers to save the backup's channel as the live input
    live["on"] = False
    world.replug(MIXER)
    await E.DeviceMonitor(world, eng.bus, auto=auto).step()  # type: ignore[arg-type]
    assert eng.main is None and eng.device.device_id == MIXER.device_id and eng.state == "running"
    await eng.stop()


async def test_session_clock_recording_and_warning_go_on_through_the_switch(rig):
    """A SessionManager with a paid-only style session (no recognizer): ring = the session's audio clock."""
    eng, world, st = rig(MIXER, BACKUP)
    sm = E.SessionManager(eng, SessionStore(), st, eng.bus, detect_hardware())
    sid = "ses_fixture"
    sm.session = {"session_id": sid, "source": "device"}
    sm.store.create_session(sid, "fixture", "device", "x", "y")
    assert eng.is_live()
    clock = []

    async def sink(x):
        sm.ring.append(x)
        clock.append(sm._audio_now())

    eng.sinks = [sink]
    await eng.start_device(MIXER.device_id, st.settings.audio_routing)
    await until(lambda: len(clock) > 5)
    sm.check_audio_flow(now=0.0)
    world.plugged.discard(MIXER.device_id)
    await until(lambda: eng.state == "device_lost")
    sm.check_audio_flow(now=1.0)  # the last sound
    sm.check_audio_flow(now=4.0)
    assert eng.describe()["stalled_for_s"] is not None and "audio.stalled" in eng.bus.kinds
    await until(lambda: eng.main is not None)
    n = len(clock)
    await until(lambda: len(clock) > n + 10)
    sm.check_audio_flow(now=5.0)
    assert eng.describe()["stalled_for_s"] is None and "audio.resumed" in eng.bus.kinds
    world.replug(MIXER)
    await until(lambda: eng.main is None)
    n = len(clock)
    await until(lambda: len(clock) > n + 5)
    assert all(b >= a for a, b in itertools.pairwise(clock)) and clock[-1] > clock[n - 1]
    assert sm.session["session_id"] == sid  # the same session all along
    await eng.stop()


async def test_the_voice_keeps_its_own_output_after_a_rescan(rig):
    eng, _world, st = rig(MIXER, BACKUP)
    sm = E.SessionManager(eng, SessionStore(), st, eng.bus, detect_hardware())
    player = RoutedPlayer(lambda _i: ClockPlayer(), 4, 1, lambda: False)
    sm.speech = SimpleNamespace(player=player)  # type: ignore[assignment]
    sm._voice_system = "Scarlett"
    sm.route_outputs = lambda _i: OutputRoute(2, "Scarlett", 0, "Speakers")
    await sm._outputs_moved()
    assert (player.system, player.computer) == (2, 0)  # new numbers, same outputs
    sm.route_outputs = lambda _i: OutputRoute(3, "Some Headset", 0, "Speakers")  # the system default moved
    await sm._outputs_moved()
    assert player.system is None  # never another loudspeaker than the one in use before
    sm.route_outputs = lambda _i: OutputRoute(5, "Scarlett", 0, "Speakers")
    await sm._outputs_moved()
    assert player.system == 5
