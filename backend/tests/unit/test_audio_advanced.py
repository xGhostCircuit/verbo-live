"""Step 15, advanced audio: ASIO on Windows, noise reduction, automatic volume, solo/monitor, failover."""

import numpy as np
import pytest
import soundfile as sf

from churchtranslate.audio import auto as A
from churchtranslate.audio import enable_asio
from churchtranslate.audio import mixer_control as M
from churchtranslate.audio.devices import PORTAUDIO, DeviceRegistry
from churchtranslate.audio.dsp import AutoGain, NoiseSuppressor, SpeechCleanup
from churchtranslate.audio.listen import ChannelListener
from churchtranslate.audio.routing import RoutingError
from churchtranslate.engine import AudioEngine, EventBus
from churchtranslate.settings.schema import AudioProcessingSettings
from churchtranslate.settings.store import SettingsStore
from tests.unit.test_auto_input import MAC, XR18

RATE = 16000


# ---------------------------------------------------------------- ASIO (Windows)
def test_asio_is_loaded_on_windows_only_and_can_be_turned_off():
    env: dict[str, str] = {}
    assert enable_asio("win32", env) and env["SD_ENABLE_ASIO"] == "1"
    env = {}
    assert not enable_asio("darwin", env) and "SD_ENABLE_ASIO" not in env
    env = {"CT_ASIO": "0"}
    assert not enable_asio("win32", env) and "SD_ENABLE_ASIO" not in env
    env = {"CT_AUDIO_WATCHER": "1"}  # the watcher process must never take the ASIO driver from the app
    assert not enable_asio("win32", env) and "SD_ENABLE_ASIO" not in env


def test_a_mixer_is_opened_through_asio_when_windows_offers_it():
    mme = XR18.model_copy(update={"host_api": "MME", "device_id": "a", "max_input_channels": 2})
    wasapi = XR18.model_copy(update={"host_api": "Windows WASAPI", "device_id": "b"})
    asio = XR18.model_copy(update={"host_api": "ASIO", "device_id": "c", "name": "X18/XR18 ASIO Driver"})
    assert A.best_device([mme, wasapi, asio, MAC], set()) == asio


# ---------------------------------------------------------------- noise reduction / automatic volume
def _speech_and_noise(seconds: float = 8.0, noise_level: float = 0.02):
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * RATE)) / RATE
    talking = np.sin(2 * np.pi * 0.7 * t) > 0  # phrases with pauses
    speech = (0.2 * np.sin(2 * np.pi * 220 * t) * talking).astype(np.float32)
    noise = (noise_level * rng.standard_normal(len(t))).astype(np.float32)
    return speech, noise, talking


def _stream(proc, x, chunk=733):
    return np.concatenate([proc.process(x[i : i + chunk]) for i in range(0, len(x), chunk)])


def test_processing_is_off_by_default_so_recognition_hears_the_same_as_before():
    p = AudioProcessingSettings()
    assert not p.noise_suppression and not p.auto_gain
    assert not SpeechCleanup(p.noise_suppression, p.auto_gain, p.speech_gate_dbfs).active


def test_noise_reduction_turns_down_steady_noise_and_keeps_the_speech():
    speech, noise, talking = _speech_and_noise()
    y = _stream(NoiseSuppressor(), speech + noise)
    assert len(y) == len(speech) - len(speech) % 256  # nothing lost or added (16 ms late)
    y = y[256:]
    n = len(y)
    later = np.arange(n) > RATE  # after the first second (the noise is learned)
    pause = ~talking[:n] & later
    before = 20 * np.log10(np.std(noise[:n][pause]))
    after = 20 * np.log10(np.std(y[pause]))
    assert before - after >= 6  # at least 6 dB quieter between phrases
    words = talking[:n] & later
    error = 20 * np.log10(np.std((y - speech[:n])[words]) / np.std(speech[:n][words]))
    assert error < -15  # speech kept (difference 15 dB below the speech)


def test_noise_reduction_gives_the_same_result_whatever_the_block_size():
    speech, noise, _ = _speech_and_noise(3.0)
    a = _stream(NoiseSuppressor(), speech + noise, 160)
    b = _stream(NoiseSuppressor(), speech + noise, 4096)
    m = min(len(a), len(b))
    assert np.allclose(a[:m], b[:m], atol=1e-5)


def test_automatic_volume_raises_a_quiet_pastor_and_holds_during_pauses():
    speech, _, talking = _speech_and_noise(10.0, 0.0)
    quiet = speech * 0.1  # ~ -40 dBFS while talking
    agc = AutoGain()
    y = _stream(agc, quiet, 800)
    assert 12 <= agc.gain_db <= 18
    last = y[-3 * RATE :][talking[len(y) - 3 * RATE : len(y)]]
    level = 20 * np.log10(np.sqrt(np.mean(last**2)))
    assert -27 <= level <= -19  # near the -23 dBFS target
    assert np.max(np.abs(y)) < 1.0
    gain_before = agc.gain_db
    agc.process(np.zeros(RATE * 3, dtype=np.float32))  # 3 s of silence: no pumping up of the noise
    assert agc.gain_db == gain_before


def test_automatic_volume_turns_down_a_far_too_loud_feed_without_clipping():
    speech, _, _ = _speech_and_noise(6.0, 0.0)
    agc = AutoGain()
    y = _stream(agc, np.clip(speech * 4.5, -1, 1), 800)
    assert agc.gain_db < -3
    assert np.max(np.abs(y)) < 1.0


# ---------------------------------------------------------------- solo / monitor
class FakeStream:
    def __init__(self, rate, callback):
        self.rate, self.callback, self.started, self.closed = rate, callback, False, False

    def start(self):
        self.started = True

    def close(self):
        self.closed = True

    def pull(self, frames):
        out = np.full((frames, 1), 9.0, dtype=np.float32)
        self.callback(out, frames, None, None)
        return out[:, 0]


def _listener(channel, volume=1.0):
    streams = []

    def opener(rate, cb):
        streams.append(FakeStream(rate, cb))
        return streams[-1]

    lis = ChannelListener(48000, channel, volume, opener=opener)
    return lis, streams


def test_solo_plays_only_the_chosen_channel_and_stop_releases_the_output():
    before = PORTAUDIO.outputs_open
    lis, streams = _listener(2)
    lis.start()
    assert PORTAUDIO.outputs_open == before + 1  # device rescans wait while it plays
    block = np.zeros((480, 4), dtype=np.float32)
    block[:, 2] = 0.5
    block[:, 0] = 0.9
    lis.feed(block, routed=np.full(480, 0.1, dtype=np.float32))
    out = streams[0].pull(600)
    assert np.allclose(out[:480], 0.5) and np.allclose(out[480:], 0.0)  # then silence, never stale sound
    lis.stop()
    assert streams[0].closed and PORTAUDIO.outputs_open == before


def test_listening_to_what_recognition_hears_plays_the_routed_signal():
    lis, streams = _listener(None, volume=0.5)
    lis.start()
    lis.feed(np.zeros((480, 2), dtype=np.float32), routed=np.full(480, 0.4, dtype=np.float32))
    assert np.allclose(streams[0].pull(480), 0.2)
    lis.stop()


def test_solo_stays_close_to_live_when_the_output_stalls():
    lis, streams = _listener(0)
    lis.start()
    for i in range(100):  # 1 s of input, nobody pulled
        lis.feed(np.full((480, 1), i, dtype=np.float32), routed=np.zeros(480, dtype=np.float32))
    assert lis._buffered <= 0.3 * 48000  # noqa: SLF001
    assert streams[0].pull(480)[0] >= 70  # the newest sound, not one second old
    lis.stop()


async def test_the_engine_refuses_solo_without_an_input_and_for_a_missing_channel(tmp_path, monkeypatch):
    monkeypatch.setattr("churchtranslate.audio.listen._open_stream", FakeStream)
    wav = tmp_path / "two.wav"
    sf.write(wav, np.zeros((48000 * 3, 2), dtype=np.float32), 48000)
    bus = EventBus()
    eng = AudioEngine(DeviceRegistry(), bus, SettingsStore(tmp_path / "s.json"))
    with pytest.raises(RuntimeError):
        eng.listen(0)
    await eng.start_file(wav, realtime=True)
    with pytest.raises(RoutingError):
        eng.listen(5)
    q = bus.subscribe()
    eng.listen(1)
    assert eng.describe()["listening"] == {"channel": 1, "volume": 1.0}
    assert q.get_nowait()["type"] == "audio.listening"
    await eng.stop()  # stopping the input also stops listening
    assert eng.listener is None and eng.describe()["listening"] is None


# ---------------------------------------------------------------- manufacturer integrations (interface only)
def test_mixer_names_come_only_from_a_verified_integration(monkeypatch):
    assert M.channel_labels(XR18) == {}  # nothing ships yet: the operator names the channels

    class Fake:  # TEST FIXTURE — not a real manufacturer integration
        maker, protocol_doc = "Test", "https://example.invalid/protocol"

        def __init__(self, verified):
            self.verified = verified

        def matches(self, device):
            return "XR18" in device.name

        def read(self, device, timeout_s=2.0):
            return M.MixerReport("Test", "XR18", {0: "Pastor"}, verified_on_hardware=self.verified)

    monkeypatch.setattr(M, "INTEGRATIONS", [Fake(False)])
    assert M.channel_labels(XR18) == {}  # not verified on hardware: not used
    monkeypatch.setattr(M, "INTEGRATIONS", [Fake(True)])
    assert M.channel_labels(XR18) == {0: "Pastor"}
    assert M.channel_labels(MAC) == {}
