"""Audio device enumeration and hot-plug monitoring via PortAudio (sounddevice).

Backends: Core Audio on macOS; MME/DirectSound/WASAPI and ASIO on Windows (ASIO: the sounddevice wheel ships a
PortAudio build with it, loaded by `churchtranslate.audio.enable_asio`; step 15).

Limitation (verified): PortAudio snapshots the device list at initialization.
Refreshing requires re-initializing PortAudio, which would close open streams.
So `DeviceRegistry.refresh()` only re-initializes while no stream is open; while
capturing, disconnects are detected by the capture watchdog instead.

"No stream" means input AND output: the Russian voice plays through PortAudio too.
Re-initializing while it played cut every sentence short (the player saw the closed
stream as "finished" and went on to the next one) and could deadlock CoreAudio
inside `AudioUnitUninitialize` (seen live 2026-11-13). Every stream open/close and
every re-initialization therefore goes through `PORTAUDIO` (one lock + counts).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import sys
import threading
from dataclasses import dataclass

import sounddevice as sd

from churchtranslate.contracts import AudioDeviceEvent, AudioDeviceInfo, AudioOutputInfo, MetadataSource

log = logging.getLogger(__name__)

# Name fragments used only to *suggest* a manufacturer (marked INFERRED). Brand names, then model names as the
# devices name themselves over USB (church mixers and interfaces).
KNOWN_MANUFACTURERS = [
    "Behringer", "Allen & Heath", "Allen&Heath", "Yamaha", "Soundcraft", "PreSonus", "Focusrite", "Mackie", "TASCAM",
    "Roland", "Zoom", "Universal Audio", "MOTU", "RME", "Steinberg", "Midas", "Audient", "SSL", "Antelope", "Rode",
    "RØDE", "Shure", "Alesis", "Peavey", "Harbinger", "Line 6", "Native Instruments", "Arturia", "Ashly",
    "Sound Devices",
]  # fmt: skip
MODEL_HINTS = {
    "Behringer": [
        "X32",
        "M32",
        "XR18",
        "XR16",
        "XR12",
        "X18",
        "X Air",
        "XAIR",
        "Wing",
        "Flow 8",
        "Xenyx",
        "UMC",
        "U-Phoria",
        "UPHORIA",
        "QX1202",
        "Q802",
        "Xyz",
    ],
    "Midas": ["MR18", "MR12", "M32", "DM12", "HD96"],
    "Yamaha": ["MG10XU", "MG12XU", "MG06X", "MGP", "AG03", "AG06", "AG08", "TF1", "TF3", "TF5", "DM3", "Steinberg UR"],
    "Steinberg": ["UR22", "UR12", "UR24", "UR44", "UR-RT"],
    "Mackie": ["ProFX", "Onyx", "DL32", "DL16", "DLZ", "Big Knob"],
    "Allen & Heath": ["Qu-", "SQ-", "CQ-", "ZED", "Avantis", "dLive", "ZEDi"],
    "Soundcraft": ["Ui24", "Ui16", "Ui12", "Notepad", "Signature", "Mtk", "Si Impact"],
    "PreSonus": ["StudioLive", "AudioBox", "Quantum", "Studio 24c", "Studio 26c", "Studio 68c", "Revelator"],
    "Focusrite": ["Scarlett", "Clarett", "Vocaster"],
    "Universal Audio": ["Apollo", "Volt"],
    "RME": ["Fireface", "Babyface", "UCX", "Digiface"],
    "Audient": ["iD4", "iD14", "iD22", "iD44", "EVO"],
    "Rode": ["RodeCaster", "RØDECaster", "Rodecaster"],
    "TASCAM": ["Model 12", "Model 16", "Model 24", "US-", "iXR"],
    "Zoom": ["LiveTrak", "L-8", "L-12", "L-20", "PodTrak", "UAC-"],
    "MOTU": ["UltraLite", "828", "M2", "M4", "M6"],
    "Native Instruments": ["Komplete Audio"],
    "Arturia": ["MiniFuse", "AudioFuse"],
}
_ALIASES = {"Allen&Heath": "Allen & Heath", "RØDE": "Rode"}
COMMON_RATES = [16000, 22050, 32000, 44100, 48000, 88200, 96000]


def stable_device_id(host_api: str, name: str) -> str:
    digest = hashlib.sha1(f"{host_api}|{name}".encode()).hexdigest()[:12]
    return f"dev_{digest}"


def _has(lowered: str, word: str) -> bool:
    """Whole word; a model code with digits may be followed by more (UR22 -> "UR22mkII"), a plain word only by a
    digit or a separator (UMC -> "UMC404HD", but Wing does not match "Wingspan")."""
    tail = "" if any(ch.isdigit() for ch in word) else "(?![a-z])"
    head = "" if not word[0].isalnum() else "(?<![a-z0-9])"
    return re.search(rf"{head}{re.escape(word.lower())}{tail}", lowered) is not None


def infer_manufacturer(name: str) -> str | None:
    lowered = name.lower()
    for m in KNOWN_MANUFACTURERS:
        if _has(lowered, m):
            return _ALIASES.get(m, m)
    for brand, models in MODEL_HINTS.items():
        if any(_has(lowered, x) for x in models):
            return brand
    return None


def probe_sample_rates(index: int, channels: int) -> list[int]:
    rates = []
    for r in COMMON_RATES:
        try:
            sd.check_input_settings(device=index, channels=max(1, min(channels, 2)), samplerate=r)
            rates.append(r)
        except Exception:  # noqa: BLE001 - PortAudio raises various errors for unsupported rates
            continue
    return rates


_os_meta_cache: tuple[frozenset[str], dict[str, tuple[str, str | None]]] | None = None


def os_device_metadata(names: frozenset[str]) -> dict[str, tuple[str, str | None]]:
    """name -> (transport, manufacturer) as reported by the OS. macOS only (system_profiler, ~0.1 s; re-read only
    when the device list changes). Elsewhere {} — names are then the only clue (marked INFERRED)."""
    global _os_meta_cache  # noqa: PLW0603
    if sys.platform != "darwin":
        return {}
    if _os_meta_cache is not None and _os_meta_cache[0] == names:
        return _os_meta_cache[1]
    out: dict[str, tuple[str, str | None]] = {}
    try:
        raw = subprocess.run(["/usr/sbin/system_profiler", "SPAudioDataType", "-json"], capture_output=True,
                             text=True, timeout=10, check=False).stdout  # fmt: skip
        for group in json.loads(raw).get("SPAudioDataType", []):
            for it in group.get("_items", []):
                t = str(it.get("coreaudio_device_transport", "")).removeprefix("coreaudio_device_type_") or "unknown"
                out[it.get("_name", "")] = (t, it.get("coreaudio_device_manufacturer"))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        log.info("system_profiler unavailable: %s", exc)
    _os_meta_cache = (names, out)
    return out


def enumerate_input_devices(probe_rates: bool = True) -> list[AudioDeviceInfo]:
    hostapis = sd.query_hostapis()
    try:
        default_in, default_out = sd.default.device
    except Exception:  # noqa: BLE001
        default_in, default_out = -1, -1
    devices: list[AudioDeviceInfo] = []
    all_devs = sd.query_devices()
    meta = os_device_metadata(frozenset(str(d["name"]) for d in all_devs))
    for i, d in enumerate(all_devs):
        if d["max_input_channels"] <= 0:
            continue
        host = hostapis[d["hostapi"]]["name"]
        transport, os_maker = meta.get(d["name"], ("unknown", None))
        guessed = infer_manufacturer(d["name"]) or (infer_manufacturer(os_maker) if os_maker else None)
        manufacturer = os_maker or guessed
        source = (
            MetadataSource.VERIFIED
            if os_maker
            else (MetadataSource.INFERRED if guessed else MetadataSource.UNAVAILABLE)
        )
        devices.append(
            AudioDeviceInfo(
                device_id=stable_device_id(host, d["name"]),
                index=i,
                name=d["name"],
                host_api=host,
                max_input_channels=d["max_input_channels"],
                max_output_channels=d["max_output_channels"],
                default_sample_rate=d["default_samplerate"],
                supported_sample_rates=probe_sample_rates(i, d["max_input_channels"]) if probe_rates else [],
                is_default_input=(i == default_in),
                is_default_output=(i == default_out),
                manufacturer=manufacturer,
                manufacturer_source=source,
                likely_mixer_or_interface=d["max_input_channels"] > 2 or guessed is not None,
                transport=transport,
            )
        )
    return devices


# This computer's own sound (owner 2026-11-18: "when I click Start session the computer needs to stay silent").
COMPUTER_OUTPUT = ("macbook", "built-in", "builtin", "internal", "imac", "studio display", "display audio", "realtek",
                   "speakers", "headphones", "airpods", "bluetooth", "hands-free", "hdmi", "displayport")  # fmt: skip
COMPUTER_TRANSPORT = ("builtin", "bluetooth", "bluetoothle", "hdmi", "displayport")


def is_computer_output(name: str, transport: str = "unknown") -> bool:
    """This computer's speakers or the operator's headphones, not the church sound system (mixer, interface,
    transmitter). A USB device is always the sound system, even when Windows calls it "Speakers (USB Audio …)"."""
    n = name.lower()
    if "usb" in n:
        return False
    return transport in COMPUTER_TRANSPORT or any(w in n for w in COMPUTER_OUTPUT)


@dataclass(frozen=True)
class OutputRoute:
    system_index: int | None = None  # the sound system output (mixer / interface / transmitter); None = none
    system_name: str | None = None
    computer_index: int | None = None  # this computer's own speakers/headphones; None = none found
    computer_name: str | None = None


def route_outputs(chosen_index: int | None) -> OutputRoute:
    """Where the voice may play. The chosen output (or, with none chosen, the system default) is the sound system
    unless it is this computer's own speakers; those play only when the operator asks (Hear on this computer)."""
    with PORTAUDIO.lock:
        all_devs = sd.query_devices()
        try:
            default_out = int(sd.default.device[1])
        except Exception:  # noqa: BLE001
            default_out = -1
    meta = os_device_metadata(frozenset(str(d["name"]) for d in all_devs))
    outs = [i for i, d in enumerate(all_devs) if d["max_output_channels"] > 0]

    def computer(i: int) -> bool:
        name = str(all_devs[i]["name"])
        return is_computer_output(name, meta.get(name, ("unknown", None))[0])

    target = chosen_index if chosen_index in outs else (default_out if default_out in outs else None)
    system = target if target is not None and not computer(target) else None
    if target is not None and computer(target):
        comp: int | None = target
    else:  # the built-in speakers first, then any other computer output
        builtin = [i for i in outs if computer(i) and meta.get(str(all_devs[i]["name"]), ("", None))[0] == "builtin"]
        comp = next(iter(builtin or [i for i in outs if computer(i)]), None)
    name = lambda i: None if i is None else str(all_devs[i]["name"])  # noqa: E731
    return OutputRoute(system, name(system), comp, name(comp))


# Windows lists one output once per driver. DirectSound converts mono and sample rates itself, so the voice opens on
# every device; MME cuts names at 31 letters; WASAPI and WDM-KS refuse a format the device does not run at.
WINDOWS_OUTPUT_APIS = ("Windows DirectSound", "MME", "Windows WASAPI")
WINDOWS_ALIASES = ("primary sound driver", "microsoft sound mapper")  # "the default output" under another name


def enumerate_outputs() -> list[AudioOutputInfo]:
    """Every output of every driver (a saved choice must be found again whatever driver it came from)."""
    hostapis = sd.query_hostapis()
    all_devs = sd.query_devices()
    try:
        default_out = int(sd.default.device[1])
    except Exception:  # noqa: BLE001
        default_out = -1
    # DirectSound calls its default "Primary Sound Driver"; MME gives the real name (cut at 31 letters)
    mme = next((int(h["default_output_device"]) for h in hostapis if h["name"] == "MME"), -1)
    mme_name = str(all_devs[mme]["name"]) if mme >= 0 else None
    meta = os_device_metadata(frozenset(str(d["name"]) for d in all_devs))
    out = []
    for i, d in enumerate(all_devs):
        if d["max_output_channels"] <= 0:
            continue
        name, api = str(d["name"]), hostapis[d["hostapi"]]
        windows = api["name"] in WINDOWS_OUTPUT_APIS  # each Windows driver names the same default itself
        out.append(AudioOutputInfo(
            device_id=stable_device_id(api["name"], name), index=i, name=name, host_api=api["name"],
            is_default=name.startswith(mme_name) if windows and mme_name else i == default_out,
            this_computer=is_computer_output(name, meta.get(name, ("unknown", None))[0])))  # fmt: skip
    return out


def outputs_to_offer(outs: list[AudioOutputInfo], chosen_id: str | None = None) -> list[AudioOutputInfo]:
    """Each output once. On Windows: one driver only, plus the saved choice if it came from another driver."""
    api = next((a for a in WINDOWS_OUTPUT_APIS if any(o.host_api == a for o in outs)), None)
    if api is None:
        return outs
    return [o for o in outs if o.device_id == chosen_id
            or (o.host_api == api and not o.name.lower().startswith(WINDOWS_ALIASES))]  # fmt: skip


def diff_devices(old: dict[str, AudioDeviceInfo], new: dict[str, AudioDeviceInfo]) -> list[AudioDeviceEvent]:
    events: list[AudioDeviceEvent] = []
    for did, dev in new.items():
        if did not in old:
            events.append(AudioDeviceEvent(kind="added", device=dev))
        elif (old[did].max_input_channels, old[did].default_sample_rate) != (
            dev.max_input_channels,
            dev.default_sample_rate,
        ):
            events.append(AudioDeviceEvent(kind="changed", device=dev))
    for did, dev in old.items():
        if did not in new:
            events.append(AudioDeviceEvent(kind="removed", device=dev.model_copy(update={"connected": False})))
    return events


class PortAudioGuard:
    """One lock for opening/closing streams and for re-initializing PortAudio, plus a count of open output
    streams (the Russian voice). Input streams are counted by `DeviceRegistry.streams_open`."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.outputs_open = 0


PORTAUDIO = PortAudioGuard()


class DeviceRegistry:
    """Tracks the device list and reports changes. Thread-safe.

    Readers never wait for a scan: the device dict is replaced as a whole, so `devices()`/`get()` read the last
    complete list without the lock (they are called on the event loop; a scan can take seconds)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._devices: dict[str, AudioDeviceInfo] = {}
        self._outputs: dict[str, AudioOutputInfo] = {}
        self.streams_open = 0  # maintained by capture sources

    def devices(self) -> list[AudioDeviceInfo]:
        return list(self._devices.values())

    def get(self, device_id: str) -> AudioDeviceInfo | None:
        return self._devices.get(device_id)

    def outputs(self, chosen_id: str | None = None) -> list[AudioOutputInfo]:
        return outputs_to_offer(list(self._outputs.values()), chosen_id)

    def output(self, device_id: str) -> AudioOutputInfo | None:
        return self._outputs.get(device_id)

    def refresh(self, probe_rates: bool = True) -> list[AudioDeviceEvent] | None:
        """Re-scan devices. Returns None if skipped because a stream (input or output) is open."""
        with self._lock, PORTAUDIO.lock:
            if self.streams_open > 0 or PORTAUDIO.outputs_open > 0:
                return None
            if self._devices:  # PortAudio must be re-initialized to see hot-plugged devices
                sd._terminate()  # noqa: SLF001 - documented sounddevice workaround for hot-plug
                sd._initialize()  # noqa: SLF001
            new = {d.device_id: d for d in enumerate_input_devices(probe_rates)}
            if not probe_rates:  # keep previously probed rates
                for did, dev in new.items():
                    if did in self._devices:
                        dev.supported_sample_rates = self._devices[did].supported_sample_rates
            events = diff_devices(self._devices, new) if self._devices else []
            self._devices = new
            self._outputs = {o.device_id: o for o in enumerate_outputs()}
            return events
