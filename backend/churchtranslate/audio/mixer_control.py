"""Manufacturer mixer integrations (step 15, A17): the interface only.

A mixer integration talks to a mixer over its maker's OFFICIAL, published control protocol (for example a network
remote-control protocol the maker documents for its own apps). It may only READ what the mixer reports: its model,
channel names, and which channels go to USB. It never changes mixer settings: the sound engineer owns the console
(P12 §12: "Do not claim to control physical mixer settings unless a verified manufacturer integration supports it").

No integration ships yet: none could be verified without the real mixer. Until one is verified on hardware, the app
shows only what the operating system reports (name, channels), and plugins of kind "mixer" are listed but never run
(plugins/registry.py). An integration is registered here only after it is tested on the real mixer and its protocol
document is linked in `protocol_doc`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from churchtranslate.contracts import AudioDeviceInfo


@dataclass(frozen=True)
class MixerReport:
    """What a verified integration read from the mixer itself (all read-only)."""

    maker: str
    model: str
    channel_names: dict[int, str] = field(default_factory=dict)  # USB input channel (0-based) → name on the console
    verified_on_hardware: bool = False


class MixerIntegration(Protocol):
    maker: str
    protocol_doc: str  # link to the maker's official protocol document

    def matches(self, device: AudioDeviceInfo) -> bool:
        """This USB audio device is a mixer this integration knows."""
        ...

    def read(self, device: AudioDeviceInfo, timeout_s: float = 2.0) -> MixerReport | None:
        """Ask the mixer (read-only). None when it does not answer; never raises for a silent mixer."""
        ...


INTEGRATIONS: list[MixerIntegration] = []  # verified integrations only (none yet)


def integration_for(device: AudioDeviceInfo) -> MixerIntegration | None:
    return next((i for i in INTEGRATIONS if i.matches(device)), None)


def channel_labels(device: AudioDeviceInfo, timeout_s: float = 2.0) -> dict[int, str]:
    """Channel names from a verified integration, or {} (the operator names channels in Audio Studio)."""
    integ = integration_for(device)
    if integ is None:
        return {}
    report = integ.read(device, timeout_s)
    if report is None or not report.verified_on_hardware:
        return {}
    return dict(report.channel_names)
