"""The live voice plays only to the sound system and the phones; this computer stays silent unless the operator
presses "Hear on this computer" (owner 2026-11-18)."""

from __future__ import annotations

import threading

import numpy as np

from churchtranslate.audio.devices import is_computer_output
from churchtranslate.tts.player import RoutedPlayer


class Rec:
    def __init__(self, idx: int, log: list[int]) -> None:
        self.idx, self.log, self._stop = idx, log, threading.Event()

    def play(self, audio, sample_rate, volume) -> bool:
        self.log.append(self.idx)
        return True

    def stop(self) -> None:
        self._stop.set()


AUDIO = np.zeros(800, dtype=np.float32)  # 0.05 s at 16 kHz


def routed(system, computer, on):
    log: list[int] = []
    return RoutedPlayer(lambda i: Rec(i, log), system, computer, lambda: on[0]), log


def test_no_sound_system_and_no_button_plays_nothing_but_keeps_time():
    p, log = routed(None, 1, [False])
    assert p.play(AUDIO, 16000, 1.0) is True and log == []


def test_sound_system_always_plays_and_the_computer_only_on_request():
    on = [False]
    p, log = routed(5, 1, on)
    p.play(AUDIO, 16000, 1.0)
    assert log == [5]
    on[0] = True
    log.clear()
    p.play(AUDIO, 16000, 1.0)
    assert sorted(log) == [1, 5]


def test_button_with_only_the_computer():
    p, log = routed(None, 1, [True])
    assert p.play(AUDIO, 16000, 1.0) is True and log == [1]


def test_what_counts_as_this_computer():
    for name, transport in (("MacBook Pro Speakers", "builtin"), ("External Headphones", "builtin"),
                            ("Speakers (Realtek(R) Audio)", "unknown"), ("AirPods Pro", "bluetooth")):  # fmt: skip
        assert is_computer_output(name, transport), name
    for name, transport in (("Scarlett 2i2 USB", "usb"), ("Speakers (USB Audio CODEC )", "unknown"),
                            ("Yamaha AG06", "usb"), ("BlackHole 2ch", "virtual")):  # fmt: skip
        assert not is_computer_output(name, transport), name
