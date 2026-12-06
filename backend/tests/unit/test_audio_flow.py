"""Sound-flow watch (owner 2026-12-06: "why audio keeps disconnecting"): live that day 41 s of the pastor never reached
the app with no warning. TEST FIXTURES: a stub session (no audio device, no models)."""

from types import SimpleNamespace

from churchtranslate.engine import AUDIO_STALL_S, SessionManager


class Bus:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def publish(self, kind, data):
        self.events.append((kind, data))


def make():
    problems: list[str] = []
    sm = SimpleNamespace(session={"session_id": "s1", "source": "device"}, transcriber=SimpleNamespace(received_s=0.0),
                         engine=SimpleNamespace(device=SimpleNamespace(name="USB Audio CODEC")), bus=Bus(), _flow=None,
                         _problem=lambda stage, msg: problems.append(msg))  # fmt: skip
    return sm, problems


def tick(sm, t):
    SessionManager.check_audio_flow(sm, now=t)  # type: ignore[arg-type]


def test_sound_that_stops_raises_a_warning_and_the_lost_seconds_are_kept():
    sm, problems = make()
    for t in range(0, 10):  # sound arrives normally
        sm.transcriber.received_s = float(t)
        tick(sm, float(t))
    assert not sm.bus.events
    for t in range(10, 51):  # 41 s: nothing arrives
        tick(sm, float(t))
    kinds = [k for k, _ in sm.bus.events]
    assert kinds == ["audio.stalled"]  # one warning, not one per second
    assert sm.bus.events[0][1]["device"] == "USB Audio CODEC"
    sm.transcriber.received_s = 10.0  # back
    tick(sm, 51.0)
    assert [k for k, _ in sm.bus.events][-1] == "audio.resumed"
    assert sm.bus.events[-1][1]["lost_s"] >= 40
    assert problems and "not heard or translated" in problems[0]


def test_a_short_hiccup_or_late_burst_is_not_reported_as_lost():
    sm, problems = make()
    sm.transcriber.received_s = 0.0
    tick(sm, 0.0)
    tick(sm, AUDIO_STALL_S - 0.5)  # shorter than the limit: no warning
    sm.transcriber.received_s = AUDIO_STALL_S - 0.5
    tick(sm, AUDIO_STALL_S - 0.4)
    assert not sm.bus.events
    tick(sm, 5.0)  # stalls ...
    sm.transcriber.received_s = 5.0  # ... then everything arrives at once: late, but nothing lost
    tick(sm, 5.1)
    assert [k for k, _ in sm.bus.events] == ["audio.stalled", "audio.resumed"]
    assert sm.bus.events[-1][1]["lost_s"] < 1
    assert problems == []


def test_file_sessions_are_not_watched():
    sm, _ = make()
    sm.session["source"] = "file:x.wav"
    for t in range(0, 20):
        tick(sm, float(t))
    assert not sm.bus.events
