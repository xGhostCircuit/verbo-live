from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from churchtranslate.asr.base import RecognizedWord
from churchtranslate.asr.stabilizer import HypothesisStabilizer
from churchtranslate.audio.devices import diff_devices, infer_manufacturer, stable_device_id
from churchtranslate.audio.routing import (
    ActivityTracker,
    RoutingError,
    channel_levels,
    route_to_mono,
    validate_routing,
)
from churchtranslate.contracts import (
    AudioDeviceInfo,
    AudioRoutingProfile,
    ChannelConfig,
    FinalTranscriptSegment,
    GpuInfo,
    InvalidTransition,
    PerformanceProfile,
    RoutingMode,
    SegmentState,
)
from churchtranslate.hardware.detect import detect_hardware, recommend
from churchtranslate.sessions.export import export_session
from churchtranslate.sessions.store import SessionStore
from churchtranslate.settings.store import SettingsStore


def W(text, s, e):
    return RecognizedWord(text, s, e, 0.9)


# ------------------------------------------------------------------ state machine
def _seg(seq=0, text="Grace is not earned.", start=0.0, end=1.0) -> FinalTranscriptSegment:
    return FinalTranscriptSegment(
        session_id="s", sequence=seq, start_s=start, end_s=end, verbatim_text=text, readable_text=text,
        words=[], asr_provider="t", asr_model="t",
    )  # fmt: skip


def test_segment_state_machine_allows_pipeline_path_and_records_history():
    seg = _seg()
    for st in [SegmentState.SEGMENTED, SegmentState.PREPARED, SegmentState.COMMITTED, SegmentState.SYNTHESIZED,
               SegmentState.DELIVERED]:  # fmt: skip
        seg.transition(st)
    assert seg.state == SegmentState.DELIVERED
    assert len(seg.history) == 5


def test_segment_cannot_skip_verification_or_be_dropped_silently():
    seg = _seg()
    with pytest.raises(InvalidTransition):
        seg.transition(SegmentState.SYNTHESIZED)  # cannot skip translation/commit
    seg.transition(SegmentState.FAILED)
    with pytest.raises(InvalidTransition):
        seg.transition(SegmentState.DELIVERED)  # failed segments must be retried, not marked delivered
    seg.transition(SegmentState.PREPARED)  # retry path exists


# ------------------------------------------------------------------ settings
def test_settings_defaults_persist_and_reload():
    s = SettingsStore()
    assert s.settings.asr.provider == "auto"
    s.update({"asr": {"step_s": 1.5}, "general": {"theme": "light"}})
    again = SettingsStore()
    assert again.settings.asr.step_s == 1.5
    assert again.settings.general.theme == "light"
    assert again.settings.asr.max_window_s == 15.0  # untouched fields keep defaults


def test_settings_reject_invalid_values_without_writing():
    s = SettingsStore()
    with pytest.raises(ValueError):
        s.update({"asr": {"step_s": 99}})
    assert not s.path.exists()


def test_settings_recover_from_corruption_using_backup():
    s = SettingsStore()
    s.update({"general": {"default_session_name": "First"}})
    s.update({"general": {"default_session_name": "Second"}})  # backup now holds "First"
    s.path.write_text("{ not json")
    recovered = SettingsStore()
    assert recovered.recovered_from_corruption
    assert recovered.settings.general.default_session_name == "First"
    assert s.path.with_suffix(".json.corrupt").exists()


def test_settings_from_newer_version_are_not_silently_downgraded():
    s = SettingsStore()
    s.path.parent.mkdir(parents=True, exist_ok=True)
    s.path.write_text(json.dumps({"schema_version": 999}))
    assert SettingsStore().recovered_from_corruption


def test_settings_reset_section():
    s = SettingsStore()
    s.update({"asr": {"step_s": 2.0}, "general": {"theme": "light"}})
    s.reset("asr")
    assert s.settings.asr.step_s == 1.0
    assert s.settings.general.theme == "light"


# ------------------------------------------------------------------ stabilizer
def test_local_agreement_commits_only_words_confirmed_by_two_passes():
    st = HypothesisStabilizer()
    assert st.insert([W("For", 0, 0.3), W("Go", 0.3, 0.5)], 0) == []
    got = st.insert([W("For", 0, 0.3), W("God", 0.3, 0.6), W("so", 0.6, 0.8)], 0)
    assert [w.text for w in got] == ["For"]  # "Go" vs "God" disagree -> not committed
    got = st.insert([W("For", 0, 0.3), W("God", 0.3, 0.6), W("so", 0.6, 0.8), W("loved", 0.8, 1.1)], 0)
    assert [w.text for w in got] == ["God", "so"]
    assert [w.text for w in st.provisional] == ["loved"]


def test_overlapping_windows_never_duplicate_committed_words():
    st = HypothesisStabilizer()
    st.insert([W("Grace", 0, 0.4), W("is", 0.4, 0.6), W("not", 0.6, 0.9)], 0)
    st.insert([W("Grace", 0, 0.4), W("is", 0.4, 0.6), W("not", 0.6, 0.9), W("earned.", 0.9, 1.3)], 0)
    # Window was trimmed to start at 0.5 s; model re-hears "not" with shifted timing.
    st.insert([W("not", 0.12, 0.4), W("earned.", 0.4, 0.8), W("It", 1.0, 1.1)], 0.5)
    st.insert([W("not", 0.11, 0.4), W("earned.", 0.4, 0.8), W("It", 1.0, 1.1), W("is", 1.1, 1.2)], 0.5)
    texts = [w.text for w in st.committed]
    assert texts == ["Grace", "is", "not", "earned.", "It"]


def test_flush_commits_remaining_heard_words():
    st = HypothesisStabilizer()
    st.insert([W("Amen.", 0, 0.5)], 0)
    assert [w.text for w in st.flush()] == ["Amen."]
    assert st.provisional == []


def test_agreement_ignores_punctuation_and_case_differences():
    st = HypothesisStabilizer()
    st.insert([W("john", 0, 0.3), W("3", 0.3, 0.5)], 0)
    got = st.insert([W("John", 0, 0.3), W("3,", 0.3, 0.5), W("16.", 0.5, 0.8)], 0)
    assert [w.text for w in got] == ["John", "3,"]


# ------------------------------------------------------------------ routing
def test_routing_single_stereo_and_custom_mix():
    block = np.zeros((4, 4), dtype=np.float32)
    block[:, 0], block[:, 1], block[:, 2] = 0.5, 0.25, 0.9
    single = AudioRoutingProfile(mode=RoutingMode.SINGLE, selected_channels=[2])
    assert np.allclose(route_to_mono(block, single), 0.9)
    stereo = AudioRoutingProfile(mode=RoutingMode.STEREO_PAIR, selected_channels=[0, 1])
    assert np.allclose(route_to_mono(block, stereo), 0.375)
    mix = AudioRoutingProfile(
        mode=RoutingMode.CUSTOM_MIX, selected_channels=[0, 2],
        channel_configs=[ChannelConfig(channel=2, muted=True), ChannelConfig(channel=0, gain_db=6.0206)],
    )  # fmt: skip
    assert np.allclose(route_to_mono(block, mix), 0.5, atol=1e-3)  # (0.5*2 + 0)/2


def test_routing_validation_rejects_missing_channels():
    with pytest.raises(RoutingError, match="do not exist"):
        validate_routing(AudioRoutingProfile(selected_channels=[3]), available_channels=2)
    with pytest.raises(RoutingError, match="exactly two"):
        validate_routing(AudioRoutingProfile(mode=RoutingMode.STEREO_PAIR, selected_channels=[0]), 8)


def test_channel_levels_and_clipping():
    block = np.zeros((480, 2), dtype=np.float32)
    block[:, 1] = 1.0
    lv = channel_levels(block, active_dbfs=-50)
    assert lv[0].rms_dbfs == -120.0 and not lv[0].active
    assert lv[1].clipping and lv[1].active


def test_activity_tracker_ranks_channel_with_bursty_signal_first():
    rng = np.random.default_rng(1)
    tr = ActivityTracker(channels=8)
    for i in range(60):
        block = rng.normal(0, 0.001, (480, 8)).astype(np.float32)  # noise floor on all
        if i % 3:
            block[:, 5] += rng.normal(0, 0.2, 480).astype(np.float32)  # "speech" on channel 6
        tr.update(channel_levels(block, -50))
    sugg = tr.suggestions({5: "Pastor"})
    assert sugg[0].channel == 5 and sugg[0].label == "Pastor"
    assert all(s.channel == 5 for s in sugg)


# ------------------------------------------------------------------ devices / hardware
def _dev(name, ch=2, rate=48000.0):
    return AudioDeviceInfo(device_id=stable_device_id("Core Audio", name), index=0, name=name, host_api="Core Audio",
                           max_input_channels=ch, max_output_channels=0, default_sample_rate=rate)  # fmt: skip


def test_manufacturer_inference_is_conservative():
    assert infer_manufacturer("Scarlett 18i20 USB") == "Focusrite"
    assert infer_manufacturer("X32 / Behringer USB") == "Behringer"
    assert infer_manufacturer("USB Audio CODEC") is None  # generic names are not guessed


def test_device_diff_detects_hotplug_and_channel_changes():
    a, b = _dev("Mic"), _dev("Mixer", ch=16)
    old = {a.device_id: a}
    new = {a.device_id: a.model_copy(update={"max_input_channels": 1}), b.device_id: b}
    kinds = sorted((e.kind, e.device.name) for e in diff_devices(old, new))
    assert kinds == [("added", "Mixer"), ("changed", "Mic")]
    removed = diff_devices(new, {})
    assert {e.kind for e in removed} == {"removed"} and not removed[0].device.connected


def test_profile_recommendation_table():
    assert recommend(65536, True, [], True)[0] == PerformanceProfile.HIGH_PERFORMANCE
    assert recommend(16384, True, [], True)[0] == PerformanceProfile.BALANCED
    cuda = [GpuInfo(vendor="NVIDIA", name="RTX 4060", memory_mb=8188, backend="cuda")]
    assert recommend(32768, False, cuda, False)[0] == PerformanceProfile.BALANCED
    prof, _basis, warnings = recommend(16384, False, [], False)
    assert prof == PerformanceProfile.LIGHTWEIGHT and warnings


def test_detect_hardware_runs_on_this_machine():
    hw = detect_hardware()
    assert hw.ram_total_mb > 0 and hw.cpu


# ------------------------------------------------------------------ storage / export
def test_session_store_is_append_only_and_rejects_duplicates():
    st = SessionStore()
    st.create_session("s", "Test", "file:x", "t", "t")
    st.add_segment(_seg(0))
    with pytest.raises(sqlite3.IntegrityError):
        st.add_segment(_seg(0, text="duplicate"))
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        st._db.execute("UPDATE segments SET verbatim_text='rewritten'")  # noqa: SLF001
    assert [s.verbatim_text for s in st.segments("s")] == ["Grace is not earned."]


def test_crashed_live_sessions_are_marked_interrupted():
    SessionStore().create_session("s", "Test", "device", "t", "t")
    assert SessionStore().list_sessions()[0]["status"] == "interrupted"


def test_export_formats():
    segs = [_seg(0, "First.", 0.5, 1.25), _seg(1, "Second.", 3661.0, 3662.5)]
    srt, _ = export_session(segs, "srt")
    assert "1\n00:00:00,500 --> 00:00:01,250\nFirst." in srt
    vtt, _ = export_session(segs, "vtt")
    assert vtt.startswith("WEBVTT") and "01:01:01.000 --> 01:01:02.500" in vtt


def test_intentional_repetition_is_preserved_not_deduplicated():
    st = HypothesisStabilizer()
    first = [W("Praise", 0, 0.3), W("the", 0.3, 0.4), W("Lord.", 0.4, 0.8)]
    st.insert(first, 0)
    st.insert([*first, W("Praise", 1.0, 1.3)], 0)
    hyp = [*first, W("Praise", 1.0, 1.3), W("the", 1.3, 1.4), W("Lord.", 1.4, 1.8), W("Amen.", 2.0, 2.4)]
    st.insert(hyp, 0)
    st.insert(hyp, 0)
    assert [w.text for w in st.committed] == ["Praise", "the", "Lord.", "Praise", "the", "Lord.", "Amen."]


def test_hypothesis_that_skips_committed_words_does_not_lose_new_words():
    # Real failure seen with Whisper: committed words absent from the new pass, bogus start time.
    st = HypothesisStabilizer()
    a = [W("For", 0, 0.14), W("God", 0.14, 0.34), W("so", 0.34, 0.6), W("loved", 0.6, 0.84), W("the", 0.84, 1.0)]
    st.insert(a, 0)
    st.insert([*a, W("world,", 1.0, 1.3)], 0)
    st.insert([W("world,", 0.0, 0.72), W("that", 1.56, 1.74)], 0)
    st.insert([W("world,", 0.0, 0.70), W("that", 1.60, 1.74), W("he", 1.74, 1.86)], 0)
    assert [w.text for w in st.committed] == ["For", "God", "so", "loved", "the", "world,", "that"]


def test_symbol_only_tokens_can_be_agreed_on():
    # Real sermon stall: Whisper emitted "90" "%" and "%" normalized to "" -> never committed.
    st = HypothesisStabilizer()
    h = [W("90", 0, 0.3), W("%", 0.3, 0.5), W("continue", 0.5, 0.9), W("fostering.", 0.9, 1.4)]
    st.insert(h, 0)
    st.insert([*h, W("It", 1.6, 1.8)], 0)
    assert [w.text for w in st.committed] == ["90", "%", "continue", "fostering."]


@pytest.mark.parametrize(
    ("committed", "new"),
    [
        # Real omissions from the 2026-11-04 sermon before the fix:
        ("was recently baptized in her church.", "she now identifies by her biological gender"),
        ("in this area of ministry.", "At that time we had five of our own biological children."),
        ("someone will surely step in.", "But if someone is in the woods and they hear"),
    ],
)
def test_common_word_in_new_speech_is_not_mistaken_for_overlap(committed, new):
    st = HypothesisStabilizer()
    old = [W(t, i * 0.3, i * 0.3 + 0.25) for i, t in enumerate(committed.split())]
    st.insert(old, 0)
    st.insert(old, 0)
    assert [w.text for w in st.committed] == committed.split()
    # Window was trimmed at the sentence end; the new pass hears only new speech.
    off = old[-1].end
    hyp = [W(t, 0.2 + i * 0.3, 0.45 + i * 0.3) for i, t in enumerate(new.split())]
    st.insert(hyp, off)
    st.insert([*hyp, W("next", 9.0, 9.2)], off)
    assert [w.text for w in st.committed][len(old) :] == new.split()


def test_varied_rehearing_of_committed_words_is_not_duplicated():
    # Real duplicate (2026-11-04 sermon): window re-heard committed words with extra
    # repetitions ("I could I could", "and and"); both copies were kept.
    st = HypothesisStabilizer()
    committed = ["I", "could", "approach", "this", "from", "a", "logical", "standpoint"]
    old = [W(t, i * 0.3, i * 0.3 + 0.25) for i, t in enumerate(committed)]
    st.insert(old, 0)
    st.insert(old, 0)
    variant = ["I", "could", "I", "could", "approach", "this", "from", "a", "logical", "standpoint"]
    # same audio span, so the variant's words are squeezed into the same time range
    end = old[-1].end
    hyp = [W(t, i * end / len(variant), (i + 1) * end / len(variant) - 0.02) for i, t in enumerate(variant)]
    nxt = [W("and", end + 0.1, end + 0.3), W("look", end + 0.3, end + 0.5), W("at", end + 0.5, end + 0.6)]
    st.insert(hyp + nxt, 0)
    st.insert(hyp + nxt + [W("statistics", end + 0.6, end + 1.2)], 0)
    assert [w.text for w in st.committed] == [*committed, "and", "look", "at"]


def test_russian_export_marks_failed_translations_instead_of_dropping_them():
    from churchtranslate.contracts import ThoughtTranslation, TranslationStatus  # noqa: PLC0415

    ok = ThoughtTranslation(
        session_id="s",
        sequence=0,
        source_segment_ids=["a"],
        start_s=0,
        end_s=1,
        en_text="God is good.",
        ru_text="Бог благ.",
        status=TranslationStatus.TRANSLATED,
    )
    bad = ThoughtTranslation(session_id="s", sequence=1, source_segment_ids=["b"], start_s=1, end_s=2,
                             en_text="All the time.", status=TranslationStatus.FAILED)  # fmt: skip
    txt, _ = export_session([], "txt", [ok, bad], "ru")
    assert "Бог благ." in txt and "All the time." in txt and "перевод не выполнен" in txt
    srt, _ = export_session([], "srt", [ok, bad], "both")
    assert "Бог благ.\nGod is good." in srt


def test_serve_never_writes_the_operator_token_to_a_log(monkeypatch, capsys):
    import io  # noqa: PLC0415
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415

    from churchtranslate import cli  # noqa: PLC0415

    monkeypatch.setattr("churchtranslate.api.app.operator_token", lambda: "SECRET-TOKEN")
    monkeypatch.setattr("churchtranslate.api.app.create_app", lambda token: None)
    fake_server = types.SimpleNamespace(run=lambda: None)
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(Config=lambda *a, **k: None,
                                                                      Server=lambda c: fake_server))  # fmt: skip
    monkeypatch.setattr(sys, "stdout", io.StringIO())  # not a TTY, like the desktop app's log file
    cli.cmd_serve(types.SimpleNamespace(port=8765, no_browser=True))
    assert "SECRET-TOKEN" not in sys.stdout.getvalue()


def test_tokens_are_redacted_from_all_log_lines(caplog):
    import logging  # noqa: PLC0415

    from churchtranslate import logsafe  # noqa: PLC0415

    logsafe.install()
    with caplog.at_level(logging.INFO):
        logging.getLogger("uvicorn.error").info(
            '%s - "WebSocket /ws/operator?token=%s" [accepted]', "127.0.0.1", "abcDEF123_-x"
        )
        logging.getLogger("uvicorn.access").info("GET /#token=SECRET123 x-operator-token: SECRET456")
    text = caplog.text
    assert "abcDEF123" not in text and "SECRET123" not in text and "SECRET456" not in text
    assert text.count("[REDACTED]") == 3


def test_operator_token_file_is_private_and_stable(isolated_data_dir):
    import os  # noqa: PLC0415
    import sys  # noqa: PLC0415

    from churchtranslate.api.app import operator_token  # noqa: PLC0415

    first = operator_token()
    assert len(first) >= 32 and operator_token() == first  # made once, then reused
    if sys.platform != "win32":
        p = isolated_data_dir / "operator.token"
        assert os.stat(p).st_mode & 0o777 == 0o600
        p.chmod(0o644)  # a file from an older version is locked down on the next start
        operator_token()
        assert os.stat(p).st_mode & 0o777 == 0o600
