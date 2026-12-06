"""Listener hub + phone app (step 10). Uses test fixture audio (silence/tones), not a real voice."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from churchtranslate.contracts import SpeechSegment, SpeechStatus, ThoughtTranslation, TranslationStatus
from churchtranslate.listener import hub as hub_mod
from churchtranslate.listener.app import create_listener_app
from churchtranslate.listener.hub import ListenerHub
from churchtranslate.listener.network import _usable, lan_addresses, listener_urls


def tr(n: int, ru: str | None = "Привет", status=TranslationStatus.TRANSLATED, sid="ses_1") -> ThoughtTranslation:
    return ThoughtTranslation(thought_id=f"thg_{n}", session_id=sid, sequence=n, source_segment_ids=[], start_s=n,
                              end_s=n + 1, en_text=f"Hello {n}", ru_text=ru, status=status)  # fmt: skip


def seg(n: int, status: SpeechStatus, sid="ses_1") -> SpeechSegment:
    return SpeechSegment(thought_id=f"thg_{n}", session_id=sid, sequence=n, text="Привет", spoken_text="Привет",
                         voice_id="tone", status=status)  # fmt: skip


TONE = np.zeros(48000, dtype=np.float32)


async def test_timeline_events_are_numbered_and_audio_is_shared():
    h = ListenerHub()
    h.session_started("ses_1", "Утреннее служение")
    h.translation(tr(0, status=TranslationStatus.PENDING))  # pending: phones see nothing yet
    h.translation(tr(0))
    await h.speech(seg(0, SpeechStatus.PLAYING), TONE, 48000)
    await h.speech(seg(0, SpeechStatus.SPOKEN), None, 0)
    types = [e["type"] for e in h.buffer]
    assert types == ["session", "sentence", "speak", "spoken"]
    assert [e["seq"] for e in h.buffer] == [1, 2, 3, 4]
    speak = h.buffer[2]["data"]
    aid = speak["audio"].removeprefix("/audio/").removesuffix(".mp3")
    assert h.audio[aid][:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3") or h.audio[aid][0] == 0xFF
    assert speak["duration_s"] == 1.0


async def test_other_sessions_and_wrong_ids_are_ignored():
    h = ListenerHub()
    h.translation(tr(0))  # no session yet
    h.session_started("ses_1", "")
    h.translation(tr(1, sid="ses_other"))
    await h.speech(seg(1, SpeechStatus.PLAYING, sid="ses_other"), TONE, 48000)
    assert [e["type"] for e in h.buffer] == ["session"]


def test_resume_replays_missed_events_or_asks_for_snapshot(monkeypatch):
    monkeypatch.setattr(hub_mod, "REPLAY", 5)
    h = ListenerHub()
    h.buffer = hub_mod.deque(maxlen=5)
    h.session_started("ses_1", "")
    for n in range(3):
        h.translation(tr(n))
    assert [e["seq"] for e in h.since(2)] == [3, 4]
    assert h.since(4) == []
    for n in range(3, 10):
        h.translation(tr(n))
    assert h.since(1) is None  # too old: phone reloads the snapshot


def test_english_removed_when_operator_turns_it_off():
    allow = {"v": True}
    h = ListenerHub(lambda: allow["v"])
    h.session_started("ses_1", "")
    h.translation(tr(0))
    assert h.public(h.buffer[-1])["data"]["en"] == "Hello 0"
    allow["v"] = False
    assert "en" not in h.public(h.buffer[-1])["data"]
    assert all("en" not in s for s in h.snapshot()["sentences"])


def test_correction_updates_the_same_sentence():
    h = ListenerHub()
    h.session_started("ses_1", "")
    h.translation(tr(0, ru="Привет"))
    h.translation(tr(0, ru="Здравствуйте"))
    assert [s["ru"] for s in h.snapshot()["sentences"]] == ["Здравствуйте"]


def test_slow_phone_gets_reset_instead_of_growing_memory(monkeypatch):
    monkeypatch.setattr(hub_mod, "CLIENT_QUEUE", 3)
    h = ListenerHub()
    c = h.connect()
    assert c is not None
    h.session_started("ses_1", "")
    for n in range(5):
        h.translation(tr(n))
    items = [c.queue.get_nowait() for _ in range(c.queue.qsize())]
    assert any(i and i["type"] == "reset" for i in items) and len(items) <= 3


def test_listener_app_has_no_operator_routes_and_streams_the_timeline():
    h = ListenerHub()
    app = create_listener_app(h)
    with TestClient(app, base_url="http://192.168.1.20:8780") as c:
        page = c.get("/")
        assert page.status_code == 200 and "Начать слушать" in page.text
        assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
        for path in ["/api/settings", "/api/sessions", "/api/speech/status", "/api/events", "/docs", "/openapi.json",
                     "/api/listener/status", "/assets/index.js"]:  # fmt: skip
            assert c.get(path).status_code == 404, path
        assert c.patch("/api/settings", json={}).status_code in (404, 405)
        assert c.get("/silence.mp3").headers["content-type"] == "audio/mpeg"
        assert c.get("/audio/../../etc.mp3").status_code == 404
        h.session_started("ses_1", "Служение")
        with c.websocket_connect("/ws") as ws:
            assert ws.receive_json() == {"type": "hello", "data": {"path": "local"}}
            first = ws.receive_json()
            assert first["type"] == "snapshot" and first["data"]["session"]["name"] == "Служение"
            h.translation(tr(0))
            ev = ws.receive_json()
            assert ev["type"] == "sentence" and ev["data"]["ru"] == "Привет"
            assert h.stats()["local"] == 1
        # reconnect from the last number seen: only what was missed
        h.translation(tr(1))
        with c.websocket_connect(f"/ws?after={ev['seq']}&session=ses_1") as ws:
            ws.receive_json()  # hello
            again = ws.receive_json()
            assert again["type"] == "sentence" and again["data"]["id"] == "thg_1"


async def test_audio_download_and_unknown_audio():
    h = ListenerHub()
    h.session_started("ses_1", "")
    h.translation(tr(0))
    await h.speech(seg(0, SpeechStatus.PLAYING), TONE, 48000)
    url = h.buffer[-1]["data"]["audio"]
    with TestClient(create_listener_app(h), base_url="http://10.0.0.5:8780") as c:
        r = c.get(url)
        assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg" and len(r.content) > 100
        assert c.get("/audio/0-deadbeef.mp3").status_code == 404
    assert h.served_bytes == len(r.content)


def test_lan_addresses_exclude_loopback_and_link_local():
    for a in lan_addresses():
        assert not a["ip"].startswith(("127.", "169.254."))
    urls = listener_urls(8780)
    assert all(u["url"].endswith(":8780/") for u in urls)


def test_vpn_and_tunnel_addresses_are_not_offered_to_phones():
    assert _usable("192.168.1.20", "en0")
    assert not _usable("10.8.0.2", "utun10")
    assert not _usable("100.101.102.103", "en0")  # Tailscale range
    assert not _usable("169.254.3.4", "en0")


def test_cloudflare_path_needs_cf_headers_and_a_local_peer():
    from types import SimpleNamespace  # noqa: PLC0415

    from churchtranslate.listener.app import path_of  # noqa: PLC0415

    def sock(host, headers):
        return SimpleNamespace(client=SimpleNamespace(host=host), headers=headers)

    assert path_of(sock("127.0.0.1", {"cf-ray": "8a1b"})) == "remote"  # cloudflared on this computer
    assert path_of(sock("192.168.1.30", {"cf-ray": "fake"})) == "local"  # a LAN phone cannot pretend
    assert path_of(sock("127.0.0.1", {})) == "local"


def test_round_trip_times_are_reported_only_once_measured():
    h = ListenerHub()
    c = h.connect("remote")
    assert c is not None
    assert h.stats()["remote_rtt_ms"] is None
    c.rtt_ms.extend([80, 120, 95])
    st = h.stats()
    assert st["remote"] == 1 and st["remote_rtt_ms"] == 95 and st["local_rtt_ms"] is None


def ru_en(n: int) -> ThoughtTranslation:
    """Russian → English (RE7): en_text holds the Russian source, ru_text the English interpretation."""
    from churchtranslate.contracts import ScriptureInfo  # noqa: PLC0415

    return ThoughtTranslation(thought_id=f"thg_{n}", session_id="ses_1", sequence=n, source_segment_ids=[], start_s=n,
                              end_s=n + 1, en_text="Бог есть любовь, Римлянам 5:8.", ru_text="God is love, Romans 5:8.",
                              status=TranslationStatus.TRANSLATED, source_language="ru", target_language="en",
                              scripture=[ScriptureInfo(en_ref="Romans 5:8", syn_ref="Римлянам 5:8",
                                                       renumbered=False)])  # fmt: skip


def test_russian_to_english_phones_get_english_with_optional_russian():
    allow = {"v": True}
    h = ListenerHub(lambda: allow["v"])
    h.session_started("ses_1", "Sunday", "en")
    assert h.session["target"] == "en"
    h.translation(ru_en(0))
    d = h.public(h.buffer[-1])["data"]
    assert (d["en"], d["ru"], d["refs"]) == (
        "God is love, Romans 5:8.",
        "Бог есть любовь, Римлянам 5:8.",
        ["Romans 5:8"],
    )
    allow["v"] = False  # operator: no Russian text on phones → the pastor's Russian is removed, English stays
    d = h.public(h.buffer[-1])["data"]
    assert "ru" not in d and d["en"] == "God is love, Romans 5:8."
    assert all("ru" not in s and s["en"] for s in h.snapshot()["sentences"])


def test_english_to_russian_session_info_is_unchanged():
    h = ListenerHub()
    h.session_started("ses_1", "Sunday")
    assert set(h.session) == {"id", "name", "live", "started"}


def test_phone_page_has_an_english_version():
    from pathlib import Path  # noqa: PLC0415

    static = Path(hub_mod.__file__).parent / "static"
    js, page = (static / "listen.js").read_text("utf-8"), (static / "index.html").read_text("utf-8")
    keys = set(__import__("re").findall(r'data-i18n(?:-aria)?="(\w+)"', page))
    en_block = js[js.index("const EN = {") : js.index("};", js.index("const EN = {"))]
    assert keys and all(f"{k}:" in en_block for k in keys)  # every Russian text on the page has an English one
    assert 'session.target === "en"' in js and "Начать слушать" in page  # Russian page as before


def test_phones_get_the_passage_in_both_languages_with_the_bible_name():
    """Owner 2026-11-18: below the translation and the original, "what passage … and which translation"."""
    from churchtranslate.contracts import ScriptureInfo  # noqa: PLC0415

    h = ListenerHub(lambda: True)
    h.session_started("ses_1", "Sunday", "en")
    t = ru_en(0)
    t.scripture = [ScriptureInfo(en_ref="1 Samuel 17:26", syn_ref="1-я книга Царств 17:26", renumbered=False,
                                 english_edition="esv", read_aloud=True)]  # fmt: skip
    h.translation(t)
    d = h.public(h.buffer[-1])["data"]
    assert d["refs_en"] == d["refs"] == ["1 Samuel 17:26 · ESV"]
    assert d["refs_ru"] == ["1-я книга Царств 17:26 · Синодальный перевод"]


def test_phone_downloads_ahead_and_catches_up_with_the_church_voice():
    """Live 2026-11-18: the phone fetched each sentence only when its turn came and fell further behind the church
    voice with every sentence (owner: Live Studio's highlight was far ahead of what the phone played)."""
    from pathlib import Path  # noqa: PLC0415

    from churchtranslate.listener.app import CSP  # noqa: PLC0415

    js = (Path(hub_mod.__file__).parent / "static" / "listen.js").read_text("utf-8")
    on_speak = js[js.index("function onSpeak") : js.index("function setRate")]
    assert "fetch(d.audio)" in on_speak and "createObjectURL" in on_speak  # downloaded while the previous one plays
    assert "CATCH_UP_RATE = 1.15" in js and "preservesPitch = true" in js  # faster, same voice pitch, only when behind
    assert "revokeObjectURL" in js
    assert "media-src 'self' blob:;" in CSP and "connect-src 'self';" in CSP  # still nothing from other sites


def _words(text: str, start: float):
    from churchtranslate.contracts import TranscriptWord  # noqa: PLC0415

    return [TranscriptWord(text=w, start_s=start + i * 0.4, end_s=start + i * 0.4 + 0.4)
            for i, w in enumerate(text.split())]  # fmt: skip


def test_phones_get_live_source_words_until_the_translation_arrives():
    """Owner 2026-11-19 ("phone live words", design: live source words): the pastor's words as he speaks, marked not
    final on the phone, gone from the live line when their translation is shown. Not kept in the replay buffer."""
    from churchtranslate.contracts import FinalTranscriptSegment, TranscriptDelta  # noqa: PLC0415

    h = ListenerHub()
    h.session_started("ses_1", "Sunday")
    c = h.connect()
    assert c is not None
    kept = len(h.buffer)
    h.live_delta(TranscriptDelta(session_id="ses_1", committed=_words("God is", 0.0), provisional=_words("good", 0.8)))
    assert h.live_text == "God is good"
    events = []
    while not c.queue.empty():
        events.append(c.queue.get_nowait())
    assert events[-1]["type"] == "live" and events[-1]["data"] == {"text": "God is good"}
    assert len(h.buffer) == kept  # never stored for replay
    words = _words("God is good.", 0.0)
    h.live_delta(TranscriptDelta(session_id="ses_1", committed=words[2:], provisional=_words("And", 1.3)))
    s = FinalTranscriptSegment(session_id="ses_1", sequence=0, start_s=0.0, end_s=1.2, verbatim_text="God is good.",
                               readable_text="God is good.", words=words, asr_provider="t", asr_model="t")  # fmt: skip
    h.live_segment(s)
    assert h.live_text == "God is good. And"  # finished, waiting for its translation
    t = ThoughtTranslation(thought_id="thg_0", session_id="ses_1", sequence=0, source_segment_ids=[s.segment_id],
                           start_s=0.0, end_s=1.2, en_text="God is good.", ru_text="Бог благ.",
                           status=TranslationStatus.TRANSLATED)  # fmt: skip
    h.translation(t)
    assert h.live_text == "And"  # translated: shown as a sentence, not in the live line
    assert h.snapshot()["live"] == "And"
    h.session_ended()
    assert h.live_text == ""


def test_live_words_are_not_sent_when_the_operator_hides_the_original():
    from churchtranslate.contracts import TranscriptDelta  # noqa: PLC0415

    h = ListenerHub(show_english=lambda: False)
    h.session_started("ses_1", "Sunday")
    c = h.connect()
    assert c is not None
    h.live_delta(TranscriptDelta(session_id="ses_1", committed=_words("God is", 0.0), provisional=[]))
    types = []
    while not c.queue.empty():
        types.append(c.queue.get_nowait()["type"])
    assert "live" not in types and h.snapshot()["live"] == ""
    assert h.public({"type": "live", "data": {"text": "x"}})["data"] == {"text": ""}


def test_phone_page_labels_live_words_as_not_final():
    from pathlib import Path  # noqa: PLC0415

    static = Path(hub_mod.__file__).parent / "static"
    html, js = (static / "index.html").read_text("utf-8"), (static / "listen.js").read_text("utf-8")
    assert "не окончательно" in html and "not final" in js
    assert 'case "live"' in js and "textContent = show ? state.live" in js  # text only, never HTML


def test_phone_page_version_changes_when_its_files_change(tmp_path, monkeypatch):
    """Live 2026-11-22: phones kept the old page; /version lets an open phone see that the page was updated."""
    static = tmp_path / "static"
    static.mkdir()
    (static / "listen.js").write_text("// v1")
    monkeypatch.setattr("churchtranslate.listener.app.STATIC", static)
    with TestClient(create_listener_app(ListenerHub()), base_url="http://192.168.1.20:8780") as c:
        r = c.get("/version")
        v1 = r.json()["v"]
        assert r.headers["cache-control"] == "no-store" and c.get("/version").json()["v"] == v1
        (static / "listen.js").write_text("// v2, a fix")
        assert c.get("/version").json()["v"] != v1


async def test_mute_all_holds_phone_voice_and_text_until_unmute():
    # owner 2026-12-06 (songs): Mute all = phones get no voice and no text; after Unmute they go on with the next one
    h = ListenerHub()
    h.session_started("ses_1", "")
    h.translation(tr(0))
    await h.speech(seg(0, SpeechStatus.PLAYING), TONE, 48000)
    on = [False]
    h.muted = lambda: on[0]
    on[0] = True
    n = len(h.buffer)
    h.translation(tr(1))  # a song line translated while muted
    muted = seg(1, SpeechStatus.PLAYING)
    muted.muted = True
    await h.speech(muted, TONE, 48000)
    done = seg(1, SpeechStatus.SPOKEN)
    done.muted = True
    await h.speech(done, None, 0)
    await h.speech(
        seg(
            0,
            SpeechStatus.SPOKEN,
        ),
        None,
        0,
    )  # the sentence before Mute still finishes
    assert [e["type"] for e in list(h.buffer)[n:]] == ["spoken"]
    assert h.buffer[-1]["data"] == {"id": "thg_0", "spoken": True}
    assert "thg_1" not in h.sentences and "thg_1" not in str(h.snapshot())
    on[0] = False
    h.unmuted()
    h.translation(tr(2))
    await h.speech(seg(2, SpeechStatus.PLAYING), TONE, 48000)
    assert [e["type"] for e in h.buffer][-2:] == ["sentence", "speak"]
    assert h.buffer[-1]["data"]["id"] == "thg_2"
