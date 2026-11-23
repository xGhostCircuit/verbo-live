"""Bible Library and Glossary editor API (step 8, B7 / G1-G3)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from churchtranslate.api.app import create_app
from churchtranslate.glossary.store import GlossaryError, GlossaryStore, Term
from churchtranslate.translation.prompt import active_glossary, build_messages

TOKEN = "test-token"
H = {"x-operator-token": TOKEN}


@pytest.fixture
def client():
    with TestClient(create_app(token=TOKEN, start_background=False), base_url="http://127.0.0.1") as c:
        yield c


def test_library_routes_require_the_token(client):
    for path in ("/api/bible/books", "/api/glossary", "/api/glossary/export.csv"):
        assert client.get(path).status_code == 401


def test_bible_lookup_converts_english_numbering(client):
    r = client.get("/api/bible/lookup", params={"q": "Psalm 68:1-2"}, headers=H).json()["results"][0]
    assert r["en_ref"] == "Psalm 68:1-2" and r["syn_ref"] == "Псалом 67:2-3" and r["renumbered"]
    assert r["verses"][0]["text"].startswith("Да восстанет Бог")
    chapter = client.get("/api/bible/lookup", params={"q": "psalm 23"}, headers=H).json()["results"][0]
    assert chapter["syn_ref"] == "Псалом 22" and len(chapter["verses"]) == 6
    assert client.get("/api/bible/lookup", params={"q": "hello"}, headers=H).status_code == 400


def test_bible_browse_and_search(client):
    books = client.get("/api/bible/books", headers=H).json()
    assert len(books["books"]) == 66 and books["edition"]["license"] == "Public domain"
    ps = next(b for b in books["books"] if b["code"] == "PSA")
    assert ps["chapters"] == 150
    ch = client.get("/api/bible/chapter/JHN/3", headers=H).json()
    assert ch["verses"][15]["text"].startswith("Ибо так возлюбил Бог мир")
    assert client.get("/api/bible/chapter/JHN/99", headers=H).status_code == 404
    hits = client.get("/api/bible/search", params={"q": "Пастырь мой"}, headers=H).json()["results"]
    assert any(h["book"] == "PSA" and h["chapter"] == 22 for h in hits)


def test_glossary_edit_history_restore_and_translator_sees_it(client):
    g = client.get("/api/glossary", headers=H).json()
    assert g["version"] == 1 and any(t["en"] == "grace" for t in g["terms"])  # seeded starter terms (G3)
    r = client.post("/api/glossary", json={"en": "Lord's Supper", "ru": "Вечеря Господня", "category": "liturgy"},
                    headers=H)  # fmt: skip
    assert r.status_code == 200, r.text
    term = r.json()["term"]
    assert client.post("/api/glossary", json={"en": "lord's supper", "ru": "x"}, headers=H).status_code == 400
    # the translator uses the new term immediately
    prompt = build_messages("We take the Lord's Supper together.", [])[1]["content"]
    assert "Lord's Supper = Вечеря Господня" in prompt
    edited = {"en": "Lord's Supper", "ru": "Вечеря Господня",
              "alternatives": [{"ru": "причастие", "when": "the congregation's usual word"}]}  # fmt: skip
    assert client.put(f"/api/glossary/{term['id']}", json=edited, headers=H).status_code == 200
    assert client.delete(f"/api/glossary/{term['id']}", headers=H).status_code == 200
    assert not any(t.en == "Lord's Supper" for t in active_glossary())
    hist = client.get("/api/glossary/history", headers=H).json()["versions"]
    assert [v["action"] for v in hist[:4]] == ["delete", "edit", "add", "seed"]
    assert client.post(f"/api/glossary/restore/{hist[1]['version']}", headers=H).status_code == 200
    restored = next(t for t in active_glossary() if t.en == "Lord's Supper")
    assert restored.alternatives == [{"ru": "причастие", "when": "the congregation's usual word"}]


def test_glossary_csv_round_trip_and_all_or_nothing_import(client):
    csv_text = client.get("/api/glossary/export.csv", headers=H).text
    assert csv_text.startswith("﻿en,ru,category,notes,alternatives")
    assert 'grace,благодать,theology,,"милость (general kindness, not theological grace)"' in csv_text
    new = "en,ru,category\nfellowship,общение,church\ngrace,благодать,theology\n"
    r = client.post("/api/glossary/import", json={"csv": new}, headers=H).json()
    assert r["added"] == 1 and r["unchanged"] == 1
    # columns missing from the CSV keep their values: grace still has its alternative
    grace = next(t for t in client.get("/api/glossary", params={"q": "grace"}, headers=H).json()["terms"]
                 if t["en"] == "grace")  # fmt: skip
    assert grace["alternatives"][0]["ru"] == "милость"
    bad = "en,ru\nhope,надежда\n,без английского\n"
    r2 = client.post("/api/glossary/import", json={"csv": bad}, headers=H)
    assert r2.status_code == 400 and "Row 3" in r2.json()["detail"]
    assert not client.get("/api/glossary", params={"q": "hope"}, headers=H).json()["terms"]  # nothing imported
    assert client.post("/api/glossary/import", json={"csv": "word,translation\na,b\n"}, headers=H).status_code == 400


def test_glossary_store_validation(tmp_path):
    s = GlossaryStore(tmp_path / "g.sqlite")
    with pytest.raises(GlossaryError):
        s.add(Term("", "благодать"))
    with pytest.raises(GlossaryError):
        s.add(Term("mercy", "милость", alternatives=[{"ru": "жалость", "when": ""}]))
    v, t = s.add(Term("  mercy   seat ", "престол благодати", category="nonsense"))
    assert t.en == "mercy seat" and t.category == "other" and v == s.version()
    assert s.update(t.id, Term("mercy seat", "престол благодати", "other", "", [], t.id))[0] == v  # no-op edit
