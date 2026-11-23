# Bible data (bundled, offline)

| File | What | Source | License |
|---|---|---|---|
| `synodal/russyn_vpl.txt` | Russian Synodal Bible (Синодальный перевод), 66 canonical books, 31 169 verses, one verse per line, Synodal numbering | eBible.org `russyn_vpl.zip` (dated 2022-11-25), downloaded 2026-11-11 | Public domain (`synodal/russyn_about.htm`) |
| `synodal/signature.txt.asc` | eBible.org signature shipped in the same archive | eBible.org | — |
| `english/kjv/eng-kjv_vpl.txt` | King James Version (1769), for Russian → English (step RE4). The file also holds the Apocrypha; the app reads the 66 canonical books (31 102 verses). `[brackets]` (KJV italics) are removed when read | eBible.org `eng-kjv_vpl.zip` (dated 2026-11-09), downloaded 2026-11-13 | Public domain outside the UK; the Crown patent covers only printing in the UK (`english/kjv/eng-kjv_about.htm`) |
| `english/kjv/signature.txt.asc` | eBible.org signature shipped in the same archive | eBible.org | — |
| `versification/eng.vrs`, `rso.vrs`, `org.vrs` | Verse-numbering systems (English, Russian Synodal, "original") with mappings | github.com/ubsicap/versification_json `examples/` | MIT (`versification/LICENSE`) |

SHA-256 of `russyn_vpl.txt`: `40b3e2c17769439b4743f94c0cf7ec18c02dbc68a6967c5bf096874fbee6a872`
(checked by a test; the app rebuilds its SQLite copy if the file changes).

SHA-256 of `english/kjv/eng-kjv_vpl.txt`: `7f46250da578d6256d195475c4c94b3909665fc7712efaf1989a58c38bf3c69e` (checked by a test).

## ESV (English Standard Version) — not in this folder, on purpose
Owner decision 2026-11-13: ESV is the default English Bible for Russian → English, and the owner provides it from
their own copy (`ESV Bible.pdf`, "The Holy Bible, English Standard Version", calibre 0.7.57, 5 973 pages; the owner
states they were allowed to download it). The ESV is © Crossway, so its text is never put in git, the code or the
installers. Each church computer imports it once (Settings → Languages & direction → English Bible → Import ESV, or
`uv run python -m churchtranslate import-bible "<file>.pdf" --permission owner`) into that computer's app data folder,
with the file's SHA-256 recorded. The app also does this by itself at startup (owner request 2026-11-13) when a PDF
with "ESV" in its name is in the app data Bible folder, the app folder or the folder above it. Until then KJV is used
and shown as KJV.

Import check on the owner's PDF (2026-11-13): 66 books, 31 086 verses. Every verse was compared with KJV by word
count: no heading or psalm title left inside a verse. The 17 verses KJV has and ESV does not are exactly the verses ESV
leaves out of the text (Matthew 17:21, 18:11, 23:14; Mark 7:16, 9:44, 9:46, 11:26, 15:28; Luke 17:36, 23:17;
John 5:4; Acts 8:37, 15:34, 24:7, 28:29; Romans 16:24; Matthew 12:47).

Russian → English numbering: Synodal → English is the exact inverse of the verified English → Synodal tables above
(`bible/english.py`), so both directions agree.

## How the numbering was verified
- Per-chapter verse counts of the text match `rso.vrs` except for the canon-only omissions (Prayer of Manasseh, Psalm 151, the Greek parts of Daniel) and three edition differences, handled in `backend/churchtranslate/bible/versification.py`.
- Every English verse was mapped and compared with an independent mapping (CrossWire SWORD's Synodal table, used only on the developer machine, not shipped, GPL). The ~200 disagreements in 28 chapters were settled by reading the Synodal text. Both sources had errors (e.g. `rso.vrs` for Isaiah 3 and Psalm 90; SWORD for Psalm 51 titles and Isaiah 3 of this edition). The settled cases are tests in `backend/tests/unit/test_bible.py`.
- Result: every English verse maps to a verse that exists in this text, except Song of Songs 1:1 (an English title verse with no Synodal verse: reported, never guessed). Synodal verses no English verse reaches are psalm titles and six Septuagint-only verses.
