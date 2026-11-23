# Verbo Live

**Free live sermon interpretation: English → Russian and Russian → English.** The speaker preaches or talks; the
congregation hears and reads the translation a few seconds later, on the church speakers, headsets or their own
phones. The AI runs **on your own computer**: no subscription, no internet needed during the service.
More languages are coming.

> On your computer the app is called **ChurchTranslate Pro** (the name will change to Verbo Live in a later version).

> 💬 **Questions, ideas or feedback?** Write to us in **[Discussions](https://github.com/xGhostCircuit/verbo-live/discussions)**: ask for help, suggest a
> feature, or tell us how it works in your church. No email needed, just a free GitHub account.

![Live Studio: the speaker's English on top, the Russian translation below, with the Bible verse found and quoted](docs/images/01_live_studio.png)
*Live Studio during a service. Top: what the speaker said, word for word. Bottom: the translation, block by block,
with Bible verses found and quoted from the Synodal Bible. Right: sound, speech recognition, translation and voice
at a glance. Top right: the **QR code** button for phones. (Demo with a synthetic test recording.)*

## What it does
- **Listens** to the speaker (microphone or the sound desk) and writes down every word, live.
- **Translates** whole thoughts, keeps your church's words the same every time with a **glossary**, and quotes
  **Bible verses exactly** (Russian Synodal; English KJV, or your church's own ESV copy).
- **Speaks** the translation in a natural voice, and shows it side by side in **Live Studio**.
- **Phones:** listeners scan a QR code on the church Wi-Fi (no app to install), or listen from home through your
  own free Cloudflare address. The **QR code** button at the top of every screen shows the codes (full screen for the
  projector).
- **Never invents or drops** what the speaker said: the speaker's words are kept exactly, corrections are recorded.
- **Updates inside the app:** Settings shows your version and "Update available"; one click updates it and never
  touches your models, settings or keys.

## How it works: free (local) AI and paid AI

```mermaid
flowchart LR
    P([Speaker]) --> M[Microphone or<br/>sound desk]
    M --> F
    M -. optional, needs internet .-> A
    M -. optional, needs internet .-> B
    subgraph F [Free local AI, on this computer]
        direction LR
        F1[Speech<br/>recognition] --> F2[Translation<br/>+ glossary<br/>+ exact Bible verses] --> F3[Voice]
    end
    subgraph A [Paid Instant: OpenAI live voice]
        A1[GPT-Live hears,<br/>translates and speaks]
    end
    subgraph B [Paid Precision: cloud + church words]
        direction LR
        B1[OpenAI hears] --> B2[Claude translates<br/>+ glossary + Bible] --> B3[Voice on<br/>this computer]
    end
    F --> O([Speakers · headsets · phones])
    A --> O
    B --> O
```

| | **Free local AI** (default) | **Instant: OpenAI live voice** (paid) | **Precision: cloud + church words** (paid) |
|---|---|---|---|
| Where the AI runs | on your computer | OpenAI (GPT-Live, the voice of the ChatGPT app) | OpenAI hears, Claude (or OpenAI) translates, your computer speaks |
| Internet during the service | not needed | needed | needed |
| Cost | **$0** | about **$3 per hour** | about **$1 per hour** |
| Voice | natural voice, chosen by you | one fluent ChatGPT voice | the same voice as the free AI |
| Church words and exact Bible verses | yes | main church words; exact verses not guaranteed | yes |
| Behind the speaker (our test clips) | text about 2–4 s after each sentence, then the voice | about 2–6 s | text about 1.5 s after each sentence, then the voice |

**The free AI is the backup — or switch it off for a smaller computer.** In **Settings → Paid AI & accounts →
Free local AI as backup** you choose:

- **On (default):** while A or B runs, the free AI keeps running too. If the internet, OpenAI or Claude stops, the
  free AI speaks at once; when the connection is back, the paid AI takes over again.
- **Off — paid AI only:** no local speech recognition or translation is loaded at all, so an ordinary laptop is
  enough (Precision still uses this computer's voice). If the connection is lost, nothing is translated until it is
  back: Live Studio shows a red warning at once and the session notes the missed time.

You set a monthly spending limit in the app (it starts at $0, so paid AI never runs until you choose it), you pay
OpenAI / Anthropic directly with your own account, and your keys stay only on your computer.

| Models: download the free AI once, then it works without internet | Paid AI: choose the engine, add your keys, set a monthly limit |
|---|---|
| ![Models page](docs/images/02_models.png) | ![Paid AI settings](docs/images/03_paid_ai.png) |

| Phones: the QR code button opens the listener codes | Setup checklist |
|---|---|
| ![QR code window](docs/images/05_qr_code.png) | ![Setup checklist](docs/images/04_setup.png) |
*Setup walks you through it: sound, AI models, translation, voice, phones, internet listening.*

## Computer requirements

What the computer needs depends on **which AI does the work**. There are three setups; you choose in
**Settings → Paid AI & accounts** (engine, and the **Free local AI as backup** switch).

| Setup | What runs on your computer | If the internet drops | Cost |
|---|---|---|---|
| **1. Free local AI only** (default) | all of the AI: hearing, translation, voice | nothing changes (no internet needed) | free |
| **2. Paid AI + free local AI as backup** | the free AI runs beside the paid AI | the free AI speaks at once | about $1–3 per hour |
| **3. Paid AI only** (backup off) | only the voice and the sound | **nothing is translated** until it is back | about $1–3 per hour |

The app checks your computer on the **Hardware** page and recommends the models that fit.

### 1. Free local AI only
| | **Minimum** (works, less accurate) | **Recommended** |
|---|---|---|
| **Mac** | Apple Silicon (M1 or newer) with **16 GB** memory · 15 GB free disk · the small models (Whisper small or large-v3-turbo + Qwen3.5 9B) | Apple Silicon Pro / Max with **32 GB or more** (48–64 GB is comfortable) · 40 GB free disk · the best models (Whisper large-v3-turbo + Qwen3.6 35B-A3B) |
| **Windows** | Windows 10/11 64-bit · NVIDIA graphics card with **8 GB** video memory · 16 GB memory · 15 GB free disk | NVIDIA graphics card with **16 GB video memory or more** · 32 GB memory · 40 GB free disk |
| **Internet** | only once, to download the models | the same |

**Not enough for setups 1 and 2:** Macs with 8 GB memory, Intel Macs, and PCs without an NVIDIA graphics card. On
those, translation is too slow to keep up with a speaker (a processor alone writes a sentence in roughly 10–20
seconds). Use setup 3 on such computers.

### 2. Paid AI + free local AI as backup
The free AI must be ready to take over at any moment, so the computer needs **what setup 1 needs**, plus internet.

| | **Minimum** | **Recommended** |
|---|---|---|
| **Mac** | the same as setup 1 minimum (Apple Silicon, 16 GB memory) | the same as setup 1 recommended (Pro / Max, 32 GB or more) |
| **Windows** | the same as setup 1 minimum (NVIDIA 8 GB video memory, 16 GB memory) | the same as setup 1 recommended (NVIDIA 16 GB+, 32 GB memory) |
| **Internet** | steady, 5 Mbit/s up and down | wired or strong Wi-Fi, 10 Mbit/s or better, not shared with a video stream |

### 3. Paid AI only (backup off)
No local speech recognition or translation is loaded, so an ordinary laptop is enough. Precision speaks with this
computer's voice; Instant only plays OpenAI's voice.

| | **Minimum** | **Recommended** |
|---|---|---|
| **Mac** | any Apple Silicon (M1 or newer) with **8 GB** memory · 5 GB free disk | Apple Silicon with 16 GB memory |
| **Windows** | Windows 10/11 64-bit · a 4-core processor from about 2018 or newer · **8 GB** memory · 5 GB free disk · **no graphics card needed** | a 6-core processor · 16 GB memory · an SSD |
| **Internet** | steady, 5 Mbit/s up and down | **wired**, or strong Wi-Fi, 10 Mbit/s or better — there is no backup |

Setup 3 is an estimate from what still runs on the computer (the voice and the sound), not a measurement on such a
small computer. On our test Mac, a paid-only session used about 230 MB of memory for the app.

### For everyone
- **Sound:** the computer's microphone works; a cable from the sound desk (mixer) through a USB audio interface is
  much better.
- **Phones:** any phone with a web browser — on the church Wi-Fi (no setup), or from anywhere through your own free
  Cloudflare tunnel (needs a one-time setup of about 20 minutes: Settings → Internet (Cloudflare) has the steps).
- Measured on: Mac M2 Max 64 GB and M5 Max 128 GB ([BENCHMARKS](docs/architecture/BENCHMARKS.md)). The smaller
  setups follow the app's own memory rules and published measurements, not our own test. **Windows is built but not
  yet tested on a Windows PC.**

## Download
Get the newest version from **[Releases](../../releases/latest)**:

| Computer | File | First start |
|---|---|---|
| Mac | `ChurchTranslate-Pro-<version>-free-mac.pkg` | macOS asks once: System Settings → Privacy & Security → **Open Anyway** |
| Windows | `ChurchTranslate-Pro-<version>-free-windows.zip` | right-click → Properties → Unblock → Extract All → `Install.cmd`; if Windows warns: **More info → Run anyway** |

The AI models download inside the app on first start (Models page; the size is shown before each download).

**Step-by-step guide** (install, free AI, sound, phones, paid keys, updates — English and Russian):
[How to set up free and paid AI](scripts/package/How%20to%20set%20up%20free%20and%20paid%20AI.txt).

## Privacy
With the free AI nothing leaves your computer. With paid AI, the speaker's audio goes to OpenAI (and the sermon text
to Claude for Precision) while the service runs. API keys are kept only on your computer (Mac Keychain, Windows
private file) and never in settings backups, logs or this project.

## Build from source
- Backend: Python 3.12 + [uv](https://docs.astral.sh/uv/): `cd backend && uv sync && uv run python -m churchtranslate serve`
- Operator screens: `cd apps/web && npm ci && npm run dev`
- All checks: `scripts/check.sh`
- Installers: `scripts/package/build_mac.sh free` / `scripts/package/build_windows.sh free` ([docs/DISTRIBUTION.md](docs/DISTRIBUTION.md))
- What works and what does not, honestly: [docs/architecture/STATUS.md](docs/architecture/STATUS.md)

## License
Verbo Live is free and open source under **GPL-3.0** ([LICENSE](LICENSE)). The AI models are downloaded from their
authors; their licenses are listed in [MODEL_LICENSES.md](MODEL_LICENSES.md).

## Questions, ideas and contact
- **[Discussions](https://github.com/xGhostCircuit/verbo-live/discussions)** — the place to reach us: questions and help (Q&A), feature ideas (Ideas), and how
  Verbo Live works in your church (Show and tell). We read every post.
- Found a bug? Open an **[Issue](https://github.com/xGhostCircuit/verbo-live/issues/new/choose)**.
- Security problem? Report it **privately** (see [SECURITY.md](SECURITY.md)), never in a public post.

## Contributing, security, support
[CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) (please report security problems privately) ·
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · Website: verbolive.com (coming soon).
