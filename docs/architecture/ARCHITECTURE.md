# ChurchTranslate Pro — Architecture

Status of every item below is tracked in [STATUS.md](STATUS.md). This document describes the target design; only what STATUS.md marks *verified* is actually built.

## 1. Requirements analysis: conflicts and decisions

The requirement set arrived as eight successive prompts (v1 → v7). Where they conflict, the later, more specific version wins:

| Conflict | Decision |
|---|---|
| v1/v2 specify Deepgram, OpenAI, Azure; v3+ forbid paid APIs | **Local inference only.** Cloud providers are never a runtime dependency. |
| "Internet mandatory during services" (mid revision) vs. "local Wi-Fi must work without internet" (v5+) | **Internet optional.** AI and LAN delivery run fully offline; internet only for setup, updates, and Cloudflare remote listeners. |
| "No paid APIs" vs. v6 "optional Claude/OpenAI integrations" | Optional, **off by default, spending limit 0**, official APIs only. Consumer subscriptions (Claude Pro/Max, ChatGPT Plus/Pro) are **not** API access and will be represented honestly; no cookie reuse or scraping. Not built yet. |
| PostgreSQL (v2) vs SQLite (v3+) | **SQLite** (single-machine, zero-admin). |
| Tauri 2 desktop shell | Deferred: Rust is not installed on the dev machine, and Python sidecar packaging must be proven first (v4 §5 explicitly allows a launcher + local browser UI fallback). Current shell: `churchtranslate serve` opens the operator UI in the default browser. |
| Expressive "YouTube-like" dubbing | Feasible only within the controls real local TTS engines expose (punctuation, rate, pauses, SSML-like hints). No claim of equivalence. |
| "Exact mixer model detection" | OS APIs often expose only a generic USB name. We show what the backend reports and label anything inferred. Physical mixer routing cannot be controlled over USB audio. |

**Open decisions for the project owner** (not blocking Phase 1–2):
1. License for the codebase (none chosen yet; Piper/Silero/Qwen licenses constrain what can be *bundled*, not our code).
2. Which denomination/terminology defaults the glossary ships with.
3. Whether a domain will be purchased for a stable Cloudflare named tunnel (Quick Tunnels change URL on restart).
4. Code-signing budget (Apple Developer ID ≈ $99/yr; Windows OV/EV certificates are paid). Without them, installers show OS warnings.

## 2. System overview

```
 Mixer / USB interface / mic
        │  PortAudio (Core Audio | WASAPI/MME)
        ▼
 ┌──────────────┐  all channels   ┌──────────────┐  mono 16 kHz  ┌──────────────────────┐
 │ DeviceSource │ ──────────────▶ │ AudioEngine  │ ────────────▶ │ StreamingTranscriber │
 │ FileSource   │  sample clock   │ meter·route· │               │ rolling Whisper +    │
 └──────────────┘                 │ HPF·resample │               │ LocalAgreement-2     │
                                  └──────┬───────┘               └─────────┬────────────┘
                                levels/activity                  committed words / provisional
                                         ▼                                  ▼
                                    EventBus ◀──────────── Segmenter → FinalTranscriptSegment
                                         │                                  │ (append-only SQLite)
                     ┌───────────────────┼──────────────────────┐           ▼
                     ▼                   ▼                      ▼     [Phase 3+] Interpretation
              Operator WS (localhost)  REST API            SessionStore   controller → translate →
                                                                           verify → TTS → listeners
```

Future stages plug in after `FinalTranscriptSegment`:

```
ThoughtSegment ─▶ BibleReferenceMatch ─▶ TranslationRequest ─▶ TranslationResult ─▶ VerificationResult
   ─▶ SpeechSynthesisJob ─▶ AudioChunk + SubtitleCue (shared per-language timeline)
   ─▶ ListenerServer (LAN, separate port) ─▶ cloudflared (public, listener routes only)
```

### Process & trust boundaries
- **Operator app** (`churchtranslate.api.app`): binds `127.0.0.1` only, requires a per-install operator token (header or WS query), rejects non-local `Host` headers (DNS-rebinding guard). Never exposed through Cloudflare.
- **Listener app** (Phase 7): a *separate* FastAPI app on its own port with only public, read-only, session-scoped routes. Cloudflare Tunnel points at this port only.
- **Model inference**: one dedicated thread per model (`ThreadPoolExecutor(max_workers=1)`), never on the event loop.

## 3. Audio subsystem

- **Backend:** `sounddevice` (PortAudio). Verified: Core Audio on macOS. Windows: MME/DirectSound/WASAPI from the PyPI wheel. **ASIO is not included** in PyPI PortAudio builds (licensing); many church mixers work via WASAPI with their class-compliant or vendor driver. ASIO support would need a custom PortAudio build — a tracked risk.
- **Device identity:** `dev_<sha1(host_api|name)>`. PortAudio indices are not stable across reconnections; names are, mostly. Two identical devices would collide — known limitation.
- **Hot-plug:** PortAudio snapshots devices at init; re-init closes streams. So the monitor polls (3 s) only while no stream is open; during capture, a 2 s **watchdog** detects a lost device. Reconnect waits for the *same* device or a configured failover — never an arbitrary device.
- **Capture:** opens *all* exposed channels at the device rate; per-channel peak/RMS/clipping at 10 Hz; routing (single / stereo pair / custom mix with per-channel gain + mute) to mono; optional 80 Hz high-pass; streaming SoX resampling to 16 kHz. Sample-count timeline (no wall-clock drift); dropped blocks are counted and shown.
- **Find speaking channel:** ranks channels by share of recent blocks ≥12 dB above each channel's own noise floor. It reports *signal activity*, not speaker identity; the operator confirms.

## 4. Speech recognition

Whisper is not a streaming model. We use the **rolling window + LocalAgreement-2** policy (Macháček et al., 2023):

1. Every `step_s` (1 s) of new audio, re-transcribe the window (≤ `max_window_s` = 15 s).
2. Commit the longest prefix on which the last two passes agree. Committed words are append-only.
3. De-duplicate re-heard words by **text alignment** (`difflib`) against the committed tail — *not* timestamps (verified unreliable near boundaries, see BENCHMARKS.md §Bug).
4. Prompt = vocabulary hints + committed text that has **left** the window (prompting with in-window text makes Whisper skip it — verified omission bug, fixed).
5. Window trims at the last committed sentence end. Overflow without agreement force-commits heard words; audio trimmed with no words at all is counted (`unrecognized_trimmed_s`).
6. Silence gate (default −50 dBFS): no inference on silent windows → prevents Whisper's "Thank you." hallucinations.
7. Low-probability words are **kept and flagged**, never replaced.

**Verbatim vs readable:** Whisper itself normalizes many disfluencies ("um", false starts). True verbatim requires a different model or fine-tune — documented limitation. Today `verbatim_text` = exactly what was recognized; `readable_text` = same words + paragraph flag.

### Model strategy

| Platform / profile | ASR | Status |
|---|---|---|
| Apple Silicon ≥32 GB (High Perf) | `mlx-community/whisper-large-v3-turbo` via mlx-whisper | **Measured** M2 Max |
| Apple Silicon 16 GB (Balanced) | same, re-check headroom once LLM+TTS share GPU | needs measurement |
| Apple Silicon <16 GB | `whisper-small-mlx` | measured M2 Max only |
| NVIDIA ≥8 GB | faster-whisper `large-v3-turbo` (CTranslate2, fp16) | **code only, unverified** |
| NVIDIA <8 GB / CPU | `small.en` / `base.en` | unverified |

Translation (Phase 3, to be benchmarked, not chosen yet): Qwen3-family instruct models (Apache-2.0) via MLX-LM on Mac and llama.cpp (GGUF, CUDA) on Windows; candidates also include dedicated MT models (e.g. NLLB — note CC-BY-NC license, unusable for commercial distribution; MADLAD-400 Apache-2.0). Selection by bilingual human evaluation on sermon text, not tokens/s.

TTS (Phase 5): Piper Russian voices (engine MIT/GPL-3 status and *per-voice* licenses to verify), Silero v4/v5 Russian (CC-BY-NC — non-commercial only), plus reference-conditioned multilingual models if licensing permits. Benchmarks first; Piper is the likely baseline because it is CPU-fast and cross-platform.

## 5. Segment lifecycle (state machine)

```
TRANSCRIBED → SEGMENTED → PREPARED ⟲ (tentative, internal, may be revised)
                              │  ├──▶ FLAGGED ──▶ PREPARED (retry) | COMMITTED (operator)
                              ▼  │
                          COMMITTED → SYNTHESIZED → DELIVERED
any stage ──▶ FAILED ──▶ PREPARED (retry)        FAILED is visible; nothing is dropped
```

Enforced by `FinalTranscriptSegment.transition()` (`ALLOWED_TRANSITIONS`), unit-tested. COMMITTED text is immutable: the subtitle shown is exactly the text sent to TTS.

## 6. Interpretation controller (Phase 8 design)

LISTEN (ASR commits) → PREPARE (tentative translation of the current clause; re-run as words arrive) → COMMIT when **all** hold: clause syntactically closed; no open negation/condition/quotation scope; tentative translation stable across two revisions; Bible quotation boundary resolved → SPEAK. Backlog > threshold ⇒ prefer committing at safe clause boundaries sooner and modest TTS rate (≤ +10%); **never** drop content. Baselines (Wait-3, full sentence) run on the same recordings for comparison.

## 7. Bible engine (Phase 4 design)

Source: eBible.org Russian Synodal (`rus` / RUSV, public domain; verify edition, canon incl. deuterocanon handling, and verse numbering — Synodal numbering differs from KJV in Psalms and some chapters; mapping table required). SQLite FTS5 for verse text.

Quote policy: canonical Synodal wording is used only if the spoken English aligns with the configured English edition's verse at ≥ 0.9 normalized token similarity over ≥ 6 tokens **and** the reference is explicit or unambiguous. Otherwise the preacher's words are translated as spoken. Uncertain matches go to the operator panel, never into audio.

## 8. Listener delivery (Phases 6–7 design)

- One TTS rendering per language segment, shared by all listeners.
- Audio: short pre-encoded segments (Opus/WebM or AAC/MP4 for iOS Safari) fetched over HTTP; subtitles + timeline over WebSocket with sequence numbers, heartbeat, resume-from-seq, bounded replay buffer.
- LAN: listener server on its own port, bound to the chosen interface, mDNS optional. Secure-context limits on `http://` LAN pages are a known risk (Web Audio works; service workers do not). Two QR codes (LAN, remote) are the default.
- Remote: `cloudflared` Quick Tunnel (dev, URL changes) or named tunnel (stable, needs a domain). Cloudflare terms on media streaming must be re-verified before production.

**Built (step 10).** `churchtranslate/listener/`: `hub.py` (shared timeline; events `session`, `sentence`,
`speak`, `stop`, `spoken`, numbered; 500-event replay; per-phone queue of 200, overflow → snapshot), `app.py`
(listener FastAPI app + `ListenerServer`, own socket on 0.0.0.0, uvicorn without signal or logging setup),
`network.py` (LAN addresses; VPN/tunnel/CGNAT/link-local excluded), `static/` (phone page, plain JS, strict CSP).
The SessionManager feeds the hub directly; phones get audio when the church voice starts a sentence, so they follow
the same order, pause and catch-up. "Play on this computer" off swaps the speaker for a silent clock.

**Built (step 11).** `tunnel.py` supervises `cloudflared` → `http://127.0.0.1:<listener port>` (quick: parses the
trycloudflare URL; named: `tunnel run` with `TUNNEL_TOKEN`). Ingress for named tunnels is configured in the
Cloudflare dashboard. A remote phone is one whose socket peer is 127.0.0.1 *and* carries CF headers (uvicorn
`proxy_headers=False` so the peer is real). The tunnel's own probe carries a per-run secret so the hub learns the
church's public IP; a remote phone with the same `cf-connecting-ip` is offered the LAN URL (navigation, never a
silent switch: https pages cannot probe http LAN addresses).

## 9. Latency budget (provisional targets, to be measured)

| Stage | Target | Measured (M2 Max, synthetic) |
|---|---|---|
| Capture block | 50 ms | 50 ms (configured) |
| ASR commit lag (word end → committed) | ≤ 2.5 s p95 | 1.7 s p95 (offline replay), ~2.1 s observed real-time |
| Thought completion wait | adaptive | — |
| Translation | ≤ 1.2 s | — |
| Verification (deterministic) | ≤ 50 ms | — |
| TTS first audio | ≤ 0.6 s | — |
| Delivery + buffer (LAN) | ≤ 0.4 s | — |
| **Listener lag** | 3–7 s typical, p95 < 10 s | — |

## 9a. Models, setup, settings, plugins (step 14)
- **Model manager** (`models/manager.py`, `models/fetch.py`, `api/models.py`): one inventory of every download
  (translation/ASR from the catalog, voices grouped by file). Downloads run in a child process (stop = pause, rerun =
  resume) and are checked against Hugging Face's published LFS SHA-256 or our pinned SHA-256. Sizes and removal go
  through `huggingface_hub.scan_cache_dir` because the cache on the project drive shares one blob store. Loading a
  missing model raises `ModelNotDownloadedError` instead of downloading.
- **Setup** (`api/setup.py`): a readiness report computed from live state; the page only links to normal routes.
- **Settings** (`settings/store.py`): export / validated all-or-nothing import / restore, each preceded by a backup in
  `settings_backups/`. `performance.profile` caps the memory budget `models/recommend.py` plans with.
- **Languages** (`languages/registry.py`): static list of working languages + install status. Read-only.
- **Manual review** (`sessions/review_pack.py`): review pack out, pasted reply in, preview, revisions. No network.
- **Plugins** (`plugins/registry.py`): folders under `<data>/plugins/`, inspected without importing anything.

## 10. Risks

1. **GPU contention:** turbo ASR uses ~82% of real time per 1 s step on M2 Max; adding an LLM and TTS on the same GPU may break real-time. Mitigations: small ASR model, 1.5 s step, quantized LLM, TTS on CPU (Piper).
2. Whisper hallucination/omission on real church audio (music, reverb, applause). Needs real recordings.
3. ASIO-only interfaces on Windows.
4. iOS Safari background audio and autoplay; HTTP LAN secure-context limits.
5. Russian TTS quality and license compatibility for redistribution.
6. Synodal verse-numbering mismatches.
7. Model downloads (multi-GB) and offline readiness.

**Built (step 12).** `translation/adaptive.py` `AdaptiveGrouper` (same add/tick/flush as `ThoughtGrouper`; chosen by
`translation.timing`). `busy()` = translation in progress or waiting, or the speech queue holds a sentence not yet
spoken. `dependency()` gives hard holds (unfinished, trailing connector, open quote: wait for a pause) and soft holds
(question, short negation, very short: wait while speech continues, ≤ 2.5 s). `max_hold_s` bounds every wait. The
benchmark (`interp/trace.py`, `interp/bench.py`) replays one recorded recognizer run through each policy on the audio
clock with real translation and voice calls.

**Built (step 13).** `SessionManager` keeps a 2-minute `AudioRing` of session audio; each finalized segment is analyzed
in the `prosody` thread (`prosody/analyze.py`, librosa pYIN/RMS) and kept as a future keyed by segment id. When the
voice thread is about to synthesize a sentence and `speech.style != natural`, `SpeechService` awaits the planner
(`SessionManager._plan` → `prosody/planner.plan_speech`, ≤ 1 s wait for analysis, else plain), then
`tts/expressive.render` speaks the plan per sentence (Silero SSML pitch/rate; Qwen `instruct`; others pace/pauses/gain).
The plan summary is stored on `SpeechSegment.plan`. The plausible-length check subtracts planned pauses; the backup
voice still covers broken GPU-voice audio.

