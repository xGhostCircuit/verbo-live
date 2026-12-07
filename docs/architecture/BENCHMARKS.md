# Measured results

All numbers measured on this machine on 2026-11-09. Nothing here is an estimate.
**Audio is synthetic** (macOS `say -v Samantha`), so accuracy figures do **not** represent real sermons.

Machine: Apple M2 Max, 64 GB, macOS 27.2, mlx 0.32.4, mlx-whisper 0.4.3, Python 3.12.13.

## Batch inference (18.9 s clip, warm)
| Model | Time | Transcript |
|---|---|---|
| whisper-small-mlx | 0.48 s | exact |
| whisper-large-v3-turbo | 0.90 s | exact (lower-case first word, comma for full stop) |

## Streaming pipeline (80.3 s clip = fixture ×4 with 1.5 s gaps; `churchtranslate transcribe`)
| Model | WER | Passes | Avg pass | Compute/audio | Commit lag p50 / p95 / max |
|---|---|---|---|---|---|
| whisper-small-mlx | 0.0% | 78 | 271 ms | 0.26 | 0.90 / 1.74 / 1.75 s |
| whisper-large-v3-turbo | 0.0% | 78 | 839 ms | 0.82 | 0.88 / 1.71 / 1.72 s |

Commit lag here is *audio time* between a word's end and its commit (offline replay, so excludes waiting on inference). In real-time replay through the UI, turbo showed ~2.1 s commit lag and ~720 ms passes.

## Bug found by the real-model test (fixed)
First streaming run with real Whisper dropped words ("world", "Son", "confess", "are") although batch output was perfect — WER 10.5%. Cause: the prompt contained committed text still inside the audio window, so Whisper skipped it and assigned the next word a bogus timestamp (0.00–0.72 s instead of ~1.0 s); timestamp-based de-dup then discarded it. Fix: prompt only with text that has left the window; de-duplicate by text alignment; never fall back to timestamps. Regression tests: `test_hypothesis_that_skips_committed_words_does_not_lose_new_words`, `test_real_mlx_whisper_streaming_on_synthetic_fixture`.

## Still to measure
Real sermon recordings (accents, reverb, music), 90–120 min runs (memory, drift), Windows/NVIDIA, concurrent ASR+LLM+TTS.

## Real sermon: an English-speaking partner church, 2026-11-04 (34:44)
Used with the church's permission. Audio downloaded from the church's YouTube channel (16 kHz mono). Model: whisper-large-v3-turbo, M2 Max.
"Integrity" = `churchtranslate evaluate`: streaming output vs one batch pass of the same model over the whole file. It isolates errors *caused by streaming* (omissions/duplicates); it is not an absolute accuracy score (needs a human-verified transcript).

| Run | Change | Speed (compute/audio) | Commit lag p50 / p95 / max | Omitted passages | Duplicated passages |
|---|---|---|---|---|---|
| 1 | baseline | **1.16 (too slow)** | 1.3 / 3.3 / **201 s** | 8 (vs YouTube captions) | — |
| 2 | symbol tokens + stall guard | 0.84 | 1.3 / 2.0 / 5.7 s | 7 (vs YouTube captions) | — |
| 3 | anchor must be at hypothesis start | 0.82 | 1.4 / 3.7 / 15.8 s | 0 | 14 (317 words) |
| 4 | + time-aligned anchors | **0.83** | **1.3 / 1.9 / 4.8 s** | **0** | **0** (1 number-format variant) |

Bugs found only on real audio (all now regression-tested):
1. `"90 %"`: symbol-only token normalized to "" never agreed → commits stalled 3+ min, window grew to 90 s, passes 3-4 s.
2. Window trim made no progress when the last sentence end was already the window start.
3. De-dup anchored on a single common word in *new* speech ("her", "of", "in") → dropped sentence openings ("she now identifies by her…").
4. Overcorrection of 3: varied re-hearings ("I could I could approach") rejected as overlap → duplicated clauses.

Also observed: mlx-whisper contacts huggingface.co to check model revisions even when cached. Offline operation must set `HF_HUB_OFFLINE=1` (to do in the launcher).

Agreement with YouTube auto-captions (run 1): 95.2% of words; most differences are spelling style (center/centre, gonna/going to, numerals). Our transcript contains the Psalm 68 reading that YouTube's captions partially skipped.

## New machine: M5 Max, 128 GB (2026-11-11)
Same commands as below, models loaded from the external drive.

| Test | M2 Max 64 GB | M5 Max 128 GB |
|---|---|---|
| Qwen3.6-35B-A3B alone, 74 sermon sentences (`bench-translate`): median / p95 | 684 ms / 1.6 s | **255 ms / 501 ms** |
| Peak memory | 20.3 GB | 20.3 GB |
| Automatic flags | — | invented_name ×2 (same misheard-name sentences as before) |
| Real-model tests (`pytest -m model`, network blocked for the offline one) | pass | pass (6.9 s) |

Not yet re-measured on the M5: live-pace combined runs (ASR + translation + review), ASR on the 35-min sermon.

### Step 8 — Scripture (real Qwen3.6, M5 Max, 10 test sentences)
All 10 correct: «Псалом 67, стих 2» for "Psalm 68, verse 1"; «Послание к Римлянам 14:24» for Romans 16:25; «1-я книга Царств» for 1 Samuel; «псалме 50, стих 12» + exact Synodal «Сердце чистое сотвори во мне, Боже» for Psalm 51:10; "the next verse" → Psalm 50:13; a paraphrase translated as spoken; 220–450 ms each. Two failures found and fixed on the way (following verses shown in the same thought made the model write «14:24–26» and keep "стих 10"): following verses are now only given to the next thoughts, and a numbering check triggers a retry.

## Step 6 — English → Russian translation models (2026-11-09)
74 real sentences in 7 contiguous passages from the 2026-11-04 sermon (`backend/tests/fixtures/sermon_20261104_eval.json`), each translated with the previous 3 translations as context, greedy decoding, same prompt for all models. M2 Max 64 GB; each model run alone (no ASR). Side-by-side sheet for a bilingual reviewer: `data/eval/translation_review_20261104/review.md`.

| Model (all Apache-2.0, 4-bit MLX) | Median | p95 | Peak memory | Meaning errors found by reading* |
|---|---|---|---|---|
| **Qwen3.6-35B-A3B** (MoE) | **684 ms** | **1.6 s** | 20.3 GB | none (one invented store name for a misheard word) |
| Qwen3.8-27B | 4.5 s | 10.4 s | 16.7 GB | none |
| Gemma 4 31B | 5.3 s | 12.5 s | 19.1 GB | none |
| Mistral Small 3.2 24B | 3.9 s | 9.9 s | 14.0 GB | dropped a negation; changed "Psalm 68" to 67 |
| Qwen3.5-9B | 1.5 s | 4.0 s | 6.1 GB | "not emotional, **but** logical"; repetition loop (139 words) |

\*Read by Claude (the developer), not yet by a qualified bilingual reviewer — required before church use (D6).
Note (2026-11-11): the owner has since decided Russian should use Synodal numbers (Psalm 68 → «Псалом 67»), now done deliberately from the verified mapping (step 8). Mistral's unprompted change is still a fault: it was a guess, not a lookup.
Excluded before testing: Hunyuan-MT-7B (license has territorial/usage restrictions).

### Live-pace combined test (ASR + translation on the same GPU, 5 min of the sermon, real-time replay)
| Config | ASR commit lag p50 / p95 | Translate p50 / p95 / max | Max backlog | Result |
|---|---|---|---|---|
| Qwen3.5-9B, v1 grouping | 2.4 / 4.1 s | 2.4 / 5.3 / 7.3 s | 1 | 60 → 59 thoughts, 0 failed; **meaning error** from a thought released too early |
| **Qwen3.6-35B-A3B**, hold-while-speaking grouping | 2.1 / 2.8 s | 2.5 / 5.0 / 13.3 s | 2 | 67 → 48 thoughts, 0 failed, 0 flags; earlier errors fixed |

GPU sharing makes translation ~3x slower than isolated (0.7 s → 2.5 s median). With TTS still to come, worst cases would exceed the p95 < 10 s listener-lag target: **main optimization item** (steps 12 and 16).

Findings fixed in step 6 (regression-tested): prompt-prefix caching (TTFT 1.3–2.8 s → 0.4–1.3 s); thoughts released while the preacher was still speaking (split a negated contrast); repetition loops (now detected, retried, output length capped); number check false alarms for "12 and 15,000" / "100 тысяч".
Open: Psalm numbering (English 68 = Synodal 67) belongs to the Bible engine (step 8); "Grace is not something you earn" → «не то, что вы заслуживаете» (deserve vs earn) — flag for reviewer.

## Step 7 — Translation verification (2026-11-09)
Labeled set `backend/tests/fixtures/verification_cases.json`: 14 errors (5 real model errors from the step-6 benchmark, 3 real errors in the default model's output found by the reviewer and confirmed by the developer, 6 deliberately constructed) and 70 translations believed correct (developer judgement; owner review pending). Reviewer = the same Qwen3.6-35B-A3B model, run alone.

| Layer | Errors caught (of 14) | False alarms (of 70) |
|---|---|---|
| Deterministic checks v2 | 10 | 0 |
| Meaning reviewer (final prompt) | 11 | 3 |
| **Either** | **14** | 3 |

The reviewer prompt was tuned on this set (major/minor severity, grammar errors, explicit "not X, a Y" rule), so these numbers are likely optimistic. Earlier reviewer versions: 8 false alarms; then 4 but missed the "not X, but Y" error.

Reviewer limits seen: wrong on a correct sentence ("не логический" judged wrong) → reviewer "meaning_changed" verdicts are never auto-applied, only flagged; inconsistent across contexts («Бог селят» caught alone, missed in a passage once).

### Live-pace combined runs (5 min of the sermon, real-time, ASR + translation + review on one M2 Max)
| Mode | Processing per thought p50 / p95 | Sentence finalized → Russian text p50 / p95 | Max backlog |
|---|---|---|---|
| No verification (step 6) | 2.5 / 5.0 s | 2.6 / 11.8 s | 2 |
| Balanced v1 (long reviewer answers) | 5.9 / 16.0 s | **31.5 / 69.0 s (fell behind)** | 10 |
| **Balanced v2** (short answers, glossary, skip review while busy) | 5.9 / 8.2 s | **6.9 / 10.6 s** | **1** |

Balanced v2: 29 reviewed, 11 skipped as busy (marked), 2 flagged for the operator — both real problems (one reversed meaning: "need of hopelessness" → «нужде в надежде», i.e. "hope"). Earlier runs: the model added the rest of a Psalm verse that had not yet been spoken (caught as "addition"); «Бог селят» auto-fixed by re-translation.
Add ~3 s of ASR commit lag for speech-to-text. **Listener-lag target (p95 < 10 s) is not met in Balanced mode yet**; Fast mode avoids the review cost. Main optimization item for steps 12/16.


## Russian voices (TTS) — M5 Max, 2026-11-11 (step 9)

26 voices from 7 engines, each speaking the same 23 sentences (`backend/tests/fixtures/tts_ru_eval.json`: 16 real Qwen3.6
translations of the 2026-11-04 sermon spread by length, 7 hard cases: Scripture references, numbers, rare biblical names,
question/negation). Text was number-normalized first (`tts/normalize.py`). **Whisper error** = character error rate of a
Whisper large-v3-turbo transcript of the audio against the text asked for: it measures *intelligibility / nothing skipped
or invented*, not naturalness or stress (those need a human listener — listening page: `models/voice_samples/index.html`).
Speed = audio length ÷ synthesis time (median); *short sentence* = time to synthesize «Теперь послушайте.» (≈ first-audio
latency, sentence-level synthesis). Peak memory is the benchmark process (includes PyTorch/MLX runtime).

| Voice | Engine | License | Whisper error (CER) | Sentences >15% | Speed (× real time) | Short sentence | Peak memory |
|---|---|---|---|---|---|---|---|
| silero-v5_ru-xenia | Silero v5_ru | CC BY-NC-SA 4.0 | 0.3% | 0/23 | 167× | 0.01 s | 1.23 GB |
| silero-v5_ru-aidar | Silero v5_ru | CC BY-NC-SA 4.0 | 0.4% | 0/23 | 167× | 0.01 s | 1.03 GB |
| silero-v5_ru-baya | Silero v5_ru | CC BY-NC-SA 4.0 | 0.4% | 0/23 | 167× | 0.01 s | 1.23 GB |
| silero-v5_ru-eugene | Silero v5_ru | CC BY-NC-SA 4.0 | 0.7% | 0/23 | 167× | 0.01 s | 1.23 GB |
| silero-v5_ru-kseniya | Silero v5_ru | CC BY-NC-SA 4.0 | 1.2% | 1/23 | 167× | 0.01 s | 1.23 GB |
| qwen3tts-0.6b-ryan | Qwen3-TTS (Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit, MLX) | Apache-2.0 | 1.3% | 0/23 | 6× | 0.38 s | 2.05 GB |
| qwen3tts-0.6b-serena | Qwen3-TTS (Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit, MLX) | Apache-2.0 | 1.4% | 1/23 | 6× | 0.32 s | 2.06 GB |
| qwen3tts-1.7b-sohee | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 1.6% | 1/23 | 5× | 0.30 s | 3.11 GB |
| qwen3tts-design-male | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit, MLX) | Apache-2.0 | 1.7% | 1/23 | 5× | 0.37 s | 3.09 GB |
| voxcpm2-design-male | VoxCPM2 (VoxCPM2-8bit, MLX) | Apache-2.0 | 2.1% | 1/23 | 5× | 0.30 s | 3.21 GB |
| qwen3tts-1.7b-ono_anna | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 2.1% | 2/23 | 5× | 0.80 s | 3.1 GB |
| macos-milena | macOS say | Apple system voice (macOS only) | 2.1% | 1/23 | 10× | 0.52 s | 0.04 GB |
| qwen3tts-1.7b-ryan | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 2.3% | 2/23 | 5× | 0.37 s | 3.09 GB |
| qwen3tts-1.7b-uncle_fu | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 2.3% | 2/23 | 5× | 0.33 s | 3.1 GB |
| qwen3tts-1.7b-dylan | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 2.4% | 2/23 | 6× | 0.28 s | 3.1 GB |
| piper-denis | Piper 1.8 | CC0 data (piper MIT) | 2.4% | 1/23 | 77× | 0.03 s | 0.42 GB |
| qwen3tts-1.7b-aiden | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 2.7% | 2/23 | 6× | 0.21 s | 3.09 GB |
| piper-irina | Piper 1.8 | RHVoice data, license unknown | 3.0% | 2/23 | 83× | 0.02 s | 0.53 GB |
| piper-ruslan | Piper 1.8 | CC BY-NC-SA 4.0 data | 3.0% | 0/23 | 77× | 0.02 s | 0.54 GB |
| voxcpm2-design-female | VoxCPM2 (VoxCPM2-8bit, MLX) | Apache-2.0 | 3.0% | 2/23 | 4× | 0.55 s | 3.21 GB |
| qwen3tts-design-female | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit, MLX) | Apache-2.0 | 3.2% | 3/23 | 5× | 0.29 s | 3.09 GB |
| qwen3tts-1.7b-vivian | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 3.5% | 2/23 | 5× | 0.28 s | 3.1 GB |
| qwen3tts-1.7b-serena | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 3.5% | 2/23 | 5× | 0.32 s | 3.1 GB |
| mms-rus | Meta MMS-TTS (VITS) | CC BY-NC 4.0 | 6.4% | 1/23 | 13× | 0.18 s | 4.18 GB |
| qwen3tts-1.7b-eric | Qwen3-TTS (Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit, MLX) | Apache-2.0 | 7.2% | 2/23 | 6× | 0.24 s | 3.1 GB |
| piper-dmitri | Piper 1.8 | CC0 data (piper MIT) | 7.3% | 4/23 | 77× | 0.02 s | 0.43 GB |


**Locked designed voices (2026-11-11, after owner listening).** Design mode (a text description of the voice) produced a
different-sounding voice per sentence: median pitch spread between sentences 23–48% (the "male" VoxCPM2 voice ranged
91–257 Hz). Each designed voice is now locked to one synthetic sample of itself (`data/voices/`, made by the model, not a
real person) and cloned: spread 4–9% (Silero: 3–4%).

| Locked voice | Model | Whisper error | Sentences >15% | Speed | Pitch spread |
|---|---|---|---|---|---|
| voxcpm2-male | VoxCPM2 8-bit (ref clone) | 0.4% | 0/23 | 4× | 8.9% |
| voxcpm2-female | VoxCPM2 8-bit (ref clone) | 0.8% | 0/23 | 5× | — |
| qwen-design-male | Qwen3-TTS 1.7B Base 8-bit (ref clone) | 0.3% | 0/23 | 5× | 8.8% |
| qwen-design-female | Qwen3-TTS 1.7B Base 8-bit (ref clone) | 0.4% | 0/23 | 5× | 7.8% |

The first VoxCPM2 female sample produced invented/babbled speech on 2 of 23 sentences (CER 0.8, 0.79); a different
sample fixed it (0.8%). Because generative voices can do this, a sentence whose audio length is implausible for its text
(outside 5–25 characters/s; all good audio measured 7.5–20) is synthesized again, then spoken by the backup Silero voice
if still wrong. This catches loops, silence and truncation, **not** a wrong word at normal length.

Not measured (failed to run here, not judged): OmniVoice (mlx-audio 0.6.5 weight mismatch), Chatterbox (MLX conversion
not cached), XTTS-v2 (PyTorch env problem), ESpeech/F5 (needs the F5 runtime), RHVoice (no macOS build).
Conclusion: **Silero v5** is clearest and fastest (CPU, ~150× real time) → default (`silero-aidar`). Piper is the
reliable fallback on any computer. Qwen3-TTS (GPU, ~5× real time) is expressive but its built-in speakers are not native
Russian; VoxCPM2/Qwen voice design change voice between sentences, so they are not offered for live use.

## Step 12 — When to send English to the translator (timing policies) — M5 Max, 2026-11-11

Sermon "Jesus is Greater – Faith" (an English-speaking partner church, 2026-11-09; not used for any earlier tuning),
minutes 10–22 (720 s). The streaming recognizer (Whisper large-v3-turbo, MLX, default settings) ran once and its
output was recorded with timing (`interp-trace`: 196 finalized sentences, 2 005 words). Every policy was replayed over
that **same** recognizer output on the session audio clock (`bench-interp`). **Real models:** every unit translated by
Qwen3.6-35B-A3B-4bit (fast checking: same prompt, glossary, Scripture as live, no meaning review, so only the timing
policy differs), spoken by Silero Ксения with catch-up speed; one translator and one voice in order, like live. The
clock is simulated; the recognizer was NOT sharing the GPU (live it does — translation was ~3× slower in step 6/7
live-pace runs; at 0.2–0.4 s per translation here that is still small next to the voice). Data:
`data/eval/interp/an English sermon video/results.json`, reviewer flags in `review.md`.

**Word delay** = from the end of an English word until the Russian voice starts the unit containing it (what a
listener waits). Reviewer = local Qwen meaning reviewer on every unit (Wait-3: on each whole sentence, its fragments
joined); it errs both ways (step 7), so its counts compare policies, they are not error rates.

| Policy | Translations | Words / unit | Word delay p50 / p95 / max | Voice behind at end | Reviewer problems / 100 words |
|---|---|---|---|---|---|
| **Adaptive** (new default) | **148** | 13.5 | **6.4 / 11.4 / 14.7 s** | 9.8 s | 1.25 |
| Full sentence | 196 | 10.2 | 6.6 / 12.0 / 15.2 s | 9.7 s | 1.25 |
| Fixed groups (step 6 default) | 118 | 17.0 | 6.8 / 12.7 / 16.7 s | 14.7 s | **0.95** |
| Wait-3 (chunks of ≥ 3 words, 3 behind) | 575 | 3.5 | 20.0 / 37.1 / 43.4 s | 42.3 s | 3.69 |

Findings
- **The Russian voice is the bottleneck, not the translator.** Translation took 0.2 s (median) per unit; the Russian
  speech for 720 s of sermon is 640–650 s long (89 % of the time), so the voice queue sets the delay. The recognizer
  needs a further ~1.2–1.4 s after a sentence ends to finalize it (source lag, counted in the word delay).
- **Wait-3 is not usable with a voice:** fragments make 18 % more Russian speech (759 s for 720 s), the voice falls
  further behind every minute, and the reviewer found 3× more meaning problems (word order, cut negations).
- **Adaptive** has the lowest delay (p50 −0.2 s, p95 −0.7 s vs full sentence; −0.5 / −1.4 s vs fixed groups) with
  25 % fewer translations than full sentence. Fixed groups give the translator more context (fewest reviewer flags)
  but make listeners wait for the second sentence.
- No policy reaches word delay p95 < 10 s on this sermon; adaptive reaches unit-end p95 9.8 s. Further gains need a
  shorter Russian rendering or faster speech (step 13).
- Revision rate / committed stability: every policy translates only **finalized** recognizer text, so nothing already
  sent to the translator or spoken is ever revised (0 revisions by construction); ASR stability is used as an input
  (speech still pending), not traded for speed.
- Adaptive release reasons (148): complete thought & translator free 77, translator free after grouping 20, grouped
  while busy 14, held for a short sentence 12 / negation 12 / question 9, long pause 2, unfinished sentence 1, max wait 1.

## Step 13 — Expressive Russian speech — M5 Max, 2026-11-11

Same unseen sermon and recognizer trace as step 12. Every English sentence was analyzed from the **real sermon audio**
(`prosody/analyze.py`: librosa pYIN + RMS; pace, pitch, loudness, final contour, stressed words relative to the
pastor's running baseline). Every translated unit of the step-12 adaptive run (its real Qwen3.6 Russian) was planned
(`prosody/planner.py`); 30 of them (15 with a planned stress, 15 spread across the rest) were spoken by real voices in 4
conditions. Data: `data/eval/expressive/an English sermon video/results.json`; listening clips in `listening/` on the drive (not in
git). Errors = Whisper large-v3-turbo round trip (as step 9), after removing Whisper's own end-of-clip hallucination
(«Продолжение следует…», 9 of 120 clips, spread over all conditions). **Stress lift** = pitch (p90) of the planned
stressed Russian word minus the sentence median, word found by Whisper word timestamps; same word compared in both
renderings. None of this measures naturalness — that needs a Russian listener (E12, listening page).

Analysis: 35 ms per sentence (p95 100 ms), own thread. Planner over 148 units: 20 Russian stresses carried over
(«Бог», «Все», «ничего», «только», «не только», «невозможно», «благодатью», «не делаем» …), 78 English stresses
dropped because no Russian word was sure, pace changed in 87 units (range 0.95–1.06), 11 pauses added, gain −1.5…+1.5 dB.

| Condition (30 sentences) | Errors (CER mean) | Sentences > 15 % | Speech length | Synthesis p50 / p95 | Stress lift |
|---|---|---|---|---|---|
| Silero Ксения — Natural | 0.6 % | 0 | 151.6 s | 0.03 / 0.07 s | 4.1 st |
| **Silero Ксения — Expressive** | **0.6 %** | **0** | **151.4 s** | **0.03 / 0.06 s** | **6.3 st** |
| Qwen3-TTS Ryan — Natural | 1.7 % | 1 | 223.8 s | 1.12 / 3.15 s | 4.1 st |
| Qwen3-TTS Ryan — Studio (style instruction) | 67 % (2.0 % without one loop) | 2 | 225.5 s | 1.06 / 3.03 s | 4.3 st |

Findings
- **Expressive (Silero) costs nothing measurable:** same intelligibility, same length, same speed; the planned stressed
  words come out ~2.2 semitones higher than in the plain voice. Whether that sounds *better* is for the listening test.
- **Studio (Qwen instruction) is not ready:** the instruction changed nothing measurable, one sentence («Собственный
  разум.») became a laughing loop (live, the length check + backup voice would catch it), and Qwen speech is 48 %
  longer than Silero — the voice is already the bottleneck (step 12). Kept as an experimental choice only.
- Silero `<emphasis>` shortens the audio (may drop sound) and `volume` is rejected: not used. `pitch` on a word and
  `rate` work and keep length.
- Found: Roman numerals («XVII века») are read badly by every voice — normalization gap (E4), not yet fixed.

## Speech channel (step 15, 2026-11-11) — which mixer channel is someone talking on?

Automatic input picks the channel that carries **speech**, from 50 ms level readings only (no extra processing).
Measured on 6 s windows. Speech: real English sermon audio. Music: **synthetic** signals. No real worship
recording or real mixer has been measured yet.

| Signal | Pause share (p10–p90) | Steady-beat score (median; p90) |
|---|---|---|
| Real sermon speech | 0.31–0.65 | 0.46; 0.63 |
| Sustained chords (synthetic) | 0.00 | 0.37 |
| Legato singing (synthetic) | 0.00–0.08 | 0.12 |
| Drums 70–140 bpm (synthetic) | 0.70 | 0.78–0.92 |

Rule: a channel is speech-like when pauses are 15–80 % and the steady-beat score is below 0.72.

**Simulated 18-channel mixer** (`scripts/bench_speech_channel.py`, seed 3). Pastor = real sermon speech on a random
channel, synthetic chords/drums/singing on three others, his voice leaking 16 and 22 dB quieter into two other mics,
the main mix on 17/18. 32 windows of 20 s from two sermons:

| | Result |
|---|---|
| Pastor's channel picked | **32 / 32** (0 wrong, 0 undecided) |
| Time to pick | 6 s after he starts talking (median and p90) |
| Same mixer, band only, nobody talking | picked a channel **0 / 32** times |

## Step 16 — Windows speech path measured on the Mac's processor (M5 Max, 2026-11-11)

faster-whisper (the Windows recognizer) has no GPU on a Mac, so this measures only the **CPU fallback** a Windows PC
without NVIDIA would use. Real English sermon, 3 minutes (10:00–13:00 of 20261104), streaming as in a service,
`Systran/faster-whisper-small.en`, int8, 18 threads. **Windows / NVIDIA numbers: not measured yet.**

| Decoding | Streaming RTF (lower = faster; must stay < 1) | Avg pass |
|---|---|---|
| beam 5 | 1.81 — cannot keep up | 1846 ms |
| greedy (beam 1, now used on the CPU) | **0.87** | 884 ms |

The CUDA path keeps beam 5.

## Step 17 — Reliability trial (M5 Max, 2026-11-11) — 5 minutes; the 2-hour run is still to do

`churchtranslate soak`: the real app as a separate process, real English sermon audio (20261104, first 5 min)
played in real time into a live session, 4 SIMULATED phones (one fetching every voice clip), the Russian voice to the
phones only. Every failure injected once: all phones dropped, translation process killed, one phone stalled 90 s,
internet listening on with a cloudflared that keeps crashing, internet check failing.

| Result | |
|---|---|
| English segments / translations | 50 / 48 thoughts, all translated, none pending, none twice, none missing |
| Translation latency | p50 372 ms, p95 597 ms, max 725 ms (incl. the restart after the kill) |
| Voice | 48 spoken; 48/48 clips fetched by the phone (1.9 MB) |
| Phones after the drop / the stall | all reconnected and had every sentence, in order |
| Memory | app 2.2 → 2.8 GB; translator 19.3 GB flat (5 min is too short for a growth rate) |

All 11 checks passed. The 2-hour run (`soak <both sermons> --minutes 120`) was started and stopped at the owner's
request (no time today); it has **not** been done yet.

## RE1 — Russian speech recognition, streaming vs batch (branch `ru-en`, M5 Max, 2026-11-13)

Real Russian sermon (a Russian-speaking partner church, public video), mlx-whisper large-v3-turbo,
`transcribe --language ru` + `evaluate --language ru` (batch reference = same model over the whole file).

| Run | Audio | Matched | Omitted passages | Inserted passages (words) | Commit lag p50 / p95 / max | RTF |
|---|---|---|---|---|---|---|
| Before fixes, full sermon | 37.3 min | 98.1% | 0 (28 words scattered) | 4 (112) | 1.25 / 2.0 / — s | 0.233 |
| Before revised-tail fix, 5-min clip 13:00–18:00 | 5 min | 98.3% | 0 (2) | 1 (34) — 26-word sentence repeated | 1.11 / 2.11 / 7.25 s | 0.256 |
| **After fixes**, same clip | 5 min | 98.1% | 0 (2) | 1 (11) — 4-word leftover «бы … с которой» | 1.11 / 2.11 / 3.23 s | 0.236 |

Findings: (1) Whisper can loop on vocabulary-prompt words when a session starts mid-speech («Исход» ×56 from 15:45);
a Russian-only guard ignores such a pass (≤3 in a row), then removes only the repeated run. (2) The repeated
sentence came from Whisper revising its last committed words one pass later («был бы сотворен, с которой» →
«был сотворен, она…»); a Russian-only anchor now accepts a long re-heard run that ends ≤4 words before the
committed end. The taken-back words stay (append-only, rule 1). A sentence-style prompt was no better than the
term list (full sermon: 5 vs 4 inserted passages), so the list stays.

English → Russian unchanged: 5-min English clip (sermon-video-B 10:00–15:00) through `main` and `ru-en` with
Whisper's temperature retries seeded identically (test harness only): 296/296 passes and 65/65 sentences
identical. Unseeded, a single first-letter case differed — Whisper's random retry, not the code.

## RE2 — Russian → English translation (branch `ru-en`, M5 Max, 2026-11-13)

Input: the live recognizer's Russian sentences from the 5-min clip (a public Russian sermon video 13:00–18:00, RE1 run), translated
in order by `bench-ru-en` with the app's grouping and service; model mlx-community/Qwen3.6-35B-A3B-4bit (the app
default on this Mac, same as English → Russian). Results: `data/eval/ru_en_re2/` (review.md = side-by-side sheet).

| Prompt | Thoughts | Translated / failed | Russian sentences covered | Translate time p50 / p95 / max |
|---|---|---|---|---|
| v1 | 35 | 35 / 0 | 68 / 68 | 0.26 / 0.42 / 1.87 s |
| final (+ unclear-speech and pronoun rules) | 35 | 35 / 0 | 68 / 68 | 0.26 / 0.42 / 0.45 s |

Real session through the app (replay of the same clip, real Whisper + real translator, non-realtime): 71 Russian
sentences → 41 thoughts, 41 translated, 0 failed, every sentence in exactly one thought, Russian voice not started.

Line-by-line review (by Claude, not yet by the owner): natural English, theology terms right («прообразы» → types,
«испытанной праведности» → tested righteousness). v1 problems: a list item dropped («Исхода, Адама и Давида» →
"of Adam and David") and an invented phrase ("because of the fall" for a garbled «опять за счет»); both fixed by the
final prompt, tested with an unrelated example (Abraham, Isaac, Jacob) so the clip did not leak into the prompt.
Still open (RE3): Whisper's capitalized «Он» for Adam becomes "He/Him"; a «не» missed by recognition («так он
усвоил этого урока») is translated as recognized. The translator is not the bottleneck (≤0.45 s per thought).

## RE3 — Russian → English checking (branch `ru-en`, M5 Max, 2026-11-13)

Same flow as English → Russian: automatic checks → meaning reviewer (balanced: risky thoughts) → one re-translation
naming the problems, kept only if better. Reviewer = the loaded Qwen3.6-35B-A3B (no extra memory).
Russian-specific: negation incl. "unable/failed/no longer"; spoken filler («вот», «мы с вами») not counted as
omitted; capital He/Him/His mid-sentence → a separate capital-free question "who does [1:he] mean?", flagged by
rule when it is not God; garbled or cut-off Russian → "recognition may have misheard" (shown, never auto-changed).

**Labeled set** (`tests/fixtures/verification_cases_ru_en.json`, 35 cases: 20 correct, 15 errors; 5 real errors from
RE2, 10 synthetic; labels by Claude until the owner reviews) — `verify-eval-ru-en`:

| Version | Errors caught (checks / reviewer / either) | False alarms on 20 correct | Reviewer median |
|---|---|---|---|
| first | 6 / 11 / 11 of 15 | 3 | 0.40 s |
| final | 6 / 12 / **13 of 15** | **0** | 0.43 s |

Missed: an invented phrase on garbled Russian ("because of the fall"; the RE2 translator rule already prevents it)
and a «не» the recognizer never heard (the Russian reads fine on its own — a recognition limit, not checkable here).

**Live pace** (sentences arrive when the recognizer finalized them), 5-min clips: development clip 13:00–18:00 and
clip 25:00–30:00 (not used while writing the rules):

| Clip | Thoughts | Reviewed | Re-translated (kept) | Needs attention | Per thought: translate / with checking p50 / p95 |
|---|---|---|---|---|---|
| 13:00–18:00 (dev) | 68 | 39 | 2 (2) | 4 | 0.42 / 0.67 / 1.51 s |
| 25:00–30:00 | 73 | 42 | 2 (2) | 3 | 0.41 / 0.69 / 1.46 s |

Clip 25:00–30:00 attention list judged by Claude: 2 real («вечеря Господня» → "Lord's evenings"; Jeremiah's «нет
числа дням») + 1 arguable (garbled «а к людям»). Re-translations: «отчецу Анну» (misheard «пророчицу») → "priest Anna"
(wrong; the source is garbled), "His people" (God) → "his people" (pronoun question answered "Israel": style only).
Development clip: Adam's "He/Him" fixed automatically twice ("in everything he did"); attention list 4 = 3 false
alarms (Exodus "added", garbled «безчеловеком», «как и первые люди» comparison) + 1 sentence cut off at the clip end.
So on real speech roughly half of the attention items are false alarms — shown, never hidden, nothing auto-changed.
Also fixed during RE3 (RE1 part): the loop guard now catches 2–3 word loops («Исход, Второзаконие, Исход, …» at 25:00).

## RE4 — Russian → English Bible quotations (branch `ru-en`, M5 Max, 2026-11-13)

English Bible: owner's ESV PDF imported into a test data folder on the drive (`import-bible`, 5.0 s, 66 books,
31 086 verses; the 17 verses KJV has and ESV leaves out are the only gaps). Verse lookup after import: 0.007 ms for
4 verses. Model `mlx-community/Qwen3.6-35B-A3B-4bit`, balanced checking, live pace. Data: `data/eval/ru_en_re4/`.

**Reference detection on the whole recognized sermon (a public Russian sermon video, 37 min):** 8 references found, all correct
(Евреям 5:8-9, Римлянам 5:14, Осия 2:14 ×2, Иеремия 23:5, Исаия 53, Исаия 53:11-12 ×2); 0 wrong. Correctly not
resolved: «послание к Кремлянам, 5 глава, 14 стих» (misheard book — the pastor then said «Римлянам 5 ,14»),
«эти 50-е главы», «это 9 глава 6 стих» (Isaiah 9:6 said 16 thoughts after Jeremiah — no book named, not guessed).

| 5-min clip | thoughts | failed | translate p50 / p95 | with checking p50 / p95 | references → English | needs attention |
|---|---|---|---|---|---|---|
| A 18:00–23:00 | 69 | 0 | 0.39 / 0.51 s | 0.68 / 1.39 s | Hebrews 5:8-9, Romans 5:14 | 5 |
| B 30:10–35:10 | 72 | 0 | 0.39 / 0.53 s | 0.67 / 1.27 s | Jeremiah 23:5, Isaiah 53, Isaiah 53:11-12 ×2 | 3 |

Quoted verses (pastor reads aloud after the reference):
- Isaiah 53:11 «На подвиг души своей он будет смотреть с довольством» → "Out of the anguish of his soul he shall see
  and be satisfied" (ESV wording); 53:12 «Посему я дам ему часть между великими» → "Therefore I will divide him a
  portion with the many" (ESV wording).
- Hebrews 5:8 (old Synodal wording the pastor then explains) → own translation, close to ESV — correct, he
  paraphrases next.
- Known false alarms seen: «Римлянам 5 ,14» number check (fixed after the run, test added); «несогрешившими» →
  "had not sinned" flagged as added negation (the «не» is inside the word) — open, harmless (medium, not retried).

Not measured yet: the owner's review of these translations; ESV on a real app session (import from Settings).

## RE5 — Russian → English glossary (branch `ru-en`, M5 Max, 2026-11-13)

Starter glossary (58 terms) in a fresh data folder; Bible: KJV (bench folder without the ESV import). Model
`mlx-community/Qwen3.6-35B-A3B-4bit`, balanced checking, live pace. Data: `data/eval/ru_en_re5/`.

| 5-min clip | thoughts | failed | translate p50 / p95 | with checking p50 / p95 | needs attention |
|---|---|---|---|---|---|
| G1 12:10–17:10 («прообраз», Завет) | 53 | 0 | 0.41 / 0.53 s | 0.75 / 1.69 s | 7 |
| G2 25:00–30:00 (same clip as RE3 B) | 64 | 0 | 0.42 / 0.56 s | 0.73 / 1.29 s | 5 |

Terms: «прообраз» → "type(s) of Christ" in all 7 thoughts (the pastor: «по-английски types of Christ»);
«Ветхий / Новый Завет» → Old / New Testament in all 6; «вечера Господня» (recognizer's spelling of «вечеря») →
"the Lord's Suppers" (RE3 same clip: "Lord's evenings"; the plural follows the misheard Russian form). Glossary match
over the whole sermon: 27 terms used, no look-alike matches after the short-word rule («верно» ≠ «вера»).
Speed unchanged from RE3/RE4 (the glossary adds a few prompt lines).

## RE6 — English voice (branch `ru-en`, M5 Max, 2026-11-13)

12 English sentences from this app's Russian → English translations (RE4/RE5 clips), 21 voices. `rtf` = synthesis
time / audio length (median, first sentence excluded); Whisper large-v3-turbo round trip. Data: `data/eval/ru_en_re6/`.

| engine | voices | rtf | Whisper word errors | note |
|---|---|---|---|---|
| Kokoro-82M (MLX, Mac GPU) | 7 (3 female, 4 male) | 0.018–0.019 | 0.6–1.5% | 330 MB |
| Piper (CPU, any computer) | 6 (3 female, 3 male) | 0.011 medium / 0.08 high | 0.3–2.4% | 75–115 MB each |
| Qwen3-TTS 1.7B CustomVoice (Mac GPU) | 4 | 0.174–0.176 | 0.4–1.9% | 2.3 GB |
| macOS system | 4 | 0.08–0.11 | 0–0.9% | built in |

16 of 21 voices have one ">10% different" sentence: the name «Baal», which Whisper writes "Bale"/"Ball" — a name,
not a voice error. Excluding it, every voice said every word.

**Keep-up** (`scripts/tts_bench/keepup_en.py`): the app's voice engine read every English thought of two 5-min clips
at speed 1.0, without the automatic catch-up (up to 10% faster), speaking timeline simulated:

| voice | clip G1 speech / clip | lag p50 / end | clip G2 speech / clip | lag p50 / end |
|---|---|---|---|---|
| Kokoro Heart (f) | 272 / 295 s | 1.7 / 0.5 s | 326 / 300 s | 11.4 / 24.6 s |
| Kokoro Michael (m) | 304 / 295 s | 10.4 / 11.0 s | 368 / 300 s | 31.7 / 64.8 s |
| Piper Lessac (f) | 244 / 295 s | 1.3 / 0.8 s | 289 / 300 s | 2.8 / 1.3 s |

English speech can be longer than the Russian pastor's time: Kokoro Michael needs about speed 1.23 on clip G2, Heart
about 1.09 (catch-up gives 1.10). The speed per voice is a setting (0.7–1.4); RE8 (adaptive timing) handles the rest.
English → Russian: en_check identical (296/296, 65/65).

## RE8 — Russian → English live timing, whole app (branch `ru-en`, M5 Max, 2026-11-13)

`churchtranslate soak --direction ru-en`: real Russian sermon audio (a public Russian sermon video) played at live pace into the real
app; Russian recognition → Russian adaptive timing → translation + checking → Kokoro Michael at speed 1.1 (with
catch-up) → 3 SIMULATED phones. `lag` = how far the voice was behind the pastor when each sentence started.

| clip | thoughts | spoken | voice lag p50 / p95 / max | translation p95 | 11 soak checks |
|---|---|---|---|---|---|
| G1 (730–1030 s) | 59 | 59 | 2.6 / 5.2 / 10.5 s (max = first sentence, voice loading) | 0.56 s | all passed |
| G2 (1500–1800 s) | 67 | 67 | 2.2 / 4.3 / 8.3 s | 0.62 s | all passed |

Before RE8 (RE6 keep-up replay, speed 1.0, no catch-up, fixed grouping) Michael ended 64.8 s behind on G2.
English → Russian: en_check identical.

## RE9 / RE11 — Expressive English, failures, Windows voice path (branch `ru-en`, M5 Max, 2026-11-13)

Same soak as RE8 (real Russian sermon, live pace, Kokoro Michael 1.1):

| run | thoughts | spoken | voice lag p50 / p95 / max | translation p95 | checks |
|---|---|---|---|---|---|
| G1, style **Expressive** | 58 | 58 (58 with a plan: pace 0.95–1.06, loudness on 46, 1 stress, 1 pause) | 2.5 / 5.2 / 7.3 s | 0.50 s | all passed |
| G2, **5 failures injected** (phones dropped, translator killed, phone stalled 90 s, cloudflared crashing, internet lost), 6 phones | 59 | 59 | 2.2 / 4.3 / 8.1 s | 0.53 s | all passed |

Windows voice path: Kokoro Michael through **kokoro-onnx** on the processor (measured on the M5 Max CPU, not a
Windows PC): first load 30 s, 6.1 s of speech in 1.1 s (5.5× real time). Windows itself: code only.
English → Russian: en_check identical.

## Full sermons, start to finish, merged app (`main`, M5 Max, 2026-11-13)

`churchtranslate soak` with the whole sermon at live pace, 6 SIMULATED phones, voice on (Kokoro Michael 1.1 for
Russian → English, Silero Ксения for English → Russian), no injected failures. Data: `data/eval/full_sermons/`.

**Pass 1** (merge as committed, before the fixes below):

| sermon | direction | length | thoughts translated / spoken | failed | voice lag p50 / p95 / max | translation p95 | app memory |
|---|---|---|---|---|---|---|---|
| a public Russian sermon video (Russian) | RU → EN | 37.3 min | 450 / 450 | 0 | 2.4 / 4.0 / 12.7 s | 0.48 s | 2.2 → 3.3 GB ❌ |
| sermon-video-B (English) | EN → RU | 34.7 min | 408 / 408 | 0 | 2.3 / 4.0 / 14.3 s | 0.57 s | 2.4 → 3.4 GB ❌ |
| an English sermon video (English) | EN → RU | 49.8 min | 683 / 683 | 0 | 2.3 / 4.0 / 9.2 s | 0.54 s | 2.4 → 3.6 GB ❌ |

Every other check passed (every source sentence translated once and in order, phones got every sentence and every
audio file), except on an English sermon video: **four English sentences were committed twice** (1272.8–1284.0 s).

Found and fixed (both existed in English → Russian before the merge):
1. **Memory**: MLX (in-process Whisper) keeps freed graphics buffers; each pass has a new window length, so the cache
   grew without end: 1.3 → 5.2 GB in 160 passes. Capped at 256 MB: flat at ~270 MB, same speed (101 passes:
   80.6 s uncapped, 78.2 s at 256 MB, 79.9 s at 1 GB).
2. **Repeated sentences**: Whisper rewrote the last 3 committed words one pass later («…should work itself out» →
   «…should lead us to…»); with no exact anchor the stabilizer kept the whole re-heard passage. The Russian RE1 fix
   (anchor on a long re-heard run ending ≤ 4 words before the committed end) now runs for English too.
3. **Dropped new words** (found while checking fix 2): «That yes, we believe in God.» was committed and the next
   window began with the NEW words «We believe that God created…»; they were dropped as a re-hearing with one
   misheard word. A re-hearing ends where the committed word ended; these ended 2.1 s later. The one-word allowance
   now needs the matched word to end within 1.5 s of the committed one.

Recognition check after fixes 2–3 (`transcribe` + `evaluate` against a batch reference, whole sermons; same method as
RE1). "Omitted passages" counts ≥ 4 missing words in a row; the word count in brackets includes shorter gaps:

| sermon | before (English: 2026-11-09 v4; Russian: RE1) | after all fixes (2026-11-14) |
|---|---|---|
| sermon-video-B | 97.8 % matched, 0 omitted (64), 1 inserted (41 w) | 97.9 %, **0 omitted (59)**, 2 inserted (43 w) |
| an English sermon video | (pass-1 soak: 4 sentences repeated) | 99.2 %, **0 omitted (25)**, 2 inserted (54 w) |
| a public Russian sermon video (RU) | — | 98.0 %, **0 omitted (28)**, 2 inserted (76 w) |

Commit lag p50 / p95 ≈ 1.28 / 1.95 s; speed RTF ≈ 0.25 (unchanged). An intermediate version (fix 2 without fix 3)
had 1 omitted passage on each English sermon; that is how fix 3 was found. English → Russian safety check on the
5-minute clip now differs from the old app in one place, the fix itself: the old app repeated the sentence
«…look at this word fatherless in there's 42 references… The word»; the new one has it once (plus 3 punctuation-level
word differences after it, from the changed window).

**Pass 2** (2026-11-14, all three fixes; same settings):

| sermon | direction | thoughts translated / spoken | failed | voice lag p50 / p95 / max | app memory start → end |
|---|---|---|---|---|---|
| a public Russian sermon video (Russian) | RU → EN | 452 / 452 | 0 | 2.4 / 4.0 / 8.7 s | 2.2 → 2.5 GB (57.6 MB/h ❌ by 8 MB/h) |
| sermon-video-B (English) | EN → RU | 409 / 409 | 0 | 2.3 / 3.9 / 14.3 s | 2.4 → 3.0 GB (one step, see below) |
| an English sermon video (English) | EN → RU | 700 / 700 | 0 | 2.3 / 3.9 / 9.1 s | 2.4 → 3.0 GB (one step, see below) |

All other checks passed, including **no re-committed sentences** (the soak's duplicate check was corrected: it now
counts the same words re-committed for audio already covered; pass 1 still shows its 2, pass 2 has 0. The one pair it
used to flag in pass 2 is the pastor reading a C.S. Lewis line twice, which the batch reference confirms).

Memory no longer climbs; it is flat with one-time steps. Each step lands on the longest Russian sentence spoken so far
(sermon-video-B +151 MB at a 469-character sentence; an English sermon video +81 MB at 394). Isolated test (Silero Ксения, real
sentences from these runs, rising length then the 6 longest + mixed × 8 rounds): memory rises with the longest sentence
(+100 MB at 469 characters) and then stays at 1 087 MB for all 8 rounds, a fixed peak and not a leak. The soak's
50 MB/h line still fails because of those steps; the 2-hour run (step 17, postponed by the owner) is the real leak test.

**Pass 3** (2026-11-14, same code as pass 2, with 5 injected failures per sermon: every phone disconnected, translation
process killed, one phone stops reading for 90 s, cloudflared crashing, internet unreachable):

| sermon | direction | thoughts translated / spoken | failed | voice lag p50 / p95 / max | app memory start → end |
|---|---|---|---|---|---|
| a public Russian sermon video (Russian) | RU → EN | 439 / 439 | 0 | 2.4 / 3.9 / 10.4 s | 2.2 → 2.5 GB (54.4 MB/h ❌ by 4 MB/h) |
| sermon-video-B (English) | EN → RU | 406 / 406 | 0 | 2.3 / 4.0 / 14.3 s | 2.4 → 3.0 GB (one step) |
| an English sermon video (English) | EN → RU | 696 / 696 | 0 | 2.3 / 4.2 / 9.7 s | 2.4 → 3.0 GB (one step) |

Every other check passed in all three, with the failures: every source segment in a translation, none translated twice,
none pending, no gaps > 20 s, no repeated segments, phones without a forced reset got every sentence in order, all phone
audio downloads worked, latency did not drift, app stayed up. Only the memory line fails, for the same bounded Silero
steps as pass 2.

## Advanced audio: noise reduction and automatic volume (step 15, M5 Max, 2026-11-14)
5-minute clips (English sermon-video-B, Russian a public Russian sermon video), whole streaming recognizer (`transcribe` + `evaluate`
against a batch reference of the clean clip). The clean-up runs exactly as in the app (streaming, 16 kHz, 0.1 s
blocks). "Noisy" = room/PA noise mixed in: pink noise (fans, air) + 60 Hz hum with harmonics, 10 dB below the loud
parts of the speech. "Too quiet" = the same audio 30 dB quieter (a mixer send turned far down). Scripts:
`.cache/scratch/s15/`.

| clip | English matched | Russian matched |
|---|---|---|
| clean | 96.8 % | 98.1 % |
| clean + noise reduction | 96.8 % (identical text) | 97.8 % |
| noisy | 95.6 % | 95.3 % (1 omitted passage) |
| noisy + noise reduction | 95.2 % | **96.4 %** (0 omitted) |
| too quiet | 92.6 % (4 omitted passages) | 97.5 % |
| too quiet + automatic volume | **97.3 %** (1 omitted) | 97.5 % |
| noisy + noise reduction + automatic volume | 95.6 % | 95.5 % |

Whisper copes with steady noise on its own; noise reduction helps the Russian recognizer a little and the English
one not at all. Automatic volume rescues a far-too-quiet English feed. Both stay **off by default** (the tested
path is unchanged) and are offered in Settings → Audio processing for a noisy or too-quiet feed. English → Russian
safety check after the change: identical.

## Live input through a Focusrite Scarlett 2i2 4th Gen (M5 Max, 2026-11-17)
Real sermon audio played into the 2i2 (Analogue 1, line level, 48 kHz), live session, English → Russian, 2 minutes.
- Input level after setting the gain: peaks −7 to −13 dBFS, no clipping. 22 blocks translated, 0 failed, translation
  ~1.8 s per block, Russian voice 4–5 s behind the pastor, 19 spoken, 0 skipped.
- 4 blocks flagged by the meaning reviewer; on reading, 3 were correct (false alarms) and 1 was a real addition
  (a garbled Hebrews 12:1 filled in with «отложим все помыслы»).
- Reviewer rule added ("meaning_changed needs a real difference"). `verify-eval`, 88 labeled cases (73 ok, 15 errors),
  Qwen3.6-35B-A3B-4bit: before — reviewer caught 14/15, false alarms 10/73; after (2 runs, identical) — caught 12/15,
  false alarms 3/73. The 3 errors the reviewer now misses are all caught by the automatic checks (negation, number,
  repetition), so checks + reviewer still catch 15/15. Note: an earlier run of the same set recorded 3 false alarms
  before the change; the reviewer varies between runs.
- Re-translating the session (whole service: checks, review, retry) with the new rule: 0/23 flagged; the two
  sentences Whisper split ("thing. in our lives", "Christ? and this activity?") merged read as one Russian sentence
  each. The garbled verse was again filled in (this time with the correct Synodal wording) and not flagged — open.
- Whisper writes a period/question mark mid-sentence and continues in lowercase in 20 of 268 stored segments. The
  segmenter now holds such a sentence end when the next word is visibly lowercase; measured effect is small
  (en_5min 9 → 8, ru_5min 15 → 15; word counts and commit lag unchanged) because the next word usually turns
  lowercase only one pass (~1 s) later.

## Windows — NVIDIA RTX 3070 8 GB, i9-9900K, 16 GB RAM (branch `windows`, 2026-12-07)

First run on a real Windows PC (a test PC; the church PCs will differ). Driver 621.47, CUDA 12
wheels, llama.cpp b11929 win-cuda. Real sermon audio; phones SIMULATED by the soak tool.

| What | Measured |
|---|---|
| Whisper large-v3-turbo, faster-whisper float16 on the GPU, 3 min of sermon-video-B | streaming RTF 0.31, load 3.9 s, device `cuda` |
| Whisper float16 vs int8_float16 (5 min, streaming) | English 99.2 % same words; **Russian (a public Russian sermon video 730 s) int8 dropped a 24-word passage, every run** → float16 kept |
| Graphics memory | Whisper float16 2.2 GB (int8 1.2), Qwen3.5 9B Q4_K_M 5.4 GB (8192 context), other programs 0.75–1.1 GB |
| Qwen3.5 9B alone, 12 sermon sentences | median 723 / p95 1017 ms, 63.5 tokens/s, load 13 s |
| Qwen3.5 9B in a live session next to Whisper (8 GB card full) | 13–15 tokens/s: part of the model runs off the card |
| Silero Ксения (CPU) | RTF 0.27, load 12 s |
| Kokoro Michael, kokoro-onnx (CPU) | about 0.3 × real time |
| Session start (3 local models) | 28–42 s |

5-minute soaks (6 simulated phones, no faults):

| run | translation p50 / p95 | voice lag p50 / p95 |
|---|---|---|
| Free local only, EN→RU (source checkout) | 6.0 / 8.6 s | 20.4 / 33.6 s (8 GB card too small for both models) |
| **Precision** (cloud hearing + Claude haiku + Silero), installed church-edition app, EN→RU | Claude 0.78 / 1.01 s | 5.9 / 10.9 s |
| **Precision**, installed church-edition app, RU→EN (Kokoro Michael) | Claude 0.67 / 1.09 s | 10.7 / 15.1 s (continuous, unhurried voice) |

In Precision the local backup also translates in the background (18 / 28 unspoken backup lines); the soak tool counts
them as "translated twice" and their sentences as "missing" on phones — a test-tool limit, the Claude lines were all
translated once and all spoken. Precision with the local backup off: session starts in 0.1 s. Instant (gpt-live)
translated and spoke. church tunnel `church.example.org` served the phone page (200, 0.3 s); operator API over
the tunnel 404; operator port unreachable from another computer.
