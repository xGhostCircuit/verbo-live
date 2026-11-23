# MVP acceptance tests and quality plan

Each criterion lists how it is verified. "Auto" = pytest/vitest; "Manual" = documented checklist with recorded result.

## Phase 1–2 (current)
| # | Criterion | Verification | Result |
|---|---|---|---|
| A1 | App launches and serves the operator UI on localhost only | Auto (Host guard, token) + Manual | pass |
| A2 | Settings persist, validate, recover from corruption | Auto | pass |
| A3 | Input devices enumerated with channels and rates | Auto (real PortAudio) | pass |
| A4 | USB mixer detected with its exposed channel count | Manual on real mixer | **not run — no mixer available** |
| A5 | Per-channel meters; operator selects channel(s) | Auto (routing) + Manual UI | pass (1-ch mic only) |
| A6 | Selected channel feeds local ASR | Auto (file replay E2E) + Manual mic | pass (file); mic manual pending |
| A7 | Every recognized word committed once, in order; no words lost at window boundaries | Auto (scripted + real Whisper) | pass |
| A8 | No text produced from silence | Auto | pass |
| A9 | Mixer unplug detected within 2 s; same device resumes; no silent switch | Manual unplug test | **not run** |
| A10 | Session history + TXT/SRT/VTT/JSON export | Auto | pass |

## Translation-phase criteria (to be implemented)
Negation preserved (corpus of ≥200 sermon sentences with negation/conditions), no source span uncovered (coverage map), Scripture references exact, glossary consistency, verification flags never dropped.

## Evaluation corpus required (owner action)
- 10+ real sermon recordings (≥ 5 h total) with permission, covering slow/fast/emotional preaching, accents, Scripture reading, music, congregation noise.
- Human-verified English transcripts for ≥ 1 h (WER ground truth).
- Bilingual (EN/RU) reviewers familiar with Synodal terminology for translation scoring: omissions, additions, meaning changes, terminology, naturalness (separate scores — no single aggregate).

## Long-run
2 h replay at real-time pace: memory growth < 200 MB, no dropped blocks, commit lag p95 stable.
