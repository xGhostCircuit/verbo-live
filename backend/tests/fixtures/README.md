# Test fixtures

| File | What it is |
|---|---|
| `synthetic_sermon_16k.wav` | **Synthetic** speech generated with macOS `say -v Samantha` (16 kHz mono, 18.9 s). Clean TTS audio is far easier than a real sermon; passing ASR tests on it says nothing about real-church accuracy. Real recordings with verified transcripts are required (see docs/architecture/TEST_PLAN.md). |
| `synthetic_sermon_16k.txt` | The exact text given to `say` (reference transcript). |
| `synthetic_sermon_ru_16k.wav` | **Synthetic** Russian speech, macOS `say -v Milena` (16 kHz mono, ~15.6 s), for the Russian → English screen test (RE7). Says nothing about real-church accuracy; real Russian sermon results are in BENCHMARKS.md (RE1–RE6). |
| `synthetic_sermon_ru_16k.txt` | The exact text given to `say`. |
