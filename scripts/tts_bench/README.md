# Russian voice benchmark (dev only)

Each engine runs in its own throwaway venv (`uv venv`; piper-tts / silero+torch / mlx-audio / coqui-tts).
Write `sentences.json` next to these scripts (normalized `backend/tests/fixtures/tts_ru_eval.json`), run `run_basic.py piper denis ...`, `run_basic.py silero aidar ...`, `run_mlx.py qwen17`, then `evaluate.py` from the backend env. Results: docs/architecture/BENCHMARKS.md.

# English voice benchmark (RE6, Russian → English, dev only)

From `backend/` (project env, voices on the drive): `uv run --no-sync python ../scripts/tts_bench/bench_en_voices.py`
synthesizes 12 real Russian → English translations with 21 English voices into `out_en/` (not in git) and runs the
Whisper round-trip; `keepup_en.py <results.json> <voice ids>` replays a 5-min clip's English thoughts through the
app's voice engine and simulates the speaking timeline. Results: `data/eval/ru_en_re6/`, BENCHMARKS.md RE6.
