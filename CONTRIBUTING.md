# Contributing

## Branching
- `main` is always releasable: every commit on it passed `scripts/check.sh`.
- Work happens on short-lived branches named `step-<n>/<topic>` (roadmap steps from MASTER_REQUIREMENTS §16) or `fix/<topic>`.
- Merge to `main` only after checks pass; prefer fast-forward or squash.

## Commits — Conventional Commits
`<type>(<scope>): <summary>` with types `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, `chore`.
Scopes: `asr`, `audio`, `ui`, `desktop`, `settings`, `sessions`, `network`, `translation`, `bible`, `tts`, `listener`.
Body: what was verified and how (tests, real sermon, hardware). Never claim untested behavior.

## Versions and releases
- Semantic versioning. Until the MVP (MASTER_REQUIREMENTS §17) is met, versions are `0.x`.
- Each completed roadmap step bumps the minor version and gets an annotated tag `v0.<step>.0`.
- Release notes go in `CHANGELOG.md` (Keep a Changelog format) before tagging.

## Checks
- `scripts/check.sh` — lint, format, types, tests, frontend build, dependency audit.
- `cd apps/web && npm run e2e` — Playwright browser tests against a real engine (uses installed Chrome).
- `cd backend && uv run pytest` — includes real-model tests (Apple Silicon, downloads models once).

## Real-sermon evaluation
```
cd backend
uv run python -m churchtranslate transcribe ../data/sermons/<file>.wav > run.json
uv run python -m churchtranslate evaluate ../data/sermons/<file>.wav --streaming run.json
```
Record results in docs/architecture/BENCHMARKS.md (measured numbers only).
