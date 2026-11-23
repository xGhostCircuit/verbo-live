## What & why
<!-- Which MASTER_REQUIREMENTS IDs does this address? e.g. R9, F5 -->

## How it was verified
- [ ] `scripts/check.sh` passes (lint, types, unit/integration, frontend, build, dependency audit)
- [ ] `npm run e2e` in `apps/web` passes (if UI changed)
- [ ] Real-hardware / real-sermon check, if applicable (describe; say "not run" if not)

## Faithfulness checklist
- [ ] No path can silently drop, invent or rewrite source speech
- [ ] No paid/cloud AI dependency added; no new outbound connection without a setting
- [ ] No UI control for an unimplemented feature
- [ ] Docs updated: STATUS.md / MASTER_REQUIREMENTS.md / BENCHMARKS.md (measured numbers only)
