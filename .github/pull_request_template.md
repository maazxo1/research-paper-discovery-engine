## What and why
<!-- One or two sentences. Link the doc section, ADR or issue this implements. -->

## How it was tested
<!-- Commands run, new tests, benchmark numbers if a hot path changed. -->

## Checklist (docs/13-engineering-standards.md)
- [ ] `pnpm lint`, `pnpm typecheck` and `pnpm test` pass locally
- [ ] Tests cover the change (property tests for codecs and formats)
- [ ] No new paid service, binding or setting (NFR-1: $0)
- [ ] Hot-path changes: CPU benchmark re-run, still ≤ 9 ms p99
- [ ] Binary format changes: spec in docs/04 updated and format version bumped
- [ ] Docs or an ADR updated if the design changed
