# Claude Code Handoff Guide

This document is written for a coding agent taking over development after v0.1.

## Mission

Extend `scientific-statistics` without weakening its statistical safety guarantees. Method count is secondary to correctness, explicit design assumptions and reproducibility.

## Read order before editing

1. `SKILL.md`
2. `references/00-principles.md`
3. `references/01-experimental-unit.md`
4. `references/14-safety-guardrails.md`
5. `docs/ARCHITECTURE.md`
6. `docs/ROADMAP.md`
7. `docs/TEST_STRATEGY.md`
8. target-version specification in `docs/`
9. relevant source modules and tests

Do not begin implementation before this read sequence is complete.

## First commands

```bash
python --version
pip install -r requirements.txt
pytest -q
python scripts/scistat.py inspect examples/mof_two_group.csv
python scripts/scistat.py compare examples/mof_two_group.csv --response BET --group treatment --method welch
```

Record baseline test status before modifying code.

## Development contract

For every new statistical method or workflow:

1. Add/update a reference document defining:
   - scientific question;
   - eligible data structure;
   - estimand;
   - assumptions;
   - stop conditions;
   - effect/uncertainty outputs;
   - reporting language.
2. Add deterministic implementation.
3. Add structured CLI or public function output.
4. Add synthetic numeric tests against known/independent expected values.
5. Add at least one misuse/failure test.
6. Add an example only after tests pass.
7. Update roadmap/changelog/version.
8. Re-run full test suite.

## Forbidden implementation shortcuts

Do not:

- build a test selector that routes purely from Shapiro/Levene p-values;
- infer independent n from number of rows;
- average technical replicates silently;
- silently delete missing/outlier/failed rows;
- use uncorrected pairwise tests after a multi-group question;
- auto-select predictors by stepwise p-values in core workflows;
- treat PXRD/isotherm curve points or SEM particles as independent synthesis replicates;
- implement advanced methods only as prompt text without numerical validation;
- change existing CLI semantics without migration notes and compatibility tests.

## Code conventions

- Python 3.10+.
- Keep numeric logic separate from agent-language instructions.
- Return plain dict/list/scalar structures that serialize to JSON.
- Make randomness explicit and seeded.
- Prefer scipy/statsmodels/sklearn-style mature implementations where appropriate.
- If a package lacks a needed method, either add a well-tested dependency or implement from a citable formula with independent validation tests.
- Never depend on proprietary model SDKs in core numeric modules.

## Version workflow

### To build v0.2

Focus only on hierarchy, mixed effects, repeated measures, batch diagnostics and reproducibility. Do not start DOE in the same change set.

Suggested sequence:

1. add hierarchy schema;
2. add `hierarchy.py` validator;
3. add batch-confounding diagnostics;
4. add linear mixed model wrapper;
5. add repeated-measure visualization;
6. add reproducibility metrics;
7. update MOF profile;
8. add scenario tests;
9. update CLI;
10. release v0.2.

### To build v0.3

Only after v0.2 tests are stable, add DOE/RSM/power/multi-response design according to `docs/V0.3_SPEC.md`.

## Definition-of-Done checklist for every PR

- [ ] baseline tests captured;
- [ ] new reference eligibility rules exist;
- [ ] new code path has unit tests;
- [ ] misuse/failure behavior is tested;
- [ ] output is JSON serializable;
- [ ] randomness is seeded;
- [ ] no guardrail regression;
- [ ] examples use independent-unit semantics correctly;
- [ ] CLI help updated;
- [ ] changelog/version updated when release-facing;
- [ ] all tests pass.

## How to use Claude Code with this package

Install/copy the skill directory under a Claude Code skill location and invoke `/scientific-statistics`, or allow automatic triggering from its description. Keep detailed docs outside `SKILL.md`; Claude Code supports bundled support files and recommends a focused skill body.

When working on implementation, explicitly tell Claude Code:

> Read `docs/CLAUDE_CODE_HANDOFF.md` and implement only the next target version. Preserve all v0.1 statistical guardrails and public CLI behavior unless the target spec explicitly changes it. Run the full test suite before and after modifications.
