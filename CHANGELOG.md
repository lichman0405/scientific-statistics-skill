# Changelog

## Unreleased — v0.2 Phase 1 + Phase 1.1

### Phase 1 — Experimental Hierarchy

- Added `schemas/hierarchy.schema.json` — 5-level nested hierarchy schema (experiment → synthesis_batch → sample → measurement → sub_observation).
- Added `scripts/scistat_skill/hierarchy.py` — validate JSON hierarchies and auto-detect hierarchy structure from flat DataFrames.
- Added `hierarchy` CLI subcommand (`scistat hierarchy DATA_FILE --output out.json`).
- Added hierarchy integration with QC pseudo-replication detection.
- Added 31 hierarchy tests covering scenarios A-F and invariants.
- Maintained all v0.1 (17) tests passing.

### Phase 1.1 — Hierarchy Semantics Correction

- **Separated `observation_role` from `independence_status`** — two orthogonal concepts:
  - `observation_role`: experimental_unit, technical_replicate, repeated_measure, sub_observation, unknown
  - `independence_status`: confirmed, assumed, needs_confirmation
- **Corrected experimental unit identification**: 2 synthesis batches × 3 BET measurements now correctly reports 2 experimental units + 6 technical replicates (was: 0 independent, 6 technical).
- Added `repeated_measure` support via `time_point` and `cycle` detection.
- Added `time_column` and `cycle_column` to hierarchy CLI.
- `from_dataframe` now creates parent synthesis_batch observations when measurement/sample columns exist.
- Deprecated `replicate_type` field with backward compat mapping to `observation_role`.
- Added scenarios G-J: synthesis with technical BET, repeated time points, repeated measures + technical replicates, ambiguous independence.
- Updated reference docs: 01-experimental-unit.md (hierarchy model), 13-mof-profile.md (hierarchy rules), 14-safety-guardrails.md (hierarchy guardrails), SKILL.md (hierarchy CLI usage).
- All 59 tests (17 v0.1 + 42 hierarchy) passing.

## 0.1.0 — Initial usable release

- Added portable `SKILL.md` workflow and statistical guardrails.
- Added CSV/XLSX/JSON loader and dataset inspector.
- Added descriptive statistics.
- Added independent Welch/Student/Mann-Whitney comparisons.
- Added paired t/Wilcoxon comparisons.
- Added one-way ANOVA, Welch ANOVA and Kruskal-Wallis with v0.1 post-hoc paths.
- Added Pearson/Spearman correlation.
- Added OLS regression with basic diagnostics.
- Added effect sizes, selected confidence intervals and multiplicity correction.
- Added raw-data group/scatter plotting helpers.
- Added MOF/materials v0.1 domain rules.
- Added development roadmap through v1.0 and agent handoff documentation.
