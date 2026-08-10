# Release Manifest — v0.1.0 (historical)

This file records the verification performed for the v0.1.0 baseline
release. It is intentionally preserved as history. The v0.2.0 release
candidate verification is reported in the v0.2.0 Release Candidate
Report (see the release/hardening handoff).

## Verified

- Python environment used for release validation: Python 3.13.5.
- Test suite: 17 passed.
- Smoke-tested commands: inspect, describe/compare paths, Welch ANOVA, Spearman correlation, OLS regression, group plot.
- Pseudo-replication demo triggers `PSEUDOREPLICATION_RISK`.
- `SKILL.md` remains below the 500-line guidance used by Claude Code documentation.

## Core dependencies validated in build environment

- NumPy 2.3.5
- pandas 2.2.3
- SciPy 1.17.0
- statsmodels 0.14.6
- matplotlib 3.10.8
- openpyxl 3.1.5
- pytest 9.0.2

## Known v0.1 limitations

See `SKILL.md` and `docs/ROADMAP.md`. In particular, mixed-effects/nested inference, DOE/RSM, raw characterization analysis and Bayesian optimization are intentionally not implemented.
