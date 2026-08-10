# GitHub Release Draft — v0.2.0

Draft content for the GitHub Release page. **Not yet created.** Assets
are NOT uploaded in this step; they are named below for the release
step.

## Release summary

Scientific Statistics Skill v0.2.0 — portable Agent Skill + deterministic
statistical runtime for defensible analysis of scientific experimental data,
with a first domain profile for MOF/materials experiments.

## Major capabilities

- Safe basic statistics: descriptive, Welch/Student/Mann–Whitney, paired
  t/Wilcoxon, ANOVA/Welch-ANOVA/Kruskal–Wallis, post-hoc with multiplicity
  correction, effect sizes + CIs, Pearson/Spearman, OLS, raw-data plots
- Experimental hierarchy validation and experimental-unit / pseudoreplication
  protection
- Batch/treatment confounding diagnostics (complete confounding blocks)
- Linear mixed-effects models (random intercept/slope, nested-model LRT,
  convergence/singularity diagnostics)
- Repeated measures: structure inspection, paired occasions, one-way
  RM-ANOVA with sphericity diagnostics, Friedman, repeated LMM
- Reproducibility / reliability / agreement: variance decomposition, VC-ICC,
  six classical ICC variants with CIs, CV, Bland–Altman
- MOF/materials domain guardrails

## Scientific safety principles

- Row count ≠ sample size until independence is established
- Technical replicates ≠ synthesis replicates
- Failed experiments are never silently discarded
- Correlation ≠ agreement; non-significant bias ≠ acceptable agreement
- Complete confounding cannot be rescued by modeling
- Classical ICC requires complete balanced designs; duplicates block, never
  silently averaged

## Validation

- 500 tests, full suite passed twice (0 failures)
- Mauchly / Greenhouse–Geisser: independently golden validated (pingouin 0.6.1)
- Huynh–Feldt: experimental / non-primary (property-tested only)
- Classical ICC (six variants incl. CIs): independently golden validated
  (pingouin 0.6.1 Wine dataset)
- Bland–Altman: golden validated (pingouin 0.6.1 dataset)
- VC-ICC CI: not implemented
- Release-validated on Python 3.13.9; declares >=3.10
- Normal test suite requires no Pingouin (development-oracle only)

## Compatibility

- v0.1's 17 original tests still pass; legacy CLI commands and Python API
  retained; `git diff v0.1.0..v0.2.0` is additive except version strings
- Documented exceptions: classical ICC duplicate cells now block (was silent
  mean aggregation); `replicate_type` maps to `observation_role`

## Known limitations

See `docs/KNOWN_LIMITATIONS_V0.2.md`: no GLMM, no Satterthwaite/Kenward–Roger,
no arbitrary residual covariance structures, no repeated-measures Bland–Altman,
no measurement-level longitudinal hierarchy model (explicit aggregation
required), no VC-ICC CI, no Gage R&R/MSA, no raw SEM/PXRD/isotherm analysis,
HF experimental/non-primary.

## Installation

```bash
pip install scientific_statistics_skill-0.2.0-py3-none-any.whl   # provides `scistat`
# or from source: pip install .
```

As an Agent Skill: copy the repository (SKILL.md + references/ + schemas/ +
adapters/) into the agent's skill directory; see `adapters/`.

## Artifacts (for the release step)

```text
scientific_statistics_skill-0.2.0-py3-none-any.whl
scientific_statistics_skill-0.2.0.tar.gz
```

Both built and verified locally (fresh-environment install + installed-CLI
smoke matrix passed).
