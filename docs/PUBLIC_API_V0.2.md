# Public API — v0.2.0

Inventory of the supported public surface of `scistat_skill` (package
`scripts/scistat_skill/`, import name `scistat_skill`). Private helpers
(`_`-prefixed) are NOT part of the supported API. Signatures below are
current on branch `release/v0.2.0`.

All analysis functions return JSON-serializable `dict` payloads
(asserted via `json.dumps(..., allow_nan=False)` in the strict-JSON
suite) unless stated otherwise.

---

## io — `load_table(path, sheet=None)`

- **Purpose**: load CSV / Excel (XLSX) / JSON tabular data into a DataFrame.
- **Required**: `path` (file path).
- **Important optional**: `sheet` (Excel sheet name).
- **Output**: `pd.DataFrame`.
- **Blocking**: unsupported extension / unreadable file → raises or returns an
  error payload per CLI behavior (see `cli.py`).

## qc — `inspect_dataframe(df)`

- **Purpose**: structural QC: missing values, duplicates, pseudo-replication
  risk, experimental-unit ambiguity.
- **Required**: `df`.
- **Output**: `dict` with issues (incl. `PSEUDOREPLICATION_RISK`).

## descriptive — `summarize(df, columns, group=None, confidence=0.95)`

- **Purpose**: descriptive statistics (per column, optionally per group).
- **Required**: `df`, `columns`.
- **Important optional**: `group`, `confidence`.
- **Output**: `dict` with per-column summaries.

## compare — `compare_two_independent(df, response, group, method="welch", levels=None, confidence=0.95)`

- **Purpose**: two independent groups — Welch / Student t / Mann–Whitney.
- **Blocking**: pseudo-replication risk, `needs_confirmation` independence,
  invalid `method`.
- **Output**: `dict` (test statistics, effect size, CI).

## compare — `compare_two_paired(df, response, group, pair_id, method="paired_t", levels=None, confidence=0.95)`

- **Purpose**: paired t / Wilcoxon signed-rank.
- **Required**: `pair_id`.
- **Output**: `dict`.

## compare — `compare_multiple(df, response, group, method="anova", posthoc=None, correction=None)`

- **Purpose**: one-way ANOVA / Welch ANOVA / Kruskal–Wallis + post-hoc
  (Tukey HSD, pairwise Welch / Mann–Whitney with multiplicity correction).
- **Output**: `dict`.

## multiple — `adjust_pvalues(pvalues, method)`

- **Purpose**: multiplicity correction (e.g. Benjamini–Hochberg, Bonferroni).
- **Output**: `dict` / array of adjusted p-values.

## effects — `hedges_g(x, y)`, `cohen_dz(diff)`, `rank_biserial_from_u(u, n1, n2)`, `signed_rank_biserial(diff)`

- **Purpose**: effect sizes (independent, paired, rank-based).
- **Output**: `dict` (estimate + CI where supported).

## correlation — `correlate(df, x_col, y_col, method="pearson", confidence=0.95, bootstrap=False, seed=None)`

- **Purpose**: Pearson / Spearman correlation with CI.
- **Output**: `dict` (r, p, CI; bootstrap CIs when requested).

## regression — `ols_regression(df, formula, confidence=0.95)`

- **Purpose**: OLS regression (statsmodels) with diagnostics.
- **Output**: `dict`.

## hierarchy — `validate(observations)`

- **Purpose**: validate an experimental hierarchy (JSON hierarchy /
  observation list) and return a structured report.
- **Required**: hierarchy observations.
- **Output**: `dict` (validity, issues, structure summary).

## hierarchy — `from_dataframe(df, *, id_column, synthesis_column, sample_column, measurement_column, observation_role_column, batch_column, operator_column, instrument_column, response_column, time_column, cycle_column, status_column, replicate_type_column)`

- **Purpose**: build and validate a hierarchy from a flat DataFrame;
  auto-detects synthesis/sample/measurement columns; accepts legacy
  `replicate_type_column` with backward-compatible mapping.
- **Output**: `dict` (hierarchy + validation).

## batch_check — `check_batch_confounding(df, *, treatment_column, batch_column, synthesis_column=None, experimental_unit_column=None, operator_column=None, instrument_column=None, factor=None, factor_column=None, nuisance=None, nuisance_column=None, independence_status="assumed", observation_level_columns=None)`

- **Purpose**: deterministic treatment × batch (or generic factor ×
  nuisance) confounding diagnostics.
- **Blocking**: `COMPLETE_CONFOUNDING` (blocking severity);
  `INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT` /
  `INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT`.
- **Output**: `dict` (confounding classification, cross-tab on experimental
  units, identifiability diagnostics, issues).

## batch_check — `check_factor_nuisance_confounding(df, *, factor_column, nuisance_column, factor_label=None, nuisance_label=None)`

- **Purpose**: generic factor-vs-nuisance confounding (no treatment/batch
  semantics assumed).
- **Output**: `dict` (same shape as `check_batch_confounding`).

## batch_check — `build_model_observation_table(df, *, synthesis_column=None, experimental_unit_column=None)`

- **Purpose**: build the model observation table (all observation rows,
  with `experimental_unit_id`) for mixed-effects fitting. Diagnostic tables
  are NOT model tables.
- **Output**: `dict` / DataFrame with `experimental_unit_id`.

## mixed — `validate_mixed_model_spec(df, *, response, fixed_effects, random_effects, grouping, independence_status, random_slope, excluded_synthesis_ids, status_column)`

- **Purpose**: pre-fit validation of a mixed-model specification.
- **Output**: `dict` (validation report; issues with severity, incl.
  blocking).

## mixed — `fit_mixed_model(df, *, response, fixed_effects, random_effects, grouping, reml, formula, independence_status, random_slope, excluded_synthesis_ids, optimizer_chain, confidence_level, status_column)`

- **Purpose**: fit a linear mixed model (MixedLM) with rigorous pre-fit
  validation and convergence/singularity reporting.
- **Blocking**: invalid specification (non-numeric response, bad random
  effects, conflicting independence, inconsistent values within units).
- **Output**: `dict` (fit_summary, fixed_effects, random_effects,
  convergence, singularity details, validation, issues).

## mixed — `summarize_mixed_model(result, fit_meta, validation, *, confidence_level, categorical_provenance)`

- **Purpose**: build a structured summary from a fitted MixedLM result.
- **Output**: `dict`.

## mixed — `compare_nested_fixed_effect_models(df, *, response, fixed_effects_full, fixed_effects_reduced, random_effects, grouping, independence_status, excluded_synthesis_ids)`

- **Purpose**: nested fixed-effect model comparison via ML likelihood-ratio.
- **Output**: `dict` (LRT statistic, df, p-value, caveats).

## repeated — `inspect_repeated_structure(df, *, experimental_unit, occasion, response, treatment=None, independence_status="assumed")`

- **Purpose**: inspect repeated-measures structure (occasions per unit,
  balance, technical replicates, time type).
- **Output**: `dict`.

## repeated — `compare_two_paired_occasions(df, *, experimental_unit, occasion, response, occasion_levels, method="paired_t", aggregation="none", confidence=0.95)`

- **Purpose**: compare two occasions (paired t / Wilcoxon).
- **Blocking**: technical replicates without explicit aggregation.
- **Output**: `dict`.

## repeated — `fit_repeated_anova(df, *, experimental_unit, occasion, response, aggregation="none")`

- **Purpose**: one-way RM-ANOVA with Mauchly sphericity diagnostics and
  GG/HF corrections.
- **Blocking**: incomplete units (listwise), unaggregated replicates.
- **Output**: `dict` (anova table fields, sphericity block, `primary_result`
  = uncorrected or `greenhouse_geisser`).

## repeated — `fit_friedman(df, *, experimental_unit, occasion, response, aggregation="none")`

- **Purpose**: Friedman omnibus test.
- **Output**: `dict`.

## repeated — `fit_repeated_lmm(df, *, experimental_unit, occasion, response, fixed_effects, occasion_numeric, random_slope, independence_status, treat_occasion_as_categorical, treatment, status_column, reml, confidence_level, aggregation)`

- **Purpose**: repeated-measures linear mixed model.
- **Blocking**: technical replicates without aggregation; unvalidated
  spec.
- **Output**: `dict`.

## repeated — `recommend_repeated_method(df, *, experimental_unit, occasion, response, treatment=None, independence_status="assumed", time_is_numeric=None, occasion_representation=None)`

- **Purpose**: deterministic repeated-measures method recommendation.
- **Output**: `dict` (reasoning codes, candidates, blocked methods).

## reproducibility — `inspect_reproducibility_structure(df, *, experimental_unit, target=None, measurement=None, method_column=None, instrument=None, operator=None, session=None, response=None, independence_status="assumed", status_column=None)`

- **Purpose**: inspect reproducibility structure (units, replicates,
  methods, sessions, nesting, missing cells).
- **Output**: `dict` (measurements_per_unit summary, session summary,
  exclusion provenance, issues).

## reproducibility — `estimate_variance_components(df, *, experimental_unit, response, independence_status="assumed", scale_type="unknown", status_column=None)`

- **Purpose**: between/within variance components via two-level random
  intercept (MixedLM).
- **Blocking**: insufficient units.
- **Output**: `dict`.

## reproducibility — `compute_variance_component_icc(df, *, experimental_unit, response, independence_status="assumed", scale_type="unknown")`

- **Purpose**: VC-ICC = σ²_between / (σ²_between + σ²_within).
- **Output**: `dict` (note: not identical to classical ICC(A/C); no CI).

## reproducibility — `compute_icc(df, *, target, rater, response, nan_policy="raise")`

- **Purpose**: six classical ICC variants (McGraw & Wong 1996) via
  two-way ANOVA, with F/df1/df2/p and CIs.
- **Blocking**: >1 measurement per target×rater cell
  (`UNBALANCED_OR_DUPLICATED_TARGET_RATER_MEASUREMENTS`); incomplete or
  unbalanced design (`nan_policy="raise"`).
- **Output**: `dict` (all six variants, rater-bias flag, issues).
  Golden-validated vs pingouin 0.6.1.

## reproducibility — `compute_cv(df, *, experimental_unit, response, scale_type="unknown", overall=True, per_unit=False, pooled_within=False, between=False, variance_decomposition=None, status_column=None)`

- **Purpose**: coefficient of variation(s), `CV = SD/mean × 100%`.
- **Blocking**: non-positive or near-zero mean; requires ratio scale.
- **Output**: `dict`.

## reproducibility — `bland_altman_agreement(df, *, target, method_column, method_a, method_b, response, agreement_multiplier=1.96, confidence_level=0.95, aggregation="none", acceptable_lower=None, acceptable_upper=None)`

- **Purpose**: Bland–Altman agreement between two methods.
- **Blocking**: repeated measurements without aggregation; <2 pairs.
- **Output**: `dict` (bias, SD, LoA + CIs, t-test caveat, Pearson r with
  association caveat, unpaired-target reporting). Golden-validated vs
  pingouin 0.6.1.

## reproducibility — `recommend_reproducibility_method(df, *, experimental_unit, target=None, response=None, method_column=None, measurement=None, instrument=None, session=None, independence_status="assumed", status_column=None)`

- **Purpose**: deterministic reproducibility method recommendation
  (REP1–REP6).
- **Output**: `dict` (reasoning codes, candidates, blocked methods).

## plots — `group_plot(df, response, group, output, seed=20260807)`, `scatter_plot(df, x_col, y_col, output)`

- **Purpose**: raw-data plots written to image files.
- **Required**: `output` (file path).
- **Output**: path to written image file.

---

## CLI surface

`scistat` subcommands: `inspect`, `describe`, `compare`, `correlate`,
`regress`, `plot-group`, `plot-scatter`, `hierarchy`, `batch-check`,
`mixed`, `repeated`, `reproducibility`. See the CLI contract audit
(section 6 of the Release Hardening checklist) for argument contracts.
