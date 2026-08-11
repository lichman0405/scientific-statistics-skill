# Changelog

## 0.2.2 — 2026-08-11

Experimental-unit & model-routing hardening. A correctness/hardening
release on top of v0.2.1; no new statistical scope.

### Fixed

- Invalid experimental-unit definitions no longer generate fabricated
  representative-row treatment × nuisance diagnostics.
- Explicitly requested experimental-unit columns must exist; no silent
  fallback.
- Missing grouping / model columns return structured blocked results
  instead of exceptions.
- List-based nested compare no longer crashes on a missing full
  fixed-effects specification.
- Formula LHS/response mismatch blocks explicitly.
- Formula-only validation now uses formula RHS predictors consistently.
- Hierarchy schema/runtime `container` semantics aligned.

### Improved

- Explicit sample-level experimental-unit override.
- Synthesis/block represented as upper structural container when
  appropriate.
- Operator/instrument nested consistency gates.
- Batch/time column heuristics.
- Deterministic formula-based nested ML likelihood-ratio comparison for
  fixed-effect interactions.
- Longitudinal MAR reporting.
- Linear-slope claim calibration.
- Structured-outlier provenance language.
- Causal claim calibration when randomization/assignment provenance is
  absent.

### Validation

- 549 tests passing
- Python 3.10 / 3.11 / 3.12 / 3.13 CI
- no Pingouin runtime/test dependency
- Blind longitudinal regression Case 04 passed
- Blind dose-selection regression Case 05 passed

## 0.2.1 — 2026-08-10

### Fixed

- **Python 3.10 / SciPy 1.15 classical ANOVA compatibility**: the
  classical one-way ANOVA path in `compare.py` no longer passes
  `equal_var=True` to `scipy.stats.f_oneway`. That keyword was added in
  SciPy 1.16, while the declared dependency contract is `scipy>=1.15` —
  Python 3.10 resolves SciPy 1.15.x, where the call raised `TypeError`.
- Removed the redundant keyword from the standard `scipy.stats.f_oneway`
  call; **no statistical semantics changed** — classical ANOVA continues
  to use the standard equal-variance `f_oneway` behavior (equal variance
  is the function's default).
- Regression test `test_classical_anova_compatible_with_scipy_1_15_f_oneway`
  protects the SciPy 1.15 compatibility contract.

### Documentation / infrastructure

- README v0.2 productization (human/developer-focused rewrite)
- Agent Skill UX cleanup (SKILL.md phase narrative removed, UX audit added)
- GitHub Actions matrix: Python 3.10–3.13 verified in CI
- no-Pingouin CI verification (Pingouin remains a development-only oracle)

The compatibility fix is a patch on top of v0.2.0 and was **not** part of
the `v0.2.0` tag.

## 0.2.0 — Release

- Full v0.2 feature set: experimental hierarchy validation, batch/confounding diagnostics, linear mixed-effects models with unit-invariant random-effects diagnostics, repeated-measures decision layer (paired / Wilcoxon / RM-ANOVA / Friedman / repeated LMM), sphericity corrections (Mauchly / Greenhouse–Geisser / Huynh–Feldt), and reproducibility / reliability / agreement analysis (variance decomposition, VC-ICC, six classical ICC variants, CV, Bland–Altman).
- MOF/materials domain guardrails extended across all phases (REP-MOF1–5, M-LMM1–5, B-MOF scenarios).
- Package version normalized to `0.2.0` (`pyproject.toml`, `scripts/scistat_skill/__init__.py::__version__`).

### Phase 5.1 — Reproducibility Acceptance Corrections

- **No runtime oracle dependency**: `tests/test_reproducibility.py` no longer imports pingouin. Both golden datasets and all oracle values are frozen literals in `tests/fixtures/phase5_golden.py`, generated once by the development-only helper `scripts/dev/generate_phase5_golden.py` (the only file in the repository permitted to import pingouin). pingouin is **not** a project dependency. `pyproject.toml`'s pytest `pythonpath` stays at the minimal `["scripts"]`: the fixture package resolves through pytest's standard prepend import mode (`tests/` is inserted into `sys.path` for top-level test modules, and `tests/fixtures/` is a real package), so the project-level path is not expanded for the sake of a test fixture import.
- **Golden fixtures are pingouin-provenanced end to end**: the six ICC variants (estimate, F, df1, df2, p-value, and both CI bounds) and all Bland–Altman statistics (bias, SD of differences, LoA, and all three CIs) are frozen from a pingouin 0.6.1 oracle environment. pingouin 0.6.1 prints its ICC CI95 column rounded to 2 decimals; the generator disables that display rounding so the frozen CI has full precision, and freezes the reported (2-decimal) values separately. Tests assert the production CI against both the full-precision oracle (1e-6 absolute) and pingouin's reported rounding.
- **pandas 3.0 / numpy 2.5 compatibility**: `mixed.py` no longer feeds pandas string dtypes to `numpy.issubdtype` (which raises `TypeError` on pandas 3.0 `StringDtype`); the numeric-dtype checks use `pandas.api.types.is_numeric_dtype`, restoring the intended False answers for string columns.
- **Mixed-model optimizer robustness**: the fallback chain in `mixed.py` gains `"nm"` (Nelder-Mead) after `["lbfgs", "bfgs", "cg"]` — on poorly-scaled random-slope predictors the gradient optimizers can stall (statsmodels: "trying a different optimizer may help") while `nm` still converges; used only as a fallback, so converging cases are unaffected.
- **Classical ICC no longer silently aggregates**: `compute_icc()` validates the raw target × rater cells *before* any `pivot_table()` call. A cell holding more than one raw measurement returns `fit_status="blocked"` with `UNBALANCED_OR_DUPLICATED_TARGET_RATER_MEASUREMENTS`. No implicit mean/median/first/drop-duplicates reduction is applied — previously `pivot_table(aggfunc="mean")` averaged replicates away invisibly.
- **Stable output contract**: `inspect_reproducibility_structure()` always returns `measurements_per_unit` as a summary dict (`min`/`max`/`mean`/`distribution`); its type no longer depends on which optional arguments were supplied. Distinct measurement identifiers are reported separately as `unique_measurement_ids_per_unit`.
- **Duplicate detection is identity-based**: record duplication is determined by identity columns only, never inferred from equal response values — two independent technical measurements may legitimately share a numeric value. Reported as `exact_duplicate_row_count`, `duplicate_measurement_identity_count`, `duplicated_measurement_identities`.
- **`session` is now functional**: accepted by `inspect_reproducibility_structure()` and `recommend_reproducibility_method()`, surfaced as `sessions`, `session_summary`, and `nesting_summary["session_target"]`. Previously declared but unused.
- **Failed-synthesis provenance**: optional `status_column=` on `inspect_reproducibility_structure()`, `estimate_variance_components()`, `compute_cv()`, and `recommend_reproducibility_method()` returns an `exclusion_provenance` block (`original_experimental_units`, `analyzed_experimental_units`, `excluded_experimental_units`, `failed_synthesis_categories`, `ordinary_missing_measurement_count`) and emits `EXCLUDED_FAILED_SYNTHESIS`. Reuses the existing `mixed.py` status vocabulary (`FAILED`, `NO_PRODUCT`, `AMORPHOUS`, `WRONG_PHASE`, `OTHER_*`); ordinary missing measurements under a success status are counted separately. Continuous estimates are documented as conditional on successful numeric outcomes — the reported experimental universe is never quietly rewritten to only the successful batches.
- **Previously dead issue codes now emit**, including `BLAND_ALTMAN_UNPAIRED` (targets dropped for lacking both methods, with `n_original_targets` / `n_unpaired_targets`) and `CORRELATION_NOT_AGREEMENT` (high Pearson r).
- **CLI**: `scistat reproducibility` gains `--session` and `--repro-status-column`, and threads `--measurement` into `inspect`.
- **Documentation honesty**: golden-validation claims now state the actual asserted tolerance (1e-6 absolute) and the frozen-fixture provenance instead of "≥7 decimal places". `references/16-reproducibility-agreement.md` corrects the CV formula to `SD / mean × 100%` (the mean is used directly, **not** `|mean|`; non-positive means are blocked rather than rescued).
- **New tests**: parametrized golden assertions over all six ICC variants and every field; agreement-vs-consistency behaviour under systematic rater bias; unclamped negative ICC; duplicate-cell blocking (including the same-value case where mean aggregation would be invisible); Bland–Altman method reversal, high-correlation-without-agreement, and non-significant-bias caveats; REP4 incomplete/unbalanced handling; failed-synthesis provenance; output-contract stability; strict-JSON (`allow_nan=False`) coverage of all seven public APIs; and CLI smoke tests for all seven reproducibility methods.
- **Unchanged scope**: no new statistical methods. VC-ICC confidence intervals, repeated-measures Bland–Altman, Gage R&R, CCC, multi-lab ISO reproducibility, GLMM, Bayesian hierarchical reliability, DOE, and SPC all remain out of scope.

### Phase 5 — Reproducibility, Reliability & Agreement

- **New module**: `scripts/scistat_skill/reproducibility.py` — deterministic reproducibility inspection, recommendation, and analysis.
- **Variance decomposition** (`estimate_variance_components()`): two-level random intercept via statsmodels MixedLM. Estimates between-unit, within-unit, and total variance.
- **VC-ICC** (`compute_variance_component_icc()`): ICC_VC = σ_between² / (σ_between² + σ_within²). Not the same estimand as classical ICC.
- **Classical ICC family** (`compute_icc()`): ICC(1,1), ICC(A,1), ICC(C,1), ICC(1,k), ICC(A,k), ICC(C,k) following McGraw & Wong (1996). Two-way ANOVA-based formulas with CI (F-based for ICC(1)/ICC(C), Satterthwaite for ICC(A)). **All six variants always returned. No auto-selection. No "poor/good/excellent" classification.**
  - **Golden validation**: All six ICC variants are asserted against a pingouin 0.6.1 oracle on the Wine dataset (8 wines × 4 judges) at **1e-6 absolute** tolerance, covering `icc`, `F`, `df1`, `df2`, `p_value`, and both CI bounds. The dataset and oracle values are **frozen literals** in `tests/fixtures/phase5_golden.py`; the test suite does not import pingouin at runtime and passes in an environment without it. Regenerate only via `scripts/dev/generate_phase5_golden.py` in the separate oracle environment.
  - Systematic rater bias detection when rater means differ substantially.
  - `nan_policy="omit"` for listwise deletion; `nan_policy="raise"` (default) for blocking.
- **CV** (`compute_cv()`): overall, per-unit, pooled within, between. With ratio-scale requirement and invariance tests (translation-non-invariant, scale×1000 invariant).
- **Bland–Altman agreement** (`bland_altman_agreement()`): bias, LoA with CI for mean difference and CI for LoA bounds, heteroscedasticity check, acceptable bounds comparision. **Pearson r reported with explicit "correlation is not agreement" caveat. t-test of zero bias reported with "p > 0.05 does not prove agreement" caveat.**
  - **Golden validation**: All Bland–Altman statistics are asserted against a pingouin 0.6.1 oracle on the `blandaltman` dataset (30 paired observations) at **1e-6 absolute** tolerance, covering bias, SD of differences, both LoA bounds, and all three CIs. Frozen as literals in `tests/fixtures/phase5_golden.py`; no runtime pingouin import.
  - Repeated measurements must be explicitly aggregated (mean/median) before analysis; otherwise blocked.
- **Structure inspection** (`inspect_reproducibility_structure()`): identifies experimental units, targets, technical replicates, balance, completeness, missing cells, methods, instruments, operators, nesting patterns.
- **Decision engine** (`recommend_reproducibility_method()`): deterministic reproducibility method recommendation with REP1–REP6 rules. No auto-selection of ICC variant. No auto-classification of reliability levels.
- **MOF scenarios** (REP-MOF1–REP-MOF5): BET repeatability, BET instrument comparison, nested operator reproducibility, incomplete rating matrix, XRD pattern comparison.
- **New CLI**: `scistat reproducibility` subcommand with methods: inspect, recommend, variance_decomposition, vc_icc, classical_icc, cv, bland_altman.
- **New reference**: `references/16-reproducibility-agreement.md` — comprehensive reproducibility/reliability/agreement model.
- New tests covering structure inspection, variance decomposition, VC-ICC, classical ICC golden validation and edge cases, CV, Bland–Altman golden validation and edge cases, decision-engine REP rules, MOF scenarios, and invariance. (Extended further in Phase 5.1 — see above.)
- Updated: `SKILL.md` (Step 11), `CHANGELOG.md` (this entry), references (safety guardrails, MOF profile).

### Phase 4.1 — Repeated-Measures Statistical Hardening

- **LMM technical replicate blocking**: When technical replicates exist and `aggregation="none"`, `fit_repeated_lmm()` returns `fit_status="blocked"` with `TECHNICAL_REPLICATE_POLICY_REQUIRED_FOR_REPEATED_LMM`. A `(1|unit)` random intercept does NOT automatically model technical-replicate nesting within (unit × occasion).
- **Fixed Mauchly's sphericity correction formula**: Changed from `c = (2k² + k + 2) / (6k)` to the correct Box (1954) formula `c = (2k² - 3k + 3) / (6(k-1))`. χ² = -(n - 1 - c) × ln(W) ~ χ²(k(k-1)/2 - 1).
- **Golden sphericity validation**: All sphericity values (W, χ², p, GG ε) independently cross-validated against pingouin 0.6.1 across 3 datasets (S-RM1 spherical, S-RM2 non-spherical, S-RM3 approximately spherical), asserted at relative tolerance 1e-6. HF ε not independently validated (pingouin doesn't provide it) — property-tested only, never the primary correction.
- **Time storage vs scientific representation**: Added `occasion_storage_type` (auto-detected: "numeric" / "string") and `occasion_representation` (user-specified: "categorical" / "continuous" / "unspecified"). Python NEVER auto-decides scientific representation from pandas dtype.
- **Fixed irregular time routing**: Categorical time with irregular spacing (e.g., Day 0, 1, 7, 30 as labels) no longer blocks or deprioritizes RM-ANOVA. Only `occasion_representation="continuous"` with irregular spacing triggers `REASON_IRREGULAR_TIME`.
- **Representation confirmation**: When `occasion_representation="unspecified"`, the decision engine raises `ISSUE_TIME_REPRESENTATION_CONFIRMATION` (blocking) — time semantics must be explicitly chosen.
- **Backward compat**: `time_is_numeric=True` maps to `occasion_representation="continuous"` when representation is unspecified.
- **Count semantics**: Updated all return blocks with explicit count fields: `raw_measurement_count`, `technical_measurement_count`, `experimental_unit_count`, `repeated_occasion_count`, `analysis_row_count_after_aggregation`.
- **Fixed preference selection**: `recommend_repeated_method()` now prioritizes `"primary"` over `"primary_if_sphericity_holds"` in candidate method ordering, so LMM beats RM-ANOVA when continuous irregular time is present.
- **CLI additions**: Added `--occasion-representation categorical|continuous` flag. `--occasion-numeric` maps to `continuous` for backward compatibility. LMM path now passes `--aggregation`.
- 15 new tests: TR-LMM1–4 (tech rep LMM blocking/aggregation), T1–5 (time representation semantics), TestSphericityGoldenValidation (6 golden fixture tests).
- Updated documentation: 15-repeated-measures.md (corrected LMM tech rep semantics, sphericity golden validation, irregular time rules), CHANGELOG.md (this entry).

### Phase 4 — Repeated Measures Decision & Analysis

- Added `scripts/scistat_skill/repeated.py` — deterministic repeated-measures inspection, recommendation, and analysis.
- **Structure inspection** (`inspect_repeated_structure()`): identifies experimental units, occasions, technical replicates, completeness, balance, time type (numeric/categorical, equal spacing), duplicate (unit, occasion) records, independence status.
- **Decision engine** (`recommend_repeated_method()`): deterministic method recommendation based on structural rules (RMD1–RMD7), not mechanical normality-test routing. Outputs structured reasoning codes, not natural-language advice.
  - RMD1: 2 occasions + complete pairs → paired analysis candidate
  - RMD2: ≥3 balanced complete occasions → RM-ANOVA/Friedman/LMM candidates
  - RMD3: Missing occasions → LMM preferred
  - RMD4: Irregular numeric time → LMM preferred
  - RMD5: Treatment × time → LMM preferred (interaction model)
  - RMD6: Technical replicates unresolved → classical methods blocked
  - RMD7: Independence needs confirmation → all inferential blocked
- **Paired two-occasion** (`compare_two_paired_occasions()`): paired t-test and Wilcoxon signed-rank. Outputs n_pairs, mean/median difference, CI, Cohen's dz, direction, incomplete unit count. Numerical verification against scipy.
- **RM-ANOVA** (`fit_repeated_anova()`): uses statsmodels AnovaRM. Outputs F-value, uncorrected p, GG/HF corrected p, partial eta squared, complete/incomplete unit counts.
  - **Sphericity diagnostics**: Mauchly's test (W, chi², df, p-value), Greenhouse-Geisser epsilon, Huynh-Feldt epsilon. Implemented using standard formulas from Rencher & Schaalje (2008). Validated against mathematical properties (bounds, monotonicity). Phase 4.1 added independent golden-test validation against pingouin 0.6.1.
  - Sphericity violation → GG-corrected p flagged as primary result.
- **Friedman test** (`fit_friedman()`): uses scipy.stats.friedmanchisquare. Outputs statistic, p-value, n blocks, Kendall's W effect size. CI explicitly noted as unavailable. Numerical verification against scipy.
- **LMM reuse** (`fit_repeated_lmm()`): wraps existing `fit_mixed_model()` from mixed.py with repeated-measures provenance. No re-implementation of mixed-model internals. Supports categorical/numeric time, treatment × time, random slopes.
- **Technical replicate aggregation policy**: Explicit mean/median aggregation required before classical paired/RM-ANOVA/Friedman. LMM also requires explicit aggregation (mean/median) or blocks fitting; a random intercept does NOT automatically model technical-replicate nesting. Never silently auto-selects aggregation.
- **Hard rules**: No mechanical normality-test routing; per-timepoint t-tests blocked as primary analysis; time representation (categorical vs numeric) chosen by user, not Python; missing occasions explicitly reported; sphericity-violated RM-ANOVA must report GG-corrected p as primary.
- Added `repeated` CLI subcommand with `--method` (recommend/inspect/paired_t/wilcoxon/rm_anova/friedman/lmm), `--occasion`, `--experimental-unit`, `--treatment`, `--aggregation`, `--occasion-numeric`, `--random-slope`, `--confidence-level`.
- 82 new tests covering: structure inspection (12), orthonormal contrast matrix (4), Mauchly/GG/HF sphericity (10), paired two-occasion (12), RM-ANOVA (10), Friedman (8), LMM reuse (6), decision engine (9), unit invariance (2), decision edge cases (2), MOF scenarios (4), no-normality-routing (1), plus numerical verifications against scipy and statsmodels.
- Updated reference docs: new `references/15-repeated-measures.md` (comprehensive repeated-measures model), SKILL.md (Step 10), CHANGELOG.md (this entry), 14-safety-guardrails.md (guardrails #41–#47), 13-mof-profile.md (MOF repeated scenarios RM-MOF1–5), 01-experimental-unit.md (repeated measures section).
- All 284 tests (17 v0.1 + 42 hierarchy + 60 batch-check + 83 mixed + 82 repeated) passing.

### Phase 3.2 — Unit-Invariant Random-Effects Diagnostics

- **Critical correction**: Phase 3.1 claimed raw covariance eigenvalue ratios are invariant under predictor-unit changes. This is **mathematically wrong**. Under diagonal congruence `G' = D G D` (predictor rescaling), raw eigenvalues and condition numbers change. This phase separates diagnostics into three invariant tiers.
- **Structural singularity** uses the **correlation matrix** `R = diag(G)^(-1/2) G diag(G)^(-1/2)` — invariant under diagonal rescaling. For a 2×2 R with off-diagonal ρ, eigenvalues are `[1+ρ, 1-ρ]`, ratio = `(1-|ρ|)/(1+|ρ|)`. Tolerance: `_RE_CORRELATION_SINGULAR_RATIO = 1e-3`.
- **Boundary variance** uses **standardized contribution** `q_j = SD(re_j) × scale(Z_j) / SD(residual)`, where `scale(Z_j)` is the centred RMS `sqrt(mean((z - mean(z))^2))`. Invariant under both predictor and response rescaling. Tolerance: `_RE_STANDARDIZED_VARIANCE_BOUNDARY = 0.01`.
- **Boundary correlation** uses raw `|ρ|` from R (already correct in Phase 3.1). Tolerance: `_RE_CORRELATION_BOUNDARY_THRESHOLD = 0.999`.
- **Raw covariance eigenvalues** saved as descriptive-only metadata with explicit note: "unit-dependent eigenvalues and condition numbers; NOT used for classification." Constants `_RE_RAW_COV_SINGULAR_RATIO = 1e-8` and `_RE_RAW_COV_NEAR_SINGULAR_CONDITION = 1e6` are descriptive-only.
- Added `_compute_random_design_scales(result)` helper — extracts `exog_re` from fitted model, computes centred RMS for each column. Constant columns (RMS=0) fall back to 1.0.
- **Complete rewrite of `_diagnose_convergence()`**: raw covariance eigenvalues (descriptive) → correlation matrix R → R eigenvalues → standardized q contributions → structural singularity (R eigenvalues) → boundary variance (q_j) → boundary correlation (R off-diagonals).
- Singularity details now include: `correlation_matrix`, `correlation_eigenvalues`, `correlation_min_to_max_eigenvalue_ratio`, `standardized_variance_contributions`, `standardized_variance_boundary_threshold`, `z_scales`, `residual_sd`, `raw_covariance_eigenvalues`, `raw_covariance_condition_number`, `raw_covariance_note`.
- **5 new test classes** with 12 new/revised tests (83 total mixed tests):
  - `TestDirectCovarianceCongruenceTransform` (4 tests): mathematical proofs via direct NumPy — raw eigenvalues change under DGD, correlation matrix invariant, q_j invariant under predictor scaling, q_j invariant under response scaling.
  - `TestAdversarialThresholdCrossing` (1 test): constructs scenario where raw cov condition number crosses threshold under day→hour but correlation matrix R is identical and invariants preserved.
  - `TestUnitInvariantDiagnostics` (4 tests): response scaling preserves classifications, predictor scaling ×24 preserves classifications, predictor scaling ×1000 preserves classifications, raw cov eigenvalues DO change.
  - `TestInterceptOnlyDiagnostics` (2 tests): 1×1 R matrix trace=1, near-zero intercept variance detected via q_int.
  - `TestRandomSlopeDiagnostics` (4 tests): normal case no warnings, near-zero slope variance, correlation matrix computed and valid, predictor scaling classification invariant.
- **Documentation corrections**: References no longer claim raw eigenvalues are predictor-unit invariant. Guardrails updated to reflect correlation-matrix-based diagnostics and standardized q contributions.
- All 202 tests (17 v0.1 + 42 hierarchy + 60 batch-check + 83 mixed) passing.

### Phase 3.1 — Mixed-Model Statistical Correctness Correction

- **Design matrix rank deficiency detection**: `_check_design_matrix_rank()` builds the actual expanded design matrix via `patsy.dmatrix`, computes SVD rank with relative tolerance (Golub & Van Loan style) based on `machine_epsilon × max_singular_value`, and returns rank + normalized eigenvalues. A rank-deficient design blocks fitting with `FIXED_EFFECT_DESIGN_RANK_DEFICIENT` (blocking).
- **Pairwise correlation downgraded to heuristic**: `FIXED_EFFECT_COLLINEARITY` renamed to `HIGH_PAIRWISE_FIXED_EFFECT_CORRELATION` with explicit language that it is a correlation heuristic only — actual design-matrix rank deficiency is checked independently on the expanded design matrix after categorical encoding and intercept construction.
- **Categorical reference provenance**: `_extract_categorical_provenance()` extracts Treatment contrast reference levels from patsy's `design_info.term_codings`. Output included in `fixed_effects.categorical_provenance`.
- **z-inference correction**: Fixed-effect inference uses asymptotic normal (z) approximation, not finite-sample t-distribution. Output uses `statistic` (not `t_value`), `statistic_type: "z"`, `p_value_method: "asymptotic_normal"`. CI computed as `estimate ± z_crit × SE`.
- **Fixed-effect confidence intervals**: Each term now includes `ci_lower`, `ci_upper`, `confidence_level`. CI midpoint matches estimate within floating-point tolerance.
- **Scale-aware convergence diagnostics**: Singularity detection uses eigenvalue ratios (min/max), normalized eigenvalues, and condition numbers — not absolute eigenvalue thresholds. Three named tolerance constants: `_RE_SINGULAR_EIG_RATIO` (1e-8), `_RE_NEAR_SINGULAR_CONDITION` (1e6), `_RE_VARIANCE_BOUNDARY_RATIO` (1e-4).
- **Three distinct boundary diagnostics**: `has_boundary_variance` (near-zero variance component, ratio < 1e-4), `has_boundary_correlation` (near-perfect random-effect correlation, |corr| > 0.999), `is_singular` (covariance structure near-singular). Each independently reported.
- **REML AIC/BIC null handling**: Under REML, `fit_summary.aic` and `fit_summary.bic` are `null` (JSON `None`). `information_criteria_status` is `"not_applicable_under_reml"`. Under ML, normal AIC/BIC with `information_criteria_status: "ml_based"`.
- **Failed synthesis exclusion classification**: `_classify_exclusions()` classifies excluded units by status: FAILED, NO_PRODUCT, AMORPHOUS, WRONG_PHASE. Reported in `EXCLUDED_FAILED_SYNTHESES.exclusion_reasons`.
- **Small-group warning language**: `TOO_FEW_GROUPS_FOR_RANDOM_EFFECTS` message explicitly says "conservative heuristic warning, not a mathematical validity threshold."
- **Unit-rescaling invariance**: Response scaling does not change singularity classification; predictor scaling does not change structural singularity classification. Verified by S1 and S2 tests.
- **JSON strictness**: `_sanitize_json_value()` recursively replaces NaN/Infinity with None throughout output contract. All output is `json.dumps`-safe.
- **Likelihood provenance**: `fit_meta` includes `likelihood_type` (`"restricted_maximum_likelihood"` or `"maximum_likelihood"`), `estimation_method`, `likelihood_method`.
- Added `--status-column` and `--confidence-level` CLI arguments.
- Added 27 new/revised Phase 3.1 tests: C-M1 (exact linear dependence), C-M2 (categorical dummy trap), C-M3 (interaction rank deficiency), C-M4 (high corr but full rank), C-M5 (REML no NaN), C-M6 (z not t), C-M7 (categorical provenance), C-M8/S1 (response-unit scaling), C-M9/S2 (predictor-unit scaling), REML AIC/BIC null, CI structure/midpoint, JSON strictness, likelihood provenance, boundary diagnostics, small-group warning language.
- Updated reference docs: SKILL.md (Phase 3.1 details in Step 9), CHANGELOG.md (this entry), 14-safety-guardrails.md (guardrails #31-#36).
- All 71 mixed-model tests passing. Total test count: 190 (17 v0.1 + 42 hierarchy + 60 batch-check + 71 mixed).

### Phase 3 — Linear Mixed-Effects Models

- Added `scripts/scistat_skill/mixed.py` — deterministic linear mixed-effects fitting via statsmodels MixedLM.
- **Pre-fit validation gates**: response numeric check, grouping factor check (min 2 levels, singleton groups), fixed-effect constant/collinearity check, independence status gating (needs_confirmation → blocked), random-slope within-group variation check.
- **Independence policy**: `confirmed` / `assumed` → fits normally; `needs_confirmation` → blocks with error.
- **ML/REML policy**: REML for final estimates (default); ML for nested fixed-effect comparison. Hard rule: REML likelihoods not comparable across different fixed-effect specifications.
- **Optimizer provenance**: lbfgs → bfgs → cg fallback chain with full tracking in fit_meta (optimizer_used, chain_attempted, fallback_occurred).
- **Convergence diagnostics**: CONVERGED / DID_NOT_CONVERGE / SINGULAR_FIT status; eigenvalue-based singularity detection (min eigenvalue < 1e-8); boundary fit detection (min eigenvalue < 1e-4).
- **Complete output contracts**: fixed effects (estimate, SE, t-value, p-value), random effects (variance components, BLUPs, cov_re, scale), fit summary (log-likelihood, AIC, BIC, n_obs, n_groups), convergence (status, singularity/boundary flags).
- **Nested model comparison**: `compare_nested_fixed_effect_models()` with ML fitting, LRT statistic, df, p-value. Validates proper nesting before comparison.
- **Failed experiment tracking**: `excluded_synthesis_ids` parameter with explicit reporting (EXCLUDED_FAILED_SYNTHESES issue). No silent deletion.
- **Observation-level data only**: Works with observation-level tables from `build_model_observation_table()`. Never uses diagnostic deduplicated tables.
- **Scope exclusion**: GLMM, repeated-measures ANOVA, ICC, Bland-Altman, DOE, Bayesian optimization, crossed random effects are explicitly not implemented.
- Added `mixed` CLI subcommand with `--validate-only`, `--compare`, `--no-reml`, `--random-slope`, `--independence-status`, `--synthesis` options.
- Added 44 mixed-effects tests covering MOF scenarios M-LMM1-5, parameter recovery (random intercept 3× + random slope), failure modes L1-L10, ML/REML tests R1-R4, optimizer/convergence diagnostics, collinearity detection, nested model comparison, CLI integration, boundary cases.
- Updated reference docs: SKILL.md (Step 9 + completion checks), CHANGELOG.md (this entry), 14-safety-guardrails.md (guardrails #24-#30).
- All 163 tests (17 v0.1 + 42 hierarchy + 60 batch-check + 44 mixed) passing.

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

### Phase 2 — Batch / Confounding Diagnostics

- Added `scripts/scistat_skill/batch_check.py` — deterministic treatment × batch confounding diagnostics.
- **Core design**: diagnosis only — identifies structural confounding; does NOT fit models, apply corrections, or estimate batch effects.
- **Experimental-unit deduplication**: cross-tabs operate on experimental units, not technical measurements. 2 syntheses × 10 measurements = 2 units.
- **Confounding classifications**: NO_APPARENT, PARTIAL (with specific issue codes), COMPLETE (blocking), SINGLE_BATCH_DESIGN.
- **Identifiability diagnostics**: factor_nested_in_nuisance, nuisance_nested_in_factor, complete_aliasing, per-cell counts, coverage analysis, design aliasing details.
- **Generic factor-vs-nuisance**: internal design supports arbitrary pairs (treatment × batch, temperature × reagent_lot, treatment × operator, treatment × instrument).
- **Operator / instrument diagnostics**: automatic secondary diagnostics when operator/instrument columns are provided.
- **Blocking policy**: COMPLETE_TREATMENT_BATCH_CONFOUNDING blocks inferential interpretation (CODE: blocking). PARTIAL and SINGLE_BATCH trigger strong warnings.
- Added `batch-check` CLI subcommand with `--treatment`, `--batch`, `--synthesis`, `--experimental-unit`, `--operator`, `--instrument`, `--factor`, `--nuisance`, `--factor-label`, `--nuisance-label`.
- Added 45 batch-check tests: B1-B10 (balanced, complete, partial, single-batch, dedup, single-treatment, operator, instrument, row-order, invariant), M1-M4 (MOF scenarios), cross-tab structure, coverage, balance, edge cases, CLI integration, hierarchy integration.
- Updated reference docs: 01-experimental-unit.md (batch/confounding section), 13-mof-profile.md (MOF diagnostic scenarios), 14-safety-guardrails.md (batch guardrails #16-#20), SKILL.md (Step 2b + CLI examples + completion checks).
- All 104 tests (17 v0.1 + 42 hierarchy + 45 batch-check) passing.

### Phase 2.1 — Mixed-Model Readiness Correction

- **Fixed `experimental_unit_count` semantics**: now documented as "number of independent experimental units / clusters" — NOT "effective sample size for fixed effects." Mixed-effects fixed-effect precision depends on the full observation structure and covariance model.
- **Separated diagnostic table from model observation table**: `_build_experimental_unit_table()` for diagnostics only. Added `build_model_observation_table()` to preserve all observation rows with `experimental_unit_id` for Phase 3+ model fitting.
- **Added unit-level consistency validation**: factor and nuisance values are validated within each experimental unit before deduplication. `INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT` and `INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT` are blocking errors. No silent first/last/mode resolution.
- **Observation-level variables allowed**: `time_point`, `cycle`, `measurement_id` are auto-detected and excluded from consistency checks. Explicit `observation_level_columns` parameter for custom columns.
- **Independence status propagated**: batch-check now accepts `independence_status` parameter. Output carries `independence_status_source` (`"explicit"` or `"inferred_default"`). `needs_confirmation` is never overridden.
- **Removed `<3 per factor level` as mixed-model gate**: small-cluster diagnostics deferred to Phase 3.
- **Phase 3 interface corrected**: design diagnostics (confounding, identifiability, experimental_unit_count, independence_status) + observation-level model data (all rows with experimental_unit_id) — no "deduplicated DataFrame for model fitting."
- Added `--independence-status` CLI argument.
- Added 15 Phase 2.1 correction tests (C1-C6 + model table edge cases).
- Updated reference docs: 01-experimental-unit.md (diagnostic vs model tables, consistency, independence propagation, eu_count semantics), 14-safety-guardrails.md (guardrails #21-#23).
- All 119 tests (17 v0.1 + 42 hierarchy + 60 batch-check) passing.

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
