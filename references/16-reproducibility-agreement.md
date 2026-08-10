# Reproducibility, Reliability & Agreement

## Core conceptual taxonomy

These are **different** statistical questions — never conflate them:

| Concept | Question | Primary tool |
|---|---|---|
| **Repeatability** | How much variation within the same unit? | SD, CV within unit |
| **Reproducibility** | How much variation between units / conditions? | Variance decomposition |
| **Reliability** | What fraction of total variance is between units? | ICC family (classical, VC) |
| **Agreement** | Do two methods give numerically close results? | Bland–Altman |

## Variance decomposition

Two-level random intercept via statsmodels MixedLM:

```
y_ij = μ + u_i + ε_ij
u_i ~ N(0, σ_between²)
ε_ij ~ N(0, σ_within²)
```

where `u_i` is the random effect for experimental unit `i`.

### API

```python
from scistat_skill.reproducibility import estimate_variance_components

result = estimate_variance_components(
    df,
    experimental_unit="batch_id",
    response="BET",
)
# result includes: between_unit_variance, within_unit_variance, total_variance
```

### Variance-component ICC

```
ICC_VC = σ_between² / (σ_between² + σ_within²)
```

Answers: what fraction of total variance is between units?

**Not the same estimand as classical ICC(A,1) or ICC(C,1).** VC-ICC estimates from a two-level mixed model; classical ICC estimates from ANOVA mean squares.

## Classical ICC family

### McGraw & Wong (1996) notation

| Type | Model | Estimand | Single | Average |
|---|---|---|---|---|
| **ICC(1)** | One-way random | How consistently do raters rank targets? | ICC(1,1) | ICC(1,k) |
| **ICC(A)** (ICC 2) | Two-way random, absolute agreement | How interchangeable are raters? | ICC(A,1) | ICC(A,k) |
| **ICC(C)** (ICC 3) | Two-way random, consistency | How consistently do raters rank (additive bias allowed)? | ICC(C,1) | ICC(C,k) |

### Key distinction: agreement vs consistency

- **ICC(A)**: rater means must be equal for high ICC. Systematic rater bias lowers ICC(A).
- **ICC(C)**: rater means can differ. Systematic rater bias does NOT lower ICC(C).

```
ICC(A,1) = (MSB - MSE) / (MSB + (k-1)MSE + k(MSJ - MSE)/n)
ICC(C,1) = (MSB - MSE) / (MSB + (k-1)MSE)
```

When raters are biased (MSJ >> MSE), ICC(A,1) < ICC(C,1).

### Design requirements

- **Complete**: every target measured by every rater
- **Balanced**: every rater has the same number of observations
- **Exactly one measurement per target × rater cell**

Violation → classical ICC blocked. Use VC-ICC or nan_policy="omit".

### Multiple measurements in one cell → BLOCKED

If a target × rater cell holds more than one raw measurement, `compute_icc`
returns `fit_status: "blocked"` with
`UNBALANCED_OR_DUPLICATED_TARGET_RATER_MEASUREMENTS`.

No silent `mean` / `median` / `first` / drop-duplicates aggregation is
applied. Structural validation runs on the **raw** rows *before* any pivot,
because `pivot_table` would otherwise average duplicates away invisibly.
Classical ICC is not a technical-replicate aggregation engine — resolve
replicates explicitly, or model them with variance components.

### API

```python
from scistat_skill.reproducibility import compute_icc

result = compute_icc(
    df,
    target="Wine",
    rater="Judge",
    response="Scores",
)
# result["icc_variants"]: all six variants with CIs, F, p
# result["systematic_rater_bias_suspected"]: boolean warning
```

**All six variants are returned.** Python does NOT auto-select a "best" variant.

### Golden validation

Validated against pingouin 0.6.1 Wine dataset (8 wines × 4 judges).

The dataset and the oracle values are **frozen literals** in
`tests/fixtures/phase5_golden.py`. The test suite does **not** import
pingouin at runtime — `pytest` passes in an environment where pingouin is
not installed. Regenerate the fixture only via the development oracle
environment:

```powershell
.\.oracle-venv\Scripts\python.exe scripts\dev\generate_phase5_golden.py
```

Asserted tolerance: **1e-6 absolute**, on `icc`, `F`, `df1`, `df2`,
`p_value`, and both CI bounds for every one of the six variants.

pingouin 0.6.1 prints its CI95 column rounded to 2 decimals. The oracle
generator disables that display rounding before reading the oracle, so the
frozen CI bounds are the full-precision values pingouin computes; the
rounded values pingouin actually reports are frozen separately as
`ci95_reported_*` and asserted in the tests as a cross-check.

| Variant | ICC | F | df1 | df2 |
|---|---|---|---|---|
| ICC(1,1) | 0.727521 | 11.680026 | 7 | 24 |
| ICC(A,1) | 0.727689 | 11.786693 | 7 | 21 |
| ICC(C,1) | 0.729487 | 11.786693 | 7 | 21 |
| ICC(1,k) | 0.914384 | 11.680026 | 7 | 24 |
| ICC(A,k) | 0.914450 | 11.786693 | 7 | 21 |
| ICC(C,k) | 0.915159 | 11.786693 | 7 | 21 |

### What we do NOT do

- ❌ Auto-select ICC(1,1) vs ICC(A,1) vs ICC(C,1)
- ❌ Classify as "poor" / "moderate" / "good" / "excellent"
- ❌ Default to consistency when agreement is the question
- ❌ Read high ICC(C) as interchangeability — consistency tolerates additive
  bias; interchangeability is a stronger absolute-agreement claim that must
  be judged against predefined acceptable limits

## Coefficient of Variation

```
CV = SD / mean × 100%
```

The mean is used directly, **not** `|mean|`. CV is only interpretable on a
ratio scale with a positive mean; non-positive means are blocked rather
than rescued by an absolute value.

### Requirements

- **Ratio-scale**: meaningful zero, all values > 0
- Translation-non-invariant: adding a constant changes CV
- Scale-invariant: multiplying by a constant preserves CV

### API

```python
from scistat_skill.reproducibility import compute_cv

result = compute_cv(
    df,
    experimental_unit="batch_id",
    response="BET",
    scale_type="ratio",
    overall=True,
    per_unit=True,
    pooled_within=True,
    between=True,
    variance_decomposition=vc_result,
)
```

## Bland–Altman agreement

### Core formula

For two methods A and B on paired targets:

```
difference_i = A_i - B_i
bias = mean(differences)
LoA = bias ± 1.96 × SD(differences)
```

### Confidence intervals

- **CI for bias**: bias ± t_crit × SE(bias), SE(bias) = SD(diffs) / √n
- **CI for LoA**: LoA ± t_crit × SE(LoA), SE(LoA) = √(3·SD² / n)

### One observation per (target, method)

Standard Bland–Altman requires independent paired observations. Repeated measurements must be explicitly aggregated (mean or median) before analysis.

### API

```python
from scistat_skill.reproducibility import bland_altman_agreement

result = bland_altman_agreement(
    df,
    target="sample_id",
    method_column="method",
    method_a="BET_old",
    method_b="BET_new",
    response="BET",
    aggregation="mean",
    acceptable_lower=-20.0,
    acceptable_upper=20.0,
)
```

### What we do NOT do

- ❌ Conclude agreement from non-significant t-test of bias
- ❌ Report Pearson r alone and claim agreement (correlation ≠ agreement)
- ❌ Plot without CI for LoA bounds

### Golden validation

Validated against pingouin 0.6.1 blandaltman dataset (30 paired observations).
Frozen in `tests/fixtures/phase5_golden.py`; asserted tolerance **1e-6
absolute**.

| Statistic | Value |
|---|---|
| mean difference (bias) | -27.166667 |
| SD of differences | 34.805948 |
| LoA lower | -95.386325 |
| LoA upper | 41.052992 |
| CI mean diff | [-40.163421, -14.169912] |
| CI LoA lower | [-117.897364, -72.875286] |
| CI LoA upper | [18.541952, 63.564031] |

### Heteroscedasticity check

Spearman ρ between (method means) and |differences|. If |ρ| > 0.3, possible heteroscedasticity is flagged.

## Correlation, agreement & calibration — interpretation rules

- **Correlation ≠ agreement.** High Pearson/Spearman r (or high ICC(C))
  does not mean two methods agree numerically or are interchangeable.
  Agreement questions use agreement-specific quantities: Bland–Altman bias
  and LoA with CIs.
- **ICC consistency ≠ interchangeability.** ICC(C) tolerates additive bias.
  Interchangeability is a stronger absolute-agreement claim judged against
  predefined acceptable limits.
- **Practical interchangeability requires an acceptance criterion.**
  Bland–Altman reports bias, LoA, CIs, and a heteroscedasticity warning, but
  without predefined acceptable limits the statistics alone do not define
  what error is experimentally acceptable. Default wording: "Without a
  predefined acceptable-difference criterion, practical interchangeability
  cannot be established from the statistical agreement analysis alone." A
  missing acceptance threshold is not itself evidence of disagreement. Only
  when observed bias / LoA clearly indicate disagreement may the report add
  "The current data do not support direct interchangeability"; practical
  acceptability still depends on domain tolerance.
- **Bland–Altman does not validate a calibration equation.** It quantifies
  agreement between paired methods; it is not a calibration-validation
  procedure.
- **Same-data regression performance is in-sample.** Fitting a calibration
  equation and computing R²/RMSE on the same paired samples yields a
  derived / exploratory / in-sample relationship — not a "validated
  calibration" or "validated conversion formula". Only independent or
  properly external validation supports those terms (see
  [18-claim-calibration.md](18-claim-calibration.md), rule L).
- **OLS method-transfer limitation.** When both measurement methods carry
  measurement error, ordinary OLS must not be presented without
  qualification as a formal method-transfer calibration. Deming and
  Passing–Bablok regression are out of current scope — record the boundary
  rather than improvising an unvalidated substitute.

## Failed experiments and exclusion provenance

A failed synthesis is **not** "just another NA". `inspect_reproducibility_structure`,
`estimate_variance_components`, `compute_cv` and `recommend_reproducibility_method`
accept an optional `status_column=` and return an `exclusion_provenance` block.

The status vocabulary is the one already established in `mixed.py`
(`_classify_exclusions`) — Phase 5 does not introduce a competing third
vocabulary:

| Category | Meaning |
|---|---|
| `FAILED` | Synthesis failed outright |
| `NO_PRODUCT` | No material recovered |
| `AMORPHOUS` | Product not crystalline |
| `WRONG_PHASE` | Wrong phase obtained |
| `OTHER_*` | Any other non-success label |

Distinguished separately: **ordinary missing measurement** — a NaN response
under a *success* status (e.g. a lost instrument reading).

`exclusion_provenance` reports `original_experimental_units`,
`analyzed_experimental_units`, `excluded_experimental_units`,
`failed_synthesis_categories`, `ordinary_missing_measurement_count`, and
emits `EXCLUDED_FAILED_SYNTHESIS`.

**Conditional-estimate note.** Continuous reproducibility estimates are
conditional on successful numeric outcomes. Failed syntheses are excluded
from the numeric model but retained in the reported experimental universe —
the denominator is never quietly rewritten to only the successful batches.

## Decision engine (REP rules)

```python
from scistat_skill.reproducibility import recommend_reproducibility_method

result = recommend_reproducibility_method(
    df,
    experimental_unit="batch_id",
    target="target",
    measurement="measurement_id",
    response="BET",
    method_column="method",
)
```

| Rule | Condition | Primary recommendation |
|---|---|---|
| REP1 | Single unit, technical replicates | CV |
| REP2 | Multiple units, technical replicates | Variance decomposition + VC-ICC |
| REP3 | Complete balanced target × rater | Classical ICC (all six variants) |
| REP4 | Incomplete/unbalanced | Classical ICC blocked; VC-ICC alternative |
| REP5 | Two methods on same targets | Bland–Altman (ICC supplements) |
| REP6 | Independence not confirmed | All inferential blocked |

## MOF scenarios

### REP-MOF1: BET repeatability

*n* MOF batches, each measured *k* times by BET.
→ VC-ICC, variance decomposition, per-batch CV.

### REP-MOF2: BET instrument comparison

Two BET instruments on the same reference materials.
→ Bland–Altman primary; ICC(A,1) supplement.

### REP-MOF3: Nested operator reproducibility

Multiple batches, operators, and instruments.
→ Variance decomposition (full Gage R&R out of scope).

### REP-MOF4: Incomplete rating matrix

Missing cells in target × rater matrix.
→ Classical ICC blocked; VC-ICC or nan_policy="omit".

### REP-MOF5: XRD pattern comparison

Same MOF on two XRD instruments.
→ Bland–Altman for bias; ICC supplement.

## Structure inspection

```python
from scistat_skill.reproducibility import inspect_reproducibility_structure

result = inspect_reproducibility_structure(
    df,
    experimental_unit="batch_id",
    target="target",
    measurement="measurement_id",
    response="BET",
    method_column="method",
    instrument="instrument",
    operator="operator",
)
# result includes: n_experimental_units, has_technical_replicates,
# balanced, complete, missing_cells, methods, instruments, operators
```

## CLI

```bash
# Inspect reproducibility structure
scistat reproducibility data.csv --response BET --experimental-unit batch_id \
  --method inspect

# Recommend methods
scistat reproducibility data.csv --response BET --experimental-unit batch_id \
  --target target --method-column method --method recommend

# Variance decomposition
scistat reproducibility data.csv --response BET --experimental-unit batch_id \
  --method variance_decomposition

# VC-ICC
scistat reproducibility data.csv --response BET --experimental-unit batch_id \
  --method vc_icc

# Classical ICC
scistat reproducibility data.csv --response Scores --target Wine --rater Judge \
  --method classical_icc --nan-policy raise

# CV
scistat reproducibility data.csv --response BET --experimental-unit batch_id \
  --method cv --scale-type ratio

# Bland–Altman
scistat reproducibility data.csv --response BET --target sample_id \
  --method-column method --method-a old_BET --method-b new_BET \
  --method bland_altman --aggregation mean \
  --acceptable-lower -20 --acceptable-upper 20
```

## Scope boundaries

### In scope

- Variance decomposition (two-level random intercept)
- VC-ICC from mixed model
- Classical ICC family (all six variants)
- CV (overall, per-unit, pooled within, between)
- Bland–Altman with LoA CIs
- Heteroscedasticity check for Bland–Altman
- REP decision rules (1–6)
- Structure inspection

### Out of scope

- Gage R&R
- Full measurement-system analysis
- Multi-lab ISO reproducibility studies
- GLMM
- Bayesian hierarchical reliability
- Concordance correlation coefficient (CCC)
- DOE
- SPC
- Repeated-measures Bland–Altman
- Measurement-level hierarchical tech rep modeling
- Bootstrap CI for VC-ICC
- Deming regression
- Passing–Bablok regression
