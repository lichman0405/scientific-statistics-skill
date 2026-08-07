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

Violation → classical ICC blocked. Use VC-ICC or nan_policy="omit".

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

## Coefficient of Variation

```
CV = SD / |mean| × 100%
```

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
