# Repeated Measures Decision & Analysis

## Core concept

A **repeated measure** is a measurement taken on the same experimental unit at
different occasions (time points, cycles, conditions). The key statistical
challenge: observations within a unit are correlated — the unit contributes
multiple data points that are NOT independent.

```
synthesis S1
├── Day 0 — two technical measurements
├── Day 1 — two technical measurements
└── Day 3 — two technical measurements
```

This is 6 observations from 1 experimental unit × 3 occasions. The 6
observations are NOT 6 independent data points.

## Key terminology

| Term | Definition |
|---|---|
| **Experimental unit** | The independently prepared/replicated entity (e.g. synthesis batch) |
| **Occasion** | The repeated-measure time/condition (e.g. Day0, Day1, Cycle 5) |
| **Technical replicate** | Multiple measurements on the same unit at the same occasion |
| **Complete case** | Unit with observations at ALL occasions |
| **Balanced** | All units have the same occasions, no unaggregated technical replicates |

## Repeated measure ≠ independent replicate

A dataset with 5 synthesis batches × 4 time points = 20 observations has:

- 5 experimental units (not 20)
- 4 repeated occasions per unit

Counting all 20 rows as independent inflates the effective sample size and
produces misleading p-values. This is the single most common repeated-measures
error in experimental science.

## Paired design (2 occasions)

When each experimental unit is measured at exactly two occasions:

- **Paired t-test**: assumes within-unit differences are approximately normally
  distributed. Tests H₀: mean difference = 0.
- **Wilcoxon signed-rank test**: non-parametric alternative. Assumes differences
  are symmetrically distributed.

**Critical assumption**: Normality is checked on the **within-unit
differences**, NOT on each occasion separately. Checking normality of Day0 and
Day7 individually is incorrect — the paired test is about the distribution of
differences.

### When paired analysis fails

- Missing one occasion → unit excluded from paired analysis
- Technical replicates unaggregated → blocked (requires explicit mean/median)

## Technical replicate aggregation

Traditional repeated-measures methods (paired t, Wilcoxon, RM-ANOVA, Friedman)
expect one value per (unit, occasion). When technical replicates exist:

1. **Explicit aggregation required**: mean or median per (unit, occasion)
2. **No silent selection**: Python never chooses mean/median automatically
3. **LMM can model at measurement level**: but technical replicates within the
   same (unit, occasion) are still nested, not independent residual replicates

### Aggregation policy

| Technical replicates | Aggregation | Result |
|---|---|---|
| No | N/A | Proceed |
| Yes | `none` (default) | **Blocked** — `TECHNICAL_REPLICATE_AGGREGATION_REQUIRED` |
| Yes | `mean` | Aggregate by mean per (unit, occasion) |
| Yes | `median` | Aggregate by median per (unit, occasion) |

## RM-ANOVA (≥3 balanced occasions)

Repeated-measures ANOVA models the within-subject factor (occasion) and tests
whether mean responses differ across occasions.

### Requirements

- ≥3 occasions
- Complete, balanced design (all units have all occasions)
- One value per (unit, occasion) — tech reps aggregated
- Sphericity assumption

### Sphericity

Sphericity means the variances of the differences between all pairs of
occasions are equal. It is a stronger condition than equal variances.

**Mauchly's test** of sphericity tests H₀: the covariance matrix of
orthonormalized contrasts is proportional to the identity matrix.

If sphericity is violated (Mauchly's p < 0.05):
- **Do NOT** report uncorrected RM-ANOVA p-value as primary conclusion
- Apply **Greenhouse-Geisser (GG) correction**: multiply df by ε̂
- GG epsilon ε̂ ∈ [1/(k-1), 1]; lower bound is the most conservative
- **Huynh-Feldt (HF) correction** is less conservative (ε̃ ≥ ε̂)

**Phase 4 implementation note**: The Mauchly test and GG/HF epsilons are
implemented using standard formulas (Rencher & Schaalje, 2008). Numerical
validation has been performed against mathematical properties:
- Spherical data → W ≈ 1 (empirical verification with n=100 spherical data)
- Non-spherical data (unequal variances) → W ≪ 1
- GG epsilon ∈ [1/(k-1), 1] (proven mathematically)
- HF epsilon ≥ GG epsilon (proven mathematically)

**Golden-test validation**: Mauchly's W, χ², p, and Greenhouse-Geisser ε have
been independently cross-validated against pingouin 0.6.1 across three datasets
(S-RM1 spherical, S-RM2 non-spherical, S-RM3 approximately spherical), asserted
at relative tolerance 1e-6 (`pytest.approx(rel=1e-6)` in
`TestSphericityGoldenValidation`). Huynh-Feldt ε is provided by our
implementation; pingouin does not compute HF ε, so HF has not been
independently cross-validated (see `docs/KNOWN_LIMITATIONS_V0.2.md`).

### Effect size

Partial eta squared (η²_p) is reported: η²_p = SS_effect / (SS_effect + SS_error).

## Friedman test (≥3 occasions, non-parametric)

The Friedman test is a non-parametric alternative to RM-ANOVA. It ranks
responses within each experimental unit across occasions and tests whether the
rank distributions differ.

### Requirements

- ≥3 occasions
- Complete block structure (all units have all occasions)
- One value per (unit, occasion)

### Effect size

**Kendall's W**: W = χ² / (n × (k-1)) where n = blocks, k = conditions.
Ranges [0, 1]; 0 = no agreement, 1 = perfect agreement.

Confidence intervals for Kendall's W are NOT available in this implementation.
Report with appropriate caution.

## Linear mixed-effects model (LMM)

LMM is the recommended primary method when:

- Missing occasions exist (LMM uses all available data under MAR)
- Irregular/non-uniform time spacing in continuous-representation designs
- Treatment × time interactions
- Both categorical and numeric time are of interest

**Technical replicate policy for LMM**: A `(1|unit)` random intercept does
NOT automatically model technical-replicate nesting within (unit × occasion).
When technical replicates exist and `aggregation="none"` (default), repeated
LMM fitting is blocked with `TECHNICAL_REPLICATE_POLICY_REQUIRED_FOR_REPEATED_LMM`.
Specify `aggregation="mean"` or `aggregation="median"` to aggregate within
each (unit, occasion) cell before fitting. Measurement-level hierarchical
modeling of technical replicates is deferred to a later version.

### Model specification

Random intercept:
```
response ~ occasion + (1 | unit)
```

Random slope (must be explicitly specified):
```
response ~ time + (1 + time | unit)
```

Treatment × time:
```
response ~ treatment * time + (1 | unit)
```

### Key advantages over classical methods

1. **Handles missing data**: LMM uses all available observations under the
   missing-at-random (MAR) assumption. Does NOT require complete cases.
2. **Flexible time modeling**: Numeric continuous time for trends; categorical
   for discrete conditions.
3. **No sphericity assumption**: LMM estimates the covariance structure from
   data rather than assuming compound symmetry.
4. **Handles technical replicates**: After explicit aggregation
   (`aggregation="mean"` or `"median"`), LMM proceeds. Without aggregation,
   technical replicates block LMM fitting until the user specifies a policy.

### Key limitations

- Does NOT "solve" missing data bias — only valid if data are MAR; the MAR
  caveat must propagate to the final report
- Random effects are assumed normally distributed
- Fixed-effect inference is asymptotic normal (z), not t; with few
  independent experimental units, report the true independent-unit count
  and avoid "certain"/"definitive"/"virtually proven" language even when
  |z| is large
- Fewer than 5 groups → unstable variance estimates (heuristic warning)

### Interpretation safeguards

- **Singular random structure ≠ absent variation.** A singular random
  slope / covariance structure means the available data do not stably
  support estimating that random-effects structure — NOT that slope
  heterogeneity is absent, that specimens behave identically, or that the
  random effect scientifically does not exist. Model simplification is an
  identifiability / numerical decision, not proof of zero true variation.
- **Continuous-time slope is a linear approximation.** A numeric-time
  fitted slope is an average linear summary over the observed range
  ("approximately linear over the observed range"), not proof that the
  underlying process is linear.
- **Baseline similarity ≠ successful randomization.** A baseline p > 0.05
  supports "no substantial baseline imbalance in this response was
  observed", not "randomization succeeded". Randomization is a design
  property established by experimental provenance.
- **LMM can use missing rows ≠ missingness harmless.** The MAR assumption
  and the missingness pattern still shape the estimand; report both with
  the model results.
- **Structural grouping ≠ confirmed independence.** A finer experimental
  unit (e.g. sample under a sample-level treatment) is a structural
  candidate; repeated-measures analysis proceeds under `assumed`
  independence unless provenance confirms it.

## Missing repeated observations

Missing occasions are handled differently by each method:

| Method | Handling of incomplete units |
|---|---|
| Paired t / Wilcoxon | Excluded (complete pairs only) |
| RM-ANOVA | Excluded (complete cases only) |
| Friedman | Excluded (complete blocks only) |
| LMM | Uses all available observations (under MAR) |

**Hard rule**: Never silently drop incomplete units without reporting them.
The `incomplete_units_excluded` count must always be reported.

When missingness causes substantial unit loss, LMM is the preferred method.

**MAR caveat**: LMM uses all available rows only under missing-at-random.
"LMM can handle missing occasions" does not mean the missingness is
harmless — the MAR assumption, the missing unit/timepoint IDs, and the
missingness pattern must propagate into the final report alongside the
model results, not only into intermediate JSON.

## Irregular time vs categorical representation

The scientific representation of the occasion variable determines how
irregular spacing affects method selection:

| Representation | Irregular spacing? | Method preference |
|---|---|---|
| **Categorical** (labels) | Does NOT matter | RM-ANOVA / Friedman still viable |
| **Continuous** (numeric quantity) | Matters | LMM preferred |

**Key rule**: Python NEVER auto-decides scientific representation from
pandas dtype. The caller must explicitly specify
`occasion_representation="categorical"` or `"continuous"`. If unspecified,
a confirmation issue is raised.

**Example**: Time points Day 0, 1, 7, 30 stored as string labels with
`occasion_representation="categorical"` — RM-ANOVA is a valid candidate.
The labels are discrete conditions; uneven spacing between conditions
does not violate any RM-ANOVA assumption.

**Example**: Time points 0, 1, 7, 30 stored as numeric with
`occasion_representation="continuous"` — irregular spacing triggers
`REASON_IRREGULAR_TIME` and LMM preference.

## Treatment × time experiments

When a between-unit treatment is crossed with a within-unit time factor:

**Core question**: Does the treatment effect change over time?
→ Treatment × time interaction.

**Correct model**:
```
response ~ treatment * time + (1 | unit)
```

**Incorrect primary analysis**:
Per-timepoint separate t-tests (Day0 t-test, Day1 t-test, Day3 t-test) —
this is blocked by default. If post-hoc simple effects are genuinely needed,
multiplicity correction must be applied.

## Categorical vs numeric time

The choice has different scientific interpretations:

| Time type | Interpretation | Example |
|---|---|---|
| **Categorical** | Each occasion is a distinct condition; no linear trend assumed | Day0, Day1, Day3 as labels |
| **Numeric continuous** | Trend/slope per unit over time | 0, 1, 3 as hours |

**Python never decides this automatically.** The Agent/user must specify.

## Why per-timepoint t-tests are wrong as primary analysis

Running separate t-tests at each time point as the primary analysis:

1. **Ignores the longitudinal structure** — treats correlated observations as
   independent cross-sections
2. **Inflates Type I error** — multiple tests without correction
3. **Cannot answer the interaction question** — "does the treatment effect
   change over time?" requires modeling the interaction, not separate tests
4. **Wastes statistical power** — a single longitudinal model pools
   information across time points

Per-timepoint t-tests may be appropriate as post-hoc exploration AFTER a
significant interaction, with proper multiplicity correction.

## Method selection decision rules

The `recommend_repeated_method()` engine applies deterministic rules:

| Rule | Condition | Recommendation |
|---|---|---|
| **RMD1** | 2 occasions, complete pairs | Paired analysis (t-test or Wilcoxon) |
| **RMD2** | ≥3 occasions, balanced, complete | RM-ANOVA / Friedman / LMM candidates |
| **RMD3** | Missing occasions | LMM preferred; classical loses incomplete units |
| **RMD4** | Irregular spacing, continuous representation | LMM preferred |
| **RMD4a** | Irregular spacing, categorical representation | RM-ANOVA still viable |
| **RMD5** | Treatment × time | LMM preferred (interaction model) |
| **RMD6** | Technical replicates unresolved | Classical methods blocked |
| **RMD7** | Independence needs confirmation | All inferential fits blocked |

## Do not mechanically normality-test select method

**Hard rule**: The decision engine does NOT implement:

```
if Shapiro p > .05: paired t
else: Wilcoxon
```

or:

```
if normal: RM-ANOVA
else: Friedman
```

Method selection is based on experimental structure, measurement scale, and
scientific estimand. The Agent/user makes the final method choice;
the Python layer provides assumption diagnostics and structural
recommendations.

## Scope

**In scope**: paired t-test, Wilcoxon signed-rank, RM-ANOVA with sphericity
diagnostics, Friedman test with Kendall's W, LMM reuse for repeated measures.

**Out of scope**: GLMM, repeated-measures MANOVA, ICC, Bland-Altman, Bayesian
optimization, crossed random effects, compound-symmetry / autoregressive
covariance structures, generalized estimating equations (GEE).
