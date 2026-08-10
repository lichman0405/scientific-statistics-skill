# Experimental Unit and Pseudo-replication

## Required resolution

Before inference, record one sentence:

> The experimental unit for this claim is ________, and the number of independent units per condition is ________.

If that sentence cannot be completed, inferential analysis is not ready.

## v0.2 Hierarchy model

The hierarchy module (`scistat_skill.hierarchy`) validates nested experimental
structure and separates two orthogonal concepts:

1. **Observation role** — what role does this observation play?
   - `experimental_unit`: this observation IS an independent unit
   - `technical_replicate`: repeated measurement, same unit, same conditions
   - `repeated_measure`: repeated observation across time/cycle/condition
   - `sub_observation`: nested within a measurement (e.g. SEM particle)
   - `unknown`: role cannot be determined → triggers confirmation flag

2. **Independence status** — for experimental units, is scientific independence confirmed?
   - `confirmed`: verified by experimental design (e.g. separate precursor weighing)
   - `assumed`: plausible but not explicitly verified
   - `needs_confirmation`: must be confirmed before inference

**Key semantic**: observation count ≠ independent sample size. A dataset
with 2 synthesis batches × 3 BET measurements has 6 observations but only
2 experimental units. The hierarchy model preserves both facts: 2
`experimental_unit` observations + 6 `technical_replicate` observations.

### Hierarchy levels (root → leaf)

```
experiment → synthesis_batch → sample → measurement → sub_observation
```

- `experiment`: top-level container
- `synthesis_batch`: the canonical experimental unit for synthesis claims
- `sample`: physical sample / aliquot within a batch
- `measurement`: instrument run, technical reading, or time-point observation
- `sub_observation`: nested within a measurement (particles, points)

### from_dataframe auto-detection

When building a hierarchy from a flat DataFrame, the module:
1. Auto-detects `synthesis_id`, `sample_id`, `measurement_id` columns
2. Detects `time_point` / `cycle` columns for repeated-measure identification
3. Creates parent `synthesis_batch` observations for rows with child identifiers
4. Classifies observation roles based on hierarchy position and temporal variation

Rows with only a `synthesis_id` column → `synthesis_batch` level, role `experimental_unit`.
Rows with `measurement_id` or `time_point`/`cycle` → child level, role assigned by context.

### Python never decides scientific independence

The module may ASSUME independence (status = `assumed`) based on structural
patterns (unique synthesis IDs), but it never asserts `confirmed` without
explicit input. The `NEEDS_INDEPENDENCE_CONFIRMATION` warning is raised when
structural identification is uncertain.

### Explicit experimental-unit override (v0.2 regression hardening)

When treatment is assigned below the synthesis level (e.g. sample-level
treatment with longitudinal response), the automatic
synthesis-batch-as-unit heuristic is wrong for that claim. Declare the
grouping candidate explicitly:

```python
from_dataframe(
    df,
    synthesis_column="synthesis_batch",
    sample_column="sample_id",
    time_column="storage_day",
    experimental_unit_column="sample_id",
)
```

```bash
scistat hierarchy data.csv \
  --synthesis-column synthesis_batch --sample-column sample_id \
  --time-column storage_day --experimental-unit-column sample_id
```

Semantics:

- `experimental_unit_count` = number of unique declared units (4 samples),
  NOT the number of synthesis batches and NOT the number of rows;
- `experimental_unit_level` reflects the declared unit level (e.g. `sample`);
- technical repeats and repeated occasions never inflate independent n;
- synthesis batches are demoted to `container` metadata for the current
  claim — still reported as upper-level structure, no longer counted as
  independent n;
- the declared column identifies a grouping candidate that Python may use
  structurally; scientific independence remains `assumed` unless explicitly
  confirmed by provenance — never auto-`confirmed`.

**Finer observed structure ≠ confirmed independent unit.** A `sample_id`
column that looks like the correct grouping is still only a structural
candidate. Report independence as `assumed` unless the experimental
provenance (e.g. separately prepared specimens, documented assignment)
confirms it.

## Materials/MOF examples

### Valid independent replication example

Three separate precursor preparations and synthesis reactions are performed under condition A, and three separately prepared reactions under condition B. Each reaction yields one batch-level BET value after a predefined measurement protocol.

- independent unit: synthesis batch;
- nominal n: 3 vs 3.

### Technical replication example

One MOF batch is measured three times by BET.

- independent synthesis n: 1;
- technical measurement count: 3;
- do not report synthesis n=3.

### Nested SEM example

One synthesis batch -> 5 SEM images -> 40 particles per image.

- particle count: 200;
- image count: 5;
- independent synthesis count: 1.

Particle measurements describe within-batch morphology but do not create 200 independent synthesis replicates.

### Repeated-measure example

The same MOF sample is measured after 0, 1, 5 and 10 adsorption cycles.

Those time/cycle observations are correlated repeated measures. v0.1 may summarize them but should not analyze them as four independent groups. Route to later repeated-measures/mixed-effects support.

### Multi-batch + technical replicates (Phase 1.1)

Two synthesis batches, each measured 3 times by BET:

- total observations: 2 + 6 = 8 (2 synth + 6 measurement)
- experimental units: 2 (both at synthesis_batch level, independence assumed)
- technical replicates: 6 (measurement level, role `technical_replicate`)
- NOT: 0 independent, 6 technical (old incorrect semantics)

## Questions to ask only when needed

1. What physical operation created an independent sample?
2. Were separate batches independently prepared from precursor weighing onward?
3. Are multiple rows repeated measurements of the same physical sample?
4. Is there a `synthesis_id`, `batch_id`, `sample_id`, `image_id` or `measurement_id`?
5. Did one batch contribute observations to multiple conditions?
6. Was treatment assignment/randomization performed at batch, aliquot, or measurement level?
7. Do observations vary across time or cycle within the same experimental unit?

## v0.2 Batch / Confounding Diagnostics

The batch-check module (`scistat_skill.batch_check`) diagnoses structural confounding
between a factor of interest (treatment) and nuisance variables (batch, operator,
instrument, reagent lot).

### Key principle

**Batch diagnostics operate on experimental units, not technical measurements.**
Two syntheses × 10 technical measurements = 2 experimental units in the
cross-tabulation, not 20 observations.

### Confounding classifications

| Classification | Meaning | Severity |
|---|---|---|
| `NO_APPARENT_TREATMENT_BATCH_CONFOUNDING` | Factor levels distributed across multiple nuisance levels | None |
| `PARTIAL_TREATMENT_BATCH_CONFOUNDING` | Some empty cells or single-batch factor levels | Warning to Critical |
| `COMPLETE_TREATMENT_BATCH_CONFOUNDING` | Factor and nuisance perfectly aliased | **Blocking** |
| `SINGLE_BATCH_DESIGN` | All experimental units in one nuisance level | Warning |

### Blocking policy

- **Blocking**: `COMPLETE_TREATMENT_BATCH_CONFOUNDING`, treatment effect not identifiable
- **Strong warning**: `PARTIAL_TREATMENT_BATCH_CONFOUNDING`, treatment in single batch, severe imbalance, single-batch design

### Hard rule

> Batch correction cannot rescue a completely confounded experimental design.

Statistical models cannot create information that is absent from the design.
If treatment and batch are perfectly aliased, no amount of post-hoc modeling
can separate them.

### Generic factor-vs-nuisance

The internal design supports arbitrary `factor × nuisance_variable` pairs
(treatment × batch, temperature × reagent_lot, treatment × operator,
treatment × instrument) without hardcoding treatment/batch semantics.

### Diagnostic table vs model observation table (Phase 2.1)

The module maintains two distinct table concepts:

| Concept | Purpose | Rows |
|---|---|---|
| **Diagnostic experimental-unit table** | Cross-tabulation, confounding detection, coverage, identifiability | One per experimental unit |
| **Model observation table** | Mixed-effects fitting, repeated measures, variance decomposition | All valid observations with experimental_unit_id |

**Hard rule**: Diagnostic deduplication must never be reused blindly for
mixed-model fitting. Mixed models require observation-level data with
experimental-unit grouping preserved.

Use `build_model_observation_table()` to construct the observation-level
table for Phase 3+ model fitting.

### Unit-level consistency validation (Phase 2.1)

Before deduplication, the module validates that unit-level variables
(factor, nuisance) are consistent within each experimental unit:

- `INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT` (blocking): factor varies within a unit
- `INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT` (blocking): nuisance varies within a unit

Observation-level variables (time_point, cycle, measurement_id,
storage_day/elapsed-day-like names) are excluded from consistency checks —
they are expected to vary within units.

**Blocking stops diagnostics (v0.2 regression hardening).** A blocking
consistency issue means the proposed experimental unit is incompatible
with the factor/nuisance assignment. The module does NOT proceed to
deduplication and cross-tabulation: it returns
`diagnostic_evaluable: false`, `confounding_classification: null`,
`identifiability.treatment_effect_identifiable: null`, and no cross-tab.
Deduplicating to a representative row would fabricate a design that does
not exist and let row order decide the result.

> The proposed experimental unit is incompatible with the factor/nuisance
> assignment. The unit may be too coarse. Resolve the scientific
> experimental unit before interpreting confounding.

The Agent may suggest a finer unit (sample/specimen), but Python never
automatically decides that sample is the experimental unit — that is a
scientific design decision.

### Independence status propagation (Phase 2.1)

Batch-check propagates `independence_status` from hierarchy or explicit input:
- Source `"explicit"`: status provided directly or from hierarchy
- Source `"inferred_default"`: no status given → defaults to `"assumed"`

`needs_confirmation` is never overridden to `"assumed"` by batch-check.

### experimental_unit_count semantics (Phase 2.1)

`experimental_unit_count` = number of independent experimental units /
clusters. It is used for cluster counting, random-effect grouping support
assessment, and design coverage analysis. It must NOT be equated to
"effective sample size for fixed effects" in mixed models — that depends
on the full observation structure and covariance model.

## v0.2 Phase 3 — Linear Mixed-Effects Models

When experimental units contain multiple observations (technical replicates,
repeated measures), a linear mixed-effects model accounts for within-unit
correlation by including a per-unit random intercept (and optionally,
random slopes).

### When to use a mixed model

- Multiple observations share the same `experimental_unit_id`
- Observations within a unit are correlated (e.g., repeated BET on the same batch)
- The goal is to estimate fixed-effect differences while partitioning
  within-unit and between-unit variance

### When NOT to use a mixed model

- Fewer than 5 groups → variance estimates unstable (consider fixed effects)
- Fewer than 2 groups → cannot estimate random effects at all
- Independence not confirmed → blocks fitting
- Treatment perfectly confounded with batch → no model can rescue this design

### Key concepts

- **Random intercept**: each experimental unit has its own baseline
- **Random slope**: each experimental unit has its own slope for a predictor
- **BLUP**: best linear unbiased predictor — group-level effects shrunken
  toward the population mean
- **REML vs ML**: REML for final estimates; ML for model comparison
- **Singular fit**: random-effects covariance matrix is near-singular →
  over-parameterisation warning

### Input data

Mixed models use observation-level data from `build_model_observation_table()`,
never diagnostic deduplicated tables. Every technical replicate, repeated
measure, and observation row is preserved with its experimental-unit grouping.

### Output contract (Phase 3.1)

See `scripts/scistat_skill/mixed.py` for the complete output contract:
- `validation`: pre-fit gate results, status-based exclusion classification
- `fit_meta`: optimizer provenance, REML/ML, likelihood type, design matrix rank, confidence level
- `fixed_effects`: estimates, SE, z-statistics (asymptotic normal), p-values, confidence intervals, categorical reference provenance
- `random_effects`: variance components, BLUPs
- `fit_summary`: log-likelihood, AIC/BIC (null under REML with status), estimation method
- `convergence`: convergence status, unit-invariant singularity diagnostics (correlation matrix eigenvalues for structural singularity, standardized variance contributions q_j = SD(b_j) × scale(Z_j) / SD(residual) for boundary variance, |ρ| from correlation matrix for boundary correlation; raw covariance eigenvalues saved as descriptive-only metadata)

Key Phase 3.2 corrections:
- Raw covariance eigenvalues and condition numbers are NOT invariant under predictor-unit changes (diagonal congruence G' = D G D changes raw eigenvalues)
- Structural singularity: correlation matrix R = diag(G)^(-1/2) G diag(G)^(-1/2) eigenvalues — genuinely invariant under diagonal rescaling
- Boundary variance: standardized contributions q_j = SD(b_j) × scale(Z_j) / SD(residual) — invariant under both predictor and response rescaling
- Boundary correlation: |ρ| from correlation matrix R — invariant under diagonal rescaling
- Raw covariance eigenvalues reported as descriptive-only metadata with explicit caveat
Key Phase 3.1 corrections:
- Design matrix rank checked on actual expanded design matrix via SVD, not pairwise correlation
- Fixed-effect inference uses asymptotic normal (z), not t-distribution
- REML AIC/BIC are null in JSON output
- Scale-aware convergence diagnostics (eigenvalue ratios, not absolute thresholds)
- All NaN/Infinity sanitized to null for strict JSON compliance

## v0.2 Phase 4 — Repeated Measures

When the same experimental unit is measured at multiple occasions (time points,
cycles, conditions), those observations are repeated measures — correlated
within-unit observations, not independent samples.

### Key concepts

- **Experimental unit**: the independently replicated entity (e.g. synthesis batch)
- **Occasion**: the repeated-measure time/condition (e.g. Day0, Cycle 5)
- **Technical replicate**: multiple measurements at the same unit × occasion

### Structural rules

1. `n_units` ≠ `n_rows` — a dataset with 5 batches × 4 time points = 20
   observations, but only 5 experimental units
2. Technical replicates do NOT create new experimental units or new occasions
3. Incomplete units (missing occasions) must be explicitly counted and reported
4. Classical paired/RM-ANOVA/Friedman require complete cases; LMM can use all
   available data under MAR

### Decision rules (summary)

| Condition | Primary recommendation |
|---|---|
| 2 occasions, complete pairs | Paired t-test or Wilcoxon |
| ≥3 balanced complete occasions | RM-ANOVA / Friedman / LMM |
| Missing occasions | LMM preferred |
| Irregular spacing, continuous representation | LMM preferred |
| Irregular spacing, categorical representation | RM-ANOVA still viable |
| Treatment × time | LMM preferred (interaction model) |
| Technical replicates unresolved | Classical methods blocked |
| Independence not confirmed | All inferential blocked |

### Method selection is structural, not normality-test-driven

The decision engine does NOT select methods based on:
```
if Shapiro(occasion1).p > .05 and Shapiro(occasion2).p > .05 → paired t
else → Wilcoxon
```

It selects based on experimental structure, measurement scale, and scientific
estimand. The Agent/user makes the final method choice.

### CLI

```bash
# Inspect
python scripts/scistat.py repeated data.csv --response BET --occasion time \
  --experimental-unit synthesis_id --method inspect
# Recommend (with explicit time representation)
python scripts/scistat.py repeated data.csv --response BET --occasion time \
  --experimental-unit synthesis_id --method recommend \
  --occasion-representation categorical
# Fit
python scripts/scistat.py repeated data.csv --response BET --occasion time \
  --method paired_t --aggregation mean
```

See `references/15-repeated-measures.md` for the complete repeated-measures model.

## v0.2 Phase 5 — Reproducibility, Reliability & Agreement

When the question is about measurement precision, rater reliability, or
method agreement, the reproducibility module provides:

### Structure inspection

```bash
scistat reproducibility data.csv --response BET --experimental-unit batch_id \
  --target sample_id --method-column instrument --method inspect
```

### Key concepts

| Concept | Question | Tool |
|---|---|---|
| Repeatability | Within-unit variation | SD, CV |
| Reproducibility | Between-unit variation | Variance decomposition |
| Reliability | True-between / total variance | ICC (classical, VC) |
| Agreement | Numerical closeness of methods | Bland–Altman |

### Decision rules (summary)

| Condition | Primary recommendation |
|---|---|
| Single unit, technical replicates | CV |
| Multiple units, technical replicates | Variance decomposition + VC-ICC |
| Complete balanced target × rater | Classical ICC (all six variants) |
| Incomplete/unbalanced | Classical ICC blocked; VC-ICC alternative |
| Two methods on same targets | Bland–Altman (ICC supplements) |
| Independence not confirmed | All inferential blocked |

### CLI

```bash
# Recommend
scistat reproducibility data.csv --response BET --experimental-unit batch_id \
  --method recommend

# Classical ICC
scistat reproducibility data.csv --response Scores --target Wine --rater Judge \
  --method classical_icc

# Bland–Altman
scistat reproducibility data.csv --response BET --target sample_id \
  --method-column instrument --method-a old_BET --method-b new_BET \
  --method bland_altman --aggregation mean
```

See `references/16-reproducibility-agreement.md` for the complete reproducibility model.

## Stop conditions

Do not inferentially analyze when:

- the user cannot distinguish technical from independent replicates;
- treatment is perfectly confounded with batch and the claim requires separating them;
- repeated measures are being proposed as independent observations;
- SEM particles/PXRD points/isotherm pressure points are being counted as independent synthesis samples;
- the hierarchy module reports `needs_experimental_unit_confirmation: true` and independence has not been verified;
- `observation_role` is `unknown` for observations that would be used in inference;
- (v0.2) a mixed model reports a singular fit and the random-effects structure has not been simplified;
- (v0.2) `independence_status` is `needs_confirmation` and a mixed model is requested;
- (v0.2) the model did not converge even after optimizer fallback;
- (v0.2 Phase 5) classical ICC is requested on an incomplete or unbalanced target × rater design;
- (v0.2 Phase 5) Bland–Altman is requested with repeated measurements and no aggregation policy;
- (v0.2 Phase 5) CV is requested on non-ratio-scale data (negative or near-zero mean);
- (v0.2 Phase 5) the user claims methods "agree" based solely on high correlation or non-significant bias t-test;
- (v0.2 Phase 5) an ICC variant is auto-selected or reliability is classified as "poor/good/excellent" without explicit user choice.
