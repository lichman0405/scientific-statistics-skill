# MOF / Materials Domain Profile v0.1

This profile constrains generic statistics for MOF synthesis and characterization.

## Common synthesis factors

- metal precursor identity/concentration;
- linker identity/concentration;
- metal:linker ratio;
- solvent composition;
- water content;
- modulator identity/amount;
- pH;
- reaction temperature;
- reaction time;
- stirring/mixing;
- addition order;
- washing/solvent exchange;
- activation conditions.

## Common responses

- synthesis success/failure;
- yield;
- target phase/purity;
- crystallinity summary;
- BET surface area;
- pore volume;
- particle-size/morphology summaries;
- adsorption capacity/selectivity;
- stability/cycling summaries.

## Hard rules

### Independent synthesis replication

For claims about synthesis conditions, independently prepared synthesis batches are usually the relevant experimental units. Multiple measurements from one batch characterize that batch; they do not automatically provide independent replication of synthesis.

### PXRD

A full PXRD curve is structured functional data. Peaks or 2θ points are not independent samples. v0.1 may analyze a scientifically validated scalar summary, but dedicated pattern comparison/PCA/phase workflows belong to later versions.

### BET / adsorption

Pressure points along one isotherm are not independent samples. Repeated BET calculations/measurements on one batch are technical replication unless the experimental protocol creates independent units. Dedicated isotherm QC/modeling is later work.

### SEM

Particles are nested within images/samples/batches. Do not use hundreds of particles from one synthesis as hundreds of independent synthesis replicates.

### Failed synthesis

Keep failed reactions in the dataset with explicit status. Do not silently drop them because BET/yield/property columns are absent.

### Batch metadata

Preserve synthesis batch, reagent lot, operator, instrument, date and activation batch when available. v0.1 flags these; v0.2 should model them.

## v0.2 Hierarchy rules (Phase 1.1)

The hierarchy module (`scistat_skill.hierarchy`) applies these MOF-domain rules
when building or validating experimental hierarchies:

### Experimental unit identification

| Scenario | Experimental unit | observation_role | independence_status |
|---|---|---|---|
| One row = one synthesis batch with unique ID | synthesis_batch | experimental_unit | assumed |
| Multiple BET measurements on same synthesis batch | synthesis_batch | experimental_unit for synth node | assumed |
| SEM particles nested under images under batch | synthesis_batch | experimental_unit | assumed |
| Explicit independent preparation confirmed | synthesis_batch | experimental_unit | confirmed |

### Observation role assignment

| Pattern | observation_role |
|---|---|
| Same synthesis_id, same time_point, multiple measurement_ids | technical_replicate |
| Same synthesis_id, different time_points or cycles | repeated_measure |
| Same measurement_id repeats under same synthesis (e.g. particles) | sub_observation |
| Cannot determine from available columns | unknown |

### Technical replicate rule

Multiple measurements from the same synthesis batch are technical replicates,
not independent experimental units. The hierarchy module flags this as
`TECHNICAL_REPLICATES_NOT_INDEPENDENT`.

### Repeated measure rule

When `time_point` or `cycle` varies across observations under the same
synthesis batch, observations are classified as `repeated_measure`. Within a
single occasion, multiple measurements remain `technical_replicate`.

### Independence confirmation

Python never asserts `independence_status = "confirmed"` without explicit input.
Structural detection (unique synthesis IDs) defaults to `"assumed"`. The
`NEEDS_INDEPENDENCE_CONFIRMATION` warning is raised when:
- No experimental units are identified
- observation_role is `unknown` for synthesis-level observations
- The hierarchy structure is ambiguous

### MOF-specific guardrails

- PXRD points are not independent samples → `sub_observation`
- BET pressure points are not independent samples → `sub_observation`  
- SEM particles are not independent synthesis units → `sub_observation`
- Failed synthesis rows must be preserved and flagged, not silently dropped
- Cross-batch measurement ID collisions are detected (`MEASUREMENT_MAPPED_TO_MULTIPLE_SYNTHESES`)

## v0.1 best-fit use cases

- basic comparison of BET/yield between independently synthesized groups;
- basic comparison of three or more independently synthesized conditions;
- exploratory correlation between synthesis parameter and scalar property;
- OLS exploration of scalar property relationships;
- descriptive repeatability review.

## Route to future versions when

- experiments are factorial/optimization-focused;
- batch effects must be modeled;
- observations are nested/repeated;
- multiple responses need joint optimization;
- raw PXRD/BET/SEM data need domain-specific processing;
- the user asks what experiment to run next.

## v0.2 Batch / Confounding Diagnostics (Phase 2)

### Core diagnostics

The batch-check module identifies treatment-batch confounding in MOF
experimental designs:

```bash
scistat batch-check data.csv --treatment treatment --batch batch_id --synthesis synthesis_id
```

### MOF-specific scenarios

#### M1 — Synthesis day confounding

Day 1: all Control. Day 2: all Treatment.

→ **COMPLETE_TREATMENT_BATCH_CONFOUNDING** (blocking).
Cannot attribute differences to treatment vs. synthesis day.

#### M2 — Reagent lot confounding

Ligand lot A: all Low temperature. Lot B: all High temperature.

→ Temperature confounded with reagent lot. Cannot separate.

#### M3 — Instrument confounding

Control BET all on Instrument A. Treatment BET all on Instrument B.

→ Instrument confounded with treatment. BET difference cannot be
interpreted as synthesis condition effect.

#### M4 — Balanced batches

Each synthesis day/batch contains multiple treatments.

→ Lower risk than M1-M3 but does not guarantee absence of bias.

### Experimental-unit deduplication

Batch diagnostics operate on synthesis batches (experimental units),
not technical measurements. A synthesis batch with 10 BET measurements
counts as 1 unit in every cross-tabulation.

### Blocking rule for MOF

`COMPLETE_TREATMENT_BATCH_CONFOUNDING` blocks any claim that
differences are due to the treatment variable. The agent must not
attribute batch differences to treatment without structural separation.

## v0.2 Linear Mixed-Effects Models (Phase 3)

### MOF mixed-model scenarios

#### M-LMM1 — BET across synthesis batches (random intercept)

10 synthesis batches (5 mod A, 5 mod B), each measured 5 times by BET.
Random intercept per batch accounts for batch-to-batch variability.

```bash
scistat mixed data.csv --response BET --fixed-effects treatment \
  --random-effects 1 --synthesis synthesis_id
```

#### M-LMM2 — Independence not confirmed

Hierarchy module reports `needs_confirmation` for synthesis batches.
Mixed-model fitting is **blocked** — independence must be verified first.

#### M-LMM3 — Temperature random slope

BET response varies with synthesis temperature, but different batches
have different temperature-response slopes (random slope).

```bash
scistat mixed data.csv --response BET \
  --fixed-effects treatment temperature \
  --random-effects 1 temperature --random-slope temperature
```

#### M-LMM4 — Nested model comparison

Full model: `BET ~ treatment + temperature`
Reduced model: `BET ~ treatment`
Compare via ML likelihood-ratio test.

```bash
scistat mixed data.csv --response BET \
  --fixed-effects treatment temperature --random-effects 1 \
  --compare --reduced-fixed-effects treatment
```

#### M-LMM5 — Failed syntheses

3 of 10 batches failed synthesis. These are excluded from fitting
and reported explicitly via `excluded_synthesis_ids`, never silently
dropped.

### MOF mixed-model guardrails

- Failed syntheses must be tracked in `excluded_synthesis_ids`
- Singular fit → simplify random effects before interpretation
- Fewer than 5 batches → unstable variance estimates (warning, heuristic only)
- `independence_status = "needs_confirmation"` → blocked
- Never interpret BLUPs as "true batch effects" without shrinkage caveat
- **Unit-invariant diagnostics**: All singularity/boundary classifications use unit-invariant measures — correlation matrix eigenvalues, standardized q_j contributions, and |ρ| from R. Changing predictor units (e.g., hours to days) or response units (e.g., m²/g to cm²/g) does not change classification. Raw covariance eigenvalues are descriptive-only, not used for classification.

## v0.2 Repeated Measures (Phase 4)

### MOF repeated-measures scenarios

#### RM-MOF1 — Water stability

One synthesis batch measured at 0h, 6h, 24h, 72h. Response: BET retention
or PXRD-derived scalar. These are 4 repeated observations on 1 unit, NOT
4 independent samples.

```bash
scistat repeated data.csv --response BET_retention --occasion time \
  --experimental-unit synthesis_id --method recommend
```

#### RM-MOF2 — Adsorption cycling

5 material batches, each cycled 20 times. Response: adsorption capacity.
20 cycles × 5 batches = 100 observations, but only 5 experimental units.

Cycles are repeated measures; they are NOT independent observations.

#### RM-MOF3 — Degradation with missing measurements

Multiple independent synthesis batches, different time points, some missing
measurements (e.g., sample lost, instrument failure). LMM preferred because
it uses all available data under MAR.

```bash
scistat repeated data.csv --response crystallinity --occasion time \
  --experimental-unit synthesis_id --method lmm --occasion-numeric
```

#### RM-MOF4 — Treatment × time stability

Different synthesis conditions × (0h, 24h, 72h). Core question: does the
condition effect change over time? → condition × time interaction.

```bash
scistat repeated data.csv --response BET --occasion time \
  --treatment condition --method lmm
```

#### RM-MOF5 — Technical characterization replicates

Each synthesis × time has 3 technical (BET) measurements. These must be
aggregated (mean/median) before classical repeated analysis. LMM can model
at measurement level but must acknowledge the nested structure.

```bash
# Aggregated classical approach
scistat repeated data.csv --response BET --occasion time \
  --method rm_anova --aggregation mean

# Or LMM at measurement level
scistat repeated data.csv --response BET --occasion time --method lmm
```

### MOF repeated-measures guardrails

- Technical BET replicates at the same (batch, time) are NOT independent longitudinal observations
- Per-timepoint BET t-tests for treatment × time are NOT a valid primary analysis
- Incomplete degradation measurements must be explicitly reported, not silently dropped
- Adsorption cycles are repeated measures, not independent samples — n_units ≠ n_rows
- Failed syntheses at specific time points must be tracked with reason (FAILED, NO_PRODUCT), not merged with ordinary missing data

### Phase 3.1 corrections for MOF analysis

- **Design matrix rank**: Always checked on the actual expanded design matrix (after
  categorical encoding + intercept), not on raw input columns. A rank-deficient
  design blocks fitting — e.g., if you accidentally include `temperature_K` and
  `temperature_C` which are perfectly collinear, this is caught.
- **z-inference**: Fixed-effect p-values and CIs use asymptotic normal (z)
  approximation, not t-distribution. For MOF data with small group counts,
  this means CIs may be slightly narrower than a corresponding t-based CI —
  report with appropriate caution.
- **REML AIC/BIC**: Under REML (the default), AIC and BIC are `null`. Only ML
  fits produce information criteria. This is critical for model selection in
  MOF studies: always compare models via ML, not REML.
- **Scale-aware diagnostics**: Singularity classification does not depend on
  response units — changing BET from m²/g to cm²/g does not change whether a
  model is flagged as singular.
- **JSON strictness**: All NaN/Infinity values are replaced with `null`. MOF
  data with extreme values will not crash downstream JSON consumers.
