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
