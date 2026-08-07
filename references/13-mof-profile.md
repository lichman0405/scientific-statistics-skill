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
