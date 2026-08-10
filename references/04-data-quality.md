# Data Quality Review

## Required checks

- missing values and their meaning;
- duplicated records;
- impossible values or unit inconsistencies;
- constant columns;
- group/sample counts;
- repeated identifiers;
- batch/operator/instrument fields;
- extreme observations;
- treatment/batch confounding;
- failed experiments retained as explicit outcomes where appropriate.

## Distribution checks

Use histograms, ECDF/box/raw points and Q-Q plots when helpful. Numerical normality tests are supplementary, not decision engines.

## Outliers

IQR/MAD/z-score style flags are screening aids only. Do not auto-delete. Record provenance and reason for any exclusion. Prefer a sensitivity analysis when an observation is scientifically plausible but influential.

**Hard rule: Statistical extremeness is not evidence of measurement error.**
An extreme, influential, or outlier-flagged observation does not mean bad
data, contamination, a wrong record, or a failed measurement. Default
behavior:

1. flag the observation;
2. review provenance (status, record history, QC metadata);
3. run a sensitivity analysis with and without it;
4. retain unless exclusion is externally or pre-specified.

Absence of an outlier flag is not evidence that the data are error-free.

## Failed experiments are not missing values

Failed synthesis, no product, wrong phase, and similar outcomes are explicit
experimental outcomes, not ordinary NA. Do not merge them into missingness.

**Conditional-estimand reminder.** When a continuous outcome is only
analyzable on successful samples, the resulting estimates are conditional on
successful / measurable outcomes. Failed experiments remain part of the
experimental universe. If treatment plausibly affects success probability,
do not promote the conditional estimate to an unconditional treatment
effect — report the conditionality. If inferential modeling of success
probability is required, state that an appropriate model is needed and do
not improvise outside the validated runtime scope.

## Small n

With very small numbers of independent experimental units, emphasize raw data and uncertainty. A non-significant result can reflect low information rather than absence of an effect.

## Batch confounding

If all controls are in Batch 1 and all treated samples in Batch 2, treatment and batch cannot be separated by ordinary comparison. Flag this as a design limitation instead of assigning the observed difference to treatment.

## Interpreting what survives data-quality review

Data-quality flags that survive review constrain the claim: results are
conditional on the retained units, the observed range, and the modeled
strata. Do not let a "clean" screening pass upgrade the claim level — a
clean dataset still needs the design to earn its interpretation. See
[18-claim-calibration.md](18-claim-calibration.md) for claim-level wording.
