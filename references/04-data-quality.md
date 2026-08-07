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

## Small n

With very small numbers of independent experimental units, emphasize raw data and uncertainty. A non-significant result can reflect low information rather than absence of an effect.

## Batch confounding

If all controls are in Batch 1 and all treated samples in Batch 2, treatment and batch cannot be separated by ordinary comparison. Flag this as a design limitation instead of assigning the observed difference to treatment.
