# Core Statistical Principles

These rules are normative for all versions unless a later specification explicitly strengthens them.

## 1. Start from the estimand, not the test name

Identify what scientific quantity is being estimated: mean difference, distributional difference, association, regression coefficient, success probability, etc. Method selection follows the estimand and data-generating structure.

## 2. Independence is a design property

A spreadsheet row is not automatically an independent observation. Independence comes from how samples were prepared, randomized, treated, measured and repeated.

## 3. Replicate vocabulary

- **Independent/experimental replicate:** independently generated experimental unit relevant to the scientific claim.
- **Technical replicate:** repeated measurement/assay of the same underlying unit.
- **Subsample:** portion or object nested inside an experimental unit.
- **Repeated measure:** multiple observations from the same unit over condition/time.

Do not inflate inferential n by counting technical replicates or subsamples as independent replicates.

## 4. p-values are not effect sizes

A p-value does not quantify practical importance. Pair p-values with effect estimates and uncertainty whenever supported.

## 5. Non-significance is not equivalence

`p > alpha` does not prove groups are the same. Equivalence/non-inferiority requires an explicit margin and dedicated methods; these are post-v0.1 features.

## 6. Normality testing is not a router

Do not use a rule such as `Shapiro p < 0.05 => nonparametric`. Consider design, estimand, sample size, shape, outliers, robustness and model diagnostics.

## 7. Missingness and failures have semantics

Distinguish:

- not measured;
- below/above detection limits;
- instrument failure;
- synthesis failure;
- zero as a valid measured value.

Never replace missing values with zero unless zero is scientifically valid and documented.

## 8. Outliers are review signals

Do not delete an observation only because it is extreme or fails an automated outlier rule. Investigate provenance and, when needed, report sensitivity analyses with and without a pre-justified exclusion.

## 9. Multiple testing must be visible

If multiple inferential questions are tested, state the family of tests and the correction/decision strategy. Avoid uncorrected repeated pairwise testing after an omnibus multi-group question.

## 10. Reproducibility

Calculations should be performed by deterministic code when possible, with method, parameters, random seed (for bootstrap), software and transformations recorded.
