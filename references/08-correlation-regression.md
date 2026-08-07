# Correlation and Regression

## Pearson correlation

Use for linear association. Always inspect a scatterplot. Report r, CI, p and n.

## Spearman correlation

Use for monotonic/rank association. v0.1 provides a seeded bootstrap CI. Report rho, bootstrap CI, p, n, resample count and seed.

## OLS regression

v0.1 supports `statsmodels` formulas such as:

```text
BET ~ temperature + modulator_eq
BET ~ temperature * modulator_eq
```

The second formula can mathematically fit an interaction, but v0.1 does not claim to implement a complete DOE workflow.

Report coefficients, SE, CI, p, R² and adjusted R². Review residual diagnostics and Cook's distance. Do not automatically remove influential observations.

## Causality

Association/regression coefficients are not causal effects unless the experimental/causal design supports that interpretation.
