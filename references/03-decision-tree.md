# v0.1 Statistical Decision Tree

This is a decision aid, not an automatic test selector.

## A. Describe only

Use descriptive statistics when the goal is data overview, quality control, or when independence is unresolved.

Report raw n, missing n, central tendency, spread and raw-data visualization.

## B. Two independent groups, continuous response

### Default mean-focused path

Use Welch's t-test when the scientific estimand is a difference in group means and data are not dominated by pathologies that make the mean a poor summary. Welch is the v0.1 default because it does not require equal variances.

### Student t-test

Use only when equal variance is scientifically/empirically defensible and the pooled-variance estimand is intended. Do not select it merely because a variance test is non-significant.

### Mann-Whitney U

Use for ordinal outcomes or when a rank/distributional comparison is scientifically appropriate. Do not describe it automatically as a test of medians.

## C. Two paired conditions

Require an explicit pair identifier.

- paired t-test: mean paired difference is the target and paired differences are reasonably modeled by the method;
- Wilcoxon signed-rank: rank-based paired-difference analysis when appropriate.

Do not pair records by row order unless the experimental design explicitly guarantees row-wise pairing.

## D. Three or more independent groups

- classical one-way ANOVA: mean comparison with defensible homoscedastic model;
- Welch ANOVA: v0.1 preferred mean-based route under unequal variances;
- Kruskal-Wallis: rank/distributional multi-group route.

Post-hoc only after a multi-group question is defined. v0.1 uses Tukey after classical ANOVA, pairwise Welch + multiplicity correction after Welch ANOVA, and pairwise Mann-Whitney + correction after Kruskal-Wallis.

## E. Association between two continuous/ordinal variables

- Pearson: linear association of numeric variables;
- Spearman: monotonic rank association or ordinal/skewed relationships.

Plot the data. Do not claim causality.

## F. Regression

Use OLS when the response/predictor relationship and error structure are suitable for ordinary linear regression. v0.1 supports formulas and basic diagnostics but not hierarchical, repeated-measure, censored, count, binary or nonlinear response models.

If batch/repeated-measure structure materially affects inference, stop and route to v0.2 mixed-effects development.
