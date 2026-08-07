# Multi-Group Rules

## Classical one-way ANOVA

Use when the mean-based homoscedastic model is defensible. Report F, p and eta-squared. Use Tukey HSD for pairwise post-hoc comparisons.

## Welch ANOVA

Preferred v0.1 mean-based route when group variances differ. v0.1 post-hoc uses pairwise Welch t-tests with Holm correction. A later release may replace this with a validated Games-Howell implementation.

## Kruskal-Wallis

Use for an appropriate rank/distributional multi-group question. Report H, p and epsilon-squared. v0.1 post-hoc uses pairwise Mann-Whitney tests with Holm correction.

## Multiplicity

Do not perform every pairwise comparison with raw p-values. State the correction and test family.
