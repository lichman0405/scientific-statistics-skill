# Two-Group Comparison Rules

## Independent groups

### Welch t-test

Default mean-comparison method in v0.1. Report:

- n per group;
- group means/medians;
- mean difference;
- 95% CI for the mean difference;
- t statistic and Welch df;
- p-value;
- Hedges g.

### Student t-test

Use only with a stated equal-variance rationale. Report the same core outputs.

### Mann-Whitney U

Report U, p-value and rank-biserial effect. Interpret as rank/distributional evidence, not automatically a median test.

## Paired groups

Pair using an explicit ID. Report number of complete pairs and excluded incomplete pairs if relevant.

### Paired t-test

Report mean paired difference, CI, t, df, p and Cohen dz.

### Wilcoxon signed-rank

Report paired median difference descriptively, W/statistic, p and matched-pairs rank-biserial effect.

## Direction convention

For independent two-group calculations, signed mean differences and Hedges g are **first listed level minus second listed level**. When scientific direction matters, pass levels explicitly (for example `--levels Treatment Control`) so the numeric sign matches the stated estimand.
