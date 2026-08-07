# Examples

- `mof_two_group.csv`: independent synthesis batches in two groups; suitable for v0.1 Welch example.
- `mof_three_group.csv`: three independent temperature groups; suitable for Welch ANOVA example.
- `mof_correlation.csv`: scalar synthesis parameter vs scalar BET response; exploratory correlation example.
- `pseudoreplication_demo.csv`: intentionally dangerous structure. Three BET measurements come from each of only two synthesis batches. The inspector should flag repeated `synthesis_id`; the rows must not be treated as six independent syntheses.
- `example_analysis_plan.json`: machine-readable plan example.
