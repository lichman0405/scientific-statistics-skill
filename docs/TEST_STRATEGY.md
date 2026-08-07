# Test Strategy

Statistical software can produce plausible-looking wrong answers. Tests are part of the scientific contract.

## Test layers

### 1. IO tests

- CSV load;
- XLSX load;
- JSON records load;
- unsupported format failure.

### 2. QC tests

- duplicated rows flagged;
- high missingness flagged;
- repeated sample/synthesis IDs trigger pseudo-replication review;
- absence of batch metadata is a review flag, not an invented batch.

### 3. Numerical unit tests

Use small synthetic datasets with known results or cross-check values calculated independently by scipy/statsmodels APIs.

Cover:

- descriptive summaries;
- Welch/Student/Mann-Whitney;
- paired t/Wilcoxon;
- ANOVA/Welch ANOVA/Kruskal;
- p-value adjustments;
- Pearson/Spearman;
- OLS coefficients and diagnostics.

### 4. Invariant tests

Examples:

- swapping group order flips signed effect/mean difference but not two-sided p-value;
- duplicating technical rows under the same sample ID must trigger a pseudo-replication warning;
- paired tests require explicit pair ID;
- multi-group command rejects fewer than three groups.

### 5. Failure-mode tests

- all constant outcomes;
- too few observations;
- missing requested columns;
- invalid group count;
- singular/degenerate regression data;
- incomplete pairs.

The expected behavior can be a clear error rather than a numeric result.

### 6. Golden scenario tests for future releases

Maintain end-to-end fixtures representing MOF laboratory scenarios. Golden outputs should focus on stable structured quantities rather than fragile prose formatting.

## Numerical tolerances

Use `pytest.approx` / NumPy tolerances. Do not compare floating-point JSON strings exactly unless formatting itself is under test.

## Cross-version regression

Before each version release, archive key v0.1 example outputs. Existing command outputs may gain fields, but existing fields must not silently change meaning.
