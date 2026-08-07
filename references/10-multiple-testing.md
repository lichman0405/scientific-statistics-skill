# Multiple Testing

## v0.1 default

Use Holm adjustment for a small family of planned pairwise comparisons unless another correction is explicitly justified.

The deterministic helper delegates supported corrections to `statsmodels.stats.multitest.multipletests`.

## Future directions

v0.2+ may add explicit FDR workflows (Benjamini-Hochberg) for high-dimensional characterization/property screens.

## Reporting

State:

- which tests belong to one family;
- raw and adjusted p-values where available;
- correction method;
- whether the family was planned or exploratory.
