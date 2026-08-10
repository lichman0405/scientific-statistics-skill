# Known Limitations — v0.2.0

Accurate as of the v0.2.0 release candidate (branch `release/v0.2.0`).
Every entry below is verified against current source and tests, not
against phase-report claims.

## Mixed models

- Continuous-response linear mixed models only (`fit_mixed_model`).
- No GLMM (no link functions / non-normal families).
- No arbitrary residual covariance structures (no AR(1)/compound-symmetry
  estimation; fixed residual structure is handled by statsmodels defaults).
- No general-purpose crossed-random-effects framework; the supported
  grouping is a single random-effect factor (`random_effects=["1"]` or a
  named grouping column). Multiple variance components via named grouping
  only, not arbitrary crossed terms.
- Inference is asymptotic Wald z (statsmodels default). No Satterthwaite
  or Kenward–Roger denominator-df corrections.
- Small group counts can be unstable; singularity / boundary variance is
  detected and reported (`is_singular`, singularity details) but not
  silently repaired.
- Optimizer chain (`lbfgs`, `bfgs`, `cg`, `nm`) with convergence
  diagnostics; convergence does not imply a valid model — diagnostics must
  be reviewed.
- Raw random-effects covariance diagnostics can depend on units; the
  v0.2 diagnostics are unit-invariant, but users must still review them.

## Repeated measures

- Classical one-way RM-ANOVA scope (single within-subject factor).
- Technical replicates require explicit aggregation (`aggregation="mean"` /
  `"median"`) before repeated LMM / RM-ANOVA / paired analysis in v0.2;
  unaggregated repeated measurements block.
- No measurement-level unit × occasion hierarchy model (a measurement
  nested within a unit within an occasion is not directly modeled).
- No repeated-measures Bland–Altman.
- Friedman post-hoc tests are not implemented (only the omnibus test).
- Time as categorical vs continuous is a scientific specification; the
  structure detector reports what it finds but does not decide the
  scientific question.

## Sphericity

Exact status (verified against `scripts/scistat_skill/repeated.py` and
`tests/test_repeated.py`):

- **Mauchly's W**: independently golden-validated against pingouin 0.6.1
  on three datasets (S-RM1 spherical, S-RM2 violated, S-RM3
  approximately spherical); W, chi², df, p asserted at relative
  tolerance 1e-6 (`TestSphericityGoldenValidation`).
- **Greenhouse–Geisser ε**: independently golden-validated against
  pingouin 0.6.1 on the same three datasets (`epsilon_gg` asserted at
  relative tolerance 1e-6), plus bounds property tests.
- **Huynh–Feldt ε**: **experimental / not independently golden-validated.**
  Only property tests exist (`epsilon_hf >= epsilon_gg`, in-bounds).
  There is no independent numeric oracle for HF. Do not treat HF values
  as oracle-validated.
- When Mauchly is significant, the primary reported p-value switches to
  `greenhouse_geisser`. **HF is never the primary correction**;
  `p_huynh_feldt` is reported alongside for reference only.

## Reliability

- Classical ICC requires complete, balanced target × rater structure;
  missing cells block (unless `nan_policy="omit"`) and duplicate
  cells block (no silent aggregation).
- VC-ICC (variance-component ICC) is not identical to classical ICC(A/C)
  estimands.
- VC-ICC confidence intervals are not implemented.
- No Gage R&R / MSA framework.
- No multi-lab ISO reproducibility framework.
- Six classical ICC variants are golden-validated against pingouin 0.6.1
  (Wine dataset) including F, df1, df2, p, and CI bounds at absolute
  tolerance 1e-6 (see `tests/golden/README.md`).

## Bland–Altman

- Standard paired two-method design only.
- Repeated measurements require explicit aggregation
  (`aggregation="mean"` / `"median"`); unaggregated repeats block.
- Acceptable-agreement limits must be supplied by the user / domain;
  the package never declares "good agreement" on its own.
- Pearson r is reported only with the association ≠ agreement caveat;
  a non-significant bias t-test never implies agreement.
- Golden-validated against the pingouin 0.6.1 `blandaltman` dataset
  (bias, SD of differences, LoA, and CIs; absolute tolerance 1e-6).

## Characterization

- No raw SEM segmentation.
- No raw PXRD peak fitting.
- No raw adsorption-isotherm fitting.
- (All three are explicitly out of v0.2 scope per `docs/V0.2_SPEC.md`.)

## Other

- No DOE/RSM, no Bayesian optimization (out of v0.2 scope).
- No automatic reliability classification ("poor/good/excellent") and no
  automatic ICC variant selection — scientific judgment is required.
- `scistat` CLI: JSON output only for machine-readable results; plots are
  written to image files (no interactive display modes).
