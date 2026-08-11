# Scientific Statistics Skill v0.2.2

v0.2.2 is a correctness/hardening release on top of v0.2.1:
*Experimental-unit & model-routing hardening*. It introduces no new
statistical analysis scope.

## Fixed

- Invalid experimental-unit definitions no longer generate fabricated
  representative-row treatment × nuisance diagnostics.
- Explicitly requested experimental-unit columns must exist; no silent
  fallback.
- Missing grouping / model columns return structured blocked results
  instead of exceptions.
- List-based nested compare no longer crashes on a missing full
  fixed-effects specification.
- Formula LHS/response mismatch blocks explicitly.
- Formula-only validation now uses formula RHS predictors consistently.
- Hierarchy schema/runtime `container` semantics aligned.

## Improved

- Explicit sample-level experimental-unit override.
- Synthesis/block represented as upper structural container when
  appropriate.
- Operator/instrument nested consistency gates.
- Batch/time column heuristics.
- Deterministic formula-based nested ML likelihood-ratio comparison for
  fixed-effect interactions.
- Longitudinal MAR reporting.
- Linear-slope claim calibration.
- Structured-outlier provenance language.
- Causal claim calibration when randomization/assignment provenance is
  absent.

## Validation

- 549 tests passing
- Python 3.10 / 3.11 / 3.12 / 3.13 CI
- no Pingouin runtime/test dependency
- Blind longitudinal regression Case 04 passed
- Blind dose-selection regression Case 05 passed

## Compatibility

No intentional API or statistical-result contract break.
Legacy v0.1 tests, CLI commands, and Python APIs remain supported.

## Known limitations

https://github.com/lichman0405/scientific-statistics-skill/blob/main/docs/KNOWN_LIMITATIONS_V0.2.md

## Release artifacts

- scientific_statistics_skill-0.2.2-py3-none-any.whl
- scientific_statistics_skill-0.2.2.tar.gz
