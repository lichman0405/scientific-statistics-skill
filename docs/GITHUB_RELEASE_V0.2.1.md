# GitHub Release Draft — v0.2.1

Draft content for the v0.2.1 release page. **Not yet created.** Assets
are NOT uploaded in this step.

## Summary

v0.2.1 is a compatibility patch release.

## Fixed

Python 3.10 installs SciPy 1.15.x under the declared dependency range
(`scipy>=1.15,<2`). v0.2.0 used a SciPy 1.16-added `equal_var` keyword in
`scipy.stats.f_oneway`, which raised `TypeError` on that combination.
v0.2.1 removes that redundant keyword while preserving classical
equal-variance ANOVA semantics — equal variance is `f_oneway`'s default,
so no statistical-result contract changed.

## Validation

- Python 3.10 / SciPy 1.15.x: PASS (full suite)
- Python 3.11: PASS
- Python 3.12: PASS
- Python 3.13: PASS
- no Pingouin runtime/test dependency (development-oracle only)
- full suite: 501 tests

## Also included

- improved README (v0.2 productization)
- Agent Skill UX cleanup
- GitHub Actions CI infrastructure (Python 3.10–3.13 matrix)

## Compatibility

No intentional API or statistical-result contract break. v0.1 original
tests still pass; legacy CLI commands and Python API retained.

## Known limitations

See [docs/KNOWN_LIMITATIONS_V0.2.md](KNOWN_LIMITATIONS_V0.2.md).

## Artifacts (for the release step)

```text
scientific_statistics_skill-0.2.1-py3-none-any.whl
scientific_statistics_skill-0.2.1.tar.gz
```
