# Scientific Statistics Skill v0.2.1

v0.2.1 is a compatibility patch release.

## Fixed

Python 3.10 installs SciPy 1.15.x under the declared dependency range
(`scipy>=1.15,<2`).

v0.2.0 used the SciPy 1.16-added `equal_var` keyword in
`scipy.stats.f_oneway`, which raised `TypeError` under SciPy 1.15.x.

v0.2.1 removes the redundant keyword while preserving classical
equal-variance ANOVA semantics. No statistical-result contract changed.

## Validation

- Python 3.10 / SciPy 1.15.3: PASS
- Python 3.11: PASS
- Python 3.12: PASS
- Python 3.13: PASS
- no Pingouin runtime/test dependency: PASS
- full suite: 501 tests

## Also included

- README v0.2 productization
- Agent Skill UX cleanup
- GitHub Actions CI matrix for Python 3.10–3.13

## Compatibility

No intentional API or statistical-result contract break.
Legacy v0.1 tests, CLI commands, and Python APIs remain supported.

## Known limitations

https://github.com/lichman0405/scientific-statistics-skill/blob/main/docs/KNOWN_LIMITATIONS_V0.2.md

## Release artifacts

- scientific_statistics_skill-0.2.1-py3-none-any.whl
- scientific_statistics_skill-0.2.1.tar.gz
