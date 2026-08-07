# Development Guide

## Run tests

```bash
pytest -q
```

## Run CLI from repository root

```bash
python scripts/scistat.py --help
```

## Add a new method

Do not start in code. First define the statistical contract in `references/`, then add code and tests.

## Output convention

Numeric commands print JSON. Plot commands print the created path. Keep outputs machine-readable so agents can generate their own user-facing reports.

## Error convention

Fail clearly on structurally invalid requests. Do not coerce a different test merely to produce a result.

## Dependency changes

Document why a dependency is needed. Prefer stable scientific packages. Pin by compatible range in `requirements.txt`; introduce exact lockfiles only when deployment environment is known.
