# Scientific Statistics Skill v0.1.0

A portable Agent Skill for defensible basic statistical analysis of scientific experimental data, with a first domain profile for MOF/materials experiments.

## What v0.1 is for

v0.1 is deliberately a **statistics safety layer + basic analysis engine**, not a complete statistics encyclopedia. It helps an agent:

1. inspect CSV/Excel/JSON data;
2. identify the experimental unit and pseudo-replication risk;
3. select a defensible basic method;
4. run deterministic Python calculations;
5. report effect size, uncertainty and multiplicity where supported;
6. explain results in scientific language;
7. refuse to improvise advanced methods that belong to later versions.

The most important invariant is: **row count is not sample size until independence is established**.

## Package layout

```text
scientific-statistics-skill-v0.1.0/
├── SKILL.md
├── README.md
├── CHANGELOG.md
├── requirements.txt
├── pyproject.toml
├── references/              # statistical rules loaded on demand
├── scripts/                 # deterministic Python calculations
│   ├── scistat.py
│   └── scistat_skill/
├── schemas/                 # machine-readable plan/data contracts
├── templates/               # report template
├── examples/                # MOF-oriented sample datasets
├── tests/                   # regression/unit tests
├── docs/                    # architecture + full roadmap + handoff
└── adapters/                # installation notes for agent environments
```

## Python environment

Recommended: Python 3.10+.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Current v0.1 uses NumPy, pandas, SciPy, statsmodels, matplotlib, and openpyxl. The code avoids depending on a model-specific SDK.

## Quick smoke test

```bash
python scripts/scistat.py inspect examples/mof_two_group.csv
python scripts/scistat.py describe examples/mof_two_group.csv --columns BET --group treatment
python scripts/scistat.py compare examples/mof_two_group.csv --response BET --group treatment --levels Treatment Control --method welch
python scripts/scistat.py correlate examples/mof_correlation.csv --x modulator_eq --y BET --method spearman
pytest -q
```

## Important boundaries

v0.1 does **not** claim to correctly analyze nested MOF characterization curves/images by treating every measurement point as independent. Dedicated mixed models, DOE/RSM, PXRD/BET curve analysis, SEM image pipelines, Bayesian optimization, and next-experiment recommendation are roadmap items.

## Handoff

A future coding agent should start with `docs/CLAUDE_CODE_HANDOFF.md`, then read `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, and the spec for the target version. Do not expand method coverage without adding statistical reference rules and tests.
