# Scientific Statistics Skill

Portable Agent Skill + deterministic statistical runtime for defensible analysis of scientific experimental data.

> The Agent interprets experimental structure and scientific intent.
> Python performs deterministic, validated statistical calculations.

## Why this exists

Most invalid scientific statistics do not come from bad formulas; they come from treating data as if it had a structure it does not have. This skill exists to enforce a few invariants before any number is computed:

- **Rows are not independent sample size** until independence is established.
- **Technical replicates are not synthesis/biological replicates** — three BET measurements on one batch do not make three batches.
- **Experimental unit first** — identify it before any inferential test.
- **Failed experiments are never silently discarded** — exclusions are reported with provenance.
- **Correlation is not agreement** — two instruments can correlate perfectly and disagree badly.
- **Sophisticated models cannot rescue confounded designs** — complete treatment × batch confounding blocks causal interpretation.

## What it supports

### Experimental structure

- Experimental hierarchy validation (synthesis → sample → measurement → sub-observation)
- Experimental-unit identification and pseudoreplication protection
- Batch / treatment confounding diagnostics (blocking on complete confounding)
- Technical-replicate detection and explicit aggregation policy

### Statistical analysis

- Descriptive statistics, quality flags
- Independent/paired/multi-group comparisons (Welch, Student, Mann–Whitney, paired t, Wilcoxon, ANOVA, Welch ANOVA, Kruskal–Wallis)
- Post-hoc comparisons with multiplicity correction
- Effect sizes and confidence intervals
- Pearson / Spearman correlation
- OLS regression with diagnostics

### Hierarchical / longitudinal

- Linear mixed-effects models (random intercept, random slope, nested-model comparison, convergence/singularity diagnostics)
- Repeated-measures structure inspection and method recommendation
- Paired occasions, one-way RM-ANOVA with sphericity diagnostics, Friedman
- Repeated-measures LMM

### Reproducibility / agreement

- Variance decomposition (between/within components)
- Variance-component ICC (VC-ICC)
- Six classical ICC variants (McGraw & Wong 1996) with F, p, and confidence intervals
- Coefficient of variation (CV)
- Bland–Altman analysis with bias, limits of agreement, and CIs

### Domain profile

- MOF / materials experiment guardrails (BET, PXRD-pattern summaries, synthesis-batch semantics)

## What it deliberately does not support

- GLMM / non-linear mixed models
- DOE / response-surface methodology
- Bayesian optimization
- Raw SEM segmentation
- Raw PXRD peak fitting
- Raw BET-isotherm fitting
- Causal inference
- Gage R&R / MSA

See [docs/KNOWN_LIMITATIONS_V0.2.md](docs/KNOWN_LIMITATIONS_V0.2.md) for the full limitation list.

## Installation

From source (recommended for the portable Skill layout):

```bash
git clone https://github.com/lichman0405/scientific-statistics-skill.git
cd scientific-statistics-skill

python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

As an installed package (provides the `scistat` console command):

```bash
pip install .
```

Both paths install the same runtime; the source checkout additionally carries `SKILL.md`, `references/`, `schemas/`, `examples/`, and `adapters/` for use as an Agent Skill.

## Using as an Agent Skill

The Agent entry point is **[SKILL.md](SKILL.md)**. Install the whole repository into your agent's skill directory, then ask a statistics question about your data.

Supported agent environments (see `adapters/`):

- [Claude Code](adapters/claude-code/README.md)
- [Codex](adapters/codex/README.md)
- [WorkBuddy / CodeBuddy](adapters/codebuddy-workbuddy/README.md)
- [Generic agents](adapters/generic/README.md)

No other platform-specific installers are claimed.

## Quick example

Start from the scientific question, not from a CLI incantation:

> I synthesized four independent MOF batches. Each batch was measured three times by BET. Compare treatment A vs B.

The Agent should:

1. identify **n = 4** experimental units — not 12 measurements;
2. classify the BET repeats as **technical replicates**, not independent syntheses;
3. check **treatment × batch confounding** before any test;
4. then select and run the appropriate analysis (here: a hierarchy check, batch check, then an independent-group comparison on batch-level or model-based estimates).

The corresponding CLI calls look like:

```bash
# 1. Validate hierarchy: 4 experimental units, 12 technical measurements
python scripts/scistat.py hierarchy data.csv --id measurement_id \
  --synthesis batch_id --measurement measurement_id --response BET

# 2. Check treatment/batch confounding
python scripts/scistat.py batch-check data.csv \
  --treatment treatment --batch batch_id --synthesis batch_id

# 3. Technical-replicate handling: before any comparison, build a
#    batch-level analysis table with one value per independent synthesis
#    under an explicitly chosen and scientifically justified aggregation
#    policy (e.g. the mean of the three BET measurements per batch).
#    batch_level.csv contains one analysis value per independent synthesis
#    after that explicitly chosen technical-replicate aggregation policy.
#    Never run the comparison directly on the 12 technical-measurement rows.
python scripts/scistat.py compare batch_level.csv --response BET \
  --group treatment --levels A B --method welch
```

(Alternatively, the mixed-model route fits all 12 rows with `batch_id` as a
random effect — the hierarchy and batch checks above still apply first.)

## Architecture

```text
Agent
  ↓
SKILL.md
  ↓
references / schemas
  ↓
deterministic Python runtime
  ↓
structured JSON
  ↓
scientific interpretation
```

The Agent is responsible for scientific structure interpretation and method selection; the Python runtime is responsible for deterministic calculation, structural validation, and reproducible result objects with machine-readable issue codes.

## Validation

- v0.2.0 release validation: **500 tests**; the full suite passed twice with 0 failures
- Release-validated on **Python 3.13.9**; package declares `>=3.10`
- CI-verified on **Python 3.10, 3.11, 3.12, and 3.13** (GitHub Actions matrix; Python 3.10 runs on SciPy 1.15.x — the declared dependency floor)
- Mauchly: **independently golden validated** (pingouin 0.6.1)
- Greenhouse–Geisser: **independently golden validated** (pingouin 0.6.1)
- Huynh–Feldt: **experimental / non-primary** (property-tested only)
- Classical ICC (six variants): **independently golden validated** (pingouin 0.6.1)
- Bland–Altman: **golden validated** (pingouin 0.6.1 dataset)
- VC-ICC CI: not implemented

The normal test suite does not require Pingouin (development-oracle only). See [tests/golden/README.md](tests/golden/README.md) for fixture provenance.

## Documentation

- [SKILL.md](SKILL.md) — Agent workflow and guardrails
- [docs/PUBLIC_API_V0.2.md](docs/PUBLIC_API_V0.2.md) — public API inventory
- [docs/KNOWN_LIMITATIONS_V0.2.md](docs/KNOWN_LIMITATIONS_V0.2.md) — limitation list
- [docs/V0.2_ACCEPTANCE_MAPPING.md](docs/V0.2_ACCEPTANCE_MAPPING.md) — spec acceptance mapping
- [references/17-issue-code-registry.md](references/17-issue-code-registry.md) — machine-readable issue codes
- [tests/golden/README.md](tests/golden/README.md) — golden fixture provenance
- [CHANGELOG.md](CHANGELOG.md) — release history

## Version

Current stable tagged release: **v0.2.0**.

v0.2.1 is the current patch-release candidate (SciPy 1.15 / Python 3.10
compatibility). The `main` branch may contain post-release documentation,
CI, and maintenance changes beyond the latest release snapshot.
Development branches are not stable releases.
