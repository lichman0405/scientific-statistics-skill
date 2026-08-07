# Architecture

## Design goal

Keep statistical policy portable across agents and numeric execution deterministic across models.

## Layers

```text
User data/question
      |
      v
Agent Skill policy (SKILL.md)
      |
      +--> references/  statistical/domain rules
      |
      +--> schemas/     explicit analysis contracts
      |
      v
Analysis plan
      |
      v
scripts/scistat.py
      |
      +--> IO/QC
      +--> descriptive
      +--> comparisons
      +--> correlation
      +--> OLS
      +--> visualization
      |
      v
Structured JSON + figures
      |
      v
Agent scientific interpretation/report
```

## Responsibility boundary

### Agent responsibilities

- identify the scientific question;
- resolve experimental unit and nesting;
- decide whether v0.1 is sufficient;
- choose a method from documented rules;
- disclose assumptions/limitations;
- interpret deterministic output.

### Python responsibilities

- load tabular files;
- calculate statistics exactly as requested;
- expose structured results;
- emit reproducible figures;
- never decide scientific independence.

### Reference responsibilities

- encode statistical policy;
- encode domain rules;
- define stop conditions;
- constrain future agents from improvising unsupported analysis.

## Why no fully automatic method selector in v0.1

The same table shape can represent independent synthesis batches, technical repeats, nested SEM particles, or repeated measurements. This information is not reliably recoverable from numeric data alone. A fully automatic selector would create false confidence.

## Stable contracts for future versions

1. `SKILL.md` remains the top-level router.
2. Numeric commands return JSON-serializable dictionaries.
3. Existing v0.1 CLI command semantics must not silently change.
4. New domain methods live behind new modules/commands.
5. Every new inferential method requires:
   - a reference document;
   - explicit eligibility/stop rules;
   - synthetic numerical tests;
   - at least one failure-mode test;
   - a reporting contract.
6. Domain profiles constrain methods; they do not duplicate core formulas.

## Dependency philosophy

Prefer mature scientific Python packages instead of reimplementing standard tests. Custom code is acceptable for glue, transparent effect-size formulas, output normalization and carefully tested missing functionality.

## Reproducibility

Any stochastic computation must expose and record its seed and resample count. v0.1 Spearman bootstrap CI defaults to seed `20260807`.
