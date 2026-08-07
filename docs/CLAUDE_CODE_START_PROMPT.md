# Ready-to-Paste Claude Code Start Prompt

Use this when handing the repository to Claude Code for the next version.

```text
You are taking over development of the Scientific Statistics Skill.

First read, in order:
1. SKILL.md
2. references/00-principles.md
3. references/01-experimental-unit.md
4. references/14-safety-guardrails.md
5. docs/ARCHITECTURE.md
6. docs/ROADMAP.md
7. docs/CLAUDE_CODE_HANDOFF.md
8. docs/TEST_STRATEGY.md
9. the specification file for the target version.

Before editing anything, run the existing test suite and record the baseline result.

Implement ONLY the requested target version. Do not opportunistically add later-version features.
Preserve all existing statistical guardrails and v0.1 CLI semantics unless the target spec explicitly requires a versioned change.

For every new statistical method/workflow, add:
- eligibility/estimand/assumption/stop rules in references/;
- deterministic implementation;
- structured JSON-serializable result;
- numerical tests against an independent reference;
- at least one misuse/failure-mode test;
- documentation and changelog updates.

Do not infer independent sample size from row count. Do not count technical replicates, SEM particles, PXRD points or adsorption pressure points as independent synthesis replicates. Do not silently remove failed experiments, missing values or outliers. Do not route only from Shapiro/Levene p-values. Do not improvise unsupported statistical methods.

After implementation, run the entire test suite and the target-version acceptance scenarios. Summarize changed files, test results, remaining limitations and any statistical decisions that require human review.
```
