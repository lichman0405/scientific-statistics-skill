# Development Roadmap: v0.1 -> v1.0

This is the master development plan. Each version must preserve the statistical guardrails in `references/14-safety-guardrails.md`.

---

## v0.1 — Statistical safety + basic inference

**Status:** implemented in this package.

### Product objective

Prevent common experimental-statistics mistakes and cover routine scalar/tabular questions.

### Capabilities

- file inspection and QC;
- experimental-unit resolution workflow;
- descriptive statistics;
- two-group independent/paired analysis;
- independent multi-group analysis;
- multiplicity handling;
- correlation;
- OLS regression;
- selected effect sizes/CIs;
- basic raw-data plots;
- MOF/materials guardrails;
- reproducible JSON outputs.

### Non-goals

No DOE, mixed models, dedicated characterization curves/images, multivariate dimension reduction, optimization or next-experiment recommendations.

### Exit criteria

- all tests pass;
- no documented hard guardrail is violated by examples;
- all implemented tests are callable from CLI;
- package runs on CSV and XLSX;
- an agent can explain when it must stop instead of calculating.

---

## v0.2 — Materials experimental structure + mixed effects

### Product objective

Correctly handle the structures that make real MOF/materials data difficult: batch, nested observations, repeated measures and reproducibility.

### Required capabilities

1. **Explicit data hierarchy model**
   - synthesis batch -> sample/aliquot -> measurement/image -> sub-observation;
   - schema validation for IDs and nesting.

2. **Mixed-effects models**
   - random-intercept linear mixed model;
   - optional random slope when identifiable;
   - batch/operator/instrument random effects;
   - nested and crossed structures documented separately.

3. **Repeated-measures support**
   - same sample across time/cycle/condition;
   - paired trajectories;
   - repeated-measures ANOVA only for appropriate complete/simple designs;
   - mixed model preferred for irregular/missing longitudinal layouts.

4. **Reproducibility metrics**
   - within-batch vs between-batch variance;
   - ICC where appropriate;
   - CV with clear denominator/scale caveats;
   - Bland-Altman for paired measurement-method comparison where appropriate.

5. **Batch-effect diagnostics**
   - treatment-batch cross-tab;
   - confounding detector;
   - visualization by batch/operator/date.

6. **MOF characterization summary contracts**
   - formal scalar-summary input format for PXRD/BET/SEM pipelines;
   - do not yet implement raw image/curve extraction unless separately validated.

### API additions

Suggested commands:

```text
scistat hierarchy
scistat mixed
scistat repeated
scistat reproducibility
scistat batch-check
```

### Required tests

- repeated technical measurements do not increase independent synthesis n;
- mixed model recovers known synthetic fixed/random effects;
- treatment perfectly confounded with batch produces a blocking warning;
- missing repeated measurements are handled by the documented mixed-model route;
- model singularity/convergence failures are surfaced, never hidden.

### Definition of Done

v0.2 is complete only when the package can represent and analyze a synthetic MOF hierarchy with multiple independent synthesis batches and technical measurements without pseudo-replication.

---

## v0.3 — DOE + synthesis optimization

### Product objective

Move from retrospective analysis to prospective experiment design for MOF synthesis.

### Required capabilities

1. **Factorial design**
   - full factorial;
   - fractional factorial;
   - main effects and interactions;
   - center points;
   - blocking/randomization guidance.

2. **Screening designs**
   - Plackett-Burman or equivalent validated screening support;
   - alias/confounding documentation.

3. **Response Surface Methodology**
   - CCD;
   - Box-Behnken;
   - quadratic model;
   - lack-of-fit checks where replicated design permits;
   - contour and response-surface visualization.

4. **Power/sample-size planning**
   - two-group;
   - one-way ANOVA;
   - correlation;
   - selected factorial-effect planning where feasible.

5. **Multi-response desirability**
   - define maximize/minimize/target goals;
   - weighted desirability;
   - Pareto-style result summaries;
   - no hidden choice of scientific weights.

6. **Confirmation runs**
   - explicit separation between model-selected optimum and independent confirmation experiments.

### Suggested commands

```text
scistat doe-screen
scistat doe-factorial
scistat rsm-design
scistat rsm-fit
scistat optimize-responses
scistat power
```

### MOF priority factors

Support structured factor metadata for temperature, time, metal/linker ratio, solvent ratio, water, modulator, concentration and activation conditions.

### Required tests

- recover known main and interaction effects from synthetic factorial data;
- detect aliased effects in fractional designs;
- recover known quadratic optimum from synthetic RSM data;
- confirmation-run output is never conflated with training/design data;
- multi-response optimizer changes when user-specified weights change.

### Definition of Done

A user can provide candidate factors/ranges and receive a reproducible design matrix, then fit returned experimental outcomes and obtain statistically documented response surfaces and confirmation recommendations.

---

## v0.4 — Multivariate materials analysis + characterization statistics

### Product objective

Handle high-dimensional scalar properties and validated summaries derived from characterization data.

### Required capabilities

1. PCA with scaling choices and loadings/scores.
2. Hierarchical clustering and basic cluster stability warnings.
3. PLS regression with cross-validation.
4. Correlation matrices with FDR control.
5. Dedicated characterization interfaces:
   - PXRD pattern similarity/feature tables;
   - adsorption-isotherm feature tables;
   - SEM particle summaries with hierarchy metadata.
6. Robust/bootstrap uncertainty for selected metrics.

### Important boundary

Raw characterization extraction (e.g., peak fitting or image segmentation) must be its own validated submodule. Statistical code must not silently invent features from scientific raw data.

### Required tests

- PCA reconstruction/variance checks;
- scaling changes are explicit;
- PLS CV does not leak test folds;
- hierarchy metadata is preserved for SEM-derived features;
- FDR family definition is reported.

---

## v0.5 — Advanced inference + uncertainty

### Product objective

Expand beyond routine Gaussian scalar analysis while retaining auditable decisions.

### Required capabilities

- GLMs: logistic, Poisson, negative binomial;
- robust regression;
- permutation tests;
- bootstrap framework with BCa if validated;
- multiple imputation workflow;
- equivalence/TOST;
- non-inferiority framework;
- censored/detection-limit data strategy where scientifically justified;
- nonlinear regression for selected domain models.

### Required tests

Each model family needs synthetic parameter-recovery tests and adversarial edge cases such as separation, overdispersion, zero inflation, singular fits and unstable bootstrap samples.

---

## v0.6 — MOF kinetics, cycling, adsorption and stability domain pack

### Product objective

Provide domain-specific models after the generic statistical foundation is stable.

### Candidate capabilities

- adsorption kinetic model comparison;
- nonlinear fitting with residual/model diagnostics;
- cycle-retention trajectories;
- degradation/stability models;
- dose/concentration-response style curves when relevant;
- isotherm replicate QC and feature uncertainty;
- model comparison using information criteria plus scientific diagnostics.

### Guardrail

Never choose a kinetic/isotherm model by R² alone.

---

## v0.7 — Quality engineering / scale-up

### Product objective

Support pilot-scale and manufacturing transition.

### Capabilities

- SPC/control charts;
- process capability Cp/Cpk/Pp/Ppk;
- Gage R&R / measurement system analysis;
- lot/batch reproducibility;
- stability monitoring;
- change-point alerts with documented assumptions.

---

## v0.8 — Sequential experimentation + Bayesian optimization

### Product objective

Recommend experiments adaptively when experiments are expensive.

### Capabilities

- Bayesian optimization for continuous/mixed factor spaces;
- constraint handling;
- failed-experiment modeling;
- uncertainty-aware acquisition;
- batch suggestions;
- stopping rules;
- explicit separation of exploration vs exploitation;
- deterministic logging of surrogate/acquisition configuration.

### Guardrails

- failed synthesis remains data;
- no recommendation outside hard safety/chemistry bounds;
- user/domain rules define feasible region;
- recommendations include uncertainty and rationale;
- BO does not replace confirmation runs.

---

## v0.9 — Scientific decision engine

### Product objective

Unify analysis, uncertainty and next-experiment suggestions.

### Capabilities

- analysis-plan object becomes versioned public contract;
- automatic routing among validated modules based on resolved design metadata;
- model comparison/ranking with explicit uncertainty;
- multi-objective decision support;
- experiment-history ledger;
- reproducible report bundle;
- richer MOF domain profile.

### Key restriction

Automation may route only among validated modules; it may not synthesize an untested statistical method.

---

## v1.0 — Production Scientific Experimental Statistics Skill

### Product objective

Stable, auditable, cross-agent scientific statistics system for internal laboratory use.

### Required release properties

- semantically versioned schemas and CLI;
- deterministic test suite with golden outputs;
- cross-platform installation docs;
- dependency lock strategy;
- structured provenance manifest;
- complete method registry with eligibility rules;
- error taxonomy;
- automated report validation checklist;
- domain-pack architecture;
- MOF/materials domain pack marked stable;
- migration docs from all 0.x versions;
- benchmark suite of realistic laboratory scenarios.

### v1.0 benchmark scenarios

At minimum:

1. two independent MOF synthesis conditions;
2. technical BET repeats nested in synthesis batches;
3. SEM particles nested in images/batches;
4. batch-confounded experiment that must be rejected;
5. factorial synthesis screen;
6. RSM optimization with confirmation runs;
7. multi-response BET/yield/purity optimization;
8. failed synthesis retained in sequential optimization;
9. repeated stability/cycling experiment;
10. high-dimensional characterization-property analysis.

### v1.0 Definition of Done

The system is not considered stable because it contains many methods. It is stable when each supported method has a documented eligibility contract, deterministic implementation, failure behavior, tests, and reporting rules, and when the router refuses unsupported designs.
