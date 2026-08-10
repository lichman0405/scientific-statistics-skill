# Claim Calibration

Statistical evidence must constrain the strength of the scientific claim.
An observed pattern is never, by itself, a proved mechanism, a causal
effect, an equivalence, a validation, or an optimality result.

**Core duty**: before finalizing any report, walk each major result up the
Claim Ladder and stop at the highest rung the design and evidence actually
support. When in doubt, state the lower rung and say what would be needed
to climb higher.

## Claim Ladder

| Level | Name | Example | Requires |
|---|---|---|---|
| **L1** | Descriptive | "In the observed data, condition A had a higher mean response." | Nothing beyond the data actually seen |
| **L2** | Inferential difference / association | "The data support a positive difference under the fitted analysis." | Fitted model, estimate + uncertainty, valid experimental units |
| **L3** | Adjusted / conditional inference | "After adjustment for the modeled batch strata, the estimated treatment contrast was X." | Explicit adjustment set, estimand, conditional population, aliasing check |
| **L4** | Causal interpretation | "Treatment caused an increase." | Design supports causal identification: experimental-unit independence, documented treatment assignment/design provenance, identifiable target contrast, and no unresolved confounding that prevents attribution. Complete treatment–batch confounding blocks causal treatment claims. Partial confounding / imbalance does not automatically block identifiability, but requires sufficient overlap, appropriate adjustment, and explicit limitation of attribution |
| **L5** | Strong validation / decision claims | "equivalent", "interchangeable", "validated", "generalizable", "optimal", "prospectively usable" | Dedicated evidence: predefined margins, external/independent validation, domain acceptance criteria, optimization design |

Rules of thumb:

- Each level must be *earned*; the analysis does not reach a level merely by
  producing numbers that look like it.
- A more complex model does not manufacture causal identification (L4) —
  identification comes from design and provenance.
- L5 words (`equivalent`, `interchangeable`, `validated`, `generalizable`,
  `optimal`, `prospectively usable`) are load-bearing. Never emit them from a
  routine result: `p > 0.05`, `r ≈ 1`, `R² ≈ 1`, low training RMSE, or high
  ICC consistency each support at most L2/L3 statements on their own.
- "The model says so" is not a level. "The design says so" is.

## Hard rules

### A. Non-significance is not equivalence

```
p > 0.05  ≠  no difference  ≠  same  ≠  equivalent  ≠  no effect
```

Preferred: *"The available data do not provide sufficient evidence of a
difference."* Equivalence / non-inferiority requires a predefined margin and
an appropriate method/design. If the current runtime does not support it,
state that as a scope limitation rather than smuggling in an equivalence
conclusion from a failed significance test.

### B. Never report p = 0

For ordinary continuous inferential statistics, do not report `p = 0` or
`p ≈ 0`. Use `p < 0.001` (or reliable scientific notation such as
`p = 3.1 × 10⁻⁶` when the engine provides it).

### C. Statistical outlier ≠ measurement error

An extreme observation, influential observation, or statistical outlier flag
is **not** evidence of measurement error, bad data, contamination, a wrong
record, or a failed measurement. Judging the latter requires external
provenance / QC evidence.

**Hard sentence: Statistical extremeness is not evidence of measurement
error.**

The converse is equally prohibited: a structured time/group pattern in the
extreme observations does not prove they are "real variation rather than
measurement error". Without external QC or provenance, the analysis cannot
establish whether measurement error is absent. Preferred:

> "The observations form a structured time/group pattern and therefore
> should not be deleted solely by an outlier rule. Without external QC or
> provenance, the analysis cannot establish whether measurement error is
> absent."

Default behavior for statistical anomalies:

1. **flag** the observation;
2. **provenance review** — what is the record's history and status;
3. **sensitivity analysis** — with and without, pre-justified;
4. **retain** unless exclusion is externally or pre-specified.

### D. Failed experiment ≠ ordinary missing value

Failed synthesis, no product, wrong phase, and similar outcomes are not
ordinary NA. When a continuous outcome can only be analyzed on successful
samples, describe conclusions as **conditional on successful / measurable
outcomes** — failed experiments still belong to the experimental universe.
If treatment plausibly affects success probability, a conditional estimate
on successes must not be promoted to an unconditional treatment effect.

### E. Baseline similarity ≠ proof of randomization

`baseline p > 0.05` does not establish that randomization succeeded.
Preferred: *"No substantial baseline imbalance in this response was
observed."* Only call the design "randomized" when real experimental
provenance establishes randomization.

Combined evidence is still not enough on its own: `baseline p > 0.05` +
balanced group sizes + treatment represented within batches do not
together reach a causal (L4) claim. If assignment/randomization provenance
is not recorded, the default claim level is adjusted/conditional (L3), with
the attribution limitation stated.

### F. Singular random-effects model ≠ absence of biological variation

A singular random slope / covariance structure supports only: *"The
available data do not stably support estimation of this random-effects
structure."* It does **not** support "there is no slope heterogeneity", "all
specimens behave identically", or "the random effect does not exist".
Model simplification is an identifiability / numerical decision, not proof
that the true variation is zero.

### G. Mixed-model asymptotic inference

MixedLM fixed-effect inference uses the asymptotic normal (z)
approximation. With few independent experimental units:

- always report the true independent-unit count alongside z/p;
- a very large |z| does not justify "certain", "definitive", or "virtually
  proven";
- consider experimental-unit-level sensitivity analysis where appropriate.

This does not invalidate MixedLM itself — it constrains the wording.

### H. Linear approximation ≠ proof of linear mechanism

With a linear slope, prefer *"approximately linear over the observed
range"* or *"the fitted slope provides an average linear summary over the
observed range"*. Do not claim "the process is linear" or "a linear physical
law has been established" from few time/dose points unless diagnostics and
model comparison genuinely support it.

### I. Confounded coefficient ≠ pure nuisance-factor effect

When batch / operator / instrument factors are aliased or confounded, a
model-produced stratum coefficient must not be read as the pure causal
effect of one nuisance factor. Preferred: *"Stratum X differed from the
reference stratum by an estimated Y under this parameterization."* — with the
attribution limitation stated. This keeps the existing rule intact: complete
treatment–batch confounding blocks treatment-effect identification; a
complex model cannot rescue complete confounding. A PARTIAL classification
is a caution/adjustment condition, not an automatic declaration that the
target contrast is unidentifiable — follow the batch-check identifiability
result and the actual overlap/design structure.

### J. Correlation / consistency ≠ agreement

- High Pearson/Spearman ≠ numerical agreement ≠ interchangeability.
- High ICC(C) ≠ absolute agreement.
- For an agreement question, prefer agreement-specific quantities
  (Bland–Altman bias and LoA with CIs).

### K. Practical interchangeability requires an acceptance criterion

Bland–Altman may report bias, LoA, CIs, and a heteroscedasticity warning.
But the statistics alone do not define what error is experimentally
acceptable. Two-layer wording:

- **No predefined acceptable-difference limits** — default to: *"Without a
  predefined acceptable-difference criterion, practical interchangeability
  cannot be established from the statistical agreement analysis alone."*
  A missing acceptance threshold is not itself evidence that the
  instruments disagree.
- **Observed bias / LoA clearly indicate disagreement** — only then may the
  report add: *"The current data do not support direct interchangeability."*
  Practical acceptability still depends on domain tolerance.

### L. In-sample calibration ≠ validated calibration

Fitting a calibration equation and computing R²/RMSE on the **same** paired
samples yields a:

- derived relationship;
- exploratory calibration;
- in-sample fit.

Not a: validated calibration, validated conversion formula, or something
ready for prospective use — unless independent or properly external
validation was performed. Additionally, when both measurement methods carry
measurement error, ordinary OLS must not be described without qualification
as a formal method-transfer calibration. (Deming and Passing–Bablok are
outside current scope; record the boundary only.)

### M. Best / optimal requires an explicit decision objective

Largest mean or smallest p-value does not equal best or optimal.
Experimental decisions may weigh magnitude, uncertainty, reproducibility,
failure rate, yield, variance, cost, and feasibility. If the analysis is
screening, say *"preferred next-step candidate under the stated criteria"*,
not *"mathematically optimal dose"* — unless a genuine optimization design
was completed.

### N. Simpson's paradox terminology

Do not label every aggregation bias / partial confounding "Simpson's
paradox". Reserve the term for a genuine reversal / qualitative reversal
between pooled and stratified relationships. If imbalance merely inflates a
magnitude, use "aggregation bias", "composition effect", "partial
confounding", or "pooled estimate inflated by imbalance".

### O. Observed structure ≠ undocumented experimental provenance

Do not infer "matched design", "randomized design", "intentional blocking",
or "successful calibration protocol" from a CSV alone. Distinguish observed
data structure from experimental design intent / provenance — the latter
must come from metadata or the user.

### P. Invalid experimental unit stops downstream design claims

When the proposed experimental unit is incompatible with the factor/
nuisance assignment (factor or nuisance varies within the declared unit),
do not continue confounding classification from a deduplicated
representative row — that fabrication lets row order decide the result.
Batch-check returns `diagnostic_evaluable: false` with a null
confounding classification. The scientific response is to resolve the
experimental-unit definition first; a finer unit (sample/specimen) may be
appropriate, but only scientific design judgment decides that — Python
never auto-promotes a column to the experimental unit.

## Risky → Preferred wording

| Risky | Preferred |
|---|---|
| no difference (from p > 0.05) | insufficient evidence of a difference |
| proved | supports / is consistent with |
| p ≈ 0 | p < threshold / scientific notation |
| measurement error (from an outlier flag) | extreme/influential observation requiring provenance review |
| randomization was good | no substantial baseline imbalance was observed |
| no random-slope variation | random-slope structure was not stably estimable |
| factor X caused Y | stratum/adjusted association, attribution limited by confounding |
| validated calibration | exploratory/derived calibration relationship |
| interchangeable | agreement must be judged against acceptable limits |
| optimal | preferred next-step candidate under stated criteria |
| perfectly linear | approximately linear over the observed range |

## Reporting checkpoint

Before any result is written into a report, ask:

1. Which ladder level does this claim actually occupy, and is that level
   earned by design and evidence (not just by the model)?
2. Would a reader be able to tell what the data support vs what they do not
   establish?
3. Does the wording survive a hostile reading — e.g., is "no difference"
   really supported, or only "no evidence of a difference"?
4. Are the conditional scope (successful outcomes, adjusted estimand,
   observed range) stated wherever the claim depends on it?

See [12-reporting.md](12-reporting.md) for the report structure and
[16-reproducibility-agreement.md](16-reproducibility-agreement.md) for
agreement-specific wording.
