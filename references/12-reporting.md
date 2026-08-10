# Scientific Reporting Standard

Use cautious evidence language. A report is a chain of five links —
**estimate → uncertainty → evidence → interpretation → limitation** —
and each link must be explicit before the next one is written.

Preferred:

> BET surface area was higher in condition A than condition B by an
> estimated X m²/g (95% CI L to U; Welch t-test, p=P; Hedges g=G).

Avoid:

- "proved";
- "no difference" solely because p>0.05;
- "significant" without the estimate/effect when space permits;
- causal claims from observational correlation;
- "equivalent", "interchangeable", "validated", "generalizable",
  "optimal", "prospectively usable" without the dedicated evidence each
  requires (see [17-claim-calibration.md](17-claim-calibration.md), L5).

## Report chain

1. **Estimate** — point estimate and effect size, in scientific units.
2. **Uncertainty** — confidence interval (and SE where useful); never a bare
   p-value as the only uncertainty summary.
3. **Evidence** — statistic and p-value with method provenance; state the
   p-value convention (e.g. `p < 0.001`, never `p = 0`).
4. **Interpretation** — scientific meaning, calibrated to the Claim Ladder;
   do not outrun what the design supports.
5. **Limitation** — the conditions under which the conclusion would weaken:
   small independent n, unresolved hierarchy, confounding, missingness,
   model diagnostics, conditional scope.

## Required structure

1. Question.
2. Experimental unit and n.
3. Data-quality/replication issues.
4. Method and rationale.
5. Numeric results.
6. Scientific interpretation.
7. Limitations.
8. Next step.

## Internal check before finalizing

For every major result, write the two sentences:

- **What the data support** — the highest rung on the Claim Ladder the
  design and evidence actually earn.
- **What the data do not establish** — what a naive reading might claim but
  the analysis cannot support (causality, equivalence, interchangeability,
  validation, generalization, optimality, absence of an effect, absence of
  variation).

If the second sentence is long, the wording in the first sentence is
probably overclaiming. When a report's interpretation has no limitation,
reread the design. If the experiment has only technical replication,
explicitly state that inferential evidence about synthesis-to-synthesis
variability cannot be established from those measurements alone.

## Next-step vocabulary

Distinguish the kind of follow-up being recommended:

- **replication** — repeat under the same protocol to check stability;
- **confirmation** — an independent test of a specific hypothesis;
- **validation** — testing a derived relationship/equation on independent
  data or external criteria (do not use for exploratory follow-up);
- **optimization** — an explicit design to maximize/minimize a stated
  objective (do not use for "the largest mean so far").

See [17-claim-calibration.md](17-claim-calibration.md) for the Claim Ladder
and risky→preferred wording table.
