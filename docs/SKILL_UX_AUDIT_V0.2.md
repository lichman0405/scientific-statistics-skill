# SKILL.md UX Audit — v0.2.0 (post-polish)

Audit of `SKILL.md` as the Agent-facing entry point. This document
evaluates the current state after the v0.2 productization cleanup
(phase-development narrative removed) and records recommendations for
future passes. No statistical behavior changed as part of this audit.

Current shape: **547 lines, 20 fenced code blocks**, ~13 reference
documents linked on demand.

## Evaluation

### Triggering — GOOD

The frontmatter `description` lists concrete triggers (CSV/Excel/JSON
input, "which test", "do groups differ", correlation/regression,
mixed-effects, repeated measures, ICC/CV/Bland–Altman) and explicit
non-triggers (kinetic/PXRD/BET-isotherm/DOE/RSM/Bayesian/image analysis).
An agent should match on the first read.

### First-use clarity — GOOD

The skill opens with the one-line purpose ("statistical copilot … the
primary goal is not maximum method coverage; it is to prevent common
invalid analyses"), ten non-negotiable principles, and a bounded scope
list (supported + explicitly outside). A first-time agent can determine
*whether* this skill applies within ~30 lines.

### Progressive disclosure — GOOD, with one recommendation

Deep statistical detail is already pushed to `references/`: formulas,
sphericity derivations, golden-validation provenance, MOF rules,
issue-code semantics, and the safety-guardrail catalogue live outside
the main path. The main path keeps routing-critical output fields
(e.g. `confounding_classification`, `experimental_unit_count`) inline —
appropriate, because the agent must act on those fields.

**Recommendation (deferred)**: Steps 9–11 carry per-option CLI variants
(`--no-reml`, `--confidence-level`, `--occasion-representation`, …) in
long code blocks. These are reference material; a future pass may reduce
each step to one canonical invocation and link
`docs/PUBLIC_API_V0.2.md` for options. Not blocking — the current
blocks are accurate and short enough to skim.

### Routing — GOOD

Routing is deterministic and tool-backed:

- Step 2/2b: hierarchy + batch-check before inference;
- Step 3: question-type mapping (basic inference);
- Step 10: `repeated … --method recommend`;
- Step 11: `reproducibility … --method recommend`;
- decision engines return reasoning codes so the agent can explain
  *why* a route was chosen.

### Tool invocation — GOOD

Every step names the concrete CLI command with a file argument; no
abstract "call the library" instructions. The runtime returns strict
JSON with `fit_status`/`issues`, which the agent is told to read before
interpreting.

### Stop/block behavior — GOOD

Blocking rules are stated as hard rules in the main path:

- `COMPLETE_TREATMENT_BATCH_CONFOUNDING` blocks treatment-effect claims;
- independence `needs_confirmation` blocks mixed/repeated/reproducibility fitting;
- technical replicates without explicit aggregation block paired/RM-ANOVA/LMM/Bland–Altman;
- duplicate target × rater cells block classical ICC (no silent averaging);
- "Never fabricate numeric output if scripts cannot run" — report failure, provide the analysis plan.

### Agent/runtime responsibility separation — GOOD

Explicitly stated in the skill ("The Agent interprets experimental
structure and scientific intent. Python performs deterministic,
validated statistical calculations.") and mirrored in the README and
all four adapters. The runtime never auto-selects ICC variants, never
auto-classifies reliability, and never auto-decides categorical vs
continuous time.

### Portability — GOOD

No platform-specific instructions inside SKILL.md; installation lives
in `adapters/` (Claude Code, Codex, WorkBuddy/CodeBuddy, generic) and
the README. The skill only requires: read `SKILL.md`, resolve relative
files, execute Python locally.

## What the productization pass removed

- "v0.1 question types" / "In v0.1" / "Hard MOF rules in v0.1" wording;
- "(v0.2 Phase 3/4/5)" markers from step headers and completion checks;
- the stale "Explicitly outside Phase 3" list that still named
  repeated-measures ANOVA, ICC, and Bland–Altman as outside (all three
  are implemented in v0.2) — merged into one accurate
  "Explicitly outside scope" list;
- the leftover "v0.2 Phase 5 additions" section (its capability content
  is covered by Step 11).

Development-phase history remains in `CHANGELOG.md` and the docs, where
it belongs.

## Verdict

SKILL.md now functions as a router + invariant contract; statistical
depth lives in `references/`. No further structural change is required
for v0.2.0. The deferred recommendation (option-level CLI variants in
Steps 9–11) should be revisited before v0.3.
