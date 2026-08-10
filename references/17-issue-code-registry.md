# Issue-Code Registry — v0.2.0

Every machine-readable issue/warning/blocking code emitted by the
public modules, verified against the current source on branch
`release/v0.2.0`. A registry-consistency test
(`tests/test_issue_code_registry.py`) enforces that every
`ISSUE_*` constant is actually emitted and that every emitted code is
documented here.

Severity vocabulary (audited during release hardening — the complete
set of severity strings emitted anywhere in the codebase; no accidental
variants such as "WARN", "Warning", "severe", or "critical-review"
outside the legacy module set were found):

- `blocking` — inference must not proceed (v0.2 canonical; mixed/repeated/batch_check)
- `error` — hierarchy/validation error (v0.1 legacy; treated as blocking)
- `warning` — proceed with caution (all layers)
- `info` — provenance / informational (mixed, reproducibility)
- `critical` — batch-check strong warning (v0.2; batch_check only)
- `review` — needs human review (v0.1 legacy; qc/hierarchy/batch_check)
- `critical-review` — legacy equivalent of a hard review flag (v0.1 legacy; qc/hierarchy)

v0.1 compatibility exception: `qc.py` and `hierarchy.py` retain the
legacy `review` / `critical-review` severities (and `error`); these are
documented exceptions, not accidental variants.

"Blocks inference" means the consuming analysis function refuses to fit
or returns `fit_status` != `fitted` when the code is present.

---

## qc — `qc.py` (v0.1; severities are v0.1 legacy)

| code | severity | trigger | blocks inference | meaning |
|---|---|---|---|---|
| `HIGH_MISSINGNESS` | warning | column ≥20% missing | no | high missingness |
| `CONSTANT_COLUMN` | warning | column constant or all missing | no | no usable variation |
| `DUPLICATED_ROWS` | warning | fully duplicated rows | no | record duplication |
| `PSEUDOREPLICATION_RISK` | critical-review | multiple rows per suspected experimental unit | no (but must be resolved) | rows may not be independent |
| `NO_BATCH_FIELD_DETECTED` | review | no batch-like column found | no | batch confounding cannot be checked |

## hierarchy — `hierarchy.py`

| code | severity | trigger | blocks inference | meaning |
|---|---|---|---|---|
| `MISSING_OBSERVATION_ID` | error | observation without id | yes | id required |
| `DUPLICATE_OBSERVATION_ID` | error | duplicate ids | yes | ids must be unique |
| `INVALID_LEVEL` | error | unknown level name | yes | level not in vocabulary |
| `INVALID_HIERARCHY_ORDER` | error | parent level > child level | yes | hierarchy order violated |
| `EXPERIMENT_HAS_PARENT` | error | experiment with parent | yes | experiment is the root |
| `HIERARCHY_CYCLE` | error | cycle in parent links | yes | not a tree |
| `ORPHAN_OBSERVATION` | error/warning | observation with missing parent | yes (error) / no (warning) | parent absent |
| `EMPTY_HIERARCHY` | error | no observations | yes | nothing to validate |
| `MEASUREMENT_MAPPED_TO_MULTIPLE_SYNTHESES` | error | measurement under >1 synthesis | yes | ambiguous nesting |
| `UNDETERMINED_OBSERVATION_ROLE` | warning | role cannot be inferred | no | explicit role needed for inference |
| `INDEPENDENCE_ASSUMED_NOT_CONFIRMED` | review | independence not confirmed | no | scientific confirmation required |
| `NEEDS_INDEPENDENCE_CONFIRMATION` | warning | independence unknown | no | confirmation gate |
| `TECHNICAL_REPLICATES_NOT_INDEPENDENT` | critical-review | technical replicates under one synthesis | no (but must be respected) | replicates ≠ independent syntheses |
| `EXPERIMENTAL_UNIT_COLUMN_UNMAPPED` | review | explicit EU column maps to no hierarchy level | no | override ignored; default heuristic applied |

## batch_check — `batch_check.py`

| code | severity | trigger | blocks inference | meaning |
|---|---|---|---|---|
| `MISSING_FACTOR_COLUMN` | error | factor column absent | yes | cannot diagnose |
| `MISSING_NUISANCE_COLUMN` | error | nuisance column absent | yes | cannot diagnose |
| `MISSING_FACTOR_OR_NUISANCE_VALUES` | warning | no complete rows | no | nothing to cross-tabulate |
| `COMPLETE_CONFOUNDING` | blocking | factor == nuisance one-to-one | yes | causal treatment effect unidentifiable |
| `SINGLE_FACTOR_LEVEL` | review | factor has one level | no | no comparison possible |
| `SINGLE_NUISANCE_LEVEL_DESIGN` | warning | nuisance has one level | no | batch variation unassessable (emitted when the design is classified `SINGLE_BATCH_DESIGN`) |
| `EMPTY_CELLS_IN_DESIGN` | warning | empty factor × nuisance cells | no | partial design |
| `FACTOR_LEVEL_IN_SINGLE_NUISANCE` | critical | a factor level appears in exactly one nuisance level | no (strong) | near-aliasing |
| `NUISANCE_WITH_SINGLE_FACTOR_LEVEL` | critical | a nuisance level holds one factor level | no (strong) | near-aliasing |
| `SEVERE_DESIGN_IMBALANCE` | warning | highly unbalanced cell counts | no | imbalance to report |
| `INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT` | blocking | factor varies within a unit | yes | unit-level assignment violated |
| `INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT` | blocking | nuisance varies within a unit | yes | unit-level assignment violated |
| `EXPERIMENTAL_UNIT_INCOMPATIBLE_WITH_ASSIGNMENT` | blocking | blocking consistency issue present | yes | diagnostics stopped; no cross-tab / classification (v0.2 regression hardening) |
| `EXPERIMENTAL_UNIT_COLUMN_NOT_FOUND` | blocking | explicit EU column missing from data | yes | no fallback to synthesis / row pseudo-units |

> Note: the emitted issue code is the short form `COMPLETE_CONFOUNDING`
> while the classification value is `COMPLETE_TREATMENT_BATCH_CONFOUNDING`.
> Both are documented; the short code is the stable machine-readable
> issue identifier.

## mixed — `mixed.py`

| code | severity | trigger | blocks inference | meaning |
|---|---|---|---|---|
| `NON_NUMERIC_RESPONSE` (`ISSUE_NON_NUMERIC_RESPONSE`) | blocking | response not numeric | yes | model requires numeric outcome |
| `EMPTY_RESPONSE_COLUMN` | blocking | response all missing/empty | yes | nothing to fit |
| `MISSING_RESPONSE_VALUES` | warning | some missing response | no | listwise drop in model data |
| `INFINITE_RESPONSE_VALUES` | warning | infinite response values | no | numerical hazards |
| `MISSING_GROUPING_VALUES` | warning | grouping has NaN | no | rows excluded |
| `SINGLE_GROUPING_LEVEL` | blocking | grouping has one level | yes | no between-group variance |
| `TOO_FEW_GROUPS_FOR_RANDOM_EFFECTS` | warning | small group count | no | variance components unstable |
| `ZERO_VARIANCE_GROUPING_FACTOR` | blocking/warning | zero variance within groups | conditional | no random variance |
| `CONSTANT_FIXED_EFFECT_COLUMN` | blocking | fixed effect constant | yes | predictor unestimable |
| `MISSING_FIXED_EFFECT_COLUMNS` | blocking | fixed-effect column absent | yes | term cannot be built |
| `HIGH_PAIRWISE_FIXED_EFFECT_CORRELATION` | warning | |r| > 0.95 among numeric predictors | no | collinearity heuristic |
| `FIXED_EFFECT_DESIGN_RANK_DEFICIENT` | blocking | rank-deficient design matrix | yes | unidentifiable coefficients |
| `NO_WITHIN_GROUP_VARIATION_FOR_RANDOM_SLOPE` | warning | slope column constant within groups | no | slope not estimable per group |
| `MIXED_MODEL_SINGULAR_RANDOM_EFFECTS` | warning | singular covariance | no | boundary/perfect correlation |
| `RANDOM_EFFECT_VARIANCE_NEAR_BOUNDARY` | warning | variance near zero boundary | no | boundary fit |
| `RANDOM_EFFECT_CORRELATION_NEAR_BOUNDARY` | warning | correlation near ±1 | no | boundary fit |
| `CONVERGENCE_WARNING` | error | optimizer failed to converge | yes | results unreliable |
| `ALL_OPTIMIZERS_FAILED` | error | every optimizer failed | yes | no fit |
| `OPTIMIZER_FALLBACK_OCCURRED` | — | — | — | **removed in hardening**: constant was never emitted (fake guardrail) |
| `EXCLUDED_FAILED_SYNTHESES` | info | `excluded_synthesis_ids` provided | no | exclusions reported, not silent |
| `NEEDS_INDEPENDENCE_CONFIRMATION` | blocking | independence unconfirmed | yes | independence gate |
| `STATSMODELS_NOT_AVAILABLE` | error | statsmodels missing | yes | environment issue |
| `MODELS_NOT_NESTED` | error | reduced model not nested | yes | LRT invalid |
| `FORMULA_PAIR_REQUIRED` | error | only one of formula_full/formula_reduced given | yes | both formulas required |
| `FORMULA_CHECK_UNAVAILABLE` | error | formula expansion fails (missing columns etc.) | yes | cannot verify nesting |
| `FORMULA_RESPONSE_MISMATCH` | blocking | formula LHS ≠ response argument | yes | fit/comparison would use a different response |
| `MISSING_MODEL_COLUMNS` | blocking | required model columns absent (formula comparison) | yes | structured block before dropna, no KeyError |
| `MISSING_FIXED_EFFECTS_SPEC` | blocking | full/reduced fixed-effects list None (list-based compare) | yes | structured block, no TypeError |
| `NEGATIVE_LR_STATISTIC` | warning | negative LR statistic | no | numerical anomaly |
| `COMPARISON_MODEL_FIT_FAILED` | error | nested fit failed | yes | comparison unavailable |

## repeated — `repeated.py`

| code | severity | trigger | blocks inference | meaning |
|---|---|---|---|---|
| `NEEDS_INDEPENDENCE_CONFIRMATION` | blocking | independence unconfirmed | yes | independence gate |
| `TECHNICAL_REPLICATE_AGGREGATION_REQUIRED` | blocking | >1 measurement per (unit, occasion) | yes | aggregate explicitly |
| `TECHNICAL_REPLICATES_AGGREGATED_MEAN` | info | mean aggregation applied | no | provenance |
| `TECHNICAL_REPLICATES_AGGREGATED_MEDIAN` | info | median aggregation applied | no | provenance |
| `TECHNICAL_REPLICATE_POLICY_REQUIRED_FOR_REPEATED_LMM` | blocking | replicates present in repeated LMM | yes | aggregation or hierarchy model required |
| `SPHERICITY_VIOLATED` | warning | Mauchly p < 0.05 | no | use corrected p |
| `TIME_REPRESENTATION_CONFIRMATION_REQUIRED` | blocking | categorical/continuous time ambiguous | yes | scientific choice required |

> Removed in hardening (were never emitted — fake guardrails):
> `MISSING_REPEATED_OCCASIONS`, `DUPLICATED_UNIT_OCCASION_RECORDS`,
> `UNBALANCED_REPEATED_DESIGN`, `NO_COMPLETE_CASE_UNITS`,
> `PER_TIMEPOINT_TTESTS_BLOCKED`.

## reproducibility — `reproducibility.py`

| code | severity | trigger | blocks inference | meaning |
|---|---|---|---|---|
| `CLASSICAL_ICC_REQUIRES_COMPLETE_BALANCED_DESIGN` | blocking | incomplete/unbalanced target × rater | yes | ANOVA ICC needs balance |
| `UNBALANCED_OR_DUPLICATED_TARGET_RATER_MEASUREMENTS` | blocking | >1 raw measurement per cell | yes | no silent aggregation |
| `MISSING_TARGET_RATER_CELLS_DETECTED` | warning | empty target × rater cells | no (inspection) | completeness check |
| `UNBALANCED_MEASUREMENTS_PER_TARGET` | warning | units differ in measurement count | no (inspection) | balance check |
| `CV_NOT_INTERPRETABLE_NEAR_ZERO_MEAN` | blocking | mean ≈ 0 | yes | CV undefined |
| `CV_INTERPRETATION_REQUIRES_POSITIVE_RATIO_SCALE` | blocking | mean ≤ 0 | yes | ratio scale required |
| `CV_RATIO_SCALE_CONFIRMATION_REQUIRED` | warning | scale_type not confirmed ratio | no | scientific confirmation |
| `SYSTEMATIC_RATER_OR_METHOD_BIAS_SUSPECTED` | warning | rater means differ >5% | no | report agreement vs consistency |
| `BLAND_ALTMAN_REPEATED_MEASUREMENTS_REQUIRE_AGGREGATION` | blocking | >1 pair per target | yes | aggregate explicitly |
| `BLAND_ALTMAN_REQUIRES_ONE_PAIR_PER_TARGET` | warning | unpaired targets excluded | no | paired subset reported |
| `ASSOCIATION_NOT_AGREEMENT` | warning | |Pearson r| > 0.9 | no | correlation ≠ agreement |
| `HETEROSCEDASTICITY_SUSPECTED` | warning | Spearman(mean, |diff|) > 0.3 | no | LoA may vary across range |
| `EXCLUDED_FAILED_SYNTHESIS` | info | non-success status rows excluded | no | failed syntheses reported |
| `NEEDS_INDEPENDENCE_CONFIRMATION` | blocking | independence unconfirmed | yes | independence gate |
| `TECHNICAL_REPLICATES_AGGREGATED_MEAN` | info | mean aggregation applied | no | provenance |
| `TECHNICAL_REPLICATES_AGGREGATED_MEDIAN` | info | median aggregation applied | no | provenance |

> Related-but-distinct: mixed emits `EXCLUDED_FAILED_SYNTHESES` (plural,
> explicit `excluded_synthesis_ids` mechanism) and reproducibility
> emits `EXCLUDED_FAILED_SYNTHESIS` (singular, status-column
> classification). The near-duplicate spelling is documented here;
> semantics differ (explicit ID list vs status-classified rows).

## Shared codes

- `NEEDS_INDEPENDENCE_CONFIRMATION` — emitted by mixed, repeated, and
  reproducibility with identical meaning (independence gate).
- `TECHNICAL_REPLICATES_AGGREGATED_MEAN` / `TECHNICAL_REPLICATES_AGGREGATED_MEDIAN`
  — emitted by repeated and reproducibility with identical meaning
  (aggregation provenance).

> Classification values (e.g. batch-check's `SINGLE_BATCH_DESIGN`,
> `COMPLETE_TREATMENT_BATCH_CONFOUNDING`) are NOT issue codes; they are
> `confounding_classification` values. The machine-readable issue
> identifiers are the codes listed above.

---

## Registry consistency test

`tests/test_issue_code_registry.py` asserts, per module:

1. every `ISSUE_*` constant is referenced at least twice in its module
   (i.e., defined **and** emitted — no dead constants);
2. every issue-code string emitted by the module (as a literal or via
   a constant) is listed in this registry table for that module;
3. no code string is documented under two different modules with
   different meanings (shared codes must have identical meanings).
