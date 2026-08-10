"""Registry consistency: every ISSUE_* constant is emitted (no dead
constants), and every emitted issue-code string is documented in
references/17-issue-code-registry.md.

This test is AST-based and reads the module sources directly, so it
stays in sync with the registry table below.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / "scripts" / "scistat_skill"

# Codes documented in references/17-issue-code-registry.md, per module.
# Values are the emitted strings (constant values where the module uses
# constants; literals where it does not).
REGISTRY: dict[str, set[str]] = {
    "qc": {
        "HIGH_MISSINGNESS", "CONSTANT_COLUMN", "DUPLICATED_ROWS",
        "PSEUDOREPLICATION_RISK", "NO_BATCH_FIELD_DETECTED",
    },
    "hierarchy": {
        "MISSING_OBSERVATION_ID", "DUPLICATE_OBSERVATION_ID",
        "INVALID_LEVEL", "INVALID_HIERARCHY_ORDER", "EXPERIMENT_HAS_PARENT",
        "HIERARCHY_CYCLE", "ORPHAN_OBSERVATION", "EMPTY_HIERARCHY",
        "MEASUREMENT_MAPPED_TO_MULTIPLE_SYNTHESES",
        "UNDETERMINED_OBSERVATION_ROLE", "INDEPENDENCE_ASSUMED_NOT_CONFIRMED",
        "NEEDS_INDEPENDENCE_CONFIRMATION", "TECHNICAL_REPLICATES_NOT_INDEPENDENT",
        "EXPERIMENTAL_UNIT_COLUMN_UNMAPPED",
    },
    "batch_check": {
        "MISSING_FACTOR_COLUMN", "MISSING_NUISANCE_COLUMN",
        "MISSING_FACTOR_OR_NUISANCE_VALUES", "COMPLETE_CONFOUNDING",
        "SINGLE_FACTOR_LEVEL", "SINGLE_NUISANCE_LEVEL_DESIGN",
        "EMPTY_CELLS_IN_DESIGN",
        "FACTOR_LEVEL_IN_SINGLE_NUISANCE", "NUISANCE_WITH_SINGLE_FACTOR_LEVEL",
        "SEVERE_DESIGN_IMBALANCE", "INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT",
        "INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT",
        "EXPERIMENTAL_UNIT_INCOMPATIBLE_WITH_ASSIGNMENT",
        "EXPERIMENTAL_UNIT_COLUMN_NOT_FOUND",
    },
    "mixed": {
        "NON_NUMERIC_RESPONSE", "EMPTY_RESPONSE_COLUMN",
        "MISSING_RESPONSE_VALUES", "INFINITE_RESPONSE_VALUES",
        "MISSING_GROUPING_VALUES", "SINGLE_GROUPING_LEVEL",
        "TOO_FEW_GROUPS_FOR_RANDOM_EFFECTS", "ZERO_VARIANCE_GROUPING_FACTOR",
        "CONSTANT_FIXED_EFFECT_COLUMN", "MISSING_FIXED_EFFECT_COLUMNS",
        "HIGH_PAIRWISE_FIXED_EFFECT_CORRELATION",
        "FIXED_EFFECT_DESIGN_RANK_DEFICIENT",
        "NO_WITHIN_GROUP_VARIATION_FOR_RANDOM_SLOPE",
        "MIXED_MODEL_SINGULAR_RANDOM_EFFECTS",
        "RANDOM_EFFECT_VARIANCE_NEAR_BOUNDARY",
        "RANDOM_EFFECT_CORRELATION_NEAR_BOUNDARY",
        "CONVERGENCE_WARNING", "ALL_OPTIMIZERS_FAILED",
        "EXCLUDED_FAILED_SYNTHESES", "NEEDS_INDEPENDENCE_CONFIRMATION",
        "STATSMODELS_NOT_AVAILABLE", "MODELS_NOT_NESTED",
        "NEGATIVE_LR_STATISTIC", "COMPARISON_MODEL_FIT_FAILED",
        "FORMULA_PAIR_REQUIRED", "FORMULA_CHECK_UNAVAILABLE",
        "FORMULA_RESPONSE_MISMATCH",
        "MISSING_MODEL_COLUMNS", "MISSING_FIXED_EFFECTS_SPEC",
    },
    "repeated": {
        "NEEDS_INDEPENDENCE_CONFIRMATION",
        "TECHNICAL_REPLICATE_AGGREGATION_REQUIRED",
        "TECHNICAL_REPLICATES_AGGREGATED_MEAN",
        "TECHNICAL_REPLICATES_AGGREGATED_MEDIAN",
        "TECHNICAL_REPLICATE_POLICY_REQUIRED_FOR_REPEATED_LMM",
        "SPHERICITY_VIOLATED", "TIME_REPRESENTATION_CONFIRMATION_REQUIRED",
    },
    "reproducibility": {
        "CLASSICAL_ICC_REQUIRES_COMPLETE_BALANCED_DESIGN",
        "UNBALANCED_OR_DUPLICATED_TARGET_RATER_MEASUREMENTS",
        "MISSING_TARGET_RATER_CELLS_DETECTED",
        "UNBALANCED_MEASUREMENTS_PER_TARGET",
        "CV_NOT_INTERPRETABLE_NEAR_ZERO_MEAN",
        "CV_INTERPRETATION_REQUIRES_POSITIVE_RATIO_SCALE",
        "CV_RATIO_SCALE_CONFIRMATION_REQUIRED",
        "SYSTEMATIC_RATER_OR_METHOD_BIAS_SUSPECTED",
        "BLAND_ALTMAN_REPEATED_MEASUREMENTS_REQUIRE_AGGREGATION",
        "BLAND_ALTMAN_REQUIRES_ONE_PAIR_PER_TARGET",
        "ASSOCIATION_NOT_AGREEMENT", "HETEROSCEDASTICITY_SUSPECTED",
        "EXCLUDED_FAILED_SYNTHESIS", "NEEDS_INDEPENDENCE_CONFIRMATION",
        "TECHNICAL_REPLICATES_AGGREGATED_MEAN",
        "TECHNICAL_REPLICATES_AGGREGATED_MEDIAN",
    },
}

# Codes that legitimately appear in more than one module with the same
# meaning (documented in the registry's "Shared codes" section).
SHARED_CODES = {
    "NEEDS_INDEPENDENCE_CONFIRMATION",
    "TECHNICAL_REPLICATES_AGGREGATED_MEAN",
    "TECHNICAL_REPLICATES_AGGREGATED_MEDIAN",
}


def _module_source(module: str) -> str:
    return (SKILL_DIR / f"{module}.py").read_text(encoding="utf-8")


def _constants(src: str) -> dict[str, str]:
    tree = ast.parse(src)
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("ISSUE_"):
                    try:
                        value = ast.literal_eval(node.value)
                    except Exception:
                        continue
                    if isinstance(value, str):
                        out[target.id] = value
    return out


def _literal_emits(src: str) -> set[str]:
    """String literals used directly as issue codes ("code": "X")."""
    tree = ast.parse(src)
    emitted: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys or [], node.values or []):
                if (
                    isinstance(k, ast.Constant) and k.value == "code"
                    and isinstance(v, ast.Constant) and isinstance(v.value, str)
                ):
                    emitted.add(v.value)
    return emitted


def _emitted_codes(src: str) -> set[str]:
    """All codes actually emitted: literals plus used constants."""
    constants = _constants(src)
    emitted = _literal_emits(src)
    for name, value in constants.items():
        if src.count(name) >= 2:  # defined AND used somewhere
            emitted.add(value)
    return emitted


MODULES = [
    "qc", "hierarchy", "batch_check", "mixed", "repeated", "reproducibility",
]


class TestIssueCodeRegistry:
    @pytest.mark.parametrize("module", MODULES)
    def test_no_dead_constants(self, module):
        src = _module_source(module)
        constants = _constants(src)
        dead = [name for name in constants if src.count(name) <= 1]
        assert not dead, (
            f"{module}.py defines issue-code constants that are never emitted "
            f"(fake guardrails): {sorted(dead)}. Delete or emit them."
        )

    @pytest.mark.parametrize("module", MODULES)
    def test_all_emitted_codes_documented(self, module):
        emitted = _emitted_codes(_module_source(module))
        documented = REGISTRY[module]
        undocumented = emitted - documented
        assert not undocumented, (
            f"{module}.py emits issue codes missing from the registry: "
            f"{sorted(undocumented)}. Update references/17-issue-code-registry.md."
        )

    @pytest.mark.parametrize("module", MODULES)
    def test_all_documented_codes_emitted(self, module):
        """Registry must not document codes the module never emits."""
        emitted = _emitted_codes(_module_source(module))
        documented = REGISTRY[module]
        phantom = documented - emitted
        assert not phantom, (
            f"Registry documents {sorted(phantom)} for {module}.py but they "
            f"are never emitted. Remove them from the registry."
        )

    def test_shared_codes_have_identical_meaning(self):
        """Any code appearing in multiple modules must be in SHARED_CODES."""
        seen: dict[str, set[str]] = {}
        for module, codes in REGISTRY.items():
            for code in codes:
                seen.setdefault(code, set()).add(module)
        multi = {code for code, mods in seen.items() if len(mods) > 1}
        assert multi <= SHARED_CODES, (
            f"Codes emitted by multiple modules must be declared shared: "
            f"{sorted(multi - SHARED_CODES)}"
        )
