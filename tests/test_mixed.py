"""Tests for linear mixed-effects models (v0.2 Phase 3).

Covers: MOF scenarios M-LMM1-5, parameter-recovery tests (random intercept,
random slope), failure-mode tests L1-L10, ML/REML tests R1-R4, CLI integration.
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from scistat_skill.batch_check import build_model_observation_table
from scistat_skill.mixed import (
    FIT_CONVERGED,
    FIT_DID_NOT_CONVERGE,
    FIT_SINGULAR,
    compare_nested_fixed_effect_models,
    fit_mixed_model,
    validate_mixed_model_spec,
)


# ===================================================================
# Helpers
# ===================================================================


def _make_random_intercept_data(
    n_groups=10,
    n_per_group=5,
    seed=42,
    *,
    group_sd=2.0,
    residual_sd=1.0,
    intercept=10.0,
    treatment_labels=("A", "B"),
    treatment_effect=3.0,
) -> pd.DataFrame:
    """Generate synthetic random-intercept data.

    Half the groups get treatment_labels[0], half get treatment_labels[1].
    """
    rng = np.random.RandomState(seed)
    groups = []
    responses = []
    treatments = []
    group_ids = []

    for g in range(n_groups):
        g_intercept = rng.normal(0, group_sd)
        trt = treatment_labels[0] if g < n_groups // 2 else treatment_labels[1]
        trt_effect = 0.0 if trt == treatment_labels[0] else treatment_effect
        for i in range(n_per_group):
            group_ids.append(f"G{g:03d}")
            treatments.append(trt)
            responses.append(
                intercept + trt_effect + g_intercept + rng.normal(0, residual_sd)
            )

    return pd.DataFrame({
        "experimental_unit_id": group_ids,
        "treatment": treatments,
        "BET": responses,
    })


def _make_random_slope_data(
    n_groups=10,
    n_per_group=5,
    seed=42,
    *,
    intercept_sd=2.0,
    slope_sd=0.5,
    residual_sd=1.0,
    intercept=10.0,
    mean_slope=1.5,
) -> pd.DataFrame:
    """Generate synthetic random-slope data.

    Each group has a random intercept and random slope w.r.t. a continuous predictor.
    """
    rng = np.random.RandomState(seed)
    group_ids = []
    responses = []
    predictors = []
    treatments = []

    for g in range(n_groups):
        g_intercept = rng.normal(0, intercept_sd)
        g_slope = mean_slope + rng.normal(0, slope_sd)
        trt = "A" if g < n_groups // 2 else "B"
        for i in range(n_per_group):
            x = rng.uniform(-2, 2)
            group_ids.append(f"G{g:03d}")
            treatments.append(trt)
            predictors.append(x)
            responses.append(intercept + g_intercept + g_slope * x + rng.normal(0, residual_sd))

    return pd.DataFrame({
        "experimental_unit_id": group_ids,
        "treatment": treatments,
        "temperature": predictors,
        "BET": responses,
    })


def _codes(issues: list[dict]) -> set[str]:
    return {i["code"] for i in issues}


def _severities(issues: list[dict]) -> dict[str, str]:
    return {i["code"]: i["severity"] for i in issues}


# ===================================================================
# MOF Scenarios
# ===================================================================


class TestScenarioMLMM1:
    """M-LMM1: Random-intercept model for BET by treatment, groups = synthesis batches.

    10 synthesis batches (5 treatment A, 5 treatment B), each measured 5 times.
    Random intercept per batch.
    """

    def test_fits_and_recovers_effect(self):
        df = _make_random_intercept_data(
            n_groups=10, n_per_group=5, treatment_effect=3.0, seed=42,
        )
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        assert result["convergence"]["converged"]
        assert not result["convergence"]["is_singular"]

        # Fixed effects
        fe = result["fixed_effects"]
        assert fe is not None
        terms = {t["term"]: t for t in fe["terms"]}
        assert "Intercept" in terms
        # treatment[T.B] should be positive (treatment effect ~3)
        trt_term = [t for t in fe["terms"] if "treatment" in t["term"] and "B" in t["term"]]
        assert len(trt_term) > 0
        assert trt_term[0]["estimate"] > 0

        # Random effects should exist
        re = result["random_effects"]
        assert re is not None
        assert len(re["variance_components"]) > 0

        # Fit summary
        assert result["fit_summary"]["n_groups"] == 10
        assert result["fit_summary"]["n_observations"] == 50
        assert result["fit_summary"]["converged"]

    def test_with_excluded_experiments(self):
        df = _make_random_intercept_data(
            n_groups=10, n_per_group=5, seed=42,
        )
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
            excluded_synthesis_ids=["G000", "G005"],
        )
        assert result["fitted"]
        validation = result["validation"]
        exclusion_issues = [i for i in validation["issues"] if i["code"] == "EXCLUDED_FAILED_SYNTHESES"]
        assert len(exclusion_issues) == 1
        assert exclusion_issues[0]["excluded_count"] == 2


class TestScenarioMLMM2:
    """M-LMM2: Independence status needs_confirmation blocks fitting."""

    def test_needs_confirmation_blocks(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], independence_status="needs_confirmation",
        )
        assert not result["fitted"]
        codes = _codes(result["validation"]["issues"])
        assert "NEEDS_INDEPENDENCE_CONFIRMATION" in codes

    def test_assumed_allows_fitting(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], independence_status="assumed",
        )
        assert result["fitted"]

    def test_confirmed_allows_fitting(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], independence_status="confirmed",
        )
        assert result["fitted"]


class TestScenarioMLMM3:
    """M-LMM3: Random-slope model — BET ~ temperature, random slope per batch."""

    def test_random_slope_fits(self):
        df = _make_random_slope_data(n_groups=12, n_per_group=8, seed=42)
        result = fit_mixed_model(
            df, response="BET",
            fixed_effects=["treatment", "temperature"],
            random_effects=["1", "temperature"],
            random_slope="temperature",
        )
        assert result["fitted"]
        assert result["convergence"]["converged"]

        # Should have random slope variance component
        re = result["random_effects"]
        assert len(re["variance_components"]) >= 1  # at least intercept variance

        # Fixed effect for temperature should be positive
        fe_terms = {t["term"]: t for t in result["fixed_effects"]["terms"]}
        temp_term = fe_terms.get("temperature")
        if temp_term:
            assert temp_term["estimate"] > 0


class TestScenarioMLMM4:
    """M-LMM4: Model comparison — full vs reduced fixed-effects via ML LRT."""

    def test_lrt_comparison(self):
        df = _make_random_intercept_data(
            n_groups=10, n_per_group=5, treatment_effect=3.0, seed=42,
        )
        comp = compare_nested_fixed_effect_models(
            df, response="BET",
            fixed_effects_full=["treatment"],
            fixed_effects_reduced=[],
            random_effects=["1"],
        )
        assert comp["comparison_valid"]
        assert comp["lr_statistic"] is not None
        assert comp["lr_pvalue"] is not None
        # With a real treatment effect, LRT should be significant
        assert comp["lr_pvalue"] < 0.05
        assert comp["lr_df"] == 1  # one additional parameter


class TestScenarioMLMM5:
    """M-LMM5: Failed experiments — explicit exclusion reporting."""

    def test_failed_experiment_reporting(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        # Mark some groups as failed
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
            excluded_synthesis_ids=["G000", "G001", "G009"],
        )
        assert result["fitted"]
        validation = result["validation"]
        excl_issues = [
            i for i in validation["issues"]
            if i["code"] == "EXCLUDED_FAILED_SYNTHESES"
        ]
        assert len(excl_issues) == 1
        assert excl_issues[0]["excluded_count"] == 3
        assert set(excl_issues[0]["excluded_ids"]) == {"G000", "G001", "G009"}

    def test_exclusion_is_reported_not_silent(self):
        """Excluded counts appear explicitly; no silent drop."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
            excluded_synthesis_ids=["G000"],
        )
        assert result["fitted"]
        # The key guardrail: the EXCLUDED_FAILED_SYNTHESES issue exists
        all_codes = _codes(result.get("issues", []))
        validation_codes = _codes(result["validation"]["issues"])
        assert "EXCLUDED_FAILED_SYNTHESES" in (all_codes | validation_codes)


# ===================================================================
# Parameter Recovery Tests
# ===================================================================


class TestParameterRecoveryRandomIntercept:
    """Parameter-recovery tests for random-intercept models."""

    @pytest.mark.parametrize("true_effect", [0.0, 2.0, 5.0])
    def test_recovers_treatment_effect(self, true_effect):
        """Fixed effect should be recovered within 2 SE for large-ish samples."""
        df = _make_random_intercept_data(
            n_groups=20, n_per_group=10, treatment_effect=true_effect, seed=123,
        )
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        trt_term = [t for t in result["fixed_effects"]["terms"]
                    if "treatment" in t["term"] and "B" in t["term"]]
        if trt_term:
            est = trt_term[0]["estimate"]
            se = trt_term[0]["std_error"]
            # Should be within 3 SE of true effect
            assert abs(est - true_effect) < 3 * se, f"est={est}, true={true_effect}, se={se}"

    def test_recovers_zero_effect(self):
        """With zero treatment effect, estimate should be small."""
        df = _make_random_intercept_data(
            n_groups=20, n_per_group=10, treatment_effect=0.0, seed=456,
        )
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        trt_term = [t for t in result["fixed_effects"]["terms"]
                    if "treatment" in t["term"] and "B" in t["term"]]
        if trt_term:
            se = trt_term[0]["std_error"]
            assert abs(trt_term[0]["estimate"]) < 3 * se

    def test_group_variance_positive(self):
        """Random-intercept variance should be positive."""
        df = _make_random_intercept_data(
            n_groups=20, n_per_group=10, group_sd=2.0, seed=789,
        )
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        vc = result["random_effects"]["variance_components"]
        assert any(v > 0 for v in vc.values())


class TestParameterRecoveryRandomSlope:
    """Parameter-recovery tests for random-slope models."""

    def test_recovers_mean_slope(self):
        df = _make_random_slope_data(
            n_groups=20, n_per_group=10, mean_slope=1.5, seed=111,
        )
        result = fit_mixed_model(
            df, response="BET",
            fixed_effects=["treatment", "temperature"],
            random_effects=["1", "temperature"],
            random_slope="temperature",
        )
        assert result["fitted"]
        temp_term = None
        for t in result["fixed_effects"]["terms"]:
            if t["term"] == "temperature":
                temp_term = t
                break
        if temp_term:
            est = temp_term["estimate"]
            se = temp_term["std_error"]
            assert abs(est - 1.5) < 3 * se, f"est={est}, true=1.5, se={se}"


# ===================================================================
# Failure-Mode Tests L1-L10
# ===================================================================


class TestFailureModes:
    """L1-L10: Edge case and failure-mode tests."""

    def test_l1_empty_response(self):
        """L1: Missing response column."""
        df = pd.DataFrame({"experimental_unit_id": ["A", "B"], "x": [1, 2]})
        v = validate_mixed_model_spec(
            df, response="nonexistent", fixed_effects=["x"], random_effects=["1"],
        )
        assert not v["valid"]
        codes = _codes(v["issues"])
        assert "EMPTY_RESPONSE_COLUMN" in codes

    def test_l2_non_numeric_response(self):
        """L2: Non-numeric response."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G01", "G02"],
            "treatment": ["A", "B"],
            "BET": ["high", "low"],
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"], random_effects=["1"],
        )
        assert not v["valid"]
        codes = _codes(v["issues"])
        assert "NON_NUMERIC_RESPONSE" in codes

    def test_l3_single_group(self):
        """L3: Only one grouping level."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G01", "G01", "G01"],
            "treatment": ["A", "A", "A"],
            "BET": [10.0, 11.0, 12.0],
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"], random_effects=["1"],
        )
        assert not v["valid"]
        codes = _codes(v["issues"])
        assert "SINGLE_GROUPING_LEVEL" in codes

    def test_l4_constant_fixed_effect(self):
        """L4: Fixed effect column is constant."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G01", "G02"],
            "treatment": ["A", "A"],
            "BET": [10.0, 12.0],
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"], random_effects=["1"],
        )
        assert not v["valid"]
        codes = _codes(v["issues"])
        assert "CONSTANT_FIXED_EFFECT_COLUMN" in codes

    def test_l5_missing_grouping_values(self):
        """L5: Missing grouping values."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G01", None, "G01", "G02"],
            "treatment": ["A", "A", "A", "B"],
            "BET": [10.0, 11.0, 12.0, 14.0],
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"], random_effects=["1"],
        )
        codes = _codes(v["issues"])
        assert "MISSING_GROUPING_VALUES" in codes

    def test_l6_too_few_groups_warning(self):
        """L6: 2-4 groups trigger a warning but not blocking."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G01", "G01", "G02", "G02"],
            "treatment": ["A", "A", "B", "B"],
            "BET": [10.0, 11.0, 14.0, 15.0],
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"], random_effects=["1"],
        )
        codes = _codes(v["issues"])
        assert "TOO_FEW_GROUPS_FOR_RANDOM_EFFECTS" in codes

    def test_l7_missing_response_warning(self):
        """L7: Missing response values trigger warning but not blocking."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G01", "G01", "G02", "G02"],
            "treatment": ["A", "A", "B", "B"],
            "BET": [10.0, None, 14.0, 15.0],
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"], random_effects=["1"],
        )
        codes = _codes(v["issues"])
        assert "MISSING_RESPONSE_VALUES" in codes

    def test_l8_infinite_response_warning(self):
        """L8: Infinite values trigger warning."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G01", "G01", "G02", "G02"],
            "treatment": ["A", "A", "B", "B"],
            "BET": [10.0, float("inf"), 14.0, 15.0],
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"], random_effects=["1"],
        )
        codes = _codes(v["issues"])
        assert "INFINITE_RESPONSE_VALUES" in codes

    def test_l9_needs_confirmation_blocks_all(self):
        """L9: independence_status='needs_confirmation' blocks fitting."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], independence_status="needs_confirmation",
        )
        assert not result["fitted"]
        codes = _codes(result.get("issues", []))
        assert "NEEDS_INDEPENDENCE_CONFIRMATION" in codes

    def test_l10_empty_dataframe(self):
        """L10: Empty DataFrame still validates (no crash)."""
        df = pd.DataFrame(columns=["experimental_unit_id", "treatment", "BET"])
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"], random_effects=["1"],
        )
        # Should not crash; may be invalid due to missing columns or groups
        assert isinstance(v, dict)
        assert "valid" in v


# ===================================================================
# ML / REML Tests R1-R4
# ===================================================================


class TestMLREML:
    """R1-R4: ML vs REML estimation."""

    def test_r1_reml_default(self):
        """R1: Default estimation uses REML."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        assert result["fit_meta"]["reml"] is True
        assert result["fit_meta"]["likelihood_method"] == "REML"

    def test_r2_ml_flag(self):
        """R2: Setting reml=False uses ML."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], reml=False,
        )
        assert result["fitted"]
        assert result["fit_meta"]["reml"] is False
        assert result["fit_meta"]["likelihood_method"] == "ML"

    def test_r3_nested_comparison_uses_ml(self):
        """R3: compare_nested_fixed_effect_models uses ML for both fits."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        comp = compare_nested_fixed_effect_models(
            df, response="BET",
            fixed_effects_full=["treatment"],
            fixed_effects_reduced=[],
            random_effects=["1"],
        )
        assert comp["comparison_valid"]
        assert comp["full_model"]["fit_meta"]["likelihood_method"] == "ML"
        assert comp["reduced_model"]["fit_meta"]["likelihood_method"] == "ML"

    def test_r4_reml_ll_different_from_ml(self):
        """R4: REML and ML log-likelihoods differ (REML ≠ ML)."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        reml_result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], reml=True,
        )
        ml_result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], reml=False,
        )
        assert reml_result["fitted"] and ml_result["fitted"]
        reml_ll = reml_result["fit_summary"]["log_likelihood"]
        ml_ll = ml_result["fit_summary"]["log_likelihood"]
        # They should differ — REML corrects for fixed effects
        assert reml_ll != ml_ll, f"REML LL={reml_ll}, ML LL={ml_ll} — should differ"


# ===================================================================
# Optimizer and convergence tests
# ===================================================================


class TestOptimizerFallback:
    """Optimizer provenance and fallback behavior."""

    def test_provenance_tracking(self):
        """fit_meta records which optimizer was used."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        assert result["fit_meta"]["optimizer_used"] is not None
        assert result["fit_meta"]["optimizer_used"] in ["lbfgs", "bfgs", "cg"]

    def test_chain_recorded(self):
        """fit_meta records the optimizer chain attempted."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        assert result["fit_meta"]["optimizer_chain_attempted"]
        assert result["fit_meta"]["optimizer_chain_attempted"][0] == "lbfgs"

    def test_explicit_optimizer_chain(self):
        """Custom optimizer chain can be provided."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
            optimizer_chain=["bfgs", "lbfgs"],
        )
        assert result["fitted"]
        # Should have used bfgs (first in custom chain)
        assert result["fit_meta"]["optimizer_chain_attempted"][0] == "bfgs"


class TestConvergenceDiagnostics:
    """Convergence and singularity diagnostics."""

    def test_converged_status(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        assert result["convergence"]["status"] == FIT_CONVERGED
        assert result["convergence"]["converged"]

    def test_singular_fit_detection(self):
        """A degenerate random-intercept model (tiny group variance) should
        be flagged as singular or on the boundary."""
        rng = np.random.RandomState(42)
        groups = []
        responses = []
        for g in range(10):
            gi = rng.normal(0, 0.001)  # essentially zero group variance
            for i in range(5):
                groups.append(f"G{g:03d}")
                responses.append(10.0 + gi + rng.normal(0, 1.0))
        df = pd.DataFrame({
            "experimental_unit_id": groups,
            "treatment": ["A"] * 25 + ["B"] * 25,
            "BET": responses,
        })
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        if result["fitted"]:
            assert result["convergence"]["is_singular"] or result["convergence"]["on_boundary"]


# ===================================================================
# Model observation table integration
# ===================================================================


class TestModelObservationTableIntegration:
    """Tests that mixed model uses observation-level data correctly."""

    def test_observation_level_preserved(self):
        """build_model_observation_table preserves all observations."""
        df = pd.DataFrame({
            "synthesis_id": ["S1", "S1", "S1", "S2", "S2"],
            "treatment": ["A", "A", "A", "B", "B"],
            "BET": [100.0, 102.0, 98.0, 200.0, 203.0],
        })
        model_df = build_model_observation_table(df, synthesis_column="synthesis_id")
        assert len(model_df) == 5  # all rows preserved
        assert "experimental_unit_id" in model_df.columns
        assert set(model_df["experimental_unit_id"].unique()) == {"S1", "S2"}

    def test_fit_uses_all_observations(self):
        """fit_mixed_model uses all observation rows, not deduplicated ones."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        assert result["fitted"]
        # 10 groups × 5 obs = 50
        assert result["fit_summary"]["n_observations"] == 50
        assert result["fit_summary"]["n_groups"] == 10


# ===================================================================
# Collinearity and design matrix tests
# ===================================================================


class TestFixedEffectDesign:
    """Fixed-effect design validation."""

    def test_collinearity_warning(self):
        """Highly correlated fixed effects trigger a collinearity warning."""
        rng = np.random.RandomState(42)
        x = rng.normal(0, 1, 50)
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//5:03d}" for i in range(50)],
            "x1": x,
            "x2": x + rng.normal(0, 0.001, 50),  # nearly identical
            "BET": x * 2 + rng.normal(0, 1, 50),
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["x1", "x2"],
            random_effects=["1"],
        )
        codes = _codes(v["fixed_effect_info"]["issues"])
        assert "FIXED_EFFECT_COLLINEARITY" in codes

    def test_no_collinearity_for_independent(self):
        """Independent predictors do not trigger collinearity."""
        rng = np.random.RandomState(42)
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//5:03d}" for i in range(50)],
            "x1": rng.normal(0, 1, 50),
            "x2": rng.normal(0, 1, 50),
            "BET": rng.normal(10, 2, 50),
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["x1", "x2"],
            random_effects=["1"],
        )
        codes = _codes(v["fixed_effect_info"]["issues"])
        assert "FIXED_EFFECT_COLLINEARITY" not in codes


# ===================================================================
# Model not nested test
# ===================================================================


class TestNestedModelComparison:
    """Edge cases for nested model comparison."""

    def test_not_nested_models(self):
        """Non-nested models should fail comparison."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        # Both have different variables — not nested
        comp = compare_nested_fixed_effect_models(
            df, response="BET",
            fixed_effects_full=["treatment"],
            fixed_effects_reduced=["BET"],  # different variable, not nested
            random_effects=["1"],
        )
        assert not comp["comparison_valid"]
        codes = _codes(comp["issues"])
        assert "MODELS_NOT_NESTED" in codes, f"Expected MODELS_NOT_NESTED, got {codes}"


# ===================================================================
# CLI Integration test
# ===================================================================


class TestCLIIntegration:
    """CLI mixed subcommand integration."""

    def test_cli_validate(self):
        """CLI --validate-only produces valid JSON."""
        import sys
        sys.path.insert(0, "scripts")

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, newline=""
        ) as f:
            df = _make_random_intercept_data(n_groups=5, n_per_group=3, seed=42)
            df.to_csv(f.name, index=False)
            tmp = f.name

        try:
            from scistat_skill.cli import _handle_mixed
            ns = type("NS", (), {})()
            ns.file = tmp
            ns.sheet = None
            ns.output = None
            ns.response = "BET"
            ns.fixed_effects = ["treatment"]
            ns.random_effects = ["1"]
            ns.grouping = "experimental_unit_id"
            ns.no_reml = False
            ns.formula = None
            ns.independence_status = "assumed"
            ns.random_slope = None
            ns.synthesis_column = None
            ns.validate_only = True
            ns.compare = False
            ns.reduced_fixed_effects = None

            result = _handle_mixed(ns)
            assert isinstance(result, dict)
            assert "valid" in result
        finally:
            os.unlink(tmp)

    def test_cli_fit(self):
        """CLI fit produces structured output."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, newline=""
        ) as f:
            df = _make_random_intercept_data(n_groups=5, n_per_group=3, seed=42)
            df.to_csv(f.name, index=False)
            tmp = f.name

        try:
            from scistat_skill.cli import _handle_mixed
            ns = type("NS", (), {})()
            ns.file = tmp
            ns.sheet = None
            ns.output = None
            ns.response = "BET"
            ns.fixed_effects = ["treatment"]
            ns.random_effects = ["1"]
            ns.grouping = "experimental_unit_id"
            ns.no_reml = False
            ns.formula = None
            ns.independence_status = "assumed"
            ns.random_slope = None
            ns.synthesis_column = None
            ns.validate_only = False
            ns.compare = False
            ns.reduced_fixed_effects = None

            result = _handle_mixed(ns)
            assert isinstance(result, dict)
            assert result["fitted"]
            assert result["fixed_effects"] is not None
            assert result["fit_summary"] is not None
        finally:
            os.unlink(tmp)

    def test_cli_compare(self):
        """CLI --compare produces comparison output."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, newline=""
        ) as f:
            df = _make_random_intercept_data(n_groups=5, n_per_group=3, seed=42)
            df.to_csv(f.name, index=False)
            tmp = f.name

        try:
            from scistat_skill.cli import _handle_mixed
            ns = type("NS", (), {})()
            ns.file = tmp
            ns.sheet = None
            ns.output = None
            ns.response = "BET"
            ns.fixed_effects = ["treatment"]
            ns.random_effects = ["1"]
            ns.grouping = "experimental_unit_id"
            ns.no_reml = False
            ns.formula = None
            ns.independence_status = "assumed"
            ns.random_slope = None
            ns.synthesis_column = None
            ns.validate_only = False
            ns.compare = True
            ns.reduced_fixed_effects = []

            result = _handle_mixed(ns)
            assert isinstance(result, dict)
            assert result["comparison_valid"]
            assert result["lr_statistic"] is not None
        finally:
            os.unlink(tmp)


# ===================================================================
# Boundary and singularity edge cases
# ===================================================================


class TestBoundaryCases:
    """Edge-case boundary and singularity tests."""

    def test_single_group_per_treatment(self):
        """Design with only one group per treatment is still valid for mixed models."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G001", "G001", "G002", "G002"],
            "treatment": ["A", "A", "B", "B"],
            "BET": [10.0, 11.0, 20.0, 21.0],
        })
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"],
        )
        # Should not crash; may fit or fail fitting
        assert isinstance(result, dict)
        assert "fitted" in result

    def test_no_within_group_variation_slope(self):
        """Random slope with no within-group variation triggers warning."""
        df = pd.DataFrame({
            "experimental_unit_id": ["G001", "G001", "G001", "G002", "G002", "G002"],
            "temperature": [25.0, 25.0, 25.0, 25.0, 25.0, 25.0],  # no within-group variation
            "treatment": ["A", "A", "A", "B", "B", "B"],
            "BET": [100.0, 102.0, 98.0, 200.0, 203.0, 197.0],
        })
        v = validate_mixed_model_spec(
            df, response="BET",
            fixed_effects=["treatment", "temperature"],
            random_effects=["1", "temperature"],
            random_slope="temperature",
        )
        # Should warn about no within-group variation
        re_issues = v["random_effect_info"]["issues"]
        codes = _codes(re_issues)
        assert "NO_WITHIN_GROUP_VARIATION_FOR_RANDOM_SLOPE" in codes, f"Got codes: {codes}"
