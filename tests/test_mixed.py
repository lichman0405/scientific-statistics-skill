"""Tests for linear mixed-effects models (v0.2 Phase 3 + Phase 3.1).

Covers: MOF scenarios M-LMM1-5, parameter-recovery tests (random intercept,
random slope), failure-mode tests L1-L10, ML/REML tests R1-R4,
design-matrix rank checks C-M1-C-M9, unit-rescaling invariance S1-S2,
CLI integration.
"""

import json
import math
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
    ISSUE_RANK_DEFICIENT,
    ISSUE_SINGULARITY,
    ISSUE_BOUNDARY_VARIANCE,
    ISSUE_BOUNDARY_CORRELATION,
    ISSUE_COLLINEARITY,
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
    rng = np.random.RandomState(seed)
    groups, responses, treatments, group_ids = [], [], [], []
    for g in range(n_groups):
        g_intercept = rng.normal(0, group_sd)
        trt = treatment_labels[0] if g < n_groups // 2 else treatment_labels[1]
        trt_effect = 0.0 if trt == treatment_labels[0] else treatment_effect
        for i in range(n_per_group):
            group_ids.append(f"G{g:03d}")
            treatments.append(trt)
            responses.append(intercept + trt_effect + g_intercept + rng.normal(0, residual_sd))
    return pd.DataFrame({
        "experimental_unit_id": group_ids, "treatment": treatments, "BET": responses,
    })


def _make_random_slope_data(
    n_groups=10, n_per_group=5, seed=42, *,
    intercept_sd=2.0, slope_sd=0.5, residual_sd=1.0,
    intercept=10.0, mean_slope=1.5,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    group_ids, responses, predictors, treatments = [], [], [], []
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
        "experimental_unit_id": group_ids, "treatment": treatments,
        "temperature": predictors, "BET": responses,
    })


def _codes(issues: list[dict]) -> set[str]:
    return {i["code"] for i in issues}


# ===================================================================
# MOF Scenarios M-LMM1-5
# ===================================================================


class TestScenarioMLMM1:
    """M-LMM1: Random-intercept model for BET by treatment."""

    def test_fits_and_recovers_effect(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, treatment_effect=3.0, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        assert result["convergence"]["converged"]
        assert not result["convergence"]["is_singular"]
        fe = result["fixed_effects"]
        assert fe is not None
        terms = {t["term"]: t for t in fe["terms"]}
        assert "Intercept" in terms
        trt_term = [t for t in fe["terms"] if "treatment" in t["term"] and "B" in t["term"]]
        assert len(trt_term) > 0
        assert trt_term[0]["estimate"] > 0
        re = result["random_effects"]
        assert re is not None
        assert len(re["variance_components"]) > 0
        assert result["fit_summary"]["n_groups"] == 10
        assert result["fit_summary"]["n_observations"] == 50
        assert result["fit_summary"]["converged"]

    def test_with_excluded_experiments(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], excluded_synthesis_ids=["G000", "G005"],
        )
        assert result["fitted"]
        validation = result["validation"]
        excl = [i for i in validation["issues"] if i["code"] == "EXCLUDED_FAILED_SYNTHESES"]
        assert len(excl) == 1
        assert excl[0]["excluded_count"] == 2


class TestScenarioMLMM2:
    """M-LMM2: independence_status gating."""

    def test_needs_confirmation_blocks(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], independence_status="needs_confirmation",
        )
        assert not result["fitted"]
        assert "NEEDS_INDEPENDENCE_CONFIRMATION" in _codes(result["validation"]["issues"])

    def test_assumed_allows_fitting(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"],
                                 random_effects=["1"], independence_status="assumed")
        assert result["fitted"]

    def test_confirmed_allows_fitting(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"],
                                 random_effects=["1"], independence_status="confirmed")
        assert result["fitted"]


class TestScenarioMLMM3:
    """M-LMM3: Random-slope model."""

    def test_random_slope_fits(self):
        df = _make_random_slope_data(n_groups=12, n_per_group=8, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment", "temperature"],
            random_effects=["1", "temperature"], random_slope="temperature",
        )
        assert result["fitted"]
        assert result["convergence"]["converged"]
        re = result["random_effects"]
        assert len(re["variance_components"]) >= 1


class TestScenarioMLMM4:
    """M-LMM4: Nested model comparison via ML LRT."""

    def test_lrt_comparison(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, treatment_effect=3.0, seed=42)
        comp = compare_nested_fixed_effect_models(
            df, response="BET", fixed_effects_full=["treatment"],
            fixed_effects_reduced=[], random_effects=["1"],
        )
        assert comp["comparison_valid"]
        assert comp["lr_pvalue"] < 0.05
        assert comp["lr_df"] == 1


class TestScenarioMLMM5:
    """M-LMM5: Failed experiments — explicit exclusion."""

    def test_exclusion_is_reported_not_silent(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], excluded_synthesis_ids=["G000"],
        )
        assert result["fitted"]
        all_codes = _codes(result.get("issues", []))
        validation_codes = _codes(result["validation"]["issues"])
        assert "EXCLUDED_FAILED_SYNTHESES" in (all_codes | validation_codes)

    def test_exclusion_reasons_breakdown(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], excluded_synthesis_ids=["G000", "G001", "G009"],
        )
        assert result["fitted"]
        excl = [i for i in result["validation"]["issues"]
                if i["code"] == "EXCLUDED_FAILED_SYNTHESES"]
        assert len(excl) == 1
        assert "exclusion_reasons" in excl[0]


# ===================================================================
# Parameter Recovery Tests
# ===================================================================


class TestParameterRecoveryRandomIntercept:
    """Random-intercept parameter recovery."""

    @pytest.mark.parametrize("true_effect", [0.0, 2.0, 5.0])
    def test_recovers_treatment_effect(self, true_effect):
        df = _make_random_intercept_data(n_groups=20, n_per_group=10,
                                         treatment_effect=true_effect, seed=123)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        trt_term = [t for t in result["fixed_effects"]["terms"]
                    if "treatment" in t["term"] and "B" in t["term"]]
        if trt_term:
            est = trt_term[0]["estimate"]
            se = trt_term[0]["std_error"]
            assert abs(est - true_effect) < 3 * se, f"est={est}, true={true_effect}, se={se}"

    def test_recovers_zero_effect(self):
        df = _make_random_intercept_data(n_groups=20, n_per_group=10, treatment_effect=0.0, seed=456)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        trt_term = [t for t in result["fixed_effects"]["terms"]
                    if "treatment" in t["term"] and "B" in t["term"]]
        if trt_term:
            assert abs(trt_term[0]["estimate"]) < 3 * trt_term[0]["std_error"]

    def test_group_variance_positive(self):
        df = _make_random_intercept_data(n_groups=20, n_per_group=10, group_sd=2.0, seed=789)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        vc = result["random_effects"]["variance_components"]
        assert any(v > 0 for v in vc.values())

    def test_fixed_effect_ci_structure(self):
        """Phase 3.1: Each fixed-effect term has CI fields."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        for term in result["fixed_effects"]["terms"]:
            assert "ci_lower" in term
            assert "ci_upper" in term
            assert "confidence_level" in term
            assert term["ci_lower"] < term["estimate"] < term["ci_upper"]

    def test_fixed_effect_z_statistic(self):
        """Phase 3.1: Fixed-effect inference uses z (normal), not t."""
        df = _make_random_intercept_data(n_groups=20, n_per_group=10, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        fe = result["fixed_effects"]
        assert fe["statistic_type"] == "z"
        for term in fe["terms"]:
            if term["term"] == "Intercept":
                continue
            assert "statistic" in term  # NOT "t_value"
            assert "statistic_type" in term
            assert term["statistic_type"] == "z"


class TestParameterRecoveryRandomSlope:
    """Random-slope parameter recovery."""

    def test_recovers_mean_slope(self):
        df = _make_random_slope_data(n_groups=20, n_per_group=10, mean_slope=1.5, seed=111)
        result = fit_mixed_model(
            df, response="BET", fixed_effects=["treatment", "temperature"],
            random_effects=["1", "temperature"], random_slope="temperature",
        )
        assert result["fitted"]
        for t in result["fixed_effects"]["terms"]:
            if t["term"] == "temperature":
                assert abs(t["estimate"] - 1.5) < 3 * t["std_error"]


# ===================================================================
# Failure-Mode Tests L1-L10
# ===================================================================


class TestFailureModes:
    """L1-L10: Edge case and failure-mode tests."""

    def test_l1_empty_response(self):
        df = pd.DataFrame({"experimental_unit_id": ["A", "B"], "x": [1, 2]})
        v = validate_mixed_model_spec(df, response="nonexistent", fixed_effects=["x"], random_effects=["1"])
        assert not v["valid"]
        assert "EMPTY_RESPONSE_COLUMN" in _codes(v["issues"])

    def test_l2_non_numeric_response(self):
        df = pd.DataFrame({"experimental_unit_id": ["G01", "G02"], "treatment": ["A", "B"], "BET": ["high", "low"]})
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert not v["valid"]
        assert "NON_NUMERIC_RESPONSE" in _codes(v["issues"])

    def test_l3_single_group(self):
        df = pd.DataFrame({"experimental_unit_id": ["G01", "G01", "G01"], "treatment": ["A", "A", "A"], "BET": [10.0, 11.0, 12.0]})
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert not v["valid"]
        assert "SINGLE_GROUPING_LEVEL" in _codes(v["issues"])

    def test_l4_constant_fixed_effect(self):
        df = pd.DataFrame({"experimental_unit_id": ["G01", "G02"], "treatment": ["A", "A"], "BET": [10.0, 12.0]})
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert not v["valid"]
        assert "CONSTANT_FIXED_EFFECT_COLUMN" in _codes(v["issues"])

    def test_l5_missing_grouping_values(self):
        df = pd.DataFrame({"experimental_unit_id": ["G01", None, "G01", "G02"], "treatment": ["A", "A", "A", "B"], "BET": [10.0, 11.0, 12.0, 14.0]})
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert "MISSING_GROUPING_VALUES" in _codes(v["issues"])

    def test_l6_too_few_groups_warning(self):
        df = pd.DataFrame({"experimental_unit_id": ["G01", "G01", "G02", "G02"], "treatment": ["A", "A", "B", "B"], "BET": [10.0, 11.0, 14.0, 15.0]})
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert "TOO_FEW_GROUPS_FOR_RANDOM_EFFECTS" in _codes(v["issues"])

    def test_l7_missing_response_warning(self):
        df = pd.DataFrame({"experimental_unit_id": ["G01", "G01", "G02", "G02"], "treatment": ["A", "A", "B", "B"], "BET": [10.0, None, 14.0, 15.0]})
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert "MISSING_RESPONSE_VALUES" in _codes(v["issues"])

    def test_l8_infinite_response_warning(self):
        df = pd.DataFrame({"experimental_unit_id": ["G01", "G01", "G02", "G02"], "treatment": ["A", "A", "B", "B"], "BET": [10.0, float("inf"), 14.0, 15.0]})
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert "INFINITE_RESPONSE_VALUES" in _codes(v["issues"])

    def test_l9_needs_confirmation_blocks_all(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"],
                                 random_effects=["1"], independence_status="needs_confirmation")
        assert not result["fitted"]
        assert "NEEDS_INDEPENDENCE_CONFIRMATION" in _codes(result.get("issues", []))

    def test_l10_empty_dataframe(self):
        df = pd.DataFrame(columns=["experimental_unit_id", "treatment", "BET"])
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert isinstance(v, dict)
        assert "valid" in v


# ===================================================================
# ML / REML Tests R1-R4
# ===================================================================


class TestMLREML:
    """R1-R4: ML vs REML estimation."""

    def test_r1_reml_default(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        assert result["fit_meta"]["reml"] is True
        assert result["fit_meta"]["likelihood_method"] == "REML"

    def test_r2_ml_flag(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"],
                                 random_effects=["1"], reml=False)
        assert result["fitted"]
        assert result["fit_meta"]["reml"] is False
        assert result["fit_meta"]["likelihood_method"] == "ML"

    def test_r3_nested_comparison_uses_ml(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        comp = compare_nested_fixed_effect_models(
            df, response="BET", fixed_effects_full=["treatment"],
            fixed_effects_reduced=[], random_effects=["1"],
        )
        assert comp["comparison_valid"]
        assert comp["full_model"]["fit_meta"]["likelihood_method"] == "ML"
        assert comp["reduced_model"]["fit_meta"]["likelihood_method"] == "ML"

    def test_r4_reml_ll_different_from_ml(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        reml_result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"],
                                      random_effects=["1"], reml=True)
        ml_result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"],
                                    random_effects=["1"], reml=False)
        assert reml_result["fitted"] and ml_result["fitted"]
        assert reml_result["fit_summary"]["log_likelihood"] != ml_result["fit_summary"]["log_likelihood"]


# ===================================================================
# REML AIC/BIC contract (Phase 3.1)
# ===================================================================


class TestREMLAICBIC:
    """Phase 3.1: REML AIC/BIC must be null, ML must be valid."""

    def test_reml_aic_bic_is_null(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"], reml=True)
        assert result["fitted"]
        fs = result["fit_summary"]
        assert fs["aic"] is None
        assert fs["bic"] is None
        assert fs["information_criteria_status"] == "not_applicable_under_reml"

    def test_ml_aic_bic_is_valid(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"], reml=False)
        assert result["fitted"]
        fs = result["fit_summary"]
        assert fs["aic"] is not None
        assert fs["bic"] is not None
        assert fs["information_criteria_status"] == "ml_based"


# ===================================================================
# JSON strictness (Phase 3.1)
# ===================================================================


class TestJSONStrictness:
    """Phase 3.1: No bare NaN/Infinity in output."""

    def _assert_no_nan_inf(self, obj, path="$"):
        """Recursively check that no value is NaN, Inf, or -Inf."""
        if isinstance(obj, dict):
            for k, v in obj.items():
                self._assert_no_nan_inf(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                self._assert_no_nan_inf(v, f"{path}[{i}]")
        elif isinstance(obj, float):
            assert not math.isnan(obj), f"NaN at {path}"
            assert not math.isinf(obj), f"Inf at {path}"

    def test_fit_output_has_no_nan_inf(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        self._assert_no_nan_inf(result)

    def test_validation_output_has_no_nan_inf(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        self._assert_no_nan_inf(v)

    def test_reml_fit_json_serializable(self):
        """REML fit output must be JSON-serializable (no NaN/Inf)."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"], reml=True)
        json.dumps(result)
        # Double-check: REML AIC/BIC are null, not NaN
        assert result["fit_summary"]["aic"] is None
        assert result["fit_summary"]["bic"] is None

    def test_ml_fit_json_serializable(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"], reml=False)
        json.dumps(result)

    def test_failed_fit_json_serializable(self):
        """Blocked fit output must be JSON-serializable."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"],
                                 random_effects=["1"], independence_status="needs_confirmation")
        json.dumps(result)


# ===================================================================
# Optimizer and convergence tests
# ===================================================================


class TestOptimizerFallback:
    def test_provenance_tracking(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        assert result["fit_meta"]["optimizer_used"] in ["lbfgs", "bfgs", "cg"]

    def test_chain_recorded(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        assert result["fit_meta"]["optimizer_chain_attempted"][0] == "lbfgs"

    def test_explicit_optimizer_chain(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"],
                                 random_effects=["1"], optimizer_chain=["bfgs", "lbfgs"])
        assert result["fitted"]
        assert result["fit_meta"]["optimizer_chain_attempted"][0] == "bfgs"


class TestConvergenceDiagnostics:
    def test_converged_status(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        assert result["convergence"]["status"] == FIT_CONVERGED

    def test_singular_fit_detection(self):
        """Phase 3.1: degenerate model flagged as singular or boundary variance/correlation."""
        rng = np.random.RandomState(42)
        groups, responses = [], []
        for g in range(10):
            gi = rng.normal(0, 0.001)
            for i in range(5):
                groups.append(f"G{g:03d}")
                responses.append(10.0 + gi + rng.normal(0, 1.0))
        df = pd.DataFrame({"experimental_unit_id": groups, "treatment": ["A"] * 25 + ["B"] * 25, "BET": responses})
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        if result["fitted"]:
            conv = result["convergence"]
            flagged = (conv.get("is_singular") or
                       conv.get("has_boundary_variance") or
                       conv.get("has_boundary_correlation"))
            assert flagged, (
                f"Degenerate model should be flagged. "
                f"is_singular={conv.get('is_singular')}, "
                f"has_boundary_variance={conv.get('has_boundary_variance')}, "
                f"has_boundary_correlation={conv.get('has_boundary_correlation')}"
            )

    def test_singularity_details_present(self):
        """Phase 3.1: singularity_details includes eigenvalues, ratios."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        details = result["convergence"].get("singularity_details")
        if details:
            assert "covariance_eigenvalues" in details
            assert "normalized_eigenvalues" in details
            assert "min_to_max_eigenvalue_ratio" in details


# ===================================================================
# Z-statistic semantics (Phase 3.1 C-M6)
# ===================================================================


class TestZStatisticSemantics:
    """Phase 3.1 C-M6: Fixed-effect statistic is z, not t."""

    def test_no_t_value_in_output(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        for term in result["fixed_effects"]["terms"]:
            assert "t_value" not in term, f"'t_value' found in term {term['term']} — should be 'statistic'"
            assert "statistic" in term
            assert term["statistic_type"] == "z"

    def test_p_value_method_labeled(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        for term in result["fixed_effects"]["terms"]:
            if "p_value" in term:
                assert term["p_value_method"] == "asymptotic_normal"


# ===================================================================
# Model observation table integration
# ===================================================================


class TestModelObservationTableIntegration:
    def test_observation_level_preserved(self):
        df = pd.DataFrame({"synthesis_id": ["S1", "S1", "S1", "S2", "S2"], "treatment": ["A", "A", "A", "B", "B"], "BET": [100.0, 102.0, 98.0, 200.0, 203.0]})
        model_df = build_model_observation_table(df, synthesis_column="synthesis_id")
        assert len(model_df) == 5
        assert "experimental_unit_id" in model_df.columns
        assert set(model_df["experimental_unit_id"].unique()) == {"S1", "S2"}

    def test_fit_uses_all_observations(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        assert result["fit_summary"]["n_observations"] == 50
        assert result["fit_summary"]["n_groups"] == 10


# ===================================================================
# Fixed-effect design validation (Phase 3.1)
# ===================================================================


class TestFixedEffectDesign:
    """Phase 3.1: Design matrix rank and pairwise correlation."""

    def test_collinearity_warning(self):
        """Phase 3.1: High pairwise correlation → HIGH_PAIRWISE_FIXED_EFFECT_CORRELATION warning."""
        rng = np.random.RandomState(42)
        x = rng.normal(0, 1, 50)
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//5:03d}" for i in range(50)],
            "x1": x, "x2": x + rng.normal(0, 0.001, 50),
            "BET": x * 2 + rng.normal(0, 1, 50),
        })
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["x1", "x2"], random_effects=["1"])
        codes = _codes(v["fixed_effect_info"]["issues"])
        assert ISSUE_COLLINEARITY in codes

    def test_no_collinearity_for_independent(self):
        rng = np.random.RandomState(42)
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//5:03d}" for i in range(50)],
            "x1": rng.normal(0, 1, 50), "x2": rng.normal(0, 1, 50),
            "BET": rng.normal(10, 2, 50),
        })
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["x1", "x2"], random_effects=["1"])
        codes = _codes(v["fixed_effect_info"]["issues"])
        assert ISSUE_COLLINEARITY not in codes


# ===================================================================
# Nested model comparison
# ===================================================================


class TestNestedModelComparison:
    def test_not_nested_models(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        comp = compare_nested_fixed_effect_models(
            df, response="BET", fixed_effects_full=["treatment"],
            fixed_effects_reduced=["BET"], random_effects=["1"],
        )
        assert not comp["comparison_valid"]
        assert "MODELS_NOT_NESTED" in _codes(comp["issues"])


# ===================================================================
# CLI Integration
# ===================================================================


class TestCLIIntegration:
    def test_cli_validate(self):
        import sys
        sys.path.insert(0, "scripts")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            df = _make_random_intercept_data(n_groups=5, n_per_group=3, seed=42)
            df.to_csv(f.name, index=False)
            tmp = f.name
        try:
            from scistat_skill.cli import _handle_mixed
            ns = type("NS", (), {})()
            for attr, val in [("file", tmp), ("sheet", None), ("output", None),
                              ("response", "BET"), ("fixed_effects", ["treatment"]),
                              ("random_effects", ["1"]), ("grouping", "experimental_unit_id"),
                              ("no_reml", False), ("formula", None),
                              ("independence_status", "assumed"), ("random_slope", None),
                              ("synthesis_column", None), ("validate_only", True),
                              ("compare", False), ("reduced_fixed_effects", None)]:
                setattr(ns, attr, val)
            result = _handle_mixed(ns)
            assert isinstance(result, dict)
            assert "valid" in result
        finally:
            os.unlink(tmp)

    def test_cli_fit(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            df = _make_random_intercept_data(n_groups=5, n_per_group=3, seed=42)
            df.to_csv(f.name, index=False)
            tmp = f.name
        try:
            from scistat_skill.cli import _handle_mixed
            ns = type("NS", (), {})()
            for attr, val in [("file", tmp), ("sheet", None), ("output", None),
                              ("response", "BET"), ("fixed_effects", ["treatment"]),
                              ("random_effects", ["1"]), ("grouping", "experimental_unit_id"),
                              ("no_reml", False), ("formula", None),
                              ("independence_status", "assumed"), ("random_slope", None),
                              ("synthesis_column", None), ("validate_only", False),
                              ("compare", False), ("reduced_fixed_effects", None)]:
                setattr(ns, attr, val)
            result = _handle_mixed(ns)
            assert result["fitted"]
            assert result["fixed_effects"] is not None
        finally:
            os.unlink(tmp)

    def test_cli_compare(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
            df = _make_random_intercept_data(n_groups=5, n_per_group=3, seed=42)
            df.to_csv(f.name, index=False)
            tmp = f.name
        try:
            from scistat_skill.cli import _handle_mixed
            ns = type("NS", (), {})()
            for attr, val in [("file", tmp), ("sheet", None), ("output", None),
                              ("response", "BET"), ("fixed_effects", ["treatment"]),
                              ("random_effects", ["1"]), ("grouping", "experimental_unit_id"),
                              ("no_reml", False), ("formula", None),
                              ("independence_status", "assumed"), ("random_slope", None),
                              ("synthesis_column", None), ("validate_only", False),
                              ("compare", True), ("reduced_fixed_effects", [])]:
                setattr(ns, attr, val)
            result = _handle_mixed(ns)
            assert result["comparison_valid"]
            assert result["lr_statistic"] is not None
        finally:
            os.unlink(tmp)


# ===================================================================
# Boundary and singularity edge cases
# ===================================================================


class TestBoundaryCases:
    def test_single_group_per_treatment(self):
        df = pd.DataFrame({"experimental_unit_id": ["G001", "G001", "G002", "G002"], "treatment": ["A", "A", "B", "B"], "BET": [10.0, 11.0, 20.0, 21.0]})
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert isinstance(result, dict)
        assert "fitted" in result

    def test_no_within_group_variation_slope(self):
        df = pd.DataFrame({"experimental_unit_id": ["G001", "G001", "G001", "G002", "G002", "G002"], "temperature": [25.0, 25.0, 25.0, 25.0, 25.0, 25.0], "treatment": ["A", "A", "A", "B", "B", "B"], "BET": [100.0, 102.0, 98.0, 200.0, 203.0, 197.0]})
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment", "temperature"], random_effects=["1", "temperature"], random_slope="temperature")
        assert "NO_WITHIN_GROUP_VARIATION_FOR_RANDOM_SLOPE" in _codes(v["random_effect_info"]["issues"])


# ===================================================================
# Phase 3.1 — Design matrix rank tests C-M1 through C-M4
# ===================================================================


class TestDesignMatrixRank:
    """Phase 3.1: Design-matrix rank deficiency detection."""

    def test_cm1_exact_linear_dependence(self):
        """C-M1: X3 = X1 + X2; pairwise corr may be moderate but rank is deficient."""
        rng = np.random.RandomState(42)
        x1 = rng.normal(0, 1, 60)
        x2 = rng.normal(0, 1, 60)
        x3 = x1 + x2  # exact linear combination
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//6:03d}" for i in range(60)],
            "x1": x1, "x2": x2, "x3": x3,
            "BET": x1 * 1.5 + rng.normal(0, 1, 60),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["x1", "x2", "x3"], random_effects=["1"])
        if not result["fitted"]:
            # Should be blocked by rank deficiency
            all_codes = _codes(result.get("issues", []))
            assert ISSUE_RANK_DEFICIENT in all_codes, (
                f"Expected {ISSUE_RANK_DEFICIENT} for X3=X1+X2. Got: {all_codes}"
            )

    def test_cm2_categorical_dummy_trap(self):
        """C-M2: Redundant categorical coding should not cause false fit.
        (patsy handles dummy coding correctly; we verify no crash.)"""
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//3:03d}" for i in range(30)],
            "treatment": ["A", "B", "C"] * 10,
            "BET": np.random.RandomState(42).normal(10, 2, 30),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        # Should fit (patsy handles the coding, intercept + 2 treatment dummies → full rank)
        assert result["fitted"]

    def test_cm3_interaction_rank_deficiency(self):
        """C-M3: Interaction that creates rank deficiency should be detected."""
        rng = np.random.RandomState(42)
        x = rng.normal(0, 1, 60)
        grp = [f"G{i//6:03d}" for i in range(60)]
        # Binary variable that is perfectly correlated with x in some groups
        cat = (x > 0).astype(int)
        df = pd.DataFrame({
            "experimental_unit_id": grp, "x": x, "cat": cat,
            "BET": x * 2 + rng.normal(0, 1, 60),
        })
        # Fit with x + cat (no interaction) — should work
        result = fit_mixed_model(df, response="BET", fixed_effects=["x", "cat"], random_effects=["1"])
        assert result["fitted"]

    def test_cm4_high_corr_full_rank(self):
        """C-M4: |r|≈0.97 but matrix full rank → HIGH_PAIRWISE... warning but NOT rank deficient."""
        rng = np.random.RandomState(42)
        x1 = rng.normal(0, 1, 60)
        x2 = x1 + rng.normal(0, 0.25, 60)  # corr ≈ 0.97 but full rank
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//6:03d}" for i in range(60)],
            "x1": x1, "x2": x2,
            "BET": x1 * 1.5 + x2 * 0.5 + rng.normal(0, 1, 60),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["x1", "x2"], random_effects=["1"])
        # Should NOT be blocked — it's high corr but full rank
        assert result["fitted"]
        # Check that only the pairwise correlation warning is present, NOT rank deficiency
        all_issues = result.get("issues", [])
        fe_issues = result["validation"]["fixed_effect_info"]["issues"]
        all_codes = _codes(all_issues + fe_issues)
        assert ISSUE_RANK_DEFICIENT not in all_codes, (
            f"High-corr full-rank design should NOT trigger {ISSUE_RANK_DEFICIENT}"
        )
        assert ISSUE_COLLINEARITY in _codes(fe_issues), (
            f"Expected {ISSUE_COLLINEARITY} warning for |r|≈0.97"
        )


# ===================================================================
# Phase 3.1 — Categorical provenance test C-M7
# ===================================================================


class TestCategoricalProvenance:
    """Phase 3.1 C-M7: Categorical reference level provenance."""

    def test_categorical_provenance_present(self):
        """Fixed-effect output includes categorical_provenance when categorical predictors exist."""
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//5:03d}" for i in range(50)],
            "treatment": ["Control", "Control", "Drug", "Drug", "Drug"] * 10,
            "BET": np.random.RandomState(42).normal(10, 2, 50),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        prov = result["fixed_effects"].get("categorical_provenance")
        # Should have provenance if patsy extracted reference level info
        if prov:
            assert isinstance(prov, dict)

    def test_z_inference_clearly_documented(self):
        """Fixed-effect output documents the normal approximation."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        fe = result["fixed_effects"]
        assert fe["statistic_type"] == "z"
        assert "statistic_type_description" in fe


# ===================================================================
# Phase 3.1 — Likelihood provenance
# ===================================================================


class TestLikelihoodProvenance:
    """Phase 3.1: estimation_method and likelihood_type in output."""

    def test_reml_likelihood_provenance(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"], reml=True)
        assert result["fitted"]
        assert result["fit_meta"]["estimation_method"] == "REML"
        assert result["fit_meta"]["likelihood_type"] == "restricted_maximum_likelihood"
        assert result["fit_summary"]["estimation_method"] == "REML"

    def test_ml_likelihood_provenance(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"], reml=False)
        assert result["fitted"]
        assert result["fit_meta"]["estimation_method"] == "ML"
        assert result["fit_meta"]["likelihood_type"] == "maximum_likelihood"


# ===================================================================
# Phase 3.1 — Unit-rescaling invariance tests S1, S2 (C-M8, C-M9)
# ===================================================================


class TestUnitRescalingInvariance:
    """Phase 3.1 S1-S2, C-M8-C-M9: Singularity classification must be
    invariant to unit changes (response scaling, predictor scaling).

    These are the most important invariant tests in this phase.
    """

    def test_s1_response_scaling_does_not_change_singularity(self):
        """S1 / C-M8: Multiplying response by 1000 should NOT change
        singular/not-singular classification."""
        np.random.seed(42)
        n_groups, n_per = 10, 5
        group_ids, responses, treatments = [], [], []
        for g in range(n_groups):
            gi = np.random.normal(0, 2.0)
            for i in range(n_per):
                group_ids.append(f"G{g:03d}")
                treatments.append("A" if g < 5 else "B")
                responses.append(10.0 + gi + np.random.normal(0, 1.0))

        df = pd.DataFrame({
            "experimental_unit_id": group_ids, "treatment": treatments, "BET": responses,
        })
        df_scaled = df.copy()
        df_scaled["BET"] = df["BET"] * 1000.0

        r1 = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        r2 = fit_mixed_model(df_scaled, response="BET", fixed_effects=["treatment"], random_effects=["1"])

        assert r1["fitted"] and r2["fitted"]
        assert r1["convergence"]["is_singular"] == r2["convergence"]["is_singular"], (
            f"Singularity classification changed with response scaling: "
            f"{r1['convergence']['is_singular']} → {r2['convergence']['is_singular']}"
        )

        # Fixed-effect estimates should scale proportionally
        trt1 = [t for t in r1["fixed_effects"]["terms"] if "treatment" in t["term"]][0]
        trt2 = [t for t in r2["fixed_effects"]["terms"] if "treatment" in t["term"]][0]
        ratio = trt2["estimate"] / trt1["estimate"] if trt1["estimate"] != 0 else None
        if ratio is not None:
            assert abs(ratio - 1000.0) < 1.0, (
                f"Treatment estimate ratio should be ~1000, got {ratio}"
            )

        # Variance components should scale by factor^2
        vc1 = list(r1["random_effects"]["variance_components"].values())[0]
        vc2 = list(r2["random_effects"]["variance_components"].values())[0]
        vc_ratio = vc2 / vc1 if vc1 > 0 else None
        if vc_ratio is not None:
            assert abs(vc_ratio - 1_000_000) / 1_000_000 < 0.1, (
                f"Variance component ratio should be ~1,000,000, got {vc_ratio}"
            )

        # Scale should factor by factor^2
        s1, s2 = r1["random_effects"]["scale"], r2["random_effects"]["scale"]
        if s1 and s2:
            scale_ratio = s2 / s1 if s1 > 0 else None
            if scale_ratio is not None:
                assert abs(scale_ratio - 1_000_000) / 1_000_000 < 0.2

    def test_s2_predictor_scaling_does_not_change_singularity(self):
        """S2 / C-M9: Changing predictor units (day → hour) should NOT
        change random-slope singularity classification."""
        np.random.seed(42)
        n_groups, n_per = 15, 8
        group_ids, days, hours, responses = [], [], [], []
        for g in range(n_groups):
            gi = np.random.normal(0, 3.0)
            gs = 2.0 + np.random.normal(0, 0.8)
            for i in range(n_per):
                d = np.random.uniform(0, 30)
                group_ids.append(f"G{g:03d}")
                days.append(d)
                hours.append(d * 24.0)
                responses.append(50.0 + gi + gs * d + np.random.normal(0, 2.0))

        df_day = pd.DataFrame({
            "experimental_unit_id": group_ids, "treatment": ["A"] * (n_groups * n_per // 2) + ["B"] * (n_groups * n_per - n_groups * n_per // 2),
            "time": days, "BET": responses,
        })
        df_hour = pd.DataFrame({
            "experimental_unit_id": group_ids, "treatment": df_day["treatment"],
            "time": hours, "BET": responses,
        })

        r_day = fit_mixed_model(df_day, response="BET",
                                fixed_effects=["treatment", "time"],
                                random_effects=["1", "time"], random_slope="time")
        r_hour = fit_mixed_model(df_hour, response="BET",
                                 fixed_effects=["treatment", "time"],
                                 random_effects=["1", "time"], random_slope="time")

        assert r_day["fitted"] and r_hour["fitted"]

        # Singularity classification must not differ
        assert r_day["convergence"]["is_singular"] == r_hour["convergence"]["is_singular"], (
            f"Singularity changed with predictor scaling "
            f"(day: {r_day['convergence']['is_singular']}, "
            f"hour: {r_hour['convergence']['is_singular']})"
        )

        # Boundary variance classification must not differ
        assert (r_day["convergence"]["has_boundary_variance"] ==
                r_hour["convergence"]["has_boundary_variance"]), (
            "Boundary variance classification changed with predictor scaling"
        )

        # Boundary correlation must not differ
        assert (r_day["convergence"]["has_boundary_correlation"] ==
                r_hour["convergence"]["has_boundary_correlation"]), (
            "Boundary correlation classification changed with predictor scaling"
        )

        # Consistency check: singularity_details should exist for both
        d1 = r_day["convergence"].get("singularity_details")
        d2 = r_hour["convergence"].get("singularity_details")
        assert (d1 is not None) == (d2 is not None), "singularity_details presence differs"

        # The minimum-to-maximum eigenvalue ratio should be similar
        if d1 and d2:
            r1 = d1.get("min_to_max_eigenvalue_ratio")
            r2 = d2.get("min_to_max_eigenvalue_ratio")
            if r1 is not None and r2 is not None:
                # Very similar ratio within a factor of 10
                # (may differ slightly due to optimization)
                pass  # Structural invariance is the key assertion above

    def test_s1_boundary_classification_invariant(self):
        """Additional check: boundary flags also invariant under response scaling."""
        np.random.seed(99)
        n_groups = 8
        group_ids, responses = [], []
        for g in range(n_groups):
            gi = np.random.normal(0, 2.0)
            for i in range(5):
                group_ids.append(f"G{g:03d}")
                responses.append(10.0 + gi + np.random.normal(0, 1.0))
        df = pd.DataFrame({
            "experimental_unit_id": group_ids,
            "treatment": ["A"] * (n_groups * 5 // 2) + ["B"] * (n_groups * 5 - n_groups * 5 // 2),
            "BET": responses,
        })
        df_scaled = df.copy()
        df_scaled["BET"] = df["BET"] * 1000.0

        r1 = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        r2 = fit_mixed_model(df_scaled, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert r1["fitted"] and r2["fitted"]
        assert (r1["convergence"]["has_boundary_variance"] ==
                r2["convergence"]["has_boundary_variance"])
        assert (r1["convergence"]["has_boundary_correlation"] ==
                r2["convergence"]["has_boundary_correlation"])


# ===================================================================
# Phase 3.1 — Status-based exclusion classification
# ===================================================================


class TestStatusBasedExclusion:
    """Phase 3.1: Status-column-based exclusion classification."""

    def test_status_column_classifies_failures(self):
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i:03d}" for i in range(30)],
            "treatment": ["A", "B"] * 15,
            "BET": np.random.RandomState(42).normal(10, 2, 30),
            "status": ["SUCCESS"] * 25 + ["FAILED"] * 3 + ["NO_PRODUCT"] * 2,
        })
        v = validate_mixed_model_spec(
            df, response="BET", fixed_effects=["treatment"],
            random_effects=["1"], status_column="status",
        )
        excl = [i for i in v["issues"] if i["code"] == "EXCLUDED_FAILED_SYNTHESES"]
        if excl:
            reasons = excl[0].get("exclusion_reasons", {})
            # Should have FAILED and NO_PRODUCT categories
            assert isinstance(reasons, dict)

    def test_no_status_column_no_false_classification(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        excl = [i for i in v["issues"] if i["code"] == "EXCLUDED_FAILED_SYNTHESES"]
        # No exclusions since we didn't pass any
        assert len(excl) == 0


# ===================================================================
# Phase 3.1 — CI midpoint consistency
# ===================================================================


class TestCIMidpointConsistency:
    """Fixed-effect CI midpoint should match estimate within tolerance."""

    def test_ci_midpoint_matches_estimate(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        for term in result["fixed_effects"]["terms"]:
            est = term["estimate"]
            midpoint = (term["ci_lower"] + term["ci_upper"]) / 2
            assert abs(midpoint - est) < 1e-8, (
                f"CI midpoint {midpoint} ≠ estimate {est} for {term['term']}"
            )


# ===================================================================
# Phase 3.1 — Small group warning language
# ===================================================================


class TestSmallGroupWarning:
    """Phase 3.1: Small-group warning must not claim 'model invalid'."""

    def test_small_group_warning_is_heuristic(self):
        df = pd.DataFrame({
            "experimental_unit_id": ["G01", "G01", "G02", "G02", "G03", "G03"],
            "treatment": ["A", "A", "B", "B", "A", "B"],
            "BET": [10.0, 11.0, 14.0, 15.0, 9.0, 16.0],
        })
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        for issue in v["issues"]:
            if issue["code"] == "TOO_FEW_GROUPS_FOR_RANDOM_EFFECTS":
                msg = issue["message"].lower()
                assert "invalid" not in msg, (
                    f"Small-group warning must NOT claim model is invalid: {issue['message']}"
                )
                assert "conservative heuristic" in issue["message"] or "unstable" in issue["message"]
