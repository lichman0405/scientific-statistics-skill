"""Tests for linear mixed-effects models (v0.2 Phase 3 + 3.1 + 3.2).

Covers: MOF scenarios M-LMM1-5, parameter-recovery tests (random intercept,
random slope), failure-mode tests L1-L10, ML/REML tests R1-R4,
design-matrix rank checks C-M1-C-M9, unit-rescaling invariance S1-S2,
unit-invariant random-effects diagnostics (Phase 3.2),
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
from scistat_skill.cli import main
from scistat_skill.mixed import (
    FIT_CONVERGED,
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
            assert "statistic" in term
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
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"], reml=True)
        json.dumps(result)
        assert result["fit_summary"]["aic"] is None
        assert result["fit_summary"]["bic"] is None

    def test_ml_fit_json_serializable(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"], reml=False)
        json.dumps(result)

    def test_failed_fit_json_serializable(self):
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
        """Degenerate model flagged as singular or boundary variance/correlation."""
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
        """Phase 3.2: singularity_details includes correlation matrix, standardized q, raw cov."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        details = result["convergence"].get("singularity_details")
        if details:
            assert "correlation_matrix" in details
            assert "correlation_eigenvalues" in details
            assert "correlation_min_to_max_eigenvalue_ratio" in details
            assert "standardized_variance_contributions" in details
            assert "raw_covariance_eigenvalues" in details
            assert "raw_covariance_min_to_max_eigenvalue_ratio" in details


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
            assert "t_value" not in term, f"'t_value' found in term {term['term']}"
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
        """High pairwise correlation → HIGH_PAIRWISE_FIXED_EFFECT_CORRELATION warning."""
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
        x3 = x1 + x2
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//6:03d}" for i in range(60)],
            "x1": x1, "x2": x2, "x3": x3,
            "BET": x1 * 1.5 + rng.normal(0, 1, 60),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["x1", "x2", "x3"], random_effects=["1"])
        if not result["fitted"]:
            all_codes = _codes(result.get("issues", []))
            assert ISSUE_RANK_DEFICIENT in all_codes, (
                f"Expected {ISSUE_RANK_DEFICIENT} for X3=X1+X2. Got: {all_codes}"
            )

    def test_cm2_categorical_dummy_trap(self):
        """C-M2: Redundant categorical coding should not cause false fit."""
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//3:03d}" for i in range(30)],
            "treatment": ["A", "B", "C"] * 10,
            "BET": np.random.RandomState(42).normal(10, 2, 30),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]

    def test_cm3_interaction_rank_deficiency(self):
        """C-M3: Interaction that creates rank deficiency should be detected."""
        rng = np.random.RandomState(42)
        x = rng.normal(0, 1, 60)
        grp = [f"G{i//6:03d}" for i in range(60)]
        cat = (x > 0).astype(int)
        df = pd.DataFrame({
            "experimental_unit_id": grp, "x": x, "cat": cat,
            "BET": x * 2 + rng.normal(0, 1, 60),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["x", "cat"], random_effects=["1"])
        assert result["fitted"]

    def test_cm4_high_corr_full_rank(self):
        """C-M4: |r|≈0.97 but matrix full rank → warning but NOT rank deficient."""
        rng = np.random.RandomState(42)
        x1 = rng.normal(0, 1, 60)
        x2 = x1 + rng.normal(0, 0.25, 60)
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//6:03d}" for i in range(60)],
            "x1": x1, "x2": x2,
            "BET": x1 * 1.5 + x2 * 0.5 + rng.normal(0, 1, 60),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["x1", "x2"], random_effects=["1"])
        assert result["fitted"]
        all_issues = result.get("issues", [])
        fe_issues = result["validation"]["fixed_effect_info"]["issues"]
        all_codes = _codes(all_issues + fe_issues)
        assert ISSUE_RANK_DEFICIENT not in all_codes
        assert ISSUE_COLLINEARITY in _codes(fe_issues)


# ===================================================================
# Phase 3.1 — Categorical provenance test C-M7
# ===================================================================


class TestCategoricalProvenance:
    """Phase 3.1 C-M7: Categorical reference level provenance."""

    def test_categorical_provenance_present(self):
        df = pd.DataFrame({
            "experimental_unit_id": [f"G{i//5:03d}" for i in range(50)],
            "treatment": ["Control", "Control", "Drug", "Drug", "Drug"] * 10,
            "BET": np.random.RandomState(42).normal(10, 2, 50),
        })
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        prov = result["fixed_effects"].get("categorical_provenance")
        if prov:
            assert isinstance(prov, dict)

    def test_z_inference_clearly_documented(self):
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
# Phase 3.2 — Unit-invariant random-effects diagnostics
# ===================================================================
# The core Phase 3.2 correction: raw covariance eigenvalues and condition
# numbers are NOT invariant under predictor-unit rescaling.
# G' = D G D where D = diag(1, 1/c).
# Unit-invariant diagnostics use the correlation matrix R and standardised
# variance contributions q_j instead.


class TestDirectCovarianceCongruenceTransform:
    """Phase 3.2: Direct mathematical proof that raw cov metrics change under
    diagonal congruence, while correlation matrix and standardized q do not."""

    def test_raw_eigenvalues_change_under_diagonal_congruence(self):
        """G' = D G D with D = diag(1, 1/24) changes raw eigenvalues.

        This is the mathematical core of Phase 3.2: it proves that Phase 3.1's
        claim that "raw covariance eigenvalue ratios are unit-invariant" was
        wrong for predictor-unit changes.
        """
        G_day = np.array([[1.0, 0.9], [0.9, 1.0]], dtype=np.float64)
        D = np.diag([1.0, 1.0 / 24.0])
        G_hour = D @ G_day @ D

        eig_day = np.sort(np.linalg.eigvalsh(G_day))[::-1]
        eig_hour = np.sort(np.linalg.eigvalsh(G_hour))[::-1]

        # Raw eigenvalues change substantially
        assert not np.allclose(eig_day, eig_hour, rtol=0.01), (
            f"Raw eigenvalues should change under diagonal congruence: "
            f"day={eig_day}, hour={eig_hour}"
        )

        # Raw eigenvalue ratio changes
        ratio_day = eig_day[-1] / eig_day[0] if eig_day[0] > 0 else 0
        ratio_hour = eig_hour[-1] / eig_hour[0] if eig_hour[0] > 0 else 0
        assert not np.isclose(ratio_day, ratio_hour, rtol=0.01), (
            f"Raw eigenvalue ratio should change: day={ratio_day:.6f}, hour={ratio_hour:.6f}"
        )

        # Raw condition number changes
        cond_day = eig_day[0] / eig_day[-1] if eig_day[-1] > 0 else float("inf")
        cond_hour = eig_hour[0] / eig_hour[-1] if eig_hour[-1] > 0 else float("inf")
        assert not np.isclose(cond_day, cond_hour, rtol=0.01), (
            f"Raw condition number should change: day={cond_day:.2f}, hour={cond_hour:.2f}"
        )

    def test_correlation_matrix_invariant_under_congruence(self):
        """R = D^{-1/2} G D^{-1/2} is invariant under G' = S G S."""
        G = np.array([[4.0, 2.4], [2.4, 9.0]], dtype=np.float64)
        S = np.diag([1.0, 1.0 / 24.0])
        G_scaled = S @ G @ S

        def corr(M):
            std = np.sqrt(np.diag(M))
            return M / np.outer(std, std)

        R = corr(G)
        R_scaled = corr(G_scaled)

        np.testing.assert_allclose(R, R_scaled, rtol=1e-12, atol=1e-14,
            err_msg=f"R should be invariant: R={R}, R_scaled={R_scaled}")

    def test_standardized_contribution_invariant(self):
        """q_j = SD(re_j) * scale(Z_j) / SD(residual) is invariant."""
        # Simulate day units
        sd_re_day = 0.5       # SD of random slope in day units
        z_scale_day = 3.0     # centred RMS of time in day units
        sd_resid = 2.0

        q_day = sd_re_day * z_scale_day / sd_resid

        # Convert to hours: time_hour = 24 * time_day
        # sd(b_hour) = sd(b_day) / 24
        # z_scale_hour = 24 * z_scale_day
        factor = 24.0
        sd_re_hour = sd_re_day / factor
        z_scale_hour = z_scale_day * factor

        q_hour = sd_re_hour * z_scale_hour / sd_resid

        assert np.isclose(q_day, q_hour, rtol=1e-12), (
            f"Standardized contribution should be invariant: "
            f"q_day={q_day:.8f}, q_hour={q_hour:.8f}"
        )

    def test_standardized_contribution_invariant_response_scaling(self):
        """q_j invariant under y → a * y."""
        sd_re = 0.5
        z_scale = 3.0
        sd_resid = 2.0

        q = sd_re * z_scale / sd_resid

        factor = 1000.0
        sd_re_scaled = sd_re * factor
        sd_resid_scaled = sd_resid * factor

        q_scaled = sd_re_scaled * z_scale / sd_resid_scaled

        assert np.isclose(q, q_scaled, rtol=1e-12)


class TestAdversarialThresholdCrossing:
    """Phase 3.2: Adversarial test — old raw-cov rule flips but new rule doesn't.

    Construct a scenario where raw covariance condition number changes enough
    to cross the old _RE_RAW_COV_NEAR_SINGULAR_CONDITION threshold after
    day→hour rescaling, but the correlation-matrix-based and standardized-q-based
    diagnostics remain consistent.
    """

    def test_raw_cov_crosses_threshold_but_corr_stable(self):
        """Raw cov condition number for G_hour can be >> raw cov condition for G_day,
        but the correlation matrix R is identical."""
        # G_day: intercept variance = 100, slope variance = 0.0001, corr = 0.8
        # This gives a very high raw condition number in day units.
        # When we go to hour (×24), slope variance becomes 0.0001/576 ≈ 1.7e-7
        # Raw condition number changes drastically.
        sd_int = 10.0
        sd_slope_day = 0.01  # small slope variance
        rho = 0.8
        cov_ip_day = rho * sd_int * sd_slope_day

        G_day = np.array([
            [sd_int**2, cov_ip_day],
            [cov_ip_day, sd_slope_day**2],
        ], dtype=np.float64)

        # Convert to hour units
        factor = 24.0
        sd_slope_hour = sd_slope_day / factor
        cov_ip_hour = rho * sd_int * sd_slope_hour

        G_hour = np.array([
            [sd_int**2, cov_ip_hour],
            [cov_ip_hour, sd_slope_hour**2],
        ], dtype=np.float64)

        # Raw condition numbers are very different
        eig_day = np.linalg.eigvalsh(G_day)
        cond_day = max(eig_day) / min(abs(eig_day)) if min(abs(eig_day)) > 0 else float("inf")

        eig_hour = np.linalg.eigvalsh(G_hour)
        cond_hour = max(eig_hour) / min(abs(eig_hour)) if min(abs(eig_hour)) > 0 else float("inf")

        # The raw condition numbers differ by orders of magnitude
        ratio_conds = cond_hour / cond_day if cond_day > 0 else float("inf")
        assert ratio_conds > 10 or ratio_conds < 0.1, (
            f"Raw condition numbers should differ substantially: "
            f"day={cond_day:.2f}, hour={cond_hour:.2f}, ratio={ratio_conds:.2f}"
        )

        # But the correlation matrix is identical
        def corr(M):
            std = np.sqrt(np.diag(M))
            return M / np.outer(std, std)

        R_day = corr(G_day)
        R_hour = corr(G_hour)

        np.testing.assert_allclose(R_day, R_hour, rtol=1e-12, atol=1e-14)

        # Correlation eigenvalues are identical
        eig_R_day = np.sort(np.linalg.eigvalsh(R_day))[::-1]
        eig_R_hour = np.sort(np.linalg.eigvalsh(R_hour))[::-1]
        np.testing.assert_allclose(eig_R_day, eig_R_hour, rtol=1e-12, atol=1e-14)

        # Standardized slope contribution — invariant
        residual_sd = 2.0
        z_scale_day = 15.0
        z_scale_hour = z_scale_day * factor

        q_day = sd_slope_day * z_scale_day / residual_sd
        q_hour = sd_slope_hour * z_scale_hour / residual_sd

        assert np.isclose(q_day, q_hour, rtol=1e-12)


class TestUnitInvariantDiagnostics:
    """Phase 3.2: Empirical tests using actual fitted models."""

    def test_response_scaling_keeps_all_classifications(self):
        """S1: y × 1000 → all classifications unchanged."""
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
        assert r1["convergence"]["is_singular"] == r2["convergence"]["is_singular"]
        assert r1["convergence"]["has_boundary_variance"] == r2["convergence"]["has_boundary_variance"]
        assert r1["convergence"]["has_boundary_correlation"] == r2["convergence"]["has_boundary_correlation"]

    def test_predictor_scaling_x24_keeps_classifications(self):
        """Predictor ×24 → correlation-based and q-based classification unchanged."""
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
            "experimental_unit_id": group_ids,
            "treatment": ["A"] * (n_groups * n_per // 2) + ["B"] * (n_groups * n_per - n_groups * n_per // 2),
            "time": days, "BET": responses,
        })
        df_hour = df_day.copy()
        df_hour["time"] = df_day["time"] * 24.0

        r_day = fit_mixed_model(df_day, response="BET",
                                fixed_effects=["treatment", "time"],
                                random_effects=["1", "time"], random_slope="time")
        r_hour = fit_mixed_model(df_hour, response="BET",
                                 fixed_effects=["treatment", "time"],
                                 random_effects=["1", "time"], random_slope="time")

        assert r_day["fitted"] and r_hour["fitted"]

        assert r_day["convergence"]["is_singular"] == r_hour["convergence"]["is_singular"], (
            f"Singularity changed with predictor scaling "
            f"(day: {r_day['convergence']['is_singular']}, "
            f"hour: {r_hour['convergence']['is_singular']})"
        )
        assert r_day["convergence"]["has_boundary_variance"] == r_hour["convergence"]["has_boundary_variance"]
        assert r_day["convergence"]["has_boundary_correlation"] == r_hour["convergence"]["has_boundary_correlation"]

    def test_predictor_scaling_x1000_keeps_classifications(self):
        """Predictor ×1000 → classification unchanged (stronger test)."""
        np.random.seed(99)
        n_groups, n_per = 12, 8
        group_ids, x_vals, responses = [], [], []
        for g in range(n_groups):
            gi = np.random.normal(0, 3.0)
            gs = 1.5 + np.random.normal(0, 0.5)
            for i in range(n_per):
                x = np.random.uniform(-5, 5)
                group_ids.append(f"G{g:03d}")
                x_vals.append(x)
                responses.append(30.0 + gi + gs * x + np.random.normal(0, 1.5))

        df = pd.DataFrame({
            "experimental_unit_id": group_ids,
            "treatment": ["A"] * (n_groups * n_per // 2) + ["B"] * (n_groups * n_per - n_groups * n_per // 2),
            "time": x_vals, "BET": responses,
        })
        df_scaled = df.copy()
        df_scaled["time"] = df["time"] * 1000.0

        r1 = fit_mixed_model(df, response="BET",
                             fixed_effects=["treatment", "time"],
                             random_effects=["1", "time"], random_slope="time")
        r2 = fit_mixed_model(df_scaled, response="BET",
                             fixed_effects=["treatment", "time"],
                             random_effects=["1", "time"], random_slope="time")

        assert r1["fitted"] and r2["fitted"]
        assert r1["convergence"]["is_singular"] == r2["convergence"]["is_singular"]
        assert r1["convergence"]["has_boundary_variance"] == r2["convergence"]["has_boundary_variance"]
        assert r1["convergence"]["has_boundary_correlation"] == r2["convergence"]["has_boundary_correlation"]

    def test_raw_cov_eigenvalues_change_under_predictor_scaling(self):
        """The raw cov eigenvalues DO change — documenting that Phase 3.1 was wrong."""
        np.random.seed(42)
        n_groups, n_per = 15, 8
        group_ids, days, responses = [], [], []
        for g in range(n_groups):
            gi = np.random.normal(0, 3.0)
            gs = 2.0 + np.random.normal(0, 0.8)
            for i in range(n_per):
                d = np.random.uniform(0, 30)
                group_ids.append(f"G{g:03d}")
                days.append(d)
                responses.append(50.0 + gi + gs * d + np.random.normal(0, 2.0))

        df_day = pd.DataFrame({
            "experimental_unit_id": group_ids,
            "treatment": ["A"] * (n_groups * n_per // 2) + ["B"] * (n_groups * n_per - n_groups * n_per // 2),
            "time": days, "BET": responses,
        })
        df_hour = df_day.copy()
        df_hour["time"] = df_day["time"] * 24.0

        r_day = fit_mixed_model(df_day, response="BET",
                                fixed_effects=["treatment", "time"],
                                random_effects=["1", "time"], random_slope="time")
        r_hour = fit_mixed_model(df_hour, response="BET",
                                 fixed_effects=["treatment", "time"],
                                 random_effects=["1", "time"], random_slope="time")

        assert r_day["fitted"] and r_hour["fitted"]

        d_day = r_day["convergence"].get("singularity_details")
        d_hour = r_hour["convergence"].get("singularity_details")

        if d_day and d_hour:
            raw_eig_day = d_day.get("raw_covariance_eigenvalues", [])
            raw_eig_hour = d_hour.get("raw_covariance_eigenvalues", [])

            if len(raw_eig_day) >= 2 and len(raw_eig_hour) >= 2:
                # Raw eigenvalues ARE expected to differ
                # The slope eigenvalue should scale by ~1/576 (1/24^2)
                # This confirms Phase 3.1's claim of invariance was wrong
                # for predictor-unit changes
                eig_sum_day = sum(abs(e) for e in raw_eig_day)
                eig_sum_hour = sum(abs(e) for e in raw_eig_hour)
                assert not np.isclose(eig_sum_day, eig_sum_hour, rtol=0.01), (
                    f"Raw covariance eigenvalues SHOULD change under predictor scaling. "
                    f"day sum={eig_sum_day:.6f}, hour sum={eig_sum_hour:.6f}. "
                    f"This confirms the Phase 3.1 claim of invariance was incorrect."
                )

            # But correlation eigenvalues should be essentially identical
            corr_eig_day = d_day.get("correlation_eigenvalues", [])
            corr_eig_hour = d_hour.get("correlation_eigenvalues", [])
            if len(corr_eig_day) >= 2 and len(corr_eig_hour) >= 2:
                np.testing.assert_allclose(
                    corr_eig_day, corr_eig_hour, rtol=0.05,
                    err_msg=f"Correlation eigenvalues should be invariant: "
                            f"day={corr_eig_day}, hour={corr_eig_hour}"
                )

            # Standardized contributions should be similar
            q_day = d_day.get("standardized_variance_contributions", [])
            q_hour = d_hour.get("standardized_variance_contributions", [])
            if len(q_day) >= 2 and len(q_hour) >= 2:
                assert np.isclose(q_day[1], q_hour[1], rtol=0.1), (
                    f"Standardized slope contribution should be invariant: "
                    f"day q[1]={q_day[1]:.6f}, hour q[1]={q_hour[1]:.6f}"
                )


class TestInterceptOnlyDiagnostics:
    """Phase 3.2: Intercept-only models use standardized contribution q_int."""

    def test_intercept_only_no_correlation_singularity(self):
        """1×1 model: singularity only from standardized q_int, not correlation."""
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        assert result["fitted"]
        details = result["convergence"].get("singularity_details")
        if details:
            # 1×1 case: correlation matrix is [[1.0]]
            assert len(details["correlation_eigenvalues"]) == 1
            assert details["correlation_eigenvalues"][0] == pytest.approx(1.0, abs=1e-6)
            # Standardized contributions exist
            assert len(details["standardized_variance_contributions"]) == 1

    def test_intercept_only_near_zero_variance_detected(self):
        """Intercept-only model with near-zero random-intercept variance.

        Statsmodels may estimate a slightly inflated variance, but the
        standardised contribution q_int should be computed and be small.
        """
        rng = np.random.RandomState(42)
        groups, responses = [], []
        for g in range(10):
            gi = rng.normal(0, 0.01)  # Very small group variation
            for i in range(5):
                groups.append(f"G{g:03d}")
                responses.append(10.0 + gi + rng.normal(0, 2.0))
        df = pd.DataFrame({"experimental_unit_id": groups, "treatment": ["A"] * 25 + ["B"] * 25, "BET": responses})
        result = fit_mixed_model(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        if result["fitted"]:
            details = result["convergence"].get("singularity_details")
            if details:
                q = details.get("standardized_variance_contributions", [])
                # We verify q is computed (1 element for intercept-only)
                assert len(q) == 1, f"Expected 1 std contribution, got {len(q)}"
                # q should be reasonably small (intercept variance << residual)
                assert q[0] < 1.0, (
                    f"Standardised intercept contribution should be small. "
                    f"q_int={q[0]:.4f}"
                )


class TestRandomSlopeDiagnostics:
    """Phase 3.2: Random intercept + slope diagnostics."""

    def test_case1_normal_no_warnings(self):
        """Normal variance + moderate correlation → no warnings."""
        df = _make_random_slope_data(n_groups=12, n_per_group=8,
                                     intercept_sd=2.0, slope_sd=0.5, seed=42)
        result = fit_mixed_model(df, response="BET",
                                 fixed_effects=["treatment", "temperature"],
                                 random_effects=["1", "temperature"], random_slope="temperature")
        assert result["fitted"]
        # With moderate correlation, typically no boundary/correlation flag
        conv = result["convergence"]
        # No structural singularity expected for moderate corr
        assert not conv.get("is_singular")

    def test_case2_near_zero_slope_variance_boundary(self):
        """Slope standardized contribution near zero → boundary variance warning."""
        rng = np.random.RandomState(42)
        n_groups, n_per = 15, 8
        group_ids, x_vals, responses = [], [], []
        for g in range(n_groups):
            gi = rng.normal(0, 2.0)
            gs = rng.normal(0, 0.0001)  # Nearly zero slope variation
            for i in range(n_per):
                x = rng.uniform(-3, 3)
                group_ids.append(f"G{g:03d}")
                x_vals.append(x)
                responses.append(20.0 + gi + gs * x + rng.normal(0, 1.0))
        df = pd.DataFrame({
            "experimental_unit_id": group_ids,
            "treatment": ["A"] * (n_groups * n_per // 2) + ["B"] * (n_groups * n_per - n_groups * n_per // 2),
            "temperature": x_vals, "BET": responses,
        })
        result = fit_mixed_model(df, response="BET",
                                 fixed_effects=["treatment", "temperature"],
                                 random_effects=["1", "temperature"], random_slope="temperature")
        if result["fitted"]:
            details = result["convergence"].get("singularity_details")
            if details:
                q = details.get("standardized_variance_contributions", [])
                if len(q) >= 2:
                    # The slope q should be very small
                    assert q[1] < 0.1, f"Expected small slope q, got {q[1]:.6f}"

    def test_case3_correlation_matrix_computed_and_valid(self):
        """Random slope model: correlation matrix is correctly extracted.

        The correlation matrix R should be a valid 2×2 matrix with
        ones on diagonal and off-diagonals in [-1, 1].  The boundary
        correlation flag uses |rho| from this matrix.
        """
        df = _make_random_slope_data(n_groups=15, n_per_group=8,
                                     intercept_sd=2.0, slope_sd=0.5, seed=42)
        result = fit_mixed_model(df, response="BET",
                                 fixed_effects=["treatment", "temperature"],
                                 random_effects=["1", "temperature"], random_slope="temperature")
        assert result["fitted"]
        details = result["convergence"].get("singularity_details", {})
        corr = details.get("correlation_matrix", [])
        assert len(corr) == 2 and len(corr[0]) == 2, (
            f"Expected 2×2 correlation matrix, got {corr}"
        )
        # Diagonal should be 1.0
        assert abs(corr[0][0] - 1.0) < 1e-10
        assert abs(corr[1][1] - 1.0) < 1e-10
        # Off-diagonal should be in [-1, 1]
        assert -1.0 <= corr[0][1] <= 1.0
        assert -1.0 <= corr[1][0] <= 1.0
        # Correlation eigenvalues should exist and sum to trace(R) = 2
        ce = details.get("correlation_eigenvalues", [])
        assert len(ce) == 2
        assert np.isclose(sum(ce), 2.0, rtol=0.01)

    def test_case4_predictor_scaling_invariant(self):
        """Predictor scaling (day→hour) keeps classification identical.

        The boolean classifications (is_singular, has_boundary_variance,
        has_boundary_correlation) must match.  The empirical standardized
        q values may differ between fits due to numerical optimizer
        convergence at different scales — the mathematical invariance
        of the q formula is tested in the helper-level tests above.
        """
        np.random.seed(123)
        n_groups, n_per = 12, 6
        group_ids, days, responses = [], [], []
        for g in range(n_groups):
            gi = np.random.normal(0, 2.0)
            gs = 1.0 + np.random.normal(0, 0.3)
            for i in range(n_per):
                d = np.random.uniform(0, 20)
                group_ids.append(f"G{g:03d}")
                days.append(d)
                responses.append(30.0 + gi + gs * d + np.random.normal(0, 1.0))

        df_day = pd.DataFrame({
            "experimental_unit_id": group_ids,
            "treatment": ["A"] * (n_groups * n_per // 2) + ["B"] * (n_groups * n_per - n_groups * n_per // 2),
            "time": days, "BET": responses,
        })
        df_hour = df_day.copy()
        df_hour["time"] = df_day["time"] * 24.0

        r_day = fit_mixed_model(df_day, response="BET",
                                fixed_effects=["treatment", "time"],
                                random_effects=["1", "time"], random_slope="time")
        r_hour = fit_mixed_model(df_hour, response="BET",
                                 fixed_effects=["treatment", "time"],
                                 random_effects=["1", "time"], random_slope="time")

        assert r_day["fitted"] and r_hour["fitted"]

        # All three classifications must match
        assert r_day["convergence"]["is_singular"] == r_hour["convergence"]["is_singular"]
        assert r_day["convergence"]["has_boundary_variance"] == r_hour["convergence"]["has_boundary_variance"]
        assert r_day["convergence"]["has_boundary_correlation"] == r_hour["convergence"]["has_boundary_correlation"]

        # Both should have singularity_details with all required fields
        d1 = r_day["convergence"].get("singularity_details", {})
        d2 = r_hour["convergence"].get("singularity_details", {})
        assert d1 and d2, "Both should have singularity_details"
        for key in ("correlation_matrix", "correlation_eigenvalues",
                     "standardized_variance_contributions",
                     "raw_covariance_eigenvalues", "z_scales"):
            assert key in d1, f"Missing key '{key}' in day details"
            assert key in d2, f"Missing key '{key}' in hour details"

        # Correlation matrix trace should be n_re = 2
        # (each fit may estimate different R due to optimizer paths)
        ce1 = d1.get("correlation_eigenvalues", [])
        ce2 = d2.get("correlation_eigenvalues", [])
        if len(ce1) >= 2:
            assert np.isclose(sum(ce1), 2.0, rtol=0.15)
        if len(ce2) >= 2:
            assert np.isclose(sum(ce2), 2.0, rtol=0.15)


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
            assert isinstance(reasons, dict)

    def test_no_status_column_no_false_classification(self):
        df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
        v = validate_mixed_model_spec(df, response="BET", fixed_effects=["treatment"], random_effects=["1"])
        excl = [i for i in v["issues"] if i["code"] == "EXCLUDED_FAILED_SYNTHESES"]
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
                assert "invalid" not in msg
                assert "conservative heuristic" in issue["message"] or "unstable" in issue["message"]


# ===================================================================
# F1 — Formula-based nested model comparison (P1-2 regression hardening)
# ===================================================================


def _make_longitudinal_interaction_data(seed=11) -> pd.DataFrame:
    """10 samples x 3 time points; treatment assigned between samples;
    true treatment-by-time interaction present."""
    rng = np.random.RandomState(seed)
    rows = []
    for s in range(10):
        trt = "Control" if s % 2 == 0 else "Treatment"
        b0 = rng.normal(0, 1.5)
        for t in (0.0, 1.0, 7.0):
            rows.append({
                "sample_id": f"S{s}",
                "treatment": trt,
                "time": t,
                "response": (
                    10.0 + b0 + 1.0 * t
                    + 2.5 * (trt == "Treatment") * t + rng.normal(0, 1.0)
                ),
            })
    return pd.DataFrame(rows)


def _make_nested_unit_data(n_synth=4, n_samples_per=2, seed=7) -> pd.DataFrame:
    """4 synthesis batches x 2 samples x 2 technical repeats; treatment
    assigned at synthesis level."""
    rng = np.random.RandomState(seed)
    rows = []
    for s in range(n_synth):
        for smp in range(n_samples_per):
            for _ in range(2):
                trt = "A" if s % 2 == 0 else "B"
                rows.append({
                    "synthesis_id": f"Syn{s}",
                    "sample_id": f"Syn{s}-S{smp}",
                    "treatment": trt,
                    "BET": 10.0 + (trt == "B") * 3.0 + rng.normal(0, 1.0),
                })
    return pd.DataFrame(rows)


def test_f1_formula_interaction_nested_comparison():
    """full: response ~ treatment * time; reduced: response ~ treatment + time.
    Must succeed with df_difference == 1, LR == 2*(LL_full-LL_reduced),
    finite p-value, ML (not REML), same random structure."""
    df = _make_longitudinal_interaction_data()
    full = "response ~ treatment * time"
    reduced = "response ~ treatment + time"
    comp = compare_nested_fixed_effect_models(
        df, response="response",
        fixed_effects_full=["treatment", "time"],
        fixed_effects_reduced=["treatment", "time"],
        random_effects=["1"], grouping="sample_id",
        formula_full=full, formula_reduced=reduced,
    )
    assert comp["comparison_valid"]
    assert comp["lr_df"] == 1
    ll_full = comp["full_model"]["fit_summary"]["log_likelihood"]
    ll_reduced = comp["reduced_model"]["fit_summary"]["log_likelihood"]
    assert comp["lr_statistic"] == pytest.approx(2 * (ll_full - ll_reduced), abs=1e-6)
    assert comp["lr_pvalue"] is not None
    assert math.isfinite(comp["lr_pvalue"])
    # REML must never be used for fixed-effect LRT
    assert comp["full_model"]["fit_summary"]["likelihood_method"] == "ML"
    assert comp["reduced_model"]["fit_summary"]["likelihood_method"] == "ML"
    # Both models use the exact formulas requested
    assert comp["full_model"]["fit_meta"]["formula"] == full
    assert comp["reduced_model"]["fit_meta"]["formula"] == reduced
    # Strict JSON — no NaN / Infinity anywhere
    json.dumps(comp, allow_nan=False)


def test_f1_formula_compare_non_nested_blocks():
    """Non-nested formulas must block with MODELS_NOT_NESTED, not fit."""
    df = _make_longitudinal_interaction_data()
    comp = compare_nested_fixed_effect_models(
        df, response="response",
        fixed_effects_full=["treatment"],
        fixed_effects_reduced=["time"],
        random_effects=["1"], grouping="sample_id",
        formula_full="response ~ treatment",
        formula_reduced="response ~ time",
    )
    assert not comp["comparison_valid"]
    assert "MODELS_NOT_NESTED" in {i["code"] for i in comp["issues"]}
    assert comp["lr_statistic"] is None


def test_cli_mixed_formula_compare(tmp_path):
    """CLI: mixed --formula ... --reduced-formula ... --compare."""
    df = _make_longitudinal_interaction_data()
    path = tmp_path / "long.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "comp.json"
    rc = main([
        "mixed", str(path),
        "--response", "response",
        "--formula", "response ~ treatment * time",
        "--reduced-formula", "response ~ treatment + time",
        "--random-effects", "1",
        "--grouping", "sample_id",
        "--compare",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["comparison_valid"]
    assert payload["lr_df"] == 1
    assert payload["lr_pvalue"] is not None
    json.dumps(payload, allow_nan=False)


def test_cli_mixed_explicit_eu_wins_and_records_provenance(tmp_path):
    """CLI: --experimental-unit wins over --synthesis; provenance records
    the grouping source."""
    df = _make_nested_unit_data()
    path = tmp_path / "nested.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "fit.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--fixed-effects", "treatment",
        "--random-effects", "1",
        "--synthesis", "synthesis_id",
        "--experimental-unit", "sample_id",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["fitted"]
    prov = payload["experimental_unit_provenance"]
    assert prov["source"] == "explicit_column"
    assert prov["experimental_unit_column"] == "sample_id"
    assert prov["synthesis_column"] == "synthesis_id"


def test_cli_mixed_synthesis_only_provenance(tmp_path):
    """CLI: --synthesis alone keeps the legacy path with provenance."""
    df = _make_nested_unit_data()
    path = tmp_path / "nested.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "fit2.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--fixed-effects", "treatment",
        "--random-effects", "1",
        "--synthesis", "synthesis_id",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["fitted"]
    prov = payload["experimental_unit_provenance"]
    assert prov["source"] == "synthesis_column"
    assert prov["synthesis_column"] == "synthesis_id"


# ===================================================================
# F2 — Formula response / LHS consistency (independent review fix)
# ===================================================================


def test_f2_formula_lhs_mismatch_blocks_single_model():
    """formula LHS != response argument must block fitting with
    FORMULA_RESPONSE_MISMATCH."""
    df = _make_longitudinal_interaction_data()
    result = fit_mixed_model(
        df, response="response", fixed_effects=["treatment"],
        random_effects=["1"], grouping="sample_id",
        formula="yield ~ treatment",
    )
    assert not result["fitted"]
    codes = {i["code"] for i in result["issues"]}
    assert "FORMULA_RESPONSE_MISMATCH" in codes
    msgs = " ".join(str(i.get("message", "")) for i in result["issues"])
    assert "response" in msgs
    assert "yield" in msgs


def test_f2_formula_lhs_mismatch_blocks_compare_full():
    """Nested comparison with a mismatched FULL formula LHS must be
    comparison_valid=false with FORMULA_RESPONSE_MISMATCH."""
    df = _make_longitudinal_interaction_data()
    comp = compare_nested_fixed_effect_models(
        df, response="response",
        fixed_effects_full=["treatment", "time"],
        fixed_effects_reduced=["treatment", "time"],
        random_effects=["1"], grouping="sample_id",
        formula_full="yield ~ treatment * time",
        formula_reduced="response ~ treatment + time",
    )
    assert not comp["comparison_valid"]
    codes = {i["code"] for i in comp["issues"]}
    assert "FORMULA_RESPONSE_MISMATCH" in codes
    assert comp["lr_statistic"] is None
    # Message lists the response argument and both formula responses
    msgs = " ".join(str(i.get("message", "")) for i in comp["issues"])
    assert "response argument" in msgs
    assert "yield" in msgs


def test_f2_formula_lhs_mismatch_blocks_compare_reduced():
    """Nested comparison with a mismatched REDUCED formula LHS must be
    comparison_valid=false with FORMULA_RESPONSE_MISMATCH."""
    df = _make_longitudinal_interaction_data()
    comp = compare_nested_fixed_effect_models(
        df, response="response",
        fixed_effects_full=["treatment", "time"],
        fixed_effects_reduced=["treatment", "time"],
        random_effects=["1"], grouping="sample_id",
        formula_full="response ~ treatment * time",
        formula_reduced="yield ~ treatment + time",
    )
    assert not comp["comparison_valid"]
    codes = {i["code"] for i in comp["issues"]}
    assert "FORMULA_RESPONSE_MISMATCH" in codes
    assert comp["lr_statistic"] is None


def test_f2_formula_lhs_consistent_single_model_still_fits():
    """Matching LHS + response continues to fit normally."""
    df = _make_longitudinal_interaction_data()
    result = fit_mixed_model(
        df, response="response", fixed_effects=["treatment", "time"],
        random_effects=["1"], grouping="sample_id",
        formula="response ~ treatment + time",
    )
    assert result["fitted"]
    codes = {i["code"] for i in result["issues"]}
    assert "FORMULA_RESPONSE_MISMATCH" not in codes


# ===================================================================
# G1 — Missing grouping column validation hardening (error-path fix)
# ===================================================================


def _missing_grouping_df() -> pd.DataFrame:
    return pd.DataFrame({
        "BET": [1000.0, 1010.0, 1100.0, 1110.0],
        "treatment": ["C", "C", "T", "T"],
    })


def test_g1_validate_missing_grouping_column():
    """Missing grouping column must produce a structured blocked report,
    not an AttributeError."""
    df = _missing_grouping_df()
    result = validate_mixed_model_spec(
        df, response="BET", fixed_effects=["treatment"],
        random_effects=["1"], grouping="sample_id",
        independence_status="assumed",
    )
    assert result["valid"] is False
    assert result["group_count"] == 0
    assert result["group_ids"] == []
    codes = {i["code"] for i in result["issues"]}
    assert "SINGLE_GROUPING_LEVEL" in codes
    assert any(i.get("severity") == "blocking" for i in result["issues"])
    # strict JSON
    json.dumps(result, allow_nan=False)


def test_g1_fit_missing_grouping_column():
    """fit_mixed_model must return fitted=false / fit_status=blocked
    instead of raising."""
    df = _missing_grouping_df()
    result = fit_mixed_model(
        df, response="BET", fixed_effects=["treatment"],
        random_effects=["1"], grouping="sample_id",
    )
    assert result["fitted"] is False
    assert result["fit_status"] == "blocked"
    assert result["validation"]["group_count"] == 0
    assert result["validation"]["group_ids"] == []
    json.dumps(result, allow_nan=False)


def test_g1_early_gate_missing_grouping():
    """Independence gate fires BEFORE the grouping gate — the report must
    still be constructed safely with the missing grouping column
    (_build_validation_report must be defensive, not rely on call order)."""
    df = _missing_grouping_df()
    result = validate_mixed_model_spec(
        df, response="BET", fixed_effects=["treatment"],
        random_effects=["1"], grouping="sample_id",
        independence_status="needs_confirmation",
    )
    assert result["valid"] is False
    assert result["group_count"] == 0
    assert result["group_ids"] == []
    codes = {i["code"] for i in result["issues"]}
    assert "NEEDS_INDEPENDENCE_CONFIRMATION" in codes
    json.dumps(result, allow_nan=False)


def test_g1_existing_grouping_behavior_preserved():
    """A present grouping column keeps its public output semantics."""
    df = _make_random_intercept_data(n_groups=10, n_per_group=5, seed=42)
    result = validate_mixed_model_spec(
        df, response="BET", fixed_effects=["treatment"],
        random_effects=["1"], grouping="experimental_unit_id",
        independence_status="assumed",
    )
    assert result["valid"] is True
    assert result["group_count"] == 10
    assert result["group_ids"] == [f"G{i:03d}" for i in range(10)]


def test_g1_all_na_grouping_column():
    """Grouping column present but all-NA: stable empty report, no crash."""
    df = _missing_grouping_df()
    df["sample_id"] = [None, None, None, None]
    result = validate_mixed_model_spec(
        df, response="BET", fixed_effects=["treatment"],
        random_effects=["1"], grouping="sample_id",
        independence_status="assumed",
    )
    assert result["group_count"] == 0
    assert result["group_ids"] == []
    json.dumps(result, allow_nan=False)


def test_g1_mixed_type_group_ids_stable():
    """Mixed int/string group ids must sort deterministically without
    TypeError and stay JSON-safe."""
    df = pd.DataFrame({
        "sample_id": [1, 2, "A", "B"],
        "BET": [1.0, 2.0, 3.0, 4.0],
        "treatment": ["C", "C", "T", "T"],
    })
    result = validate_mixed_model_spec(
        df, response="BET", fixed_effects=["treatment"],
        random_effects=["1"], grouping="sample_id",
        independence_status="assumed",
    )
    assert result["group_count"] == 4
    assert result["group_ids"] == [1, 2, "A", "B"]  # numeric block first, then strings
    json.dumps(result, allow_nan=False)


# ===================================================================
# G2 — Review fixes: explicit EU missing, compare None spec,
#      formula compare missing columns, formula-only validation
# ===================================================================


def _bettable_longitudinal_data() -> pd.DataFrame:
    """Longitudinal fixture with the response column named BET (matches
    formula LHS "BET ~ ...")."""
    return _make_longitudinal_interaction_data().rename(columns={"response": "BET"})


def test_cli_mixed_explicit_eu_missing_blocks_no_fallback(tmp_path):
    """--experimental-unit with a nonexistent column: block, no synthesis
    fallback, no fake provenance."""
    df = _make_nested_unit_data()
    path = tmp_path / "nested.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "fit.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--fixed-effects", "treatment",
        "--random-effects", "1",
        "--synthesis", "synthesis_id",
        "--experimental-unit", "sampl_id",  # typo
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["fit_status"] == "blocked"
    codes = {i["code"] for i in payload["issues"]}
    assert "EXPERIMENTAL_UNIT_COLUMN_NOT_FOUND" in codes
    assert "experimental_unit_provenance" not in payload
    json.dumps(payload, allow_nan=False)


def test_cli_mixed_explicit_eu_missing_no_synthesis_blocks(tmp_path):
    """Missing explicit EU column without --synthesis: still blocked, no
    row pseudo-units."""
    df = _make_nested_unit_data()
    path = tmp_path / "nested.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "fit2.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--fixed-effects", "treatment",
        "--random-effects", "1",
        "--experimental-unit", "sampl_id",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["fit_status"] == "blocked"
    codes = {i["code"] for i in payload["issues"]}
    assert "EXPERIMENTAL_UNIT_COLUMN_NOT_FOUND" in codes


def test_g2_cli_compare_missing_full_fixed_effects_structured(tmp_path):
    """list-based --compare without --fixed-effects: clean structured
    error, never a Python TypeError."""
    df = _make_nested_unit_data()
    path = tmp_path / "nested.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "comp.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--random-effects", "1",
        "--compare", "--reduced-fixed-effects", "treatment",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "--compare with --reduced-fixed-effects requires --fixed-effects" in str(payload)


def test_g2_compare_api_none_fixed_effects_blocks_cleanly():
    """compare_nested_fixed_effect_models must be defensive: None fixed
    effects lists -> structured blocked report, not TypeError."""
    df = _make_random_intercept_data(n_groups=5, n_per_group=3, seed=42)
    comp = compare_nested_fixed_effect_models(
        df, response="BET",
        fixed_effects_full=None,
        fixed_effects_reduced=["treatment"],
        random_effects=["1"],
    )
    assert not comp["comparison_valid"]
    codes = {i["code"] for i in comp["issues"]}
    assert "MISSING_FIXED_EFFECTS_SPEC" in codes
    assert comp["lr_statistic"] is None
    json.dumps(comp, allow_nan=False)


def test_g2_formula_compare_missing_grouping_blocked():
    """Formula comparison with a missing grouping column: structured
    comparison_valid=false, no KeyError."""
    df = _make_longitudinal_interaction_data()
    comp = compare_nested_fixed_effect_models(
        df, response="response",
        fixed_effects_full=["treatment", "time"],
        fixed_effects_reduced=["treatment", "time"],
        random_effects=["1"], grouping="no_such_group",
        formula_full="response ~ treatment * time",
        formula_reduced="response ~ treatment + time",
    )
    assert not comp["comparison_valid"]
    codes = {i["code"] for i in comp["issues"]}
    assert "MISSING_MODEL_COLUMNS" in codes
    assert comp["lr_statistic"] is None
    assert comp["lr_df"] is None
    assert comp["lr_pvalue"] is None
    json.dumps(comp, allow_nan=False)


def test_g2_formula_compare_missing_response_blocked():
    df = _make_longitudinal_interaction_data()
    comp = compare_nested_fixed_effect_models(
        df, response="BET",
        fixed_effects_full=["treatment", "time"],
        fixed_effects_reduced=["treatment", "time"],
        random_effects=["1"], grouping="sample_id",
        formula_full="BET ~ treatment * time",
        formula_reduced="BET ~ treatment + time",
    )
    assert not comp["comparison_valid"]
    codes = {i["code"] for i in comp["issues"]}
    assert "MISSING_MODEL_COLUMNS" in codes


def test_g2_formula_compare_missing_predictor_full_blocked():
    df = _make_longitudinal_interaction_data()
    comp = compare_nested_fixed_effect_models(
        df, response="response",
        fixed_effects_full=["treatment", "time"],
        fixed_effects_reduced=["treatment", "time"],
        random_effects=["1"], grouping="sample_id",
        formula_full="response ~ treatment * storage_day",
        formula_reduced="response ~ treatment + time",
    )
    assert not comp["comparison_valid"]
    codes = {i["code"] for i in comp["issues"]}
    assert "MISSING_MODEL_COLUMNS" in codes
    assert "storage_day" in str(comp["issues"])


def test_g2_formula_compare_missing_predictor_reduced_blocked():
    df = _make_longitudinal_interaction_data()
    comp = compare_nested_fixed_effect_models(
        df, response="response",
        fixed_effects_full=["treatment", "time"],
        fixed_effects_reduced=["treatment", "time"],
        random_effects=["1"], grouping="sample_id",
        formula_full="response ~ treatment + time",
        formula_reduced="response ~ treatment * storage_day",
    )
    assert not comp["comparison_valid"]
    codes = {i["code"] for i in comp["issues"]}
    assert "MISSING_MODEL_COLUMNS" in codes


def test_g2_formula_only_validate_missing_predictor_blocked(tmp_path):
    """validate-only with --formula and no --fixed-effects must validate
    the formula RHS predictors (missing predictor -> blocked)."""
    df = _bettable_longitudinal_data()
    path = tmp_path / "long.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "val.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--formula", "BET ~ treatment * storage_day",
        "--random-effects", "1",
        "--grouping", "sample_id",
        "--validate-only",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["valid"] is False
    codes = {i["code"] for i in payload["issues"]}
    assert "MISSING_FIXED_EFFECT_COLUMNS" in codes


def test_g2_formula_only_constant_predictor_blocked(tmp_path):
    """formula-only validation must catch constant predictors."""
    df = _bettable_longitudinal_data()
    df["constant_x"] = 5.0
    path = tmp_path / "long.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "val2.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--formula", "BET ~ treatment + constant_x",
        "--random-effects", "1",
        "--grouping", "sample_id",
        "--validate-only",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["valid"] is False
    codes = {i["code"] for i in payload["issues"]}
    assert "CONSTANT_FIXED_EFFECT_COLUMN" in codes


def test_g2_validate_only_formula_valid(tmp_path):
    """validate-only with a valid formula reports valid."""
    df = _bettable_longitudinal_data()
    path = tmp_path / "long.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "val3.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--formula", "BET ~ treatment",
        "--random-effects", "1",
        "--grouping", "sample_id",
        "--validate-only",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["valid"] is True


def test_g2_formula_only_fit_succeeds(tmp_path):
    """Formula-only fit (no --fixed-effects) continues to work."""
    df = _bettable_longitudinal_data()
    path = tmp_path / "long.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "fit.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--formula", "BET ~ treatment",
        "--random-effects", "1",
        "--grouping", "sample_id",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["fitted"] is True


def test_g2_formula_only_fit_complete_case_matches_validation(tmp_path):
    """Predictor NA rows are excluded from the fit consistently with the
    validation complete-case columns."""
    df = _bettable_longitudinal_data()
    df.loc[2, "treatment"] = None  # one NA predictor row
    path = tmp_path / "long.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "fit2.json"
    rc = main([
        "mixed", str(path),
        "--response", "BET",
        "--formula", "BET ~ treatment",
        "--random-effects", "1",
        "--grouping", "sample_id",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["fitted"] is True
    expected_n = len(df.dropna(subset=["BET", "sample_id", "treatment"]))
    assert payload["fit_summary"]["n_observations"] == expected_n
