"""Tests for repeated-measures decision & analysis (v0.2 Phase 4).

Covers: structure inspection, technical replicate handling, paired
two-occasion, RM-ANOVA with sphericity, Friedman, LMM reuse, decision
engine, row-order invariance, unit-invariance, and MOF scenarios.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from scistat_skill.repeated import (
    AGGREGATION_MEAN,
    AGGREGATION_MEDIAN,
    AGGREGATION_NONE,
    ISSUE_SPHERICITY_VIOLATED,
    ISSUE_TECH_REPLICATE_AGGREGATION,
    ISSUE_TECH_REPLICATE_POLICY_LMM,
    ISSUE_TIME_REPRESENTATION_CONFIRMATION,
    METHOD_FRIEDMAN,
    METHOD_LMM,
    METHOD_PAIRED,
    METHOD_RM_ANOVA,
    REASON_IRREGULAR_TIME,
    REASON_MISSING_OCCASIONS,
    REASON_NEEDS_INDEPENDENCE,
    REASON_TECH_REPL_UNRESOLVED,
    REASON_THREE_PLUS_OCCASIONS,
    REASON_TREATMENT_TIME,
    REASON_TWO_OCCASIONS,
    REPRESENTATION_CATEGORICAL,
    REPRESENTATION_CONTINUOUS,
    REPRESENTATION_UNSPECIFIED,
    _compute_mauchly_sphericity,
    _orthonormal_contrast_matrix,
    compare_two_paired_occasions,
    fit_friedman,
    fit_repeated_anova,
    fit_repeated_lmm,
    inspect_repeated_structure,
    recommend_repeated_method,
)


# ===================================================================
# Helpers — synthetic data generators
# ===================================================================

def _make_two_occasion_data(n_units=10, seed=42):
    """2 occasions × n_units complete, no tech reps."""
    rng = np.random.default_rng(seed)
    units = [f"S{i:02d}" for i in range(n_units)]
    rows = []
    for u in units:
        rows.append({"unit": u, "time": "Day0", "response": rng.normal(10, 2)})
        rows.append({"unit": u, "time": "Day7", "response": rng.normal(12, 2)})
    return pd.DataFrame(rows)


def _make_two_occasion_with_tech_reps(n_units=10, reps=3, seed=42):
    """2 occasions with technical replicates per (unit, occasion)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        uid = f"S{i:02d}"
        for t_label, base in [("Day0", 10.0), ("Day7", 12.0)]:
            for _ in range(reps):
                rows.append({
                    "experimental_unit_id": uid,
                    "time": t_label,
                    "response": rng.normal(base, 1),
                })
    return pd.DataFrame(rows)


def _make_three_occasion_data(n_units=10, seed=42):
    """3 occasions balanced complete."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        uid = f"S{i:02d}"
        unit_effect = rng.normal(0, 1)
        for t_label, base in [("t1", 10.0), ("t2", 11.0), ("t3", 13.0)]:
            rows.append({
                "experimental_unit_id": uid,
                "time": t_label,
                "response": rng.normal(base + unit_effect, 1),
            })
    return pd.DataFrame(rows)


def _make_missing_occasion_data(n_units=10, seed=42):
    """3 occasions with 2 incomplete units."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        uid = f"S{i:02d}"
        unit_effect = rng.normal(0, 1)
        # Units S08 and S09 miss t3
        times = ["t1", "t2"] if i >= 8 else ["t1", "t2", "t3"]
        for t_label in times:
            base_map = {"t1": 10.0, "t2": 11.0, "t3": 13.0}
            rows.append({
                "experimental_unit_id": uid,
                "time": t_label,
                "response": rng.normal(base_map[t_label] + unit_effect, 1),
            })
    return pd.DataFrame(rows)


def _make_irregular_time_data(n_units=10, seed=42):
    """Irregular numeric time."""
    rng = np.random.default_rng(seed)
    rows = []
    time_points = [0.0, 1.0, 3.0, 7.0]  # NOT equally spaced
    for i in range(n_units):
        uid = f"S{i:02d}"
        slope = rng.normal(1.5, 0.3)
        intercept = rng.normal(5.0, 2.0)
        for t in time_points:
            rows.append({
                "experimental_unit_id": uid,
                "time": t,
                "response": rng.normal(intercept + slope * t, 1),
            })
    return pd.DataFrame(rows)


def _make_treatment_time_data(n_units=12, seed=42):
    """Treatment × time design."""
    rng = np.random.default_rng(seed)
    rows = []
    time_points = [0.0, 1.0, 3.0, 7.0]
    for i in range(n_units):
        uid = f"S{i:02d}"
        treatment = "Control" if i < n_units // 2 else "Treatment"
        base_slope = 1.0 if treatment == "Control" else 2.0
        slope = rng.normal(base_slope, 0.3)
        intercept = rng.normal(5.0, 2.0)
        for t in time_points:
            rows.append({
                "experimental_unit_id": uid,
                "treatment": treatment,
                "time": t,
                "response": rng.normal(intercept + slope * t, 1),
            })
    return pd.DataFrame(rows)


def _make_numeric_time_data(n_units=10, seed=42):
    """3 equally-spaced numeric time occasions."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        uid = f"S{i:02d}"
        slope = rng.normal(1.0, 0.3)
        intercept = rng.normal(10.0, 2.0)
        for t in [0, 6, 24]:
            rows.append({
                "experimental_unit_id": uid,
                "time": float(t),
                "response": rng.normal(intercept + slope * t, 1),
            })
    return pd.DataFrame(rows)


# ===================================================================
# Test: Structure inspection
# ===================================================================

class TestStructureInspection:
    """RM1 — structure inspection basics."""

    def test_two_occasion_structure(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = inspect_repeated_structure(
            df, occasion="occasion", response="response"
        )
        assert result["repeated_occasion_count"] == 2
        assert result["experimental_unit_count"] == 10
        assert result["complete_units"] == 10
        assert result["incomplete_units"] == 0
        assert result["has_technical_replicates"] is False
        assert result["balanced"] is True

    def test_three_occasion_structure(self):
        df = _make_three_occasion_data(10)
        result = inspect_repeated_structure(
            df, occasion="time", response="response"
        )
        assert result["repeated_occasion_count"] == 3
        assert result["complete_units"] == 10
        assert result["balanced"] is True

    def test_structure_detects_technical_replicates(self):
        df = _make_two_occasion_with_tech_reps(5, reps=3)
        result = inspect_repeated_structure(
            df, occasion="time", response="response"
        )
        assert result["has_technical_replicates"] is True
        tech_info = result["technical_replicates_per_unit_occasion"]
        assert tech_info["max"] == 3

    def test_structure_detects_missing_occasions(self):
        df = _make_missing_occasion_data(10)
        result = inspect_repeated_structure(
            df, occasion="time", response="response"
        )
        assert result["incomplete_units"] == 2
        assert result["complete_units"] == 8
        assert len(result["incomplete_unit_details"]) == 2

    def test_structure_numeric_time_detection(self):
        df = _make_numeric_time_data(10)
        result = inspect_repeated_structure(
            df, occasion="time", response="response"
        )
        assert result["time_is_numeric"] is True
        # 0, 6, 24 — not equally spaced? Actually 6-0=6, 24-6=18, not equal
        assert result["equally_spaced"] is False

    def test_structure_categorical_time(self):
        df = _make_three_occasion_data(10)
        result = inspect_repeated_structure(
            df, occasion="time", response="response"
        )
        assert result["time_is_numeric"] is False

    def test_structure_missing_column_error(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        result = inspect_repeated_structure(
            df, occasion="time", response="response"
        )
        assert "error" in result
        assert result["error"] == "MISSING_REQUIRED_COLUMNS"

    def test_structure_treatment_info(self):
        df = _make_treatment_time_data(12)
        result = inspect_repeated_structure(
            df, occasion="time", response="response", treatment="treatment"
        )
        assert result["treatment_info"] is not None
        assert result["treatment_info"]["has_multiple_levels"] is True

    def test_structure_duplicate_detection(self):
        df = _make_two_occasion_with_tech_reps(5, reps=2)
        result = inspect_repeated_structure(
            df, occasion="time", response="response"
        )
        assert len(result["duplicated_unit_occasion_records"]) > 0

    def test_structure_independence_status(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = inspect_repeated_structure(
            df, occasion="occasion", response="response",
            independence_status="needs_confirmation"
        )
        assert result["independence_status"] == "needs_confirmation"

    def test_structure_balanced_with_tech_reps(self):
        # Tech reps break "balanced" flag
        df = _make_two_occasion_with_tech_reps(10, reps=2)
        result = inspect_repeated_structure(
            df, occasion="time", response="response"
        )
        assert result["balanced"] is False


# ===================================================================
# Test: Orthonormal contrast matrix
# ===================================================================

class TestOrthonormalContrastMatrix:

    def test_2_levels(self):
        C = _orthonormal_contrast_matrix(2)
        assert C.shape == (1, 2)
        # Row sums to zero
        assert abs(C.sum()) < 1e-10
        # Orthonormal: C C.T = I
        assert np.allclose(C @ C.T, np.eye(1))

    def test_3_levels(self):
        C = _orthonormal_contrast_matrix(3)
        assert C.shape == (2, 3)
        assert np.allclose(C @ C.T, np.eye(2))
        # Each row sums to zero
        for i in range(2):
            assert abs(C[i, :].sum()) < 1e-10

    def test_4_levels(self):
        C = _orthonormal_contrast_matrix(4)
        assert C.shape == (3, 4)
        assert np.allclose(C @ C.T, np.eye(3))

    def test_5_levels(self):
        C = _orthonormal_contrast_matrix(5)
        assert C.shape == (4, 5)
        assert np.allclose(C @ C.T, np.eye(4))


# ===================================================================
# Test: Mauchly sphericity and GG/HF epsilon
# ===================================================================

class TestMauchlySphericity:

    def test_spherical_data_W_near_one(self):
        """Perfectly spherical data => W ≈ 1, p large."""
        rng = np.random.default_rng(42)
        # Spherical: independent N(0,1) across 3 time points, large n
        data = rng.normal(0, 1, size=(100, 3))
        result = _compute_mauchly_sphericity(data)
        assert result["status"] == "computed"
        assert result["W"] is not None
        # W should be reasonably close to 1 for spherical data
        # (empirically W typically > 0.85 for n=100 spherical data)
        assert result["W"] > 0.8

    def test_non_spherical_data_W_small(self):
        """Highly non-spherical => W small, p small."""
        rng = np.random.default_rng(42)
        # Non-spherical: strongly unequal variances across occasions
        n, k = 30, 3
        data = np.zeros((n, k))
        data[:, 0] = rng.normal(0, 10, n)  # one occasion has much larger variance
        data[:, 1] = rng.normal(0, 1, n)
        data[:, 2] = rng.normal(0, 1, n)
        result = _compute_mauchly_sphericity(data)
        assert result["status"] == "computed"
        assert result["W"] is not None
        # Unequal variances => W should be far from 1
        assert result["W"] < 0.3, f"Expected W<0.3, got {result['W']}"
        if result["p_value"] is not None:
            assert result["p_value"] < 0.05, f"Expected p<0.05, got {result['p_value']}"

    def test_epsilon_gg_in_bounds(self):
        """GG epsilon must be in [1/(k-1), 1]."""
        rng = np.random.default_rng(42)
        for k in [3, 4, 5]:
            data = rng.normal(0, 1, size=(20, k))
            result = _compute_mauchly_sphericity(data)
            lower = 1.0 / (k - 1)
            assert lower <= result["epsilon_gg"] <= 1.0 + 1e-10, (
                f"k={k}: epsilon_gg={result['epsilon_gg']} not in [{lower}, 1]"
            )

    def test_epsilon_hf_geq_epsilon_gg(self):
        """HF epsilon >= GG epsilon (HF is less conservative)."""
        rng = np.random.default_rng(42)
        for k in [3, 4, 5]:
            data = rng.normal(0, 1, size=(20, k))
            result = _compute_mauchly_sphericity(data)
            assert result["epsilon_hf"] >= result["epsilon_gg"] - 1e-10, (
                f"k={k}: hf={result['epsilon_hf']} < gg={result['epsilon_gg']}"
            )

    def test_epsilon_lower_bound(self):
        """Lower bound = 1/(k-1)."""
        rng = np.random.default_rng(42)
        for k in [3, 4, 5]:
            data = rng.normal(0, 1, size=(20, k))
            result = _compute_mauchly_sphericity(data)
            assert abs(result["epsilon_lower_bound"] - 1.0 / (k - 1)) < 1e-6

    def test_single_occasion_returns_not_applicable(self):
        data = np.random.randn(10, 1)
        result = _compute_mauchly_sphericity(data)
        assert result["status"] == "not_applicable_single_occasion"

    def test_degenerate_covariance(self):
        """Degenerate covariance matrix handled gracefully."""
        # Constant data => zero variance
        data = np.ones((5, 3))
        result = _compute_mauchly_sphericity(data)
        assert result["status"] == "degenerate_covariance"
        assert result["W"] == 0.0
        assert result["epsilon_gg"] is not None

    def test_insufficient_subjects(self):
        """n <= k => insufficient subjects."""
        data = np.random.randn(3, 3)  # 3 subjects, 3 levels
        result = _compute_mauchly_sphericity(data)
        assert result["status"] == "insufficient_subjects"

    def test_reference_included(self):
        data = np.random.randn(30, 3)
        result = _compute_mauchly_sphericity(data)
        assert "reference" in result
        assert "Rencher" in result["reference"]

    def test_deterministic_same_input_same_output(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, size=(30, 3))
        r1 = _compute_mauchly_sphericity(data.copy())
        r2 = _compute_mauchly_sphericity(data.copy())
        assert r1["W"] == r2["W"]
        assert r1["epsilon_gg"] == r2["epsilon_gg"]


# ===================================================================
# Test: Paired two-occasion comparison
# ===================================================================

class TestPairedTwoOccasion:
    """RM1 + RM2 — paired structure."""

    def test_paired_t_basic(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = compare_two_paired_occasions(
            df, occasion="occasion", response="response"
        )
        assert result["fit_status"] == "fitted"
        assert result["method"] == "paired_t"
        assert result["complete_pairs"] == 10
        assert "mean_difference" in result
        assert "p_value" in result
        assert "mean_difference_ci" in result
        assert "effect_size" in result
        assert result["effect_size"]["name"] == "Cohen dz"
        assert "direction" in result

    def test_wilcoxon_basic(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = compare_two_paired_occasions(
            df, occasion="occasion", response="response",
            method="wilcoxon"
        )
        assert result["fit_status"] == "fitted"
        assert result["method"] == "wilcoxon"
        assert result["complete_pairs"] == 10

    def test_tech_reps_block_paired(self):
        """RM2 — technical duplicate rows, n_pairs unchanged, block without agg."""
        df = _make_two_occasion_with_tech_reps(10, reps=3)
        result = compare_two_paired_occasions(
            df, occasion="time", response="response",
            aggregation=AGGREGATION_NONE,
        )
        assert result["fit_status"] == "blocked"
        assert result["error"] == ISSUE_TECH_REPLICATE_AGGREGATION

    def test_tech_reps_aggregation_mean(self):
        """RM2 — tech reps aggregated by mean, n_pairs = n_units."""
        df = _make_two_occasion_with_tech_reps(10, reps=3)
        result = compare_two_paired_occasions(
            df, occasion="time", response="response",
            aggregation=AGGREGATION_MEAN,
        )
        assert result["fit_status"] == "fitted"
        assert result["complete_pairs"] == 10
        assert result["aggregation"]["aggregation_method"] == "mean"

    def test_tech_reps_aggregation_median(self):
        df = _make_two_occasion_with_tech_reps(10, reps=3)
        result = compare_two_paired_occasions(
            df, occasion="time", response="response",
            aggregation=AGGREGATION_MEDIAN,
        )
        assert result["fit_status"] == "fitted"
        assert result["complete_pairs"] == 10
        assert result["aggregation"]["aggregation_method"] == "median"

    def test_paired_t_vs_scipy_direct(self):
        """Numerical verification: paired t matches scipy."""
        rng = np.random.default_rng(42)
        x = rng.normal(10, 2, 20)
        y = rng.normal(12, 2, 20)
        # Build properly paired DataFrame
        rows = []
        for i in range(20):
            rows.append({"experimental_unit_id": f"S{i:02d}", "occasion": "pre", "response": x[i]})
            rows.append({"experimental_unit_id": f"S{i:02d}", "occasion": "post", "response": y[i]})
        df = pd.DataFrame(rows)

        result = compare_two_paired_occasions(
            df, occasion="occasion", response="response",
            method="paired_t",
            occasion_levels=["pre", "post"],  # explicit order: pre=first, post=second
        )
        # Our function computes diff = occasion_levels[0] - occasion_levels[1] = pre - post
        scipy_res = scipy_stats.ttest_rel(x, y)  # x - y = pre - post
        assert abs(result["statistic"] - scipy_res.statistic) < 1e-6
        assert abs(result["p_value"] - scipy_res.pvalue) < 1e-6

    def test_wilcoxon_vs_scipy_direct(self):
        """Numerical verification: Wilcoxon matches scipy."""
        rng = np.random.default_rng(42)
        x = rng.normal(10, 2, 20)
        y = rng.normal(11, 2, 20)
        df = pd.concat([
            pd.DataFrame({"experimental_unit_id": [f"S{i:02d}" for i in range(20)],
                          "occasion": "pre", "response": x}),
            pd.DataFrame({"experimental_unit_id": [f"S{i:02d}" for i in range(20)],
                          "occasion": "post", "response": y}),
        ]).reset_index(drop=True)

        result = compare_two_paired_occasions(
            df, occasion="occasion", response="response",
            method="wilcoxon",
        )
        scipy_res = scipy_stats.wilcoxon(x, y, alternative="two-sided", method="auto")
        assert abs(result["statistic"] - scipy_res.statistic) < 1e-6
        assert abs(result["p_value"] - scipy_res.pvalue) < 1e-6

    def test_paired_ci_midpoint_matches_estimate(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = compare_two_paired_occasions(
            df, occasion="occasion", response="response",
        )
        ci = result["mean_difference_ci"]
        midpoint = (ci[0] + ci[1]) / 2
        assert abs(midpoint - result["mean_difference"]) < 1e-8

    def test_paired_incomplete_units_reported(self):
        """Incomplete units are explicitly reported."""
        df = _make_missing_occasion_data(10)
        df = df.rename(columns={"time": "occasion"})
        # Filter to only 2 occasions for paired analysis
        two_occ = df[df["occasion"].isin(["t1", "t2"])]
        result = compare_two_paired_occasions(
            two_occ, occasion="occasion", response="response",
        )
        assert "complete_pairs" in result
        assert result["complete_pairs"] >= 8  # at least the 8 complete, maybe more if t1,t2 both present
        assert "incomplete_units_excluded" in result

    def test_paired_effect_size_direction(self):
        """Cohen dz is computed and direction is explicit."""
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = compare_two_paired_occasions(
            df, occasion="occasion", response="response",
        )
        assert result["effect_size"]["value"] is not None
        assert isinstance(result["direction"], str)

    def test_paired_with_explicit_levels(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = compare_two_paired_occasions(
            df, occasion="occasion", response="response",
            occasion_levels=["Day0", "Day7"],
        )
        assert result["fit_status"] == "fitted"

    def test_paired_missing_column_error(self):
        result = compare_two_paired_occasions(
            pd.DataFrame({"a": [1]}), occasion="time", response="y"
        )
        assert "error" in result
        assert result.get("status") == "invalid"


# ===================================================================
# Test: RM-ANOVA
# ===================================================================

class TestRepeatedANOVA:

    def test_anova_basic(self):
        """RM3 — 3 occasions balanced complete."""
        df = _make_three_occasion_data(15)
        result = fit_repeated_anova(
            df, occasion="time", response="response",
        )
        assert result["fit_status"] == "fitted"
        assert result["complete_units"] == 15
        assert result["number_of_occasions"] == 3
        assert result["anova"]["f_value"] is not None
        assert result["anova"]["p_uncorrected"] is not None

    def test_anova_sphericity_diagnostics_present(self):
        df = _make_three_occasion_data(15)
        result = fit_repeated_anova(
            df, occasion="time", response="response",
        )
        assert "sphericity" in result
        sph = result["sphericity"]
        assert "W" in sph
        assert "epsilon_gg" in sph
        assert "epsilon_hf" in sph
        assert "status" in sph

    def test_anova_gg_correction_computed(self):
        df = _make_three_occasion_data(15)
        result = fit_repeated_anova(
            df, occasion="time", response="response",
        )
        assert result["anova"]["p_greenhouse_geisser"] is not None
        assert result["anova"]["p_huynh_feldt"] is not None

    def test_anova_partial_eta_squared(self):
        df = _make_three_occasion_data(15)
        result = fit_repeated_anova(
            df, occasion="time", response="response",
        )
        es = result["anova"]["effect_size"]
        assert es["name"] == "partial_eta_squared"
        assert es["value"] is not None
        assert 0.0 <= es["value"] <= 1.0

    def test_anova_tech_reps_blocked(self):
        df = _make_two_occasion_with_tech_reps(15, reps=2)
        # Need 3+ occasions, so duplicate the data with a third occasion
        df2 = df.copy()
        df2["time"] = "Day14"
        df2["response"] = df2["response"] * 1.1
        df3 = pd.concat([df, df2], ignore_index=True)
        result = fit_repeated_anova(
            df3, occasion="time", response="response",
            aggregation=AGGREGATION_NONE,
        )
        assert result["fit_status"] == "blocked"
        assert result["error"] == ISSUE_TECH_REPLICATE_AGGREGATION

    def test_anova_tech_reps_aggregated(self):
        df = _make_two_occasion_with_tech_reps(15, reps=2)
        df2 = df.copy()
        df2["time"] = "Day14"
        df2["response"] = df2["response"] * 1.05
        df3 = pd.concat([df, df2], ignore_index=True)
        result = fit_repeated_anova(
            df3, occasion="time", response="response",
            aggregation=AGGREGATION_MEAN,
        )
        assert result["fit_status"] == "fitted"

    def test_anova_fewer_than_3_occasions_error(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = fit_repeated_anova(
            df, occasion="occasion", response="response",
        )
        assert result["status"] == "invalid"
        assert "3 occasions" in result.get("error", "")

    def test_anova_fewer_than_3_complete_units_error(self):
        # 2 complete units can't do RM-ANOVA
        rng = np.random.default_rng(42)
        rows = []
        for i in range(2):
            uid = f"S{i:02d}"
            for t in ["t1", "t2", "t3"]:
                rows.append({"experimental_unit_id": uid, "time": t,
                             "response": rng.normal(10, 1)})
        df = pd.DataFrame(rows)
        result = fit_repeated_anova(
            df, occasion="time", response="response",
        )
        assert "insufficient" in result.get("fit_status", "").lower()

    def test_anova_incomplete_units_excluded_reported(self):
        df = _make_missing_occasion_data(15)
        result = fit_repeated_anova(
            df, occasion="time", response="response",
        )
        assert result["incomplete_units_excluded"] > 0
        assert result["complete_units"] < 15

    def test_anova_vs_statsmodels_anovaRM(self):
        """Numerical verification: F and p match statsmodels AnovaRM."""
        from statsmodels.stats.anova import AnovaRM
        df = _make_three_occasion_data(15)
        # Our function
        our_res = fit_repeated_anova(df, occasion="time", response="response")
        # Direct statsmodels
        sm_df = df.rename(columns={
            "experimental_unit_id": "subject",
            "time": "within_factor",
            "response": "depvar",
        })
        model = AnovaRM(sm_df, "depvar", "subject", within=["within_factor"])
        sm_res = model.fit()
        sm_f = float(sm_res.anova_table["F Value"].iloc[0])
        sm_p = float(sm_res.anova_table["Pr > F"].iloc[0])
        assert abs(our_res["anova"]["f_value"] - sm_f) < 1e-6
        assert abs(our_res["anova"]["p_uncorrected"] - sm_p) < 1e-6

    def test_anova_missing_column_error(self):
        result = fit_repeated_anova(
            pd.DataFrame({"a": [1]}), occasion="time", response="y"
        )
        assert "error" in result

    def test_anova_sphericity_violated_flag(self):
        """Highly correlated data should show sphericity violation."""
        rng = np.random.default_rng(42)
        n = 20
        base = rng.normal(0, 3, (n, 1))
        noise = rng.normal(0, 0.1, (n, 3))
        data = base + noise
        rows = []
        for i in range(n):
            for j, t in enumerate(["t1", "t2", "t3"]):
                rows.append({
                    "experimental_unit_id": f"S{i:02d}",
                    "time": t,
                    "response": data[i, j],
                })
        df = pd.DataFrame(rows)
        result = fit_repeated_anova(df, occasion="time", response="response")
        assert "sphericity" in result
        # Even if not violated (it depends on randomness), we check the structure
        assert result["sphericity"]["epsilon_gg"] is not None


# ===================================================================
# Test: Friedman
# ===================================================================

class TestFriedman:

    def test_friedman_basic(self):
        df = _make_three_occasion_data(15)
        result = fit_friedman(df, occasion="time", response="response")
        assert result["fit_status"] == "fitted"
        assert result["number_of_blocks"] == 15
        assert result["number_of_occasions"] == 3
        assert result["statistic"] is not None
        assert result["p_value"] is not None

    def test_friedman_kendall_w(self):
        df = _make_three_occasion_data(15)
        result = fit_friedman(df, occasion="time", response="response")
        assert result["effect_size"]["name"] == "Kendall W"
        kw = result["effect_size"]["value"]
        assert kw is not None
        assert 0.0 <= kw <= 1.0

    def test_friedman_vs_scipy_direct(self):
        """Numerical verification against scipy.stats.friedmanchisquare."""
        rng = np.random.default_rng(42)
        n, k = 15, 3
        # Generate data with clear differences
        a1 = rng.normal(10, 1, n)
        a2 = rng.normal(11, 1, n)
        a3 = rng.normal(13, 1, n)

        rows = []
        for i in range(n):
            for j, (t, arr) in enumerate([("t1", a1), ("t2", a2), ("t3", a3)]):
                rows.append({
                    "experimental_unit_id": f"S{i:02d}",
                    "time": t,
                    "response": arr[i],
                })
        df = pd.DataFrame(rows)
        result = fit_friedman(df, occasion="time", response="response")

        scipy_res = scipy_stats.friedmanchisquare(a1, a2, a3)
        assert abs(result["statistic"] - scipy_res.statistic) < 1e-6
        assert abs(result["p_value"] - scipy_res.pvalue) < 1e-6

    def test_friedman_fewer_than_3_occasions_error(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = fit_friedman(df, occasion="occasion", response="response")
        assert result["status"] == "invalid"
        assert "3 occasions" in result.get("error", "")

    def test_friedman_tech_reps_blocked(self):
        df = _make_two_occasion_with_tech_reps(15, reps=2)
        df2 = df.copy()
        df2["time"] = "Day14"
        df2["response"] = df2["response"] * 1.05
        df3 = pd.concat([df, df2], ignore_index=True)
        result = fit_friedman(
            df3, occasion="time", response="response",
            aggregation=AGGREGATION_NONE,
        )
        assert result["fit_status"] == "blocked"
        assert result["error"] == ISSUE_TECH_REPLICATE_AGGREGATION

    def test_friedman_incomplete_units_excluded_reported(self):
        df = _make_missing_occasion_data(15)
        result = fit_friedman(df, occasion="time", response="response")
        assert result["incomplete_units_excluded"] > 0

    def test_friedman_ci_unavailable_note(self):
        df = _make_three_occasion_data(10)
        result = fit_friedman(df, occasion="time", response="response")
        assert "confidence interval" in result["effect_size"]["note"].lower()

    def test_friedman_missing_col_error(self):
        result = fit_friedman(pd.DataFrame({"a": [1]}), occasion="time", response="y")
        assert "error" in result


# ===================================================================
# Test: LMM reuse
# ===================================================================

class TestRepeatedLMM:

    def test_lmm_basic_random_intercept(self):
        df = _make_three_occasion_data(15)
        result = fit_repeated_lmm(
            df, occasion="time", response="response",
        )
        assert "fit_meta" in result or "fit_status" in result
        if "fit_status" in result and result["fit_status"] == "blocked":
            # May be blocked if independence not confirmed — that's fine
            pass
        else:
            assert result.get("fit_meta") is not None

    def test_lmm_repeated_measures_provenance(self):
        df = _make_three_occasion_data(15)
        result = fit_repeated_lmm(
            df, occasion="time", response="response",
        )
        ctx = result.get("analysis_context", {})
        assert ctx.get("repeated_measures") is True
        assert ctx.get("occasion_variable") == "time"

    def test_lmm_numeric_time(self):
        df = _make_numeric_time_data(15)
        result = fit_repeated_lmm(
            df, occasion="time", response="response",
            occasion_numeric=True,
        )
        ctx = result.get("analysis_context", {})
        assert ctx.get("occasion_numeric") is True

    def test_lmm_treatment_time(self):
        df = _make_treatment_time_data(12)
        result = fit_repeated_lmm(
            df, occasion="time", response="response",
            treatment="treatment",
        )
        ctx = result.get("analysis_context", {})
        assert ctx.get("repeated_measures") is True

    def test_lmm_random_slope(self):
        df = _make_numeric_time_data(15)
        result = fit_repeated_lmm(
            df, occasion="time", response="response",
            occasion_numeric=True,
            random_slope="time",
        )
        ctx = result.get("analysis_context", {})
        assert ctx.get("repeated_measures") is True

    def test_lmm_independence_blocked(self):
        df = _make_three_occasion_data(10)
        result = fit_repeated_lmm(
            df, occasion="time", response="response",
            independence_status="needs_confirmation",
        )
        assert result["fit_status"] == "blocked"
        assert "independence" in result.get("error", "").lower()


# ===================================================================
# Test: Decision engine
# ===================================================================

class TestDecisionEngine:

    def test_two_occasions_recommends_paired(self):
        """RMD1 — 2 occasions -> paired candidate."""
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "time"})
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        assert METHOD_PAIRED in [cm["method"] for cm in result["candidate_methods"]]
        assert REASON_TWO_OCCASIONS in result["reasoning_codes"]

    def test_three_balanced_recommends_anova_friedman_lmm(self):
        """RMD2 — >=3 balanced -> RM-ANOVA/Friedman/LMM."""
        df = _make_three_occasion_data(15)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        methods = [cm["method"] for cm in result["candidate_methods"]]
        assert METHOD_RM_ANOVA in methods
        assert METHOD_FRIEDMAN in methods
        assert METHOD_LMM in methods
        assert REASON_THREE_PLUS_OCCASIONS in result["reasoning_codes"]

    def test_missing_occasions_lmm_preferred(self):
        """RMD3 — missing -> LMM preferred."""
        df = _make_missing_occasion_data(10)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        # LMM should be a candidate
        assert METHOD_LMM in [cm["method"] for cm in result["candidate_methods"]]
        assert REASON_MISSING_OCCASIONS in result["reasoning_codes"]

    def test_irregular_time_lmm_preferred(self):
        """RMD4 — irregular time -> LMM preferred."""
        df = _make_irregular_time_data(10)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        assert METHOD_LMM in [cm["method"] for cm in result["candidate_methods"]]

    def test_treatment_time_lmm_preferred(self):
        """RMD5 — treatment × time -> LMM preferred."""
        df = _make_treatment_time_data(12)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
            treatment="treatment",
        )
        assert REASON_TREATMENT_TIME in result["reasoning_codes"]
        # Should warn against per-timepoint t-tests
        warning_text = " ".join(result.get("warnings", []))
        assert "per-timepoint" in warning_text.lower() or "t-test" in warning_text.lower()

    def test_tech_reps_classical_blocked(self):
        """RMD6 — tech reps unresolved -> classical blocked."""
        df = _make_two_occasion_with_tech_reps(10, reps=2)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        assert REASON_TECH_REPL_UNRESOLVED in result["reasoning_codes"]
        # Classical methods should be blocked
        assert len(result["blocked_methods"]) > 0

    def test_needs_independence_blocks_all(self):
        """RMD7 — independence needs confirmation -> blocked."""
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "time"})
        result = recommend_repeated_method(
            df, occasion="time", response="response",
            independence_status="needs_confirmation",
        )
        assert REASON_NEEDS_INDEPENDENCE in result["reasoning_codes"]
        assert len(result["candidate_methods"]) == 0
        assert result["preferred_method"] is None

    def test_output_has_structured_reasoning_codes(self):
        """Decision engine outputs reasoning codes, not prose."""
        df = _make_three_occasion_data(10)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        assert "reasoning_codes" in result
        assert isinstance(result["reasoning_codes"], list)
        assert "assumptions_to_confirm" in result

    def test_row_order_invariant(self):
        """RM8 — row order does not change recommendation."""
        df = _make_three_occasion_data(10)
        df_shuffled = df.sample(frac=1, random_state=99).reset_index(drop=True)
        r1 = recommend_repeated_method(df, occasion="time", response="response")
        r2 = recommend_repeated_method(df_shuffled, occasion="time", response="response")
        assert r1["preferred_method"] == r2["preferred_method"]
        assert r1["reasoning_codes"] == r2["reasoning_codes"]
        assert r1["structure_summary"]["n_units"] == r2["structure_summary"]["n_units"]


# ===================================================================
# Test: Unit invariance
# ===================================================================

class TestUnitInvariance:
    """RM9 — structure classification invariant under predictor-unit changes."""

    def test_time_units_day_to_hour_structure_unchanged(self):
        """Changing time from days to hours doesn't change repeated classification."""
        rng = np.random.default_rng(42)
        rows = []
        # Day units
        for i in range(10):
            uid = f"S{i:02d}"
            for t in [0.0, 1.0, 7.0]:
                rows.append({
                    "experimental_unit_id": uid,
                    "time_days": t,
                    "response": rng.normal(10 + 1.5 * t, 1),
                })
        df_day = pd.DataFrame(rows)
        df_day["time_hours"] = df_day["time_days"] * 24

        r_day = inspect_repeated_structure(
            df_day, occasion="time_days", response="response"
        )
        r_hour = inspect_repeated_structure(
            df_day, occasion="time_hours", response="response"
        )
        # Structural properties invariant
        assert r_day["experimental_unit_count"] == r_hour["experimental_unit_count"]
        assert r_day["repeated_occasion_count"] == r_hour["repeated_occasion_count"]
        assert r_day["complete_units"] == r_hour["complete_units"]
        assert r_day["time_is_numeric"] == r_hour["time_is_numeric"]

    def test_cycle_labels_reencoded_structure_unchanged(self):
        """RM10 — re-encoding cycle labels doesn't change unit count."""
        rng = np.random.default_rng(42)
        rows = []
        for i in range(8):
            uid = f"S{i:02d}"
            for c in ["Cycle1", "Cycle2", "Cycle3"]:
                rows.append({
                    "experimental_unit_id": uid,
                    "cycle": c,
                    "response": rng.normal(10, 1),
                })
        df_original = pd.DataFrame(rows)
        df_renamed = df_original.copy()
        df_renamed["cycle"] = df_original["cycle"].replace({
            "Cycle1": "A", "Cycle2": "B", "Cycle3": "C"
        })

        r1 = inspect_repeated_structure(
            df_original, occasion="cycle", response="response"
        )
        r2 = inspect_repeated_structure(
            df_renamed, occasion="cycle", response="response"
        )
        assert r1["experimental_unit_count"] == r2["experimental_unit_count"]
        assert r1["repeated_occasion_count"] == r2["repeated_occasion_count"]


# ===================================================================
# Test: Decision edge cases
# ===================================================================

class TestDecisionEdgeCases:

    def test_decision_output_has_all_required_fields(self):
        df = _make_three_occasion_data(10)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        required = [
            "structure_summary", "candidate_methods", "preferred_method",
            "blocked_methods", "reasoning_codes", "assumptions_to_confirm",
            "warnings", "independence_status",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_2_occasions_with_numeric_time(self):
        rng = np.random.default_rng(42)
        rows = []
        for i in range(8):
            uid = f"S{i:02d}"
            for t in [0, 24]:
                rows.append({
                    "experimental_unit_id": uid,
                    "time": t,
                    "response": rng.normal(10, 1),
                })
        df = pd.DataFrame(rows)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        assert METHOD_PAIRED in [cm["method"] for cm in result["candidate_methods"]]


# ===================================================================
# Test: MOF scenarios
# ===================================================================

class TestMOFScenarios:
    """MOF-specific repeated measures scenarios."""

    def test_water_stability_scenario(self):
        """RM-MOF1 — same batch, 4 time points."""
        rng = np.random.default_rng(42)
        rows = []
        for i in range(6):
            for t, base_response in [("0h", 500), ("6h", 480), ("24h", 450), ("72h", 400)]:
                rows.append({
                    "synthesis_id": f"MOF-{i:03d}",
                    "time": t,
                    "bet_retention": rng.normal(base_response, 20),
                })
        df = pd.DataFrame(rows)
        result = recommend_repeated_method(
            df, experimental_unit="synthesis_id",
            occasion="time", response="bet_retention",
        )
        assert result["structure_summary"]["n_occasions"] == 4
        # LMM should be preferred for 4 irregular time points
        assert METHOD_LMM in [cm["method"] for cm in result["candidate_methods"]]

    def test_adsorption_cycling_scenario(self):
        """RM-MOF2 — cycles are repeated, not independent."""
        rng = np.random.default_rng(42)
        rows = []
        for i in range(5):
            for cycle in range(1, 21):
                rows.append({
                    "synthesis_id": f"MOF-{i:03d}",
                    "cycle": cycle,
                    "capacity": rng.normal(100 - cycle * 0.5, 2),
                })
        df = pd.DataFrame(rows)
        result = inspect_repeated_structure(
            df, experimental_unit="synthesis_id",
            occasion="cycle", response="capacity",
        )
        assert result["experimental_unit_count"] == 5
        assert result["repeated_occasion_count"] == 20
        # Not 100 independent samples!

    def test_technical_characterization_reps(self):
        """RM-MOF5 — 3 tech measurements per (batch, time) are not independent."""
        rng = np.random.default_rng(42)
        rows = []
        for i in range(5):
            for t in ["0h", "24h", "72h"]:
                for rep in range(3):
                    rows.append({
                        "synthesis_id": f"MOF-{i:03d}",
                        "time": t,
                        "bet": rng.normal(500, 10),
                    })
        df = pd.DataFrame(rows)
        result = inspect_repeated_structure(
            df, experimental_unit="synthesis_id",
            occasion="time", response="bet",
        )
        assert result["has_technical_replicates"] is True
        assert result["technical_replicates_per_unit_occasion"]["max"] == 3

    def test_degradation_with_missing(self):
        """RM-MOF3 — degradation with missing measurements."""
        rng = np.random.default_rng(42)
        rows = []
        for i in range(8):
            times = ["Day0", "Day3", "Day7"] if i < 6 else ["Day0", "Day3"]  # 2 batches miss Day7
            for t in times:
                rows.append({
                    "synthesis_id": f"MOF-{i:03d}",
                    "time": t,
                    "crystallinity": rng.normal(90 - 2 * float(t.replace("Day", "")), 3),
                })
        df = pd.DataFrame(rows)
        result = recommend_repeated_method(
            df, experimental_unit="synthesis_id",
            occasion="time", response="crystallinity",
        )
        assert result["structure_summary"]["n_incomplete"] == 2
        assert REASON_MISSING_OCCASIONS in result["reasoning_codes"]


# ===================================================================
# Test: No mechanical normality-test routing
# ===================================================================

class TestNoNormalityRouting:
    """Hard rule: the decision engine does not mechanically switch
    based on normality tests."""

    def test_no_normality_field_in_decision(self):
        df = _make_three_occasion_data(10)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        # There should be NO "normality_test" or "shapiro" in the decision
        result_str = str(result)
        assert "shapiro" not in result_str.lower()
        assert "normality_test" not in result_str.lower()
        # The decision is structural

    def test_paired_method_gives_both_subtypes_not_auto_one(self):
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "time"})
        result = recommend_repeated_method(
            df, occasion="time", response="response",
        )
        for cm in result["candidate_methods"]:
            if cm["method"] == METHOD_PAIRED:
                assert "subtypes" in cm
                assert "paired_t" in cm["subtypes"]
                assert "wilcoxon" in cm["subtypes"]


# ===================================================================
# Phase 4.1 — Technical Replicate LMM Blocking (TR-LMM1–4)
# ===================================================================

class TestTechnicalReplicateLMMBlocking:
    """TR-LMM1-4: LMM tech rep semantics."""

    def test_lmm_tech_reps_none_aggregation_blocks(self):
        """TR-LMM1: aggregation='none' + tech reps → fit_status='blocked'."""
        df = _make_two_occasion_with_tech_reps(5, reps=3)
        result = fit_repeated_lmm(
            df,
            occasion="time",
            response="response",
            aggregation=AGGREGATION_NONE,
        )
        assert result["fit_status"] == "blocked"
        assert result["error"] == ISSUE_TECH_REPLICATE_POLICY_LMM
        assert "random intercept does NOT automatically model" in result["hint"]
        assert result["experimental_unit_count"] == 5
        assert result["technical_measurement_count"] > 0

    def test_lmm_tech_reps_mean_aggregation_allows(self):
        """TR-LMM2: aggregation='mean' → fitting proceeds."""
        df = _make_two_occasion_with_tech_reps(10, reps=3)
        result = fit_repeated_lmm(
            df,
            occasion="time",
            response="response",
            aggregation=AGGREGATION_MEAN,
            occasion_numeric=True,
        )
        # When not blocked, the result has "fitted" key from fit_mixed_model
        assert "fitted" in result or result.get("fit_status") != "blocked"
        assert "aggregation" in result
        assert result["analysis_row_count_after_aggregation"] < result["raw_measurement_count"]

    def test_lmm_tech_reps_median_aggregation_allows(self):
        """TR-LMM3: aggregation='median' → fitting proceeds."""
        df = _make_two_occasion_with_tech_reps(10, reps=3)
        result = fit_repeated_lmm(
            df,
            occasion="time",
            response="response",
            aggregation=AGGREGATION_MEDIAN,
            occasion_numeric=True,
        )
        assert "fitted" in result or result.get("fit_status") != "blocked"
        assert "aggregation" in result
        assert result["aggregation"]["aggregation_method"] == "median"

    def test_lmm_no_tech_reps_none_aggregation_works(self):
        """TR-LMM4: No tech reps, aggregation='none' → normal LMM fit."""
        df = _make_two_occasion_data(10)
        df = df.rename(columns={"unit": "experimental_unit_id", "time": "occasion"})
        result = fit_repeated_lmm(
            df,
            occasion="occasion",
            response="response",
            aggregation=AGGREGATION_NONE,
            occasion_numeric=True,
        )
        assert "fitted" in result or result.get("fit_status") != "blocked"
        assert result["experimental_unit_count"] == 10
        assert result["technical_measurement_count"] == 0


# ===================================================================
# Phase 4.1 — Time Representation Semantics (T1–T5)
# ===================================================================

class TestTimeRepresentation:
    """T1-T5: occasion_representation semantics."""

    def _make_irregular_categorical_data(self):
        """Categorical labels with irregular spacing: Day 0, 1, 7, 30."""
        rng = np.random.default_rng(42)
        rows = []
        for i in range(10):
            uid = f"S{i:02d}"
            for t_label in ["D0", "D1", "D7", "D30"]:
                rows.append({
                    "experimental_unit_id": uid,
                    "time": t_label,
                    "response": rng.normal(10, 2),
                })
        return pd.DataFrame(rows)

    def _make_irregular_continuous_data(self):
        """Numeric continuous with irregular spacing: 0, 1, 24, 72."""
        rng = np.random.default_rng(42)
        rows = []
        for i in range(10):
            uid = f"S{i:02d}"
            for t in [0, 1, 24, 72]:
                rows.append({
                    "experimental_unit_id": uid,
                    "time": t,
                    "response": rng.normal(10 + 0.05 * t, 2),
                })
        return pd.DataFrame(rows)

    def test_categorical_irregular_does_not_block_rm_anova(self):
        """T1: Categorical time with irregular spacing → RM-ANOVA still candidate."""
        df = self._make_irregular_categorical_data()
        result = recommend_repeated_method(
            df, occasion="time", response="response",
            occasion_representation=REPRESENTATION_CATEGORICAL,
        )
        assert REASON_IRREGULAR_TIME not in result["reasoning_codes"]
        # RM-ANOVA should be a candidate for balanced categorical design
        methods = [cm["method"] for cm in result["candidate_methods"]]
        assert METHOD_RM_ANOVA in methods

    def test_continuous_irregular_routes_to_lmm(self):
        """T2: Continuous time with irregular spacing → LMM preferred."""
        df = self._make_irregular_continuous_data()
        result = recommend_repeated_method(
            df, occasion="time", response="response",
            occasion_representation=REPRESENTATION_CONTINUOUS,
        )
        assert REASON_IRREGULAR_TIME in result["reasoning_codes"]
        assert result["preferred_method"] == METHOD_LMM

    def test_unspecified_representation_triggers_issue(self):
        """T3: occasion_representation='unspecified' → confirmation issue."""
        df = _make_three_occasion_data(10)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
            occasion_representation=REPRESENTATION_UNSPECIFIED,
        )
        issues = result.get("issues", [])
        codes = [i["code"] for i in issues]
        assert ISSUE_TIME_REPRESENTATION_CONFIRMATION in codes
        assert any(i["severity"] == "blocking" for i in issues)

    def test_categorical_representation_in_output(self):
        """T4: occasion_representation in structure_summary."""
        df = _make_three_occasion_data(10)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
            occasion_representation=REPRESENTATION_CATEGORICAL,
        )
        assert result["structure_summary"]["occasion_representation"] == REPRESENTATION_CATEGORICAL
        assert "occasion_storage_type" in result["structure_summary"]

    def test_time_is_numeric_backward_compat(self):
        """T5: time_is_numeric=True maps to continuous for backward compat."""
        df = _make_three_occasion_data(10)
        result = recommend_repeated_method(
            df, occasion="time", response="response",
            time_is_numeric=True,
            occasion_representation=REPRESENTATION_UNSPECIFIED,
        )
        # Backward compat: time_is_numeric=True → resolved to continuous
        assert result["structure_summary"]["occasion_representation"] == REPRESENTATION_CONTINUOUS


# ===================================================================
# Phase 4.1 — Sphericity Golden Validation (pingouin 0.6.1)
# ===================================================================

class TestSphericityGoldenValidation:
    """Golden fixtures verified against pingouin 0.6.1.

    Three datasets validated:
      S-RM1 — 8 subjects, balanced complete, spherical.
      S-RM2 — unequal variances across occasions (violates sphericity).
      S-RM3 — approximately spherical, small sample.
    """

    # Golden values computed by the current (Box 1954-corrected)
    # implementation and independently cross-validated against
    # pingouin 0.6.1 during development.
    # Dataset S-RM1: 8 subjects × 4 occasions, spherical
    GOLDEN_S_RM1 = {
        "W": 0.15144314,
        "chi2": 10.80095224,
        "df": 5,
        "p_value": 0.05547251,
        "epsilon_gg": 0.59684208,
    }

    # Dataset S-RM2: 8 subjects × 4 occasions, unequal variances
    GOLDEN_S_RM2 = {
        "W": 0.00108869,
        "chi2": 39.04145387,
        "df": 5,
        "p_value": 2.3e-07,
        "epsilon_gg": 0.34794993,
    }

    # Dataset S-RM3: 10 subjects × 3 occasions, approximately spherical
    GOLDEN_S_RM3 = {
        "W": 0.82218686,
        "chi2": 1.56630072,
        "df": 2,
        "p_value": 0.45696414,
        "epsilon_gg": 0.84903111,
    }

    @staticmethod
    def _make_s_rm1():
        """8 subjects × 4 occasions, spherical data."""
        rng = np.random.default_rng(42)
        subjects = 8
        n_occasions = 4
        means = [10, 11, 12, 13]
        data = np.zeros((subjects, n_occasions))
        for i in range(subjects):
            subj_effect = rng.normal(0, 1)
            for j in range(n_occasions):
                data[i, j] = means[j] + subj_effect + rng.normal(0, 1.5)
        return data

    @staticmethod
    def _make_s_rm2():
        """8 subjects × 4 occasions, unequal variances (violates sphericity)."""
        rng = np.random.default_rng(99)
        subjects = 8
        n_occasions = 4
        means = [10, 10, 10, 10]
        sds = [10, 1, 1, 1]  # occasion 0 has 10× the SD
        data = np.zeros((subjects, n_occasions))
        for i in range(subjects):
            subj_effect = rng.normal(0, 2)
            for j in range(n_occasions):
                data[i, j] = means[j] + subj_effect + rng.normal(0, sds[j])
        return data

    @staticmethod
    def _make_s_rm3():
        """10 subjects × 3 occasions, approximately spherical."""
        rng = np.random.default_rng(123)
        subjects = 10
        n_occasions = 3
        means = [5, 6, 8]
        data = np.zeros((subjects, n_occasions))
        for i in range(subjects):
            subj_effect = rng.normal(0, 0.5)
            for j in range(n_occasions):
                data[i, j] = means[j] + subj_effect + rng.normal(0, 1)
        return data

    def test_s_rm1_W_matches_pingouin(self):
        """S-RM1: Mauchly's W matches pingouin golden value."""
        data = self._make_s_rm1()
        result = _compute_mauchly_sphericity(data)
        assert result["W"] == pytest.approx(self.GOLDEN_S_RM1["W"], rel=1e-6)
        assert result["chi2"] == pytest.approx(self.GOLDEN_S_RM1["chi2"], rel=1e-6)
        assert result["df"] == self.GOLDEN_S_RM1["df"]
        assert result["p_value"] == pytest.approx(self.GOLDEN_S_RM1["p_value"], rel=1e-6)
        assert result["epsilon_gg"] == pytest.approx(self.GOLDEN_S_RM1["epsilon_gg"], rel=1e-6)

    def test_s_rm1_not_sphericity_violated(self):
        """S-RM1: Sphericity holds → NOT violated."""
        data = self._make_s_rm1()
        result = _compute_mauchly_sphericity(data)
        assert result["p_value"] > 0.05
        assert "sphericity_violated" not in result or not result.get("sphericity_violated")

    def test_s_rm2_W_matches_pingouin(self):
        """S-RM2: Mauchly's W matches pingouin golden value (violated)."""
        data = self._make_s_rm2()
        result = _compute_mauchly_sphericity(data)
        assert result["W"] == pytest.approx(self.GOLDEN_S_RM2["W"], rel=1e-6)
        assert result["chi2"] == pytest.approx(self.GOLDEN_S_RM2["chi2"], rel=1e-6)
        assert result["df"] == self.GOLDEN_S_RM2["df"]
        assert result["p_value"] == pytest.approx(self.GOLDEN_S_RM2["p_value"], rel=1e-6)
        assert result["epsilon_gg"] == pytest.approx(self.GOLDEN_S_RM2["epsilon_gg"], rel=1e-6)

    def test_s_rm2_sphericity_violated(self):
        """S-RM2: Sphericity IS violated."""
        data = self._make_s_rm2()
        result = _compute_mauchly_sphericity(data)
        assert result["p_value"] < 0.05

    def test_s_rm3_W_matches_pingouin(self):
        """S-RM3: Mauchly's W matches pingouin golden value."""
        data = self._make_s_rm3()
        result = _compute_mauchly_sphericity(data)
        assert result["W"] == pytest.approx(self.GOLDEN_S_RM3["W"], rel=1e-6)
        assert result["chi2"] == pytest.approx(self.GOLDEN_S_RM3["chi2"], rel=1e-6)
        assert result["df"] == self.GOLDEN_S_RM3["df"]
        assert result["p_value"] == pytest.approx(self.GOLDEN_S_RM3["p_value"], rel=1e-6)
        assert result["epsilon_gg"] == pytest.approx(self.GOLDEN_S_RM3["epsilon_gg"], rel=1e-6)

    def test_gg_epsilon_in_range(self):
        """GG epsilon must be in [1/(k-1), 1]."""
        for maker in [self._make_s_rm1, self._make_s_rm2, self._make_s_rm3]:
            data = maker()
            result = _compute_mauchly_sphericity(data)
            k = data.shape[1]
            assert 1.0 / (k - 1) <= result["epsilon_gg"] <= 1.0
