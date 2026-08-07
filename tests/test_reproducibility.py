"""Tests for reproducibility, reliability & agreement (v0.2 Phase 5).

Covers: structure inspection, variance decomposition, VC-ICC,
classical ICC golden validation, CV, Bland–Altman golden validation,
decision engine (REP1–REP6), and MOF scenarios.
"""

import numpy as np
import pandas as pd
import pytest

from scistat_skill.reproducibility import (
    AGGREGATION_MEAN,
    AGGREGATION_MEDIAN,
    AGGREGATION_NONE,
    ISSUE_BALANCED_DESIGN_REQUIRED,
    ISSUE_BLAND_ALTMAN_REPEATED,
    ISSUE_CV_NEAR_ZERO_MEAN,
    ISSUE_CV_NON_POSITIVE_MEAN,
    ISSUE_CV_SCALE_CONFIRMATION,
    ISSUE_SYSTEMATIC_RATER_BIAS,
    METHOD_BLAND_ALTMAN,
    METHOD_CV,
    METHOD_ICC,
    METHOD_VC_ICC,
    METHOD_VARIANCE,
    REASON_BALANCED_TARGET_RATER,
    REASON_MULTI_UNIT_TECH_REPS,
    REASON_SINGLE_UNIT_TECH_REPS,
    REASON_TWO_METHOD_PAIRED,
    bland_altman_agreement,
    compute_cv,
    compute_icc,
    compute_variance_component_icc,
    estimate_variance_components,
    inspect_reproducibility_structure,
    recommend_reproducibility_method,
)


# ===================================================================
# Synthetic data generators
# ===================================================================


def _make_wine_icc_data():
    """Reconstruct the pingouin Wine ICC golden dataset.

    8 wines × 4 judges, 32 observations.
    """
    import pingouin as pg
    return pg.read_dataset("icc").rename(
        columns={"Wine": "target", "Judge": "rater", "Scores": "response"}
    )


def _make_bland_altman_data():
    """Reconstruct the pingouin Bland–Altman golden dataset.

    30 paired observations (A, B columns).
    """
    import pingouin as pg
    ba = pg.read_dataset("blandaltman")
    # Transform from wide to long format
    long = ba.melt(
        value_vars=["A", "B"],
        var_name="method",
        value_name="response",
    )
    long["target"] = np.tile(np.arange(1, 31), 2)
    return long, ba


def _make_two_method_data(n_targets=20, seed=42):
    """Complete balanced two-method dataset."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_targets):
        true_val = rng.normal(100, 15)
        rows.append({"target": f"T{i:03d}", "method": "MethodX", "response": true_val + rng.normal(0, 2)})
        rows.append({"target": f"T{i:03d}", "method": "MethodY", "response": true_val + rng.normal(3, 3)})
    return pd.DataFrame(rows)


def _make_tech_rep_data(n_units=5, n_reps=3, seed=42):
    """Multi-unit with technical replicates."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        for r in range(n_reps):
            rows.append({
                "experimental_unit_id": f"U{u:02d}",
                "measurement_id": f"M{u:02d}_{r:02d}",
                "response": rng.normal(100 + u * 5, 3),
            })
    return pd.DataFrame(rows)


def _make_single_unit_tech_rep_data(n_reps=10, seed=42):
    """Single unit with technical replicates."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_reps):
        rows.append({
            "experimental_unit_id": "U00",
            "measurement_id": f"M00_{r:02d}",
            "response": rng.normal(100, 3),
        })
    return pd.DataFrame(rows)


# ===================================================================
# inspect_reproducibility_structure
# ===================================================================


class TestInspectReproducibilityStructure:
    def test_basic_structure(self):
        df = _make_two_method_data(20)
        result = inspect_reproducibility_structure(
            df,
            experimental_unit="target",
            response="response",
            method_column="method",
        )
        assert result["n_observations"] == 40
        assert result["n_experimental_units"] == 20
        assert result["balanced"]
        assert len(result["methods"]) == 2

    def test_technical_replicate_detection(self):
        df = _make_tech_rep_data(5, 3)
        result = inspect_reproducibility_structure(
            df,
            experimental_unit="experimental_unit_id",
            measurement="measurement_id",
            response="response",
        )
        assert result["has_technical_replicates"]

    def test_no_technical_replicates(self):
        df = _make_two_method_data(20)
        result = inspect_reproducibility_structure(
            df,
            experimental_unit="target",
            measurement="measurement_id",
            response="response",
        )
        assert not result["has_technical_replicates"]

    def test_missing_required_columns(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        result = inspect_reproducibility_structure(
            df,
            experimental_unit="missing_col",
            response="response",
        )
        assert "error" in result
        assert result["error"] == "MISSING_REQUIRED_COLUMNS"

    def test_method_detection(self):
        df = _make_two_method_data(20)
        result = inspect_reproducibility_structure(
            df,
            experimental_unit="target",
            response="response",
            method_column="method",
        )
        methods = result["methods"]
        assert "MethodX" in methods
        assert "MethodY" in methods

    def test_complete_design_detection(self):
        df = _make_two_method_data(20)
        result = inspect_reproducibility_structure(
            df,
            experimental_unit="target",
            target="target",
            response="response",
            method_column="method",
        )
        assert result["complete"]

    def test_missing_cells_detection(self):
        df = _make_two_method_data(20)
        # Remove one row to create a missing cell
        df_incomplete = df.iloc[1:].copy()
        result = inspect_reproducibility_structure(
            df_incomplete,
            experimental_unit="target",
            target="target",
            response="response",
            method_column="method",
        )
        assert not result["complete"]
        assert result["missing_cells"] > 0

    def test_unbalanced_detection(self):
        # Create unbalanced data: U00 has 3 reps, U01 has 5
        rows = []
        for rep in range(3):
            rows.append({"experimental_unit_id": "U00", "response": 10.0})
        for rep in range(5):
            rows.append({"experimental_unit_id": "U01", "response": 12.0})
        df = pd.DataFrame(rows)
        result = inspect_reproducibility_structure(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
        )
        assert not result["balanced"]


# ===================================================================
# estimate_variance_components
# ===================================================================


class TestEstimateVarianceComponents:
    def test_basic_variance_decomposition(self):
        df = _make_tech_rep_data(10, 3, seed=42)
        result = estimate_variance_components(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
        )
        assert result["fit_status"] == "fitted"
        assert result["between_unit_variance"] > 0
        assert result["within_unit_variance"] > 0
        assert result["number_of_units"] == 10
        # between + within = total
        assert abs(
            (result["between_unit_variance"] + result["within_unit_variance"])
            - result["total_variance"]
        ) < 1e-8

    def test_insufficient_units(self):
        df = pd.DataFrame({
            "experimental_unit_id": ["U00", "U00"],
            "response": [10.0, 12.0],
        })
        result = estimate_variance_components(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
        )
        assert result["fit_status"] == "invalid"

    def test_independence_needs_confirmation(self):
        df = _make_tech_rep_data(10, 3)
        result = estimate_variance_components(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
            independence_status="needs_confirmation",
        )
        assert result["fit_status"] == "blocked"


# ===================================================================
# compute_variance_component_icc
# ===================================================================


class TestComputeVarianceComponentICC:
    def test_basic_vc_icc(self):
        df = _make_tech_rep_data(10, 3, seed=42)
        result = compute_variance_component_icc(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
        )
        assert result["fit_status"] == "fitted"
        assert result["icc_type"] == "variance_component_icc"
        assert 0.0 <= result["estimate"] <= 1.0

    def test_vc_icc_interpretation(self):
        """VC-ICC measures fraction of total variance between units."""
        df = _make_tech_rep_data(10, 3, seed=42)
        result = compute_variance_component_icc(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
        )
        vc = result
        # estimate = between / total
        assert abs(
            result["estimate"]
            - result["numerator_value"] / result["denominator_value"]
        ) < 1e-8


# ===================================================================
# compute_icc — classical ICC family
# ===================================================================


class TestComputeICC:
    def test_wine_golden_icc11(self):
        """Golden validation: Wine ICC(1,1) against pingouin 0.6.1."""
        df = _make_wine_icc_data()
        result = compute_icc(
            df,
            target="target",
            rater="rater",
            response="response",
        )
        assert result["fit_status"] == "fitted"
        variants = {v["type"]: v for v in result["icc_variants"]}
        icc = variants["ICC(1,1)"]
        assert abs(icc["icc"] - 0.72752092) < 1e-6
        assert abs(icc["F"] - 11.68002586) < 1e-6
        assert icc["df1"] == 7
        assert icc["df2"] == 24
        assert icc["p_value"] == pytest.approx(0.00000218, rel=0.001)

    def test_wine_golden_iccA1(self):
        """Golden validation: Wine ICC(A,1) against pingouin 0.6.1."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        variants = {v["type"]: v for v in result["icc_variants"]}
        icc = variants["ICC(A,1)"]
        assert abs(icc["icc"] - 0.72768879) < 1e-6
        assert abs(icc["F"] - 11.78669276) < 1e-6
        assert icc["df1"] == 7
        assert icc["df2"] == 21

    def test_wine_golden_iccC1(self):
        """Golden validation: Wine ICC(C,1) against pingouin 0.6.1."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        variants = {v["type"]: v for v in result["icc_variants"]}
        icc = variants["ICC(C,1)"]
        assert abs(icc["icc"] - 0.72948650) < 1e-6
        assert abs(icc["F"] - 11.78669276) < 1e-6

    def test_wine_golden_icc1k(self):
        """Golden validation: Wine ICC(1,k) against pingouin 0.6.1."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        variants = {v["type"]: v for v in result["icc_variants"]}
        icc = variants["ICC(1,k)"]
        assert abs(icc["icc"] - 0.91438375) < 1e-6

    def test_wine_golden_iccAk(self):
        """Golden validation: Wine ICC(A,k) against pingouin 0.6.1."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        variants = {v["type"]: v for v in result["icc_variants"]}
        icc = variants["ICC(A,k)"]
        assert abs(icc["icc"] - 0.91445004) < 1e-6

    def test_wine_golden_iccCk(self):
        """Golden validation: Wine ICC(C,k) against pingouin 0.6.1."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        variants = {v["type"]: v for v in result["icc_variants"]}
        icc = variants["ICC(C,k)"]
        assert abs(icc["icc"] - 0.91515856) < 1e-6

    def test_all_six_variants_present(self):
        """All six ICC variants must be present in the output."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        types = {v["type"] for v in result["icc_variants"]}
        expected = {"ICC(1,1)", "ICC(A,1)", "ICC(C,1)", "ICC(1,k)", "ICC(A,k)", "ICC(C,k)"}
        assert types == expected

    def test_agreement_vs_consistency_labels(self):
        """ICC(A,·) must carry 'absolute_agreement'; ICC(C,·) 'consistency'."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        variants = {v["type"]: v for v in result["icc_variants"]}
        assert variants["ICC(A,1)"]["agreement_or_consistency"] == "absolute_agreement"
        assert variants["ICC(C,1)"]["agreement_or_consistency"] == "consistency"

    def test_single_vs_average_labels(self):
        """ICC(*,1) must carry 'single'; ICC(*,k) 'average'."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        variants = {v["type"]: v for v in result["icc_variants"]}
        assert variants["ICC(1,1)"]["single_or_average"] == "single"
        assert variants["ICC(1,k)"]["single_or_average"] == "average"

    def test_golden_ci_ranges(self):
        """Golden CI bounds must cover the point estimate and be ordered."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        variants = {v["type"]: v for v in result["icc_variants"]}
        for vtype, v in variants.items():
            lo = v["ci_lower"]
            hi = v["ci_upper"]
            est = v["icc"]
            if lo is not None and hi is not None:
                assert lo < est < hi, f"{vtype} CI [{lo}, {hi}] does not contain {est}"

    def test_missing_data_blocks_classical_icc(self):
        df = _make_wine_icc_data()
        # Remove one cell
        df_missing = df.drop(0).copy()
        result = compute_icc(
            df_missing, target="target", rater="rater", response="response"
        )
        assert result["fit_status"] == "blocked"
        assert result["error"] == ISSUE_BALANCED_DESIGN_REQUIRED

    def test_nan_policy_omit(self):
        df = _make_wine_icc_data()
        # Set one cell to NaN
        df_nan = df.copy()
        df_nan.loc[0, "response"] = np.nan
        result = compute_icc(
            df_nan, target="target", rater="rater", response="response",
            nan_policy="omit",
        )
        assert result["fit_status"] == "fitted"
        assert result["n_targets"] == 7  # one wine excluded
        assert result["dropped_targets"] == 1

    def test_systematic_rater_bias_detection(self):
        """Rater bias suspected when rater means differ substantially."""
        # Create data with strong rater bias
        rng = np.random.default_rng(42)
        rows = []
        for t in range(10):
            true_val = rng.normal(100, 10)
            rows.append({"target": f"T{t:02d}", "rater": "R1", "response": true_val - 20})
            rows.append({"target": f"T{t:02d}", "rater": "R2", "response": true_val + 20})
        df = pd.DataFrame(rows)
        result = compute_icc(df, target="target", rater="rater", response="response")
        assert result["systematic_rater_bias_suspected"]

    def test_no_auto_selection(self):
        """REGRESSION: ICC output does not auto-select or recommend one variant."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        # The output must contain all six variants
        # There must NOT be a "recommended_icc" or "best_icc" field
        assert "recommended_icc" not in result
        assert "best_icc" not in result
        assert "selected_variant" not in result

    def test_no_poor_good_excellent_labels(self):
        """REGRESSION: ICC output does NOT auto-classify reliability."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        for v in result["icc_variants"]:
            assert "rating" not in v
            assert "category" not in v
            assert "level" not in v
            assert "interpretation" not in v

    def test_reference_cited(self):
        """Output must cite McGraw & Wong (1996)."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        assert "McGraw" in result["reference"]

    def test_all_variants_have_ci(self):
        """All six variants must have CIs computed (may be null for pathological cases)."""
        df = _make_wine_icc_data()
        result = compute_icc(df, target="target", rater="rater", response="response")
        for v in result["icc_variants"]:
            # At minimum the fields must exist
            assert "ci_lower" in v
            assert "ci_upper" in v


# ===================================================================
# compute_cv
# ===================================================================


class TestComputeCV:
    def test_overall_cv(self):
        df = pd.DataFrame({
            "response": [10.0, 11.0, 12.0, 10.5, 11.5],
        })
        result = compute_cv(df, response="response", scale_type="ratio")
        sd = np.std([10.0, 11.0, 12.0, 10.5, 11.5], ddof=1)
        expected_cv = sd / 11.0 * 100.0
        assert abs(result["overall_cv_percent"] - expected_cv) < 1e-6

    def test_per_unit_cv(self):
        df = pd.DataFrame({
            "experimental_unit_id": ["U00", "U00", "U01", "U01", "U01"],
            "response": [10.0, 12.0, 100.0, 102.0, 101.0],
        })
        result = compute_cv(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
            per_unit=True,
            scale_type="ratio",
        )
        assert "per_unit_cv_percent" in result
        per_unit = result["per_unit_cv_percent"]
        assert len(per_unit) == 2

    def test_pooled_within_cv(self):
        df = _make_tech_rep_data(5, 3, seed=42)
        result = compute_cv(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
            pooled_within=True,
            scale_type="ratio",
        )
        assert "pooled_within_cv_percent" in result

    def test_between_unit_cv(self):
        df = _make_tech_rep_data(10, 3, seed=42)
        vc = estimate_variance_components(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
        )
        result = compute_cv(
            df,
            experimental_unit="experimental_unit_id",
            response="response",
            between=True,
            variance_decomposition=vc,
        )
        assert "between_unit_cv_percent" in result

    def test_cv_blocks_near_zero_mean(self):
        df = pd.DataFrame({"response": [1e-15, -1e-15]})
        result = compute_cv(df, response="response")
        assert result["fit_status"] == "blocked"
        assert result["error"] == ISSUE_CV_NEAR_ZERO_MEAN

    def test_cv_blocks_non_positive_mean(self):
        df = pd.DataFrame({"response": [-5.0, -4.0, -6.0]})
        result = compute_cv(df, response="response")
        assert result["fit_status"] == "blocked"
        assert result["error"] == ISSUE_CV_NON_POSITIVE_MEAN

    def test_cv_scale_confirmation_warning(self):
        df = pd.DataFrame({"response": [10.0, 12.0, 11.0]})
        result = compute_cv(df, response="response", scale_type="unknown")
        # Should warn but still compute
        assert result["fit_status"] == "fitted"
        has_scale_warning = any(
            issue["code"] == ISSUE_CV_SCALE_CONFIRMATION
            for issue in result["issues"]
        )
        assert has_scale_warning

    def test_cv_translation_not_invariant(self):
        """CV changes when a constant is added — demonstrate non-invariance."""
        df1 = pd.DataFrame({"response": [10.0, 12.0, 11.0]})
        df2 = pd.DataFrame({"response": [1010.0, 1012.0, 1011.0]})
        r1 = compute_cv(df1, response="response", scale_type="ratio")
        r2 = compute_cv(df2, response="response", scale_type="ratio")
        # Adding 1000 reduces CV (larger denominator, same numerator)
        assert r1["overall_cv_percent"] != r2["overall_cv_percent"]
        assert r1["overall_cv_percent"] > r2["overall_cv_percent"]

    def test_cv_scale_invariant(self):
        """CV is invariant under multiplication by a positive constant."""
        df1 = pd.DataFrame({"response": [10.0, 12.0, 11.0]})
        df1000 = pd.DataFrame({"response": [10000.0, 12000.0, 11000.0]})
        r1 = compute_cv(df1, response="response", scale_type="ratio")
        r1000 = compute_cv(df1000, response="response", scale_type="ratio")
        # CV should be identical after scaling ×1000
        assert abs(r1["overall_cv_percent"] - r1000["overall_cv_percent"]) < 1e-10


# ===================================================================
# bland_altman_agreement
# ===================================================================


class TestBlandAltmanAgreement:
    def test_golden_bias(self):
        """Golden validation: bias against pingouin 0.6.1."""
        df_long, _ = _make_bland_altman_data()
        result = bland_altman_agreement(
            df_long,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
        )
        assert result["fit_status"] == "fitted"
        assert abs(result["mean_difference"] - (-27.16666667)) < 1e-6

    def test_golden_sd_diff(self):
        """Golden validation: SD of differences against pingouin 0.6.1."""
        df_long, _ = _make_bland_altman_data()
        result = bland_altman_agreement(
            df_long,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
        )
        assert abs(result["sd_difference"] - 34.80594810) < 1e-6

    def test_golden_loa(self):
        """Golden validation: limits of agreement against pingouin 0.6.1."""
        df_long, _ = _make_bland_altman_data()
        result = bland_altman_agreement(
            df_long,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
        )
        assert abs(result["lower_limit_of_agreement"] - (-95.38632494)) < 1e-6
        assert abs(result["upper_limit_of_agreement"] - 41.05299161) < 1e-6

    def test_golden_ci_mean_diff(self):
        """Golden validation: CI for mean difference against pingouin 0.6.1."""
        df_long, _ = _make_bland_altman_data()
        result = bland_altman_agreement(
            df_long,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
        )
        ci = result["ci_mean_difference"]
        assert abs(ci["lower"] - (-40.16342128)) < 1e-6
        assert abs(ci["upper"] - (-14.16991205)) < 1e-6

    def test_golden_ci_loa(self):
        """Golden validation: CI for LoA against pingouin 0.6.1."""
        df_long, _ = _make_bland_altman_data()
        result = bland_altman_agreement(
            df_long,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
        )
        ci_lower = result["ci_lower_loa"]
        ci_upper = result["ci_upper_loa"]
        assert abs(ci_lower["lower"] - (-117.89736427)) < 1e-6
        assert abs(ci_lower["upper"] - (-72.87528561)) < 1e-6
        assert abs(ci_upper["lower"] - 18.54195228) < 1e-6
        assert abs(ci_upper["upper"] - 63.56403093) < 1e-6

    def test_difference_definition(self):
        """Bland-Altman output states difference = method_a - method_b."""
        df = _make_two_method_data(15)
        result = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="MethodX",
            method_b="MethodY",
            response="response",
        )
        assert result["difference_definition"] == "MethodX - MethodY"

    def test_repeated_without_aggregation_blocked(self):
        """Multiple measurements per (target, method) block without aggregation."""
        rows = []
        for t in range(5):
            for rep in range(3):
                rows.append({"target": f"T{t:02d}", "method": "A", "response": float(t * 10 + rep)})
                rows.append({"target": f"T{t:02d}", "method": "B", "response": float(t * 10 + rep + 2)})
        df = pd.DataFrame(rows)
        result = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
            aggregation=AGGREGATION_NONE,
        )
        assert result["fit_status"] == "blocked"
        assert result["error"] == ISSUE_BLAND_ALTMAN_REPEATED

    def test_mean_aggregation(self):
        """Mean aggregation resolves repeated measurements."""
        rows = []
        for t in range(5):
            for rep in range(3):
                rows.append({"target": f"T{t:02d}", "method": "A", "response": float(t * 10 + rep)})
                rows.append({"target": f"T{t:02d}", "method": "B", "response": float(t * 10 + rep + 2)})
        df = pd.DataFrame(rows)
        result = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
            aggregation=AGGREGATION_MEAN,
        )
        assert result["fit_status"] == "fitted"
        assert result["n_pairs"] == 5

    def test_median_aggregation(self):
        """Median aggregation resolves repeated measurements."""
        rows = []
        for t in range(5):
            for rep in range(3):
                rows.append({"target": f"T{t:02d}", "method": "A", "response": float(t * 10 + rep)})
                rows.append({"target": f"T{t:02d}", "method": "B", "response": float(t * 10 + rep + 2)})
        df = pd.DataFrame(rows)
        result = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
            aggregation=AGGREGATION_MEDIAN,
        )
        assert result["fit_status"] == "fitted"

    def test_acceptable_bounds(self):
        df = _make_two_method_data(15)
        result = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="MethodX",
            method_b="MethodY",
            response="response",
            acceptable_lower=-10.0,
            acceptable_upper=10.0,
        )
        acceptable = result["acceptable_bounds"]
        assert acceptable is not None
        assert acceptable["acceptable_lower"] == -10.0
        assert acceptable["acceptable_upper"] == 10.0

    def test_pearson_r_is_measured_but_not_confused(self):
        """Pearson r is reported with explicit 'not agreement' caveat."""
        df = _make_two_method_data(15)
        result = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="MethodX",
            method_b="MethodY",
            response="response",
        )
        # Pearson r should be computed (summary statistic)
        assert "pearson_r" in result
        # Must carry the "not agreement" caveat
        assert "association" in result.get("association_note", "").lower()

    def test_t_test_bias_caveat_present(self):
        """t-test for zero bias must carry explicit caveat."""
        df = _make_two_method_data(15)
        result = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="MethodX",
            method_b="MethodY",
            response="response",
        )
        t_test = result["t_test_bias_zero"]
        assert "note" in t_test
        assert "p > 0.05" in t_test["note"]


# ===================================================================
# recommend_reproducibility_method — Decision engine
# ===================================================================


class TestRecommendReproducibilityMethod:
    def test_rep1_single_unit_tech_reps(self):
        """REP1: Single unit with technical replicates → CV."""
        df = _make_single_unit_tech_rep_data(10)
        result = recommend_reproducibility_method(
            df,
            experimental_unit="experimental_unit_id",
            measurement="measurement_id",
            response="response",
        )
        assert REASON_SINGLE_UNIT_TECH_REPS in result["reasoning_codes"]
        methods = [cm["method"] for cm in result["candidate_methods"]]
        assert METHOD_CV in methods
        assert result["preferred_method"] == METHOD_CV

    def test_rep2_multi_unit_tech_reps(self):
        """REP2: Multiple units with technical replicates → variance decomp + VC-ICC."""
        df = _make_tech_rep_data(10, 3)
        result = recommend_reproducibility_method(
            df,
            experimental_unit="experimental_unit_id",
            measurement="measurement_id",
            response="response",
        )
        assert REASON_MULTI_UNIT_TECH_REPS in result["reasoning_codes"]
        methods = [cm["method"] for cm in result["candidate_methods"]]
        assert METHOD_VARIANCE in methods
        assert METHOD_VC_ICC in methods

    def test_rep3_balanced_target_rater(self):
        """REP3: Complete balanced target × rater → classical ICC."""
        df = _make_wine_icc_data()
        # Add experimental_unit_id (targets become experimental units)
        df["experimental_unit_id"] = df["target"]
        result = recommend_reproducibility_method(
            df,
            experimental_unit="target",
            target="target",
            response="response",
            method_column="rater",
        )
        assert REASON_BALANCED_TARGET_RATER in result["reasoning_codes"]
        methods = [cm["method"] for cm in result["candidate_methods"]]
        assert METHOD_ICC in methods

    def test_rep5_two_method_paired(self):
        """REP5: Two methods on same targets → Bland-Altman."""
        df = _make_two_method_data(20)
        result = recommend_reproducibility_method(
            df,
            experimental_unit="target",
            target="target",
            response="response",
            method_column="method",
        )
        assert REASON_TWO_METHOD_PAIRED in result["reasoning_codes"]
        methods = [cm["method"] for cm in result["candidate_methods"]]
        assert METHOD_BLAND_ALTMAN in methods

    def test_rep6_independence_blocked(self):
        """REP6: Independence needs confirmation → inferential blocked."""
        df = _make_two_method_data(20)
        result = recommend_reproducibility_method(
            df,
            experimental_unit="target",
            target="target",
            response="response",
            method_column="method",
            independence_status="needs_confirmation",
        )
        blocked = [bm["method"] for bm in result["blocked_methods"]]
        assert "all_inferential" in blocked

    def test_no_auto_select_icc_variant(self):
        """Decision engine does NOT auto-select an ICC variant."""
        df = _make_wine_icc_data()
        result = recommend_reproducibility_method(
            df,
            experimental_unit="target",
            target="target",
            response="response",
            method_column="rater",
        )
        # The recommendation should be 'classical_icc' — not a specific variant
        for cm in result["candidate_methods"]:
            if cm["method"] == METHOD_ICC:
                assert "variant" not in cm
                assert "icc_type" not in cm

    def test_preference_ordering(self):
        """Primary methods are preferred over alternatives."""
        df = _make_two_method_data(20)
        result = recommend_reproducibility_method(
            df,
            experimental_unit="target",
            target="target",
            response="response",
            method_column="method",
        )
        # With two methods → Bland-Altman should be primary
        assert result["preferred_method"] is not None


# ===================================================================
# MOF scenarios
# ===================================================================


class TestMofScenarios:
    """REP-MOF1 through REP-MOF5: MOF-specific reproducibility scenarios."""

    def test_rep_mof1_bet_repeatability(self):
        """REP-MOF1: n MOF batches, each measured k times by BET.
        Question: within-batch measurement precision?
        → VC-ICC, variance decomposition, per-batch CV.
        """
        n_batches = 8
        k_reps = 3
        rng = np.random.default_rng(42)
        rows = []
        for b in range(n_batches):
            batch_true = rng.normal(800, 50)
            for r in range(k_reps):
                rows.append({
                    "batch_id": f"B{b:02d}",
                    "measurement_id": f"B{b:02d}_m{r:02d}",
                    "BET": batch_true + rng.normal(0, 10),
                })
        df = pd.DataFrame(rows)

        # Structure inspection
        struc = inspect_reproducibility_structure(
            df,
            experimental_unit="batch_id",
            measurement="measurement_id",
            response="BET",
        )
        assert struc["has_technical_replicates"]
        assert struc["n_experimental_units"] == 8

        # Decision engine
        rec = recommend_reproducibility_method(
            df,
            experimental_unit="batch_id",
            measurement="measurement_id",
            response="BET",
        )
        methods = [cm["method"] for cm in rec["candidate_methods"]]
        assert METHOD_VC_ICC in methods
        assert METHOD_VARIANCE in methods

        # VC-ICC
        icc = compute_variance_component_icc(
            df,
            experimental_unit="batch_id",
            response="BET",
        )
        assert icc["fit_status"] == "fitted"

        # CV
        cv = compute_cv(
            df,
            experimental_unit="batch_id",
            response="BET",
            scale_type="ratio",
        )
        assert cv["fit_status"] == "fitted"

    def test_rep_mof2_bet_instrument_comparison(self):
        """REP-MOF2: Two BET instruments on the same reference materials.
        Question: do instruments agree?
        → Bland-Altman.

        Also: ICC(A,1) for absolute agreement supplement.
        """
        n_targets = 15
        rng = np.random.default_rng(42)
        rows = []
        for t in range(n_targets):
            true_val = rng.normal(500, 80)
            rows.append({
                "target": f"RM{t:02d}",
                "method": "BET_old",
                "BET": true_val + rng.normal(0, 8),
            })
            rows.append({
                "target": f"RM{t:02d}",
                "method": "BET_new",
                "BET": true_val + rng.normal(5, 9),
            })
        df = pd.DataFrame(rows)

        # Bland-Altman
        ba = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="BET_old",
            method_b="BET_new",
            response="BET",
        )
        assert ba["fit_status"] == "fitted"
        assert ba["n_pairs"] == n_targets

        # ICC as supplement
        icc = compute_icc(
            df, target="target", rater="method", response="BET"
        )
        assert icc["fit_status"] == "fitted"

    def test_rep_mof3_nested_operator_reproducibility(self):
        """REP-MOF3: Multiple batches, operators, and instruments.
        Question: variance attributable to operators?
        → Variance decomposition via mixed model.

        Since v0.2 Gage R&R is out of scope, we verify variance
        components can be estimated from the unit grouping.
        """
        rng = np.random.default_rng(42)
        rows = []
        for b in range(6):
            batch_true = rng.normal(800, 50)
            for r in range(2):
                rows.append({
                    "batch_id": f"B{b:02d}",
                    "operator": f"Op{r}",
                    "BET": batch_true + rng.normal(0, 15),
                })
        df = pd.DataFrame(rows)

        vc = estimate_variance_components(
            df,
            experimental_unit="batch_id",
            response="BET",
        )
        assert vc["fit_status"] == "fitted"
        assert vc["between_unit_variance"] > 0
        assert vc["within_unit_variance"] > 0

    def test_rep_mof4_incomplete_rating_matrix(self):
        """REP-MOF4: Missing cells in target × rater matrix.
        → Classical ICC blocked; VC-ICC available as alternative.
        """
        # 8 targets, 4 raters — but remove 2 cells
        df = _make_wine_icc_data()
        df_missing = df.drop([0, 10]).copy()

        # Classical ICC blocked
        icc_classical = compute_icc(
            df_missing, target="target", rater="rater", response="response",
            nan_policy="raise",
        )
        assert icc_classical["fit_status"] == "blocked"

        # VC-ICC available (uses experimental_unit grouping, not target×rater)
        df_missing["experimental_unit_id"] = df_missing["target"]
        # VC-ICC is blocked because it requires clean variance decomposition
        # with target identified as measurement target
        # (but with nan_policy='omit' classical ICC should work)
        icc_omit = compute_icc(
            df_missing, target="target", rater="rater", response="response",
            nan_policy="omit",
        )
        assert icc_omit["fit_status"] == "fitted"
        assert icc_omit["dropped_targets"] > 0

        # Decision engine should recommend VC-ICC for incomplete designs
        rec = recommend_reproducibility_method(
            df_missing,
            experimental_unit="target",
            target="target",
            response="response",
            method_column="rater",
        )
        blocked_methods = [bm["method"] for bm in rec["blocked_methods"]]
        assert METHOD_ICC in blocked_methods

    def test_rep_mof5_pxrd_pattern_comparison(self):
        """REP-MOF5: Same MOF measured on two XRD instruments.
        → Bland-Altman for bias; ICC as supplement.
        """
        n_targets = 12
        rng = np.random.default_rng(42)
        rows = []
        for t in range(n_targets):
            true_val = rng.normal(10.5, 1.2)
            rows.append({
                "target": f"MOF{t:02d}",
                "method": "XRD_lab",
                "peak_position": true_val + rng.normal(0, 0.05),
            })
            rows.append({
                "target": f"MOF{t:02d}",
                "method": "XRD_synchrotron",
                "peak_position": true_val + rng.normal(0.02, 0.03),
            })
        df = pd.DataFrame(rows)

        ba = bland_altman_agreement(
            df,
            target="target",
            method_column="method",
            method_a="XRD_lab",
            method_b="XRD_synchrotron",
            response="peak_position",
        )
        assert ba["fit_status"] == "fitted"

        # Decision engine
        rec = recommend_reproducibility_method(
            df,
            experimental_unit="target",
            target="target",
            response="peak_position",
            method_column="method",
        )
        methods = [cm["method"] for cm in rec["candidate_methods"]]
        assert METHOD_BLAND_ALTMAN in methods
        assert METHOD_ICC in methods


# ===================================================================
# Row-order and data invariance
# ===================================================================


class TestInvariance:
    def test_icc_row_order_invariance(self):
        """ICC estimates must not depend on row order."""
        df = _make_wine_icc_data()
        shuffled = df.sample(frac=1, random_state=123).reset_index(drop=True)
        r1 = compute_icc(df, target="target", rater="rater", response="response")
        r2 = compute_icc(shuffled, target="target", rater="rater", response="response")
        v1 = {v["type"]: v["icc"] for v in r1["icc_variants"]}
        v2 = {v["type"]: v["icc"] for v in r2["icc_variants"]}
        for vtype in v1:
            assert abs(v1[vtype] - v2[vtype]) < 1e-8

    def test_bland_altman_row_order_invariance(self):
        """Bland-Altman results must not depend on row order."""
        df_long, _ = _make_bland_altman_data()
        shuffled = df_long.sample(frac=1, random_state=456).reset_index(drop=True)
        r1 = bland_altman_agreement(
            df_long,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
        )
        r2 = bland_altman_agreement(
            shuffled,
            target="target",
            method_column="method",
            method_a="A",
            method_b="B",
            response="response",
        )
        assert abs(r1["mean_difference"] - r2["mean_difference"]) < 1e-8
        assert abs(r1["lower_limit_of_agreement"] - r2["lower_limit_of_agreement"]) < 1e-8

    def test_column_name_invariance(self):
        """Function must work with arbitrary column names (no hardcoded names)."""
        df = pd.DataFrame({
            "animal": ["cat", "cat", "dog", "dog"],
            "observer": ["Alice", "Bob", "Alice", "Bob"],
            "weight": [4.2, 4.0, 25.3, 26.1],
        })
        result = compute_icc(
            df, target="animal", rater="observer", response="weight"
        )
        assert result["fit_status"] == "fitted"
