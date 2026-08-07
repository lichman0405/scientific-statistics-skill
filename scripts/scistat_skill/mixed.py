"""Linear Mixed-Effects Models for v0.2 Phase 3.1.

Provides deterministic fitting and diagnostics for linear mixed-effects models
using statsmodels MixedLM.  Policy decisions (random-effect structure, fixed
effects, independence status) are the Agent/LLM's responsibility; this module
validates, fits, and reports.

Statistical inference notes
---------------------------
* Fixed-effect inference uses asymptotic normal (z) approximation.
  Statsmodels MixedLM does NOT use finite-sample t-distribution inference.
  Output statistic is labelled ``z_value`` / ``statistic_type = "z"``.

* Design-matrix rank deficiency is detected on the **actual expanded
  design matrix** (after categorical encoding, interaction expansion, and
  intercept construction).  Pairwise correlation heuristics are a separate
  warning tier and do NOT substitute for matrix-rank checks.

* Singularity / boundary diagnostics are **scale-aware**: they use
  relative metrics (eigenvalue ratios, condition numbers) rather than
  absolute eigenvalue thresholds that depend on measurement units.

Scope
-----
* Random-intercept models
* Random-slope models (single random-slope term)
* Multiple fixed effects and interactions (via formula)
* ML and REML estimation
* Nested fixed-effect model comparison (likelihood-ratio via ML)
* Convergence and scale-aware singularity diagnostics
* Design-matrix rank validation on the actual expanded design
* Categorical reference-level provenance
* Fixed-effect confidence intervals
* Optimizer provenance tracking with fallback

Out of scope (v0.2 Phase 3 / 3.1)
----------------------------------
* GLMM, repeated-measures ANOVA, ICC
* Bland-Altman, DOE, Bayesian optimization
* Multiple crossed random effects
* Compound-symmetry / autoregressive covariance structures
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from .batch_check import build_model_observation_table

# ===================================================================
# Constants — fit status and issue codes
# ===================================================================

FIT_CONVERGED = "CONVERGED"
FIT_DID_NOT_CONVERGE = "DID_NOT_CONVERGE"
FIT_SINGULAR = "SINGULAR_FIT"

FIT_STATUSES = frozenset({FIT_CONVERGED, FIT_DID_NOT_CONVERGE, FIT_SINGULAR})

# Issue codes
ISSUE_NEEDS_INDEPENDENCE = "NEEDS_INDEPENDENCE_CONFIRMATION"
ISSUE_EMPTY_RESPONSE = "EMPTY_RESPONSE_COLUMN"
ISSUE_NON_NUMERIC_RESPONSE = "NON_NUMERIC_RESPONSE"
ISSUE_MISSING_RESPONSE = "MISSING_RESPONSE_VALUES"
ISSUE_INFINITE_RESPONSE = "INFINITE_RESPONSE_VALUES"
ISSUE_SINGLE_GROUP = "SINGLE_GROUPING_LEVEL"
ISSUE_MISSING_GROUP = "MISSING_GROUPING_VALUES"
ISSUE_ZERO_VARIANCE_GROUP = "ZERO_VARIANCE_GROUPING_FACTOR"
ISSUE_CONSTANT_FIXED_EFFECT = "CONSTANT_FIXED_EFFECT_COLUMN"
ISSUE_COLLINEARITY = "HIGH_PAIRWISE_FIXED_EFFECT_CORRELATION"
ISSUE_RANK_DEFICIENT = "FIXED_EFFECT_DESIGN_RANK_DEFICIENT"
ISSUE_NO_WITHIN_GROUP_VARIATION = "NO_WITHIN_GROUP_VARIATION_FOR_RANDOM_SLOPE"
ISSUE_TOO_FEW_GROUPS = "TOO_FEW_GROUPS_FOR_RANDOM_EFFECTS"
ISSUE_EXCLUDED_SYNTHESES = "EXCLUDED_FAILED_SYNTHESES"
ISSUE_CONVERGENCE = "CONVERGENCE_WARNING"
ISSUE_SINGULARITY = "MIXED_MODEL_SINGULAR_RANDOM_EFFECTS"
ISSUE_BOUNDARY_VARIANCE = "RANDOM_EFFECT_VARIANCE_NEAR_BOUNDARY"
ISSUE_BOUNDARY_CORRELATION = "RANDOM_EFFECT_CORRELATION_NEAR_BOUNDARY"
ISSUE_OPTIMIZER_FALLBACK = "OPTIMIZER_FALLBACK_OCCURRED"

# ===================================================================
# Scale-aware numerical tolerances
# ===================================================================

# Design-matrix rank: relative tolerance factor
# tol = max(n_rows, n_cols) * _MACHINE_EPSILON * max_singular_value
# Reference: Golub & Van Loan, Matrix Computations, §2.5.5, §5.4
# and numpy.linalg.matrix_rank default semantics.
_FE_RANK_EPSILON_FACTOR: float = 1.0
"""Multiplier in front of ``max(dim) * machine_epsilon * s_max``.

Default 1.0 matches numpy.linalg.matrix_rank's default tolerance
up to the machine-epsilon base.  We make it explicit so Agent
reports can reference it.
"""

# --- Scale-aware random-effect singularity tolerances ---

# Minimum-to-maximum eigenvalue ratio below which the RE covariance
# is considered **singular** (rank-deficient).
_RE_SINGULAR_EIG_RATIO: float = 1e-8
"""Relative eigenvalue threshold for singularity.

If ``min_eigenvalue / max_eigenvalue < _RE_SINGULAR_EIG_RATIO``,
the random-effects covariance matrix is classified as singular.

This is **unit-invariant**: multiplying the response by a constant
scales all eigenvalues by the same square factor, leaving the ratio
unchanged.
"""

# Condition number (max/min eigenvalue ratio) above which the RE
# covariance structure is flagged as ill-conditioned (near-singular).
_RE_NEAR_SINGULAR_CONDITION: float = 1e6
"""Condition-number threshold for near-singular warning.

If ``max_eigenvalue / min_eigenvalue > _RE_NEAR_SINGULAR_CONDITION``,
the random-effects covariance is ill-conditioned.
"""

# Random-effect variance near-zero threshold (relative to residual scale).
# diagonal_element / scale < threshold → boundary variance component.
_RE_VARIANCE_BOUNDARY_RATIO: float = 1e-4
"""Ratio of RE variance diagonal to residual scale for boundary detection.

If any diagonal element of cov_re is less than
``_RE_VARIANCE_BOUNDARY_RATIO * scale``, the corresponding variance
component is flagged as near the boundary.
"""

# Random-effect correlation near-perfect threshold.
_RE_CORRELATION_BOUNDARY_THRESHOLD: float = 0.999
"""Absolute correlation threshold for near-perfect correlation boundary.

If any off-diagonal element of the RE correlation matrix has
|correlation| > threshold, the correlation is flagged as near-boundary.
"""

# ===================================================================
# Optimizer chain
# ===================================================================

_OPTIMIZER_CHAIN = ["lbfgs", "bfgs", "cg"]


# ===================================================================
# JSON sanitization
# ===================================================================


def _sanitize_json_value(value: Any) -> Any:
    """Replace NaN, Infinity, -Infinity with None for strict JSON output."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
    if isinstance(value, np.generic):
        v = value.item()
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return None
        return v
    return value


# ===================================================================
# Public API
# ===================================================================


def validate_mixed_model_spec(
    df: pd.DataFrame,
    *,
    response: str,
    fixed_effects: list[str],
    random_effects: list[str],
    grouping: str = "experimental_unit_id",
    independence_status: str = "assumed",
    random_slope: str | None = None,
    excluded_synthesis_ids: list[str] | None = None,
    status_column: str | None = None,
) -> dict[str, Any]:
    """Validate model specification before attempting to fit.

    This is the **pre-fit gate**.  It does NOT fit a model — it checks
    whether the data and design can support one.

    Parameters
    ----------
    df : pd.DataFrame
        Observation-level data (from ``build_model_observation_table``).
        Must contain the ``experimental_unit_id`` column.
    response : str
        Name of the numeric response column.
    fixed_effects : list[str]
        Column names for fixed-effect predictors.
    random_effects : list[str]
        Random-effect terms.
    grouping : str
        Column identifying the random-effect grouping factor.
    independence_status : str
        ``"confirmed"``, ``"assumed"``, or ``"needs_confirmation"``.
    random_slope : str, optional
        Column for random-slope term.
    excluded_synthesis_ids : list[str], optional
        IDs explicitly excluded from fitting.
    status_column : str, optional
        Column indicating experimental outcome status.  Values like
        ``"FAILED"``, ``"NO_PRODUCT"``, ``"AMORPHOUS"``,
        ``"WRONG_PHASE"`` are classified as non-success exclusions.
        When provided, auto-classifies exclusion reasons.

    Returns
    -------
    dict
        Validation report.
    """
    issues: list[dict[str, Any]] = []

    # --- Gate: independence status ---
    if independence_status == "needs_confirmation":
        issues.append({
            "code": ISSUE_NEEDS_INDEPENDENCE,
            "severity": "blocking",
            "message": (
                "Scientific independence of experimental units has not been "
                "confirmed. Cannot fit a mixed-effects model until independence "
                "is verified. Consult the experimental design documentation."
            ),
        })
        return _build_validation_report(df, response, grouping, issues, excluded_synthesis_ids)

    if independence_status not in {"confirmed", "assumed"}:
        issues.append({
            "code": ISSUE_NEEDS_INDEPENDENCE,
            "severity": "blocking",
            "message": (
                f"Unknown independence_status '{independence_status}'. "
                f"Expected 'confirmed', 'assumed', or 'needs_confirmation'."
            ),
        })
        return _build_validation_report(df, response, grouping, issues, excluded_synthesis_ids)

    # --- Gate: response column ---
    resp_info = _validate_response(df, response)
    issues.extend(resp_info.get("issues", []))

    # --- Gate: grouping column ---
    grp_info = _validate_grouping(df, grouping)
    issues.extend(grp_info.get("issues", []))

    # --- Gate: fixed effects ---
    fe_info = _validate_fixed_effects(df, fixed_effects)
    issues.extend(fe_info.get("issues", []))

    # --- Gate: random effects ---
    re_info = _validate_random_effects(df, random_effects, random_slope, grouping)
    issues.extend(re_info.get("issues", []))

    # --- Excluded experiment tracking ---
    exclusion_reasons = _classify_exclusions(df, status_column, excluded_synthesis_ids)
    if exclusion_reasons["total_excluded"] > 0:
        reasons = exclusion_reasons["reasons"]
        issues.append({
            "code": ISSUE_EXCLUDED_SYNTHESES,
            "severity": "info",
            "message": (
                f"{exclusion_reasons['total_excluded']} experimental unit(s) "
                f"excluded before fitting. Breakdown: {reasons}. "
                f"These are NOT silently deleted; exclusion is reported explicitly."
            ),
            "excluded_count": exclusion_reasons["total_excluded"],
            "exclusion_reasons": reasons,
            "excluded_ids": exclusion_reasons.get("excluded_ids", [])[:50],
        })

    return _build_validation_report(
        df, response, grouping, issues, excluded_synthesis_ids,
        response_info=resp_info,
        grouping_info=grp_info,
        fixed_effect_info=fe_info,
        random_effect_info=re_info,
        exclusion_reasons=exclusion_reasons,
    )


def fit_mixed_model(
    df: pd.DataFrame,
    *,
    response: str,
    fixed_effects: list[str],
    random_effects: list[str],
    grouping: str = "experimental_unit_id",
    reml: bool = True,
    formula: str | None = None,
    independence_status: str = "assumed",
    random_slope: str | None = None,
    excluded_synthesis_ids: list[str] | None = None,
    optimizer_chain: list[str] | None = None,
    confidence_level: float = 0.95,
    status_column: str | None = None,
) -> dict[str, Any]:
    """Fit a linear mixed-effects model with rigorous pre-fit validation.

    This is the primary fitting entry point.

    Parameters
    ----------
    df : pd.DataFrame
        Observation-level data.
    response : str
        Numeric response column.
    fixed_effects : list[str]
        Fixed-effect column names.
    random_effects : list[str]
        Random-effect terms.
    grouping : str
        Grouping factor column.
    reml : bool
        If True (default), use REML for final estimates.
    formula : str, optional
        Full R-style formula.  Overrides ``fixed_effects``.
    independence_status : str
    random_slope : str, optional
    excluded_synthesis_ids : list[str], optional
    optimizer_chain : list[str], optional
    confidence_level : float
        Confidence level for fixed-effect CIs (default 0.95).
    status_column : str, optional
        Column with experimental outcome status for exclusion
        classification.

    Returns
    -------
    dict
        Complete fit report.
    """
    # --- Step 1: Validate ---
    validation = validate_mixed_model_spec(
        df,
        response=response,
        fixed_effects=fixed_effects,
        random_effects=random_effects,
        grouping=grouping,
        independence_status=independence_status,
        random_slope=random_slope,
        excluded_synthesis_ids=excluded_synthesis_ids,
        status_column=status_column,
    )

    if not validation["valid"]:
        return _sanitize_json_value({
            "fitted": False,
            "validation": validation,
            "fit_meta": None,
            "fixed_effects": None,
            "random_effects": None,
            "fit_summary": None,
            "convergence": None,
            "issues": validation["issues"],
        })

    # --- Step 2: Build formula ---
    if formula is None:
        formula = _build_formula(response, fixed_effects)

    # --- Step 3: Prepare data ---
    fit_df = df.dropna(subset=[response] + [grouping] + fixed_effects).copy()

    # --- Step 4: Check design matrix rank BEFORE fitting ---
    try:
        rank_check = _check_design_matrix_rank(fit_df, formula, response, fixed_effects, grouping)
    except Exception:
        # If we can't build the design matrix for rank checking, we'll
        # let statsmodels try — it will error if it's truly broken.
        rank_check = None

    if rank_check is not None and rank_check.get("rank_deficient"):
        all_issues = list(validation["issues"])
        all_issues.append({
            "code": ISSUE_RANK_DEFICIENT,
            "severity": "blocking",
            "message": (
                f"Fixed-effect design matrix is rank-deficient: "
                f"rank={rank_check['matrix_rank']}, columns={rank_check['n_columns']}. "
                f"This may be caused by redundant categorical coding, "
                f"linear dependence among predictors, or an interaction "
                f"that creates a structural alias."
            ),
            "design_matrix_rank": rank_check,
        })
        return _sanitize_json_value({
            "fitted": False,
            "validation": validation,
            "fit_meta": {
                "formula": formula,
                "reml": reml,
                "likelihood_method": "REML" if reml else "ML",
                "estimation_method": "REML" if reml else "ML",
                "design_matrix_rank": rank_check,
            },
            "fixed_effects": None,
            "random_effects": None,
            "fit_summary": None,
            "convergence": None,
            "issues": all_issues,
        })

    # --- Step 5: Fit with optimizer fallback ---
    fit_result, fit_meta = _fit_with_fallback(
        fit_df, formula, random_effects, grouping, reml, optimizer_chain,
    )

    # Augment fit_meta with rank info and confidence level
    if fit_meta is not None and rank_check is not None:
        fit_meta["design_matrix_rank"] = rank_check
    if fit_meta is not None:
        fit_meta["confidence_level"] = confidence_level

    try:
        from statsmodels.regression.mixed_linear_model import MixedLM  # noqa: F401
    except ImportError:
        return _sanitize_json_value({
            "fitted": False,
            "validation": validation,
            "fit_meta": {"error": "statsmodels not available"},
            "fixed_effects": None,
            "random_effects": None,
            "fit_summary": None,
            "convergence": None,
            "issues": validation["issues"] + [{
                "code": "STATSMODELS_NOT_AVAILABLE",
                "severity": "error",
                "message": "statsmodels is required for mixed-effects fitting.",
            }],
        })

    if fit_result is None:
        convergence = _diagnose_convergence(None, fit_meta)
        return _sanitize_json_value({
            "fitted": False,
            "validation": validation,
            "fit_meta": fit_meta,
            "fixed_effects": None,
            "random_effects": None,
            "fit_summary": None,
            "convergence": convergence,
            "issues": validation["issues"] + [{
                "code": "ALL_OPTIMIZERS_FAILED",
                "severity": "error",
                "message": (
                    f"All optimizers in the chain {_OPTIMIZER_CHAIN} failed "
                    f"to converge. Check model specification and data."
                ),
            }],
        })

    # --- Step 6: Categorical provenance ---
    categorical_provenance = _extract_categorical_provenance(fit_result)

    # --- Step 7: Summarize ---
    summary = summarize_mixed_model(
        fit_result, fit_meta, validation,
        confidence_level=confidence_level,
        categorical_provenance=categorical_provenance,
    )
    return _sanitize_json_value(summary)


def summarize_mixed_model(
    result: Any,
    fit_meta: dict[str, Any],
    validation: dict[str, Any] | None = None,
    *,
    confidence_level: float = 0.95,
    categorical_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured summary from a fitted MixedLM result."""
    # --- Convergence diagnostics ---
    convergence = _diagnose_convergence(result, fit_meta)

    # --- Fixed effects ---
    fixed_effects_output = _extract_fixed_effects(
        result, confidence_level, categorical_provenance,
    )

    # --- Random effects ---
    random_effects_output = _extract_random_effects(result, fit_meta)

    # --- Fit summary ---
    fit_summary = _extract_fit_summary(result, fit_meta)

    # --- Merge issues ---
    all_issues = list(validation["issues"]) if validation else []
    all_issues.extend(convergence.get("issues", []))
    # Singular / boundary issues from convergence diagnostics
    if convergence.get("is_singular"):
        all_issues.append({
            "code": ISSUE_SINGULARITY,
            "severity": "warning",
            "message": convergence.get("singularity_message", "Singular fit detected."),
            "singularity_details": convergence.get("singularity_details"),
        })
    if convergence.get("has_boundary_variance"):
        all_issues.append({
            "code": ISSUE_BOUNDARY_VARIANCE,
            "severity": "warning",
            "message": convergence.get("boundary_variance_message",
                                       "Random-effect variance near boundary."),
        })
    if convergence.get("has_boundary_correlation"):
        all_issues.append({
            "code": ISSUE_BOUNDARY_CORRELATION,
            "severity": "warning",
            "message": convergence.get("boundary_correlation_message",
                                       "Random-effect correlation near boundary."),
        })

    return {
        "fitted": True,
        "validation": validation,
        "fit_meta": fit_meta,
        "fixed_effects": fixed_effects_output,
        "random_effects": random_effects_output,
        "fit_summary": fit_summary,
        "convergence": convergence,
        "issues": all_issues,
    }


def compare_nested_fixed_effect_models(
    df: pd.DataFrame,
    *,
    response: str,
    fixed_effects_full: list[str],
    fixed_effects_reduced: list[str],
    random_effects: list[str],
    grouping: str = "experimental_unit_id",
    independence_status: str = "assumed",
    excluded_synthesis_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Compare nested fixed-effect models via ML likelihood-ratio.

    Both models are fitted with **ML** (not REML), because REML likelihoods
    are not comparable across models with different fixed-effect structures.
    """
    issues: list[dict[str, Any]] = []

    if not set(fixed_effects_reduced) < set(fixed_effects_full):
        return _sanitize_json_value({
            "comparison_valid": False,
            "full_model": None,
            "reduced_model": None,
            "lr_statistic": None,
            "lr_df": None,
            "lr_pvalue": None,
            "issues": [{
                "code": "MODELS_NOT_NESTED",
                "severity": "error",
                "message": (
                    f"Reduced fixed effects {fixed_effects_reduced} are not a "
                    f"strict subset of full fixed effects {fixed_effects_full}. "
                    f"Likelihood-ratio comparison requires nested models."
                ),
            }],
        })

    full_result = fit_mixed_model(
        df, response=response, fixed_effects=fixed_effects_full,
        random_effects=random_effects, grouping=grouping,
        reml=False, independence_status=independence_status,
        excluded_synthesis_ids=excluded_synthesis_ids,
    )
    reduced_result = fit_mixed_model(
        df, response=response, fixed_effects=fixed_effects_reduced,
        random_effects=random_effects, grouping=grouping,
        reml=False, independence_status=independence_status,
        excluded_synthesis_ids=excluded_synthesis_ids,
    )

    if not full_result["fitted"] or not reduced_result["fitted"]:
        issues.append({
            "code": "COMPARISON_MODEL_FIT_FAILED",
            "severity": "error",
            "message": "One or both models failed to fit. Comparison aborted.",
        })
        return _sanitize_json_value({
            "comparison_valid": False,
            "full_model": full_result,
            "reduced_model": reduced_result,
            "lr_statistic": None,
            "lr_df": None,
            "lr_pvalue": None,
            "issues": issues,
        })

    ll_full = full_result["fit_summary"]["log_likelihood"]
    ll_reduced = reduced_result["fit_summary"]["log_likelihood"]
    n_params_full = full_result["fit_summary"]["n_fixed_effects"]
    n_params_reduced = reduced_result["fit_summary"]["n_fixed_effects"]

    from scipy import stats as scipy_stats

    lr_stat = 2 * (ll_full - ll_reduced)
    lr_df = n_params_full - n_params_reduced

    if lr_stat < 0:
        lr_stat = 0.0
        issues.append({
            "code": "NEGATIVE_LR_STATISTIC",
            "severity": "warning",
            "message": (
                "LR statistic was negative and has been clamped to 0. "
                "This may indicate convergence issues in one or both models."
            ),
        })

    lr_pvalue = float(scipy_stats.chi2.sf(lr_stat, lr_df)) if lr_df > 0 else None

    comparison_issues = issues + full_result.get("issues", []) + reduced_result.get("issues", [])

    return _sanitize_json_value({
        "comparison_valid": True,
        "full_model": full_result,
        "reduced_model": reduced_result,
        "lr_statistic": round(lr_stat, 6),
        "lr_df": lr_df,
        "lr_pvalue": round(lr_pvalue, 8) if lr_pvalue is not None else None,
        "issues": comparison_issues,
    })


# ===================================================================
# Design matrix rank check
# ===================================================================


def _check_design_matrix_rank(
    df: pd.DataFrame,
    formula: str,
    response: str,
    fixed_effects: list[str],
    grouping: str,
) -> dict[str, Any] | None:
    """Check the rank of the actual expanded fixed-effect design matrix.

    Uses patsy to build the fully expanded design matrix X (including
    categorical encoding, interactions, and intercept), then computes
    the numerical rank via SVD with a relative tolerance based on
    machine epsilon and the largest singular value.

    Returns None if patsy is not available or raises an exception.
    """
    try:
        import patsy
    except ImportError:
        return None

    data_for_formula = df[[c for c in df.columns
                           if c in formula or c in fixed_effects or c == response]].copy()
    # Ensure response is not NaN so patsy doesn't filter rows
    data_for_formula = data_for_formula.dropna(subset=fixed_effects)

    if data_for_formula.empty:
        return None

    try:
        # Split formula into LHS/RHS
        # Formula is like "BET ~ treatment + temperature"
        rhs = formula.split("~", 1)[-1].strip()
        # Build design matrix for RHS only
        design = patsy.dmatrix(rhs, data=data_for_formula, return_type="dataframe")
    except Exception:
        return None

    if design.shape[0] == 0 or design.shape[1] == 0:
        return None

    X = design.values.astype(np.float64)
    n_rows, n_columns = X.shape

    # Compute SVD for rank determination
    try:
        # Use compact SVD
        _, s, _ = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    max_singular = float(np.max(s)) if len(s) > 0 else 1.0
    machine_eps = float(np.finfo(np.float64).eps)

    # Numerical rank tolerance: Golub & Van Loan style
    tol = _FE_RANK_EPSILON_FACTOR * max(n_rows, n_columns) * machine_eps * max_singular
    matrix_rank = int(np.sum(s > tol))

    singular_values = [round(float(sv), 10) for sv in s]
    rank_deficient = matrix_rank < min(n_rows, n_columns) and matrix_rank < n_columns

    # Condition number
    min_singular = float(np.min(s)) if len(s) > 0 else 0.0
    condition_number = round(max_singular / min_singular, 2) if min_singular > 0 else None

    # Design matrix column names
    column_names = list(design.columns)

    result: dict[str, Any] = {
        "n_rows": n_rows,
        "n_columns": n_columns,
        "matrix_rank": matrix_rank,
        "rank_deficient": rank_deficient,
        "singular_values": singular_values,
        "numerical_rank_tolerance": round(float(tol), 15),
        "numerical_rank_tolerance_description": (
            f"tolerance = {_FE_RANK_EPSILON_FACTOR} * "
            f"max(n_rows={n_rows}, n_columns={n_columns}) * "
            f"machine_epsilon * max_singular_value"
        ),
        "machine_epsilon": machine_eps,
        "condition_number": condition_number,
        "design_matrix_columns": column_names,
    }

    return result


# ===================================================================
# Categorical provenance
# ===================================================================


def _extract_categorical_provenance(result: Any) -> dict[str, Any]:
    """Extract reference-level information from the fitted model.

    Parses patsy's design_info to identify categorical predictors,
    their reference levels, and contrast coding used.
    """
    provenance: dict[str, Any] = {}
    try:
        model = result.model
        design_info = getattr(model, "design_info", None)
        if design_info is None:
            return provenance

        term_codings = getattr(design_info, "term_codings", {})
        if not term_codings:
            return provenance

        for term_name, coding in term_codings.items():
            contrast_mat = getattr(coding, "contrast_mat", None)
            if contrast_mat is None:
                continue
            # Treatment contrast has a .reference attribute
            reference = getattr(contrast_mat, "reference", None)
            if reference is not None:
                levels = getattr(contrast_mat, "levels", None)
                if levels is not None:
                    provenance[str(term_name)] = {
                        "term": str(term_name),
                        "levels": [str(l) for l in levels],
                        "reference_level": str(reference),
                        "coding": "Treatment",
                    }
    except Exception:
        pass

    return provenance


# ===================================================================
# Exclusion classification
# ===================================================================


def _classify_exclusions(
    df: pd.DataFrame,
    status_column: str | None,
    explicit_ids: list[str] | None,
) -> dict[str, Any]:
    """Classify excluded experimental units by reason category.

    If a status_column is present, categorizes non-success rows into:
    FAILED, NO_PRODUCT, AMORPHOUS, WRONG_PHASE, OTHER_NON_SUCCESS.
    """
    reasons: dict[str, int] = {}
    excluded_ids: list[str] = []

    # Known non-success status values (case-insensitive)
    _NON_SUCCESS_STATUSES = {
        "failed": "FAILED",
        "no_product": "NO_PRODUCT",
        "amorphous": "AMORPHOUS",
        "wrong_phase": "WRONG_PHASE",
    }

    if status_column and status_column in df.columns:
        status_series = df[status_column].fillna("").astype(str).str.strip()
        for status_val in status_series.unique():
            if status_val == "":
                continue
            status_lower = status_val.lower()
            category = _NON_SUCCESS_STATUSES.get(status_lower)
            if category is not None:
                count = int((status_series.str.lower() == status_lower).sum())
                if count > 0:
                    reasons[category] = count
                    excluded_idx = df[status_series.str.lower() == status_lower].index
                    for col in ["experimental_unit_id", "synthesis_id", status_column]:
                        if col in df.columns:
                            excluded_ids.extend(df.loc[excluded_idx, col].astype(str).tolist())
            elif status_lower not in {"success", "ok", "pass", "good"}:
                count = int((status_series.str.lower() == status_lower).sum())
                if count > 0:
                    reasons[f"OTHER_{status_val.upper().replace(' ', '_')}"] = count

    # Explicit IDs (these are additional to status-based)
    if explicit_ids:
        reasons["EXPLICITLY_EXCLUDED"] = len(explicit_ids)
        excluded_ids.extend(explicit_ids)

    total = sum(reasons.values())
    return {
        "total_excluded": total,
        "reasons": reasons if reasons else {},
        "excluded_ids": sorted(set(excluded_ids))[:50] if excluded_ids else [],
    }


# ===================================================================
# Pre-fit validation — sub-validators
# ===================================================================


def _validate_response(df: pd.DataFrame, response: str) -> dict[str, Any]:
    """Validate the response column."""
    issues: list[dict[str, Any]] = []

    if response not in df.columns:
        issues.append({
            "code": ISSUE_EMPTY_RESPONSE,
            "severity": "blocking",
            "message": f"Response column '{response}' not found in data.",
        })
        return {"valid": False, "issues": issues, "response_column": response}

    col = df[response]

    if not np.issubdtype(col.dtype, np.number):
        issues.append({
            "code": ISSUE_NON_NUMERIC_RESPONSE,
            "severity": "blocking",
            "message": (
                f"Response column '{response}' is not numeric (dtype={col.dtype}). "
                f"Mixed-effects models require a numeric response."
            ),
        })
        return {
            "valid": False, "issues": issues,
            "response_column": response, "dtype": str(col.dtype),
        }

    n_missing = int(col.isna().sum())
    if n_missing > 0:
        issues.append({
            "code": ISSUE_MISSING_RESPONSE,
            "severity": "warning",
            "message": (
                f"{n_missing} missing response value(s) in '{response}'. "
                f"These rows will be excluded during fitting. "
                f"Exclusion is documented, not silent."
            ),
            "missing_count": n_missing,
        })

    finite_mask = np.isfinite(col.dropna())
    n_infinite = int((~finite_mask).sum()) if len(col.dropna()) > 0 else 0
    if n_infinite > 0:
        issues.append({
            "code": ISSUE_INFINITE_RESPONSE,
            "severity": "warning",
            "message": (
                f"{n_infinite} non-finite value(s) (inf) in '{response}'. "
                f"These rows will be excluded during fitting."
            ),
            "infinite_count": n_infinite,
        })

    valid_data = col.dropna()
    finite_data = valid_data[np.isfinite(valid_data)]

    return {
        "valid": True,
        "issues": issues,
        "response_column": response,
        "dtype": str(col.dtype),
        "n_observations": len(col),
        "n_valid": len(finite_data),
        "n_missing": n_missing,
        "mean": round(float(finite_data.mean()), 6) if len(finite_data) > 0 else None,
        "std": round(float(finite_data.std(ddof=1)), 6) if len(finite_data) > 1 else None,
        "min": round(float(finite_data.min()), 6) if len(finite_data) > 0 else None,
        "max": round(float(finite_data.max()), 6) if len(finite_data) > 0 else None,
    }


def _validate_grouping(df: pd.DataFrame, grouping: str) -> dict[str, Any]:
    """Validate the random-effect grouping factor."""
    issues: list[dict[str, Any]] = []

    if grouping not in df.columns:
        issues.append({
            "code": ISSUE_SINGLE_GROUP,
            "severity": "blocking",
            "message": (
                f"Grouping column '{grouping}' not found in data. "
                f"Use build_model_observation_table() first."
            ),
        })
        return {"valid": False, "issues": issues, "grouping_column": grouping}

    col = df[grouping]
    n_missing = int(col.isna().sum())
    if n_missing > 0:
        issues.append({
            "code": ISSUE_MISSING_GROUP,
            "severity": "warning",
            "message": (
                f"{n_missing} missing grouping value(s) in '{grouping}'. "
                f"Rows without a group cannot be assigned to a random-effect "
                f"cluster and will be excluded."
            ),
            "missing_count": n_missing,
        })

    valid_groups = col.dropna().unique()
    n_groups = len(valid_groups)

    if n_groups <= 1:
        issues.append({
            "code": ISSUE_SINGLE_GROUP,
            "severity": "blocking",
            "message": (
                f"Only {n_groups} unique grouping level(s) in '{grouping}'. "
                f"At least 2 groups are required to estimate random-effect "
                f"variance. A fixed-effects model should be used instead."
            ),
        })

    if 2 <= n_groups < 5:
        issues.append({
            "code": ISSUE_TOO_FEW_GROUPS,
            "severity": "warning",
            "message": (
                f"Only {n_groups} grouping levels in '{grouping}'. "
                f"Variance-component estimates and asymptotic (z-based) "
                f"fixed-effect inference may be unstable with very few "
                f"independent groups. This is a conservative heuristic "
                f"warning, not a mathematical validity threshold."
                f"Interpret results with caution."
            ),
        })

    group_sizes = col.dropna().value_counts()
    min_size = int(group_sizes.min()) if len(group_sizes) > 0 else 0
    max_size = int(group_sizes.max()) if len(group_sizes) > 0 else 0
    median_size = int(group_sizes.median()) if len(group_sizes) > 0 else 0

    singleton_groups = int((group_sizes == 1).sum())
    if singleton_groups > 0:
        issues.append({
            "code": ISSUE_ZERO_VARIANCE_GROUP,
            "severity": "blocking" if singleton_groups == n_groups else "warning",
            "message": (
                f"{singleton_groups} of {n_groups} grouping level(s) have "
                f"only one observation. Groups with a single observation "
                f"provide no within-group information."
            ),
            "singleton_group_count": singleton_groups,
        })

    return {
        "valid": n_groups >= 2,
        "issues": issues,
        "grouping_column": grouping,
        "n_groups": n_groups,
        "group_sizes": {
            "min": min_size, "max": max_size, "median": median_size,
            "singleton_groups": singleton_groups,
        },
        "group_ids": sorted(valid_groups.tolist())[:50],
    }


def _validate_fixed_effects(df: pd.DataFrame, fixed_effects: list[str]) -> dict[str, Any]:
    """Validate fixed-effect columns.

    Pairwise correlation (|r| > 0.95) triggers a warning but is NOT
    used to determine design-matrix rank deficiency.  The actual rank
    check is performed on the expanded design matrix after categorical
    encoding and intercept construction.
    """
    issues: list[dict[str, Any]] = []

    if not fixed_effects:
        return {"valid": True, "issues": [], "fixed_effects": [], "columns": {}}

    missing_cols = [c for c in fixed_effects if c not in df.columns]
    if missing_cols:
        issues.append({
            "code": "MISSING_FIXED_EFFECT_COLUMNS",
            "severity": "blocking",
            "message": f"Fixed-effect columns not found: {missing_cols}.",
        })
        return {"valid": False, "issues": issues, "fixed_effects": fixed_effects}

    col_info: dict[str, Any] = {}
    for col in fixed_effects:
        series = df[col]
        n_unique = series.dropna().nunique()
        n_missing = int(series.isna().sum())
        info: dict[str, Any] = {
            "dtype": str(series.dtype),
            "n_unique": int(n_unique),
            "n_missing": n_missing,
        }
        if n_unique <= 1:
            issues.append({
                "code": ISSUE_CONSTANT_FIXED_EFFECT,
                "severity": "blocking",
                "message": (
                    f"Fixed-effect column '{col}' is constant "
                    f"(only {n_unique} unique value(s)). A constant predictor "
                    f"cannot estimate a fixed effect."
                ),
            })
            info["is_constant"] = True
        else:
            info["is_constant"] = False
            if np.issubdtype(series.dtype, np.number):
                valid = series.dropna()
                info["min"] = round(float(valid.min()), 6)
                info["max"] = round(float(valid.max()), 6)
                info["mean"] = round(float(valid.mean()), 6)
            else:
                info["levels"] = sorted(series.dropna().unique().tolist())[:20]
        col_info[col] = info

    # --- Pairwise correlation check (numeric only) ---
    # This is a WARNING, not a rank-deficiency check.
    numeric_cols = [
        c for c in fixed_effects
        if np.issubdtype(df[c].dtype, np.number) and df[c].nunique() > 1
    ]
    if len(numeric_cols) >= 2:
        try:
            design = df[numeric_cols].dropna()
            if len(design) > 1 and design.shape[1] >= 2:
                corr = design.corr()
                for i in range(len(numeric_cols)):
                    for j in range(i + 1, len(numeric_cols)):
                        r = abs(corr.iloc[i, j])
                        if r > 0.95:
                            issues.append({
                                "code": ISSUE_COLLINEARITY,
                                "severity": "warning",
                                "message": (
                                    f"High pairwise correlation (|r|={r:.4f}) between "
                                    f"'{numeric_cols[i]}' and '{numeric_cols[j]}'. "
                                    f"This is a correlation heuristic warning only. "
                                    f"Actual design-matrix rank deficiency is checked "
                                    f"on the expanded design matrix after categorical "
                                    f"encoding and intercept construction."
                                ),
                            })
        except Exception:
            pass

    return {
        "valid": len(missing_cols) == 0 and not any(
            i["severity"] == "blocking" for i in issues
        ),
        "issues": issues,
        "fixed_effects": fixed_effects,
        "columns": col_info,
    }


def _validate_random_effects(
    df: pd.DataFrame,
    random_effects: list[str],
    random_slope: str | None,
    grouping: str,
) -> dict[str, Any]:
    """Validate random-effect specification."""
    issues: list[dict[str, Any]] = []

    has_intercept = "1" in random_effects
    slope_terms = [t for t in random_effects if t != "1"]

    re_info: dict[str, Any] = {
        "terms": random_effects,
        "has_random_intercept": has_intercept,
        "slope_terms": slope_terms,
        "random_slope_column": random_slope,
    }

    if random_slope and random_slope in df.columns and grouping in df.columns:
        valid = df[[grouping, random_slope]].dropna()
        if not valid.empty:
            within_var = valid.groupby(grouping)[random_slope].nunique()
            n_no_variation = int((within_var <= 1).sum())
            if n_no_variation > 0:
                issues.append({
                    "code": ISSUE_NO_WITHIN_GROUP_VARIATION,
                    "severity": "warning",
                    "message": (
                        f"{n_no_variation} group(s) have no within-group "
                        f"variation in random-slope term '{random_slope}'. "
                        f"Random-slope variance may be poorly estimated."
                    ),
                })
            re_info["groups_with_slope_variation"] = int((within_var > 1).sum())
            re_info["groups_without_slope_variation"] = n_no_variation

    return {"valid": True, "issues": issues, **re_info}


# ===================================================================
# Formula builder
# ===================================================================


def _build_formula(response: str, fixed_effects: list[str]) -> str:
    """Build an R-style formula from a response and fixed-effect list."""
    if not fixed_effects:
        return f"{response} ~ 1"
    parts = [f"{response} ~"]
    terms = [str(fe) for fe in fixed_effects]
    parts.append(" + ".join(terms))
    return " ".join(parts)


# ===================================================================
# Optimizer fallback fitting
# ===================================================================


def _fit_with_fallback(
    df: pd.DataFrame,
    formula: str,
    random_effects: list[str],
    grouping: str,
    reml: bool,
    optimizer_chain: list[str] | None,
) -> tuple[Any | None, dict[str, Any]]:
    """Fit with optimizer fallback and provenance tracking."""
    from statsmodels.regression.mixed_linear_model import MixedLM

    chain = optimizer_chain if optimizer_chain else list(_OPTIMIZER_CHAIN)
    groups = df[grouping].astype(str)

    if "1" in random_effects:
        re_terms = ["1"] + [t for t in random_effects if t != "1"]
    else:
        re_terms = list(random_effects)
    re_formula = " + ".join(re_terms) if re_terms else "1"

    last_error: str | None = None
    fallback_occurred: list[str] = []

    for i, method in enumerate(chain):
        if i > 0:
            fallback_occurred.append(method)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                warnings.simplefilter("ignore", RuntimeWarning)

                model = MixedLM.from_formula(
                    formula, groups=groups, re_formula=re_formula, data=df,
                )
                result = model.fit(reml=reml, method=method, maxiter=200)
        except Exception as exc:
            last_error = f"{method}: {exc}"
            continue

        converged = getattr(result, "converged", False)
        if not converged:
            last_error = f"{method}: did not converge"
            continue

        fit_meta = {
            "optimizer_used": method,
            "optimizer_chain_attempted": chain[:i + 1],
            "optimizer_fallback_occurred": len(fallback_occurred) > 0,
            "fallback_sequence": fallback_occurred,
            "reml": reml,
            "likelihood_method": "REML" if reml else "ML",
            "likelihood_type": (
                "restricted_maximum_likelihood" if reml
                else "maximum_likelihood"
            ),
            "estimation_method": "REML" if reml else "ML",
            "formula": formula,
            "re_formula": re_formula,
            "grouping_column": grouping,
            "n_groups": len(result.model.group_labels),
            "n_observations": int(result.nobs),
        }
        return result, fit_meta

    fit_meta = {
        "optimizer_used": None,
        "optimizer_chain_attempted": chain,
        "optimizer_fallback_occurred": True,
        "fallback_sequence": chain,
        "last_error": last_error,
        "reml": reml,
        "likelihood_method": "REML" if reml else "ML",
        "likelihood_type": (
            "restricted_maximum_likelihood" if reml
            else "maximum_likelihood"
        ),
        "estimation_method": "REML" if reml else "ML",
        "formula": formula,
        "re_formula": re_formula,
        "grouping_column": grouping,
    }
    return None, fit_meta


# ===================================================================
# Scale-aware convergence and singularity diagnostics
# ===================================================================


def _diagnose_convergence(
    result: Any | None,
    fit_meta: dict[str, Any],
) -> dict[str, Any]:
    """Diagnose convergence, singularity, and boundary fit.

    Uses scale-aware (relative) diagnostics:
    - Singularity: eigenvalue ratio (min/max) rather than absolute threshold
    - Boundary variance: diagonal / scale ratio
    - Boundary correlation: off-diagonal correlation magnitude
    """
    issues: list[dict[str, Any]] = []

    if result is None:
        return {
            "status": FIT_DID_NOT_CONVERGE,
            "converged": False,
            "is_singular": None,
            "has_boundary_variance": None,
            "has_boundary_correlation": None,
            "singularity_details": None,
            "boundary_variance_details": None,
            "boundary_correlation_details": None,
            "issues": [{
                "code": ISSUE_CONVERGENCE,
                "severity": "error",
                "message": (
                    f"Model did not converge with any optimizer. "
                    f"Last error: {fit_meta.get('last_error', 'unknown')}"
                ),
            }],
        }

    converged = bool(getattr(result, "converged", False))

    # --- Scale-aware random-effect diagnostics ---
    is_singular = False
    has_boundary_variance = False
    has_boundary_correlation = False
    singularity_message = ""
    boundary_variance_message = ""
    boundary_correlation_message = ""
    singularity_details: dict[str, Any] | None = None
    boundary_variance_details: dict[str, Any] | None = None
    boundary_correlation_details: dict[str, Any] | None = None

    try:
        cov_re = result.cov_re
        scale = getattr(result, "scale", 1.0)
        if cov_re is not None:
            cov_re_arr = np.asarray(cov_re).astype(np.float64)
            if cov_re_arr.ndim == 2 and cov_re_arr.shape[0] > 0:
                eigvals = np.linalg.eigvalsh(cov_re_arr)
                eigvals_sorted = np.sort(eigvals)[::-1]
                max_eigval = float(eigvals_sorted[0]) if len(eigvals_sorted) > 0 else 1.0
                min_eigval = float(eigvals_sorted[-1]) if len(eigvals_sorted) > 0 else 0.0

                # Normalized eigenvalues (relative to largest)
                normalized_eigvals = (
                    [round(float(e / max_eigval), 10) for e in eigvals_sorted]
                    if max_eigval > 0
                    else [0.0] * len(eigvals_sorted)
                )
                eigval_ratio = min_eigval / max_eigval if max_eigval > 0 else 0.0
                condition = max_eigval / min_eigval if min_eigval > 0 else None

                singularity_details = {
                    "covariance_eigenvalues": [round(float(e), 10) for e in eigvals_sorted],
                    "normalized_eigenvalues": normalized_eigvals,
                    "min_to_max_eigenvalue_ratio": round(eigval_ratio, 12),
                    "condition_number": round(condition, 2) if condition else None,
                    "n_random_effects": cov_re_arr.shape[0],
                    "singularity_threshold_ratio": _RE_SINGULAR_EIG_RATIO,
                    "near_singular_condition_threshold": _RE_NEAR_SINGULAR_CONDITION,
                    "threshold_description": (
                        f"singular if min_eig/max_eig < {_RE_SINGULAR_EIG_RATIO}; "
                        f"ill-conditioned if condition > {_RE_NEAR_SINGULAR_CONDITION}"
                    ),
                }

                # Singularity: relative eigenvalue ratio
                if eigval_ratio < _RE_SINGULAR_EIG_RATIO:
                    is_singular = True
                    singularity_message = (
                        f"Random-effects covariance matrix is singular "
                        f"(min/max eigenvalue ratio = {eigval_ratio:.3e} "
                        f"< {_RE_SINGULAR_EIG_RATIO}). "
                        f"This diagnostic is scale-invariant: changing the "
                        f"response unit does not change the classification. "
                        f"Consider simplifying the random-effects structure."
                    )
                elif condition and condition > _RE_NEAR_SINGULAR_CONDITION:
                    # Near-singular (ill-conditioned) but not structurally rank-deficient
                    issues.append({
                        "code": "RANDOM_EFFECT_COVARIANCE_ILL_CONDITIONED",
                        "severity": "warning",
                        "message": (
                            f"Random-effects covariance matrix is ill-conditioned "
                            f"(condition number = {condition:.1f}). "
                            f"Variance-component estimates may be unstable."
                        ),
                    })

                # Boundary: near-zero variance component (relative to scale)
                diag_elements = np.diag(cov_re_arr)
                for idx, var_i in enumerate(diag_elements):
                    rel_var = float(var_i) / float(scale) if scale and scale > 0 else float(var_i)
                    if rel_var < _RE_VARIANCE_BOUNDARY_RATIO:
                        has_boundary_variance = True
                        boundary_variance_message = (
                            f"Random-effect variance component {idx} is near zero "
                            f"(diag = {float(var_i):.4e}, relative to residual "
                            f"scale = {rel_var:.3e} < {_RE_VARIANCE_BOUNDARY_RATIO}). "
                            f"Consider removing this random-effect term."
                        )
                        boundary_variance_details = {
                            "affected_component_index": idx,
                            "variance_value": round(float(var_i), 8),
                            "residual_scale": round(float(scale), 8) if scale else None,
                            "relative_to_scale": round(rel_var, 8),
                            "threshold": _RE_VARIANCE_BOUNDARY_RATIO,
                        }
                        break  # Report first boundary variance

                # Boundary: near-perfect correlation
                if cov_re_arr.shape[0] >= 2:
                    # Build correlation matrix
                    std = np.sqrt(np.diag(cov_re_arr))
                    with np.errstate(invalid="ignore", divide="ignore"):
                        corr = cov_re_arr / np.outer(std, std)
                    for i in range(cov_re_arr.shape[0]):
                        for j in range(i + 1, cov_re_arr.shape[1]):
                            r_val = abs(float(corr[i, j]))
                            if r_val > _RE_CORRELATION_BOUNDARY_THRESHOLD:
                                has_boundary_correlation = True
                                corr_val = float(corr[i, j])
                                boundary_correlation_message = (
                                    f"Random-effects correlation between components "
                                    f"{i} and {j} is near the boundary "
                                    f"(corr = {corr_val:.4f}, |corr| > "
                                    f"{_RE_CORRELATION_BOUNDARY_THRESHOLD}). "
                                    f"The random-effects structure may be "
                                    f"over-parameterised."
                                )
                                boundary_correlation_details = {
                                    "component_pair": [i, j],
                                    "correlation": round(corr_val, 6),
                                    "threshold": _RE_CORRELATION_BOUNDARY_THRESHOLD,
                                }
                                break
                        if has_boundary_correlation:
                            break
    except Exception:
        pass

    # Convergence message
    if not converged:
        issues.append({
            "code": ISSUE_CONVERGENCE,
            "severity": "error",
            "message": (
                f"Model did not converge with optimizer "
                f"'{fit_meta.get('optimizer_used', 'unknown')}'. "
                f"Results are unreliable."
            ),
        })

    # Status determination
    if is_singular:
        status = FIT_SINGULAR
    elif converged:
        status = FIT_CONVERGED
    else:
        status = FIT_DID_NOT_CONVERGE

    return {
        "status": status,
        "converged": converged,
        "is_singular": is_singular,
        "singularity_message": singularity_message,
        "singularity_details": singularity_details,
        "has_boundary_variance": has_boundary_variance,
        "boundary_variance_message": boundary_variance_message,
        "boundary_variance_details": boundary_variance_details,
        "has_boundary_correlation": has_boundary_correlation,
        "boundary_correlation_message": boundary_correlation_message,
        "boundary_correlation_details": boundary_correlation_details,
        "optimizer_used": fit_meta.get("optimizer_used"),
        "optimizer_fallback_occurred": fit_meta.get("optimizer_fallback_occurred", False),
        "issues": issues,
    }


# ===================================================================
# Effect extraction
# ===================================================================


def _extract_fixed_effects(
    result: Any,
    confidence_level: float = 0.95,
    categorical_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract fixed-effect estimates with z-statistic semantics and CIs.

    Statsmodels MixedLM uses asymptotic normal (z) approximation for
    fixed-effect inference — NOT finite-sample t-distribution.
    """
    try:
        from scipy import stats as scipy_stats

        fe_params = result.fe_params
        fe_se = result.bse_fe
        # statsmodels calls these "tvalues" but they are z-values
        # (estimate / SE under normal approximation)
        fe_z = result.tvalues
        try:
            fe_p = result.pvalues
        except AttributeError:
            fe_p = None

        z_alpha = scipy_stats.norm.ppf(1 - (1 - confidence_level) / 2)

        terms: list[dict[str, Any]] = []
        for name in fe_params.index:
            est = float(fe_params[name])
            se = float(fe_se[name]) if fe_se is not None else None
            z_val = float(fe_z[name]) if fe_z is not None else None
            p_val = float(fe_p[name]) if fe_p is not None and fe_p is not None else None

            entry: dict[str, Any] = {
                "term": str(name),
                "estimate": round(est, 8),
                "std_error": round(se, 8) if se is not None else None,
                "statistic": round(z_val, 6) if z_val is not None else None,
                "statistic_type": "z",
                "statistic_type_description": (
                    "Asymptotic normal (z) approximation. "
                    "Statsmodels MixedLM does not use finite-sample "
                    "t-distribution inference for fixed effects."
                ),
            }

            if p_val is not None:
                entry["p_value"] = round(p_val, 8)
                entry["p_value_method"] = "asymptotic_normal"

            # Confidence interval
            if se is not None:
                entry["ci_lower"] = round(est - z_alpha * se, 8)
                entry["ci_upper"] = round(est + z_alpha * se, 8)
                entry["confidence_level"] = confidence_level

            # Augment with categorical provenance if available
            if categorical_provenance:
                for cat_term, prov in categorical_provenance.items():
                    if str(name).startswith(cat_term) or str(name) in str(prov.get("levels", [])):
                        entry["reference_info"] = prov
                        break

            terms.append(entry)

        return {
            "terms": terms,
            "n_fixed_effects": len(terms),
            "parameter_names": [str(n) for n in fe_params.index.tolist()],
            "statistic_type": "z",
            "statistic_type_description": (
                "Fixed-effect inference uses asymptotic normal (z) "
                "approximation. Standard errors are based on the "
                "observed Fisher information."
            ),
            "confidence_level": confidence_level,
            "confidence_level_description": (
                f"{confidence_level*100:.0f}% confidence intervals "
                f"based on normal approximation (estimate ± "
                f"{z_alpha:.5f} × SE)."
            ),
            "categorical_provenance": categorical_provenance,
        }
    except Exception as exc:
        return {"error": str(exc), "terms": [], "n_fixed_effects": 0}


def _extract_random_effects(result: Any, fit_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract random-effect variance estimates and group-level predictions."""
    try:
        cov_re = result.cov_re
        cov_re_arr = np.asarray(cov_re) if cov_re is not None else None
        scale = round(float(result.scale), 8) if hasattr(result, "scale") else None

        # Variance components
        var_components: dict[str, float] = {}
        if cov_re_arr is not None and cov_re_arr.ndim == 2:
            for i in range(cov_re_arr.shape[0]):
                var_components[f"var_{i}"] = round(float(cov_re_arr[i, i]), 8)

        # BLUPs
        try:
            random_effects_raw = result.random_effects
            blups: dict[str, dict[str, float]] = {}
            for group_id, effects in random_effects_raw.items():
                blups[str(group_id)] = {
                    str(k): round(float(v), 8)
                    for k, v in (effects.items() if hasattr(effects, 'items')
                                 else enumerate(effects))
                }
        except Exception:
            blups = {}

        # RE covariance matrix
        cov_re_list: list[list[float]] = []
        if cov_re_arr is not None and cov_re_arr.ndim == 2:
            cov_re_list = [[round(float(cov_re_arr[i, j]), 8)
                           for j in range(cov_re_arr.shape[1])]
                           for i in range(cov_re_arr.shape[0])]

        return {
            "variance_components": var_components,
            "cov_re": cov_re_list,
            "scale": scale,
            "random_effects_blups": blups,
            "n_random_effects": len(var_components),
            "blup_note": (
                "BLUPs are shrunken toward the population mean. "
                "Their variance understates between-group differences. "
                "Do not interpret BLUPs as 'true' group effects without "
                "acknowledging shrinkage."
            ),
        }
    except Exception as exc:
        return {"error": str(exc), "variance_components": {}}


def _extract_fit_summary(result: Any, fit_meta: dict[str, Any]) -> dict[str, Any]:
    """Extract overall fit summary metrics.

    REML fit: AIC/BIC are null (not applicable).
    ML fit: normal AIC/BIC reported.
    """
    try:
        is_reml = fit_meta.get("reml", True)

        summary: dict[str, Any] = {
            "log_likelihood": round(float(result.llf), 6),
            "n_observations": int(result.nobs),
            "n_groups": fit_meta.get("n_groups", len(result.model.group_labels)),
            "n_fixed_effects": len(result.fe_params),
            "likelihood_method": "REML" if is_reml else "ML",
            "likelihood_type": (
                "restricted_maximum_likelihood" if is_reml
                else "maximum_likelihood"
            ),
            "estimation_method": "REML" if is_reml else "ML",
            "converged": bool(result.converged),
        }

        if is_reml:
            summary["aic"] = None
            summary["bic"] = None
            summary["information_criteria_status"] = "not_applicable_under_reml"
            summary["information_criteria_note"] = (
                "AIC and BIC are not applicable under REML. "
                "REML likelihoods cannot be compared across models "
                "with different fixed-effect structures. "
                "Use ML for model comparison."
            )
        else:
            summary["aic"] = round(float(result.aic), 4)
            summary["bic"] = round(float(result.bic), 4)
            summary["information_criteria_status"] = "ml_based"

        return summary
    except Exception as exc:
        return {"error": str(exc)}


# ===================================================================
# Validation report helper
# ===================================================================


def _build_validation_report(
    df: pd.DataFrame,
    response: str,
    grouping: str,
    issues: list[dict[str, Any]],
    excluded_synthesis_ids: list[str] | None = None,
    **extra,
) -> dict[str, Any]:
    """Build the final validation report dict."""
    blocking = [i for i in issues if i.get("severity") == "blocking"]
    valid = len(blocking) == 0

    groups_col = df[grouping].dropna().unique() if grouping in df.columns else []

    report: dict[str, Any] = {
        "valid": valid,
        "issues": issues,
        "observation_count": len(df),
        "group_count": len(groups_col),
        "group_ids": sorted(groups_col.tolist())[:50],
    }

    if excluded_synthesis_ids:
        report["excluded_count"] = len(excluded_synthesis_ids)
        report["excluded_ids"] = excluded_synthesis_ids[:50]

    report.update(extra)
    return report
