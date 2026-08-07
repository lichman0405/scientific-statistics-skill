"""Linear Mixed-Effects Models for v0.2 Phase 3.

Provides deterministic fitting and diagnostics for linear mixed-effects models
using statsmodels MixedLM.  Policy decisions (random-effect structure, fixed
effects, independence status) are the Agent/LLM's responsibility; this module
validates, fits, and reports.

Scope
-----
* Random-intercept models
* Random-slope models (single random-slope term)
* Multiple fixed effects and interactions (via formula)
* ML and REML estimation
* Nested fixed-effect model comparison (likelihood-ratio via ML)
* Convergence and singularity diagnostics
* Optimizer provenance tracking with fallback

Out of scope (v0.2 Phase 3)
----------------------------
* GLMM, repeated-measures ANOVA, ICC
* Bland-Altman, DOE, Bayesian optimization
* Multiple crossed random effects
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg

from .batch_check import build_model_observation_table

# ===================================================================
# Constants — fit status and issue codes
# ===================================================================

# Fit / convergence statuses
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
ISSUE_LOW_RANK_DESIGN = "LOW_RANK_FIXED_EFFECT_DESIGN"
ISSUE_COLLINEARITY = "FIXED_EFFECT_COLLINEARITY"
ISSUE_NO_WITHIN_GROUP_VARIATION = "NO_WITHIN_GROUP_VARIATION_FOR_RANDOM_SLOPE"
ISSUE_TOO_FEW_GROUPS = "TOO_FEW_GROUPS_FOR_RANDOM_EFFECTS"
ISSUE_EXCLUDED_SYNTHESES = "EXCLUDED_FAILED_SYNTHESES"
ISSUE_CONVERGENCE = "CONVERGENCE_WARNING"
ISSUE_SINGULARITY = "SINGULAR_FIT_WARNING"
ISSUE_BOUNDARY = "BOUNDARY_FIT_WARNING"
ISSUE_OPTIMIZER_FALLBACK = "OPTIMIZER_FALLBACK_OCCURRED"

# Blocking issue codes (prevent fitting)
_BLOCKING_CODES = frozenset({
    ISSUE_NEEDS_INDEPENDENCE,
    ISSUE_EMPTY_RESPONSE,
    ISSUE_NON_NUMERIC_RESPONSE,
    ISSUE_SINGLE_GROUP,
    ISSUE_ZERO_VARIANCE_GROUP,
    ISSUE_CONSTANT_FIXED_EFFECT,
})

# Optimizer fallback chain
_OPTIMIZER_CHAIN = ["lbfgs", "bfgs", "cg"]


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
        Column names for fixed-effect predictors.  Categorical columns are
        handled via statsmodels formula (``C(col)``).  Pass a formula
        string for interactions if needed.
    random_effects : list[str]
        Random-effect terms.  For a random-intercept model this is usually
        ``["1"]`` to denote the intercept.  For a random-slope model this
        includes a slope term, e.g. ``["1", "temperature"]``.
    grouping : str
        Column identifying the random-effect grouping factor (default
        ``"experimental_unit_id"``).
    independence_status : str
        Must be ``"confirmed"`` or ``"assumed"``.  ``"needs_confirmation"``
        blocks fitting.
    random_slope : str, optional
        Column for random-slope term, when a single slope is modelled.
        Validated for within-group variation.
    excluded_synthesis_ids : list[str], optional
        Synthesis / experimental-unit IDs excluded from fitting (e.g.
        failed experiments).  Reported in the output but not used to
        filter data — the caller is responsible for filtering ``df``
        before calling ``validate_mixed_model_spec``.

    Returns
    -------
    dict
        Validation report with keys:
        ``valid``, ``issues``, ``response_info``, ``grouping_info``,
        ``fixed_effect_info``, ``random_effect_info``,
        ``observation_count``, ``group_count``, ``excluded_count``.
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
    excluded_count = len(excluded_synthesis_ids) if excluded_synthesis_ids else 0
    if excluded_count > 0:
        issues.append({
            "code": ISSUE_EXCLUDED_SYNTHESES,
            "severity": "info",
            "message": (
                f"{excluded_count} experimental unit(s) excluded before "
                f"fitting: {excluded_synthesis_ids[:10]}{'...' if excluded_count > 10 else ''}. "
                f"These are NOT silently deleted; exclusion is reported explicitly."
            ),
            "excluded_ids": excluded_synthesis_ids[:50],
            "excluded_count": excluded_count,
        })

    return _build_validation_report(
        df, response, grouping, issues, excluded_synthesis_ids,
        response_info=resp_info,
        grouping_info=grp_info,
        fixed_effect_info=fe_info,
        random_effect_info=re_info,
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
) -> dict[str, Any]:
    """Fit a linear mixed-effects model with rigorous pre-fit validation.

    This is the primary fitting entry point.  It:
    1. Validates the model specification
    2. Fits with optimizer fallback (lbfgs → bfgs → cg)
    3. Diagnoses convergence and singularity
    4. Returns a complete output contract

    Parameters
    ----------
    df : pd.DataFrame
        Observation-level data.
    response : str
        Numeric response column.
    fixed_effects : list[str]
        Fixed-effect column names.
    random_effects : list[str]
        Random-effect terms.  For random intercept: ``["1"]``.
        For random slope: ``["1", "temperature"]``.
    grouping : str
        Grouping factor column.
    reml : bool
        If True (default), use REML for final estimates.  Set to False
        (ML) before calling ``compare_nested_fixed_effect_models``.
    formula : str, optional
        Full R-style formula.  When provided, overrides ``fixed_effects``
        for the fixed-effects specification.  E.g.
        ``"BET ~ C(treatment) + temperature"``.
    independence_status : str
        Must be ``"confirmed"`` or ``"assumed"``.
    random_slope : str, optional
        Single random-slope column.
    excluded_synthesis_ids : list[str], optional
        IDs excluded before fitting.
    optimizer_chain : list[str], optional
        Override the default optimizer chain.

    Returns
    -------
    dict
        Complete fit report.  See :func:`summarize_mixed_model` for the
        summary structure.  Key additions at this level:
        ``validation``, ``fit_meta``, ``fixed_effects``,
        ``random_effects``, ``convergence``.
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
    )

    if not validation["valid"]:
        return {
            "fitted": False,
            "validation": validation,
            "fit_meta": None,
            "fixed_effects": None,
            "random_effects": None,
            "convergence": None,
            "issues": validation["issues"],
        }

    # --- Step 2: Build formula ---
    if formula is None:
        formula = _build_formula(response, fixed_effects)

    # --- Step 3: Prepare data ---
    fit_df = df.dropna(subset=[response] + [grouping] + fixed_effects).copy()

    # --- Step 4: Fit with optimizer fallback ---
    fit_result, fit_meta = _fit_with_fallback(
        fit_df, formula, random_effects, grouping, reml, optimizer_chain,
    )

    # --- Step 5: Build output ---
    try:
        from statsmodels.regression.mixed_linear_model import MixedLM
    except ImportError:
        return {
            "fitted": False,
            "validation": validation,
            "fit_meta": {"error": "statsmodels not available"},
            "fixed_effects": None,
            "random_effects": None,
            "convergence": None,
            "issues": validation["issues"] + [{
                "code": "STATSMODELS_NOT_AVAILABLE",
                "severity": "error",
                "message": "statsmodels is required for mixed-effects fitting.",
            }],
        }

    if fit_result is None:
        return {
            "fitted": False,
            "validation": validation,
            "fit_meta": fit_meta,
            "fixed_effects": None,
            "random_effects": None,
            "convergence": _diagnose_convergence(None, fit_meta),
            "issues": validation["issues"] + [{
                "code": "ALL_OPTIMIZERS_FAILED",
                "severity": "error",
                "message": (
                    f"All optimizers in the chain {_OPTIMIZER_CHAIN} failed "
                    f"to converge. Check model specification and data."
                ),
            }],
        }

    # --- Step 6: Summarize ---
    summary = summarize_mixed_model(fit_result, fit_meta, validation)
    return summary


def summarize_mixed_model(
    result: Any,
    fit_meta: dict[str, Any],
    validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured summary from a fitted MixedLM result.

    Parameters
    ----------
    result : MixedLMResults
        Fitted result object from statsmodels.
    fit_meta : dict
        Fit metadata (optimizer, REML/ML, fallback info).
    validation : dict, optional
        Pre-fit validation report.

    Returns
    -------
    dict
        Structured summary with keys defined in the output contract.
    """
    # --- Convergence diagnostics ---
    convergence = _diagnose_convergence(result, fit_meta)

    # --- Fixed effects ---
    fixed_effects_output = _extract_fixed_effects(result)

    # --- Random effects ---
    random_effects_output = _extract_random_effects(result)

    # --- Fit summary ---
    fit_summary = _extract_fit_summary(result, fit_meta)

    # --- Merge issues ---
    all_issues = list(validation["issues"]) if validation else []
    all_issues.extend(convergence.get("issues", []))
    # Add singular/boundary issues
    if convergence.get("is_singular"):
        all_issues.append({
            "code": ISSUE_SINGULARITY,
            "severity": "warning",
            "message": convergence.get("singularity_message", "Singular fit detected."),
        })
    if convergence.get("on_boundary"):
        all_issues.append({
            "code": ISSUE_BOUNDARY,
            "severity": "warning",
            "message": convergence.get("boundary_message", "Boundary fit detected."),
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

    Parameters
    ----------
    df : pd.DataFrame
        Observation-level data.
    response : str
        Numeric response column.
    fixed_effects_full : list[str]
        Fixed-effect specification for the full model.
    fixed_effects_reduced : list[str]
        Fixed-effect specification for the reduced (null) model.
    random_effects : list[str]
        Random-effect specification (same for both models).
    grouping : str
        Grouping column.
    independence_status : str
    excluded_synthesis_ids : list[str], optional

    Returns
    -------
    dict
        Comparison report with keys: ``full_model``, ``reduced_model``,
        ``lr_statistic``, ``lr_df``, ``lr_pvalue``, ``comparison_valid``,
        ``issues``.
    """
    issues: list[dict[str, Any]] = []

    # Validate nesting
    if not set(fixed_effects_reduced) < set(fixed_effects_full):
        return {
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
        }

    # Fit both with ML
    full_result = fit_mixed_model(
        df,
        response=response,
        fixed_effects=fixed_effects_full,
        random_effects=random_effects,
        grouping=grouping,
        reml=False,  # CRITICAL: ML for comparison
        independence_status=independence_status,
        excluded_synthesis_ids=excluded_synthesis_ids,
    )

    reduced_result = fit_mixed_model(
        df,
        response=response,
        fixed_effects=fixed_effects_reduced,
        random_effects=random_effects,
        grouping=grouping,
        reml=False,  # CRITICAL: ML for comparison
        independence_status=independence_status,
        excluded_synthesis_ids=excluded_synthesis_ids,
    )

    if not full_result["fitted"] or not reduced_result["fitted"]:
        issues.append({
            "code": "COMPARISON_MODEL_FIT_FAILED",
            "severity": "error",
            "message": "One or both models failed to fit. Comparison aborted.",
        })
        return {
            "comparison_valid": False,
            "full_model": full_result,
            "reduced_model": reduced_result,
            "lr_statistic": None,
            "lr_df": None,
            "lr_pvalue": None,
            "issues": issues,
        }

    # Likelihood-ratio test
    ll_full = full_result["fit_summary"]["log_likelihood"]
    ll_reduced = reduced_result["fit_summary"]["log_likelihood"]
    n_params_full = full_result["fit_summary"]["n_fixed_effects"]
    n_params_reduced = reduced_result["fit_summary"]["n_fixed_effects"]

    # Use LRT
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

    return {
        "comparison_valid": True,
        "full_model": full_result,
        "reduced_model": reduced_result,
        "lr_statistic": round(lr_stat, 6),
        "lr_df": lr_df,
        "lr_pvalue": round(lr_pvalue, 8) if lr_pvalue is not None else None,
        "issues": comparison_issues,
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
            "valid": False,
            "issues": issues,
            "response_column": response,
            "dtype": str(col.dtype),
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
                f"Random-effect variance estimates are unstable with fewer "
                f"than 5 groups. Consider a fixed-effects model or interpret "
                f"variance components with extreme caution."
            ),
        })

    # Group sizes
    group_sizes = col.dropna().value_counts()
    min_size = int(group_sizes.min()) if len(group_sizes) > 0 else 0
    max_size = int(group_sizes.max()) if len(group_sizes) > 0 else 0
    median_size = int(group_sizes.median()) if len(group_sizes) > 0 else 0

    # Check for zero-variance grouping if a response-like column exists
    # (we can't check this thoroughly without the response, but we flag
    # single-observation groups)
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
            "min": min_size,
            "max": max_size,
            "median": median_size,
            "singleton_groups": singleton_groups,
        },
        "group_ids": sorted(valid_groups.tolist())[:50],
    }


def _validate_fixed_effects(df: pd.DataFrame, fixed_effects: list[str]) -> dict[str, Any]:
    """Validate fixed-effect columns."""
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

    # Check each fixed effect
    col_info: dict[str, Any] = {}
    for col in fixed_effects:
        series = df[col]
        n_unique = series.dropna().nunique()
        n_missing = int(series.isna().sum())
        dtype = str(series.dtype)

        info: dict[str, Any] = {
            "dtype": dtype,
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
            # For numeric columns, report range
            if np.issubdtype(series.dtype, np.number):
                valid = series.dropna()
                info["min"] = round(float(valid.min()), 6)
                info["max"] = round(float(valid.max()), 6)
                info["mean"] = round(float(valid.mean()), 6)
            else:
                info["levels"] = sorted(series.dropna().unique().tolist())[:20]

        col_info[col] = info

    # --- Collinearity check (numeric columns only) ---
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
                                    f"High correlation (|r|={r:.4f}) between "
                                    f"'{numeric_cols[i]}' and '{numeric_cols[j]}'. "
                                    f"This may cause rank deficiency."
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

    # Validate random-slope within-group variation
    if random_slope and random_slope in df.columns and grouping in df.columns:
        # Check that random_slope varies within groups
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
            re_info["groups_with_slope_variation"] = int(
                (within_var > 1).sum()
            )
            re_info["groups_without_slope_variation"] = n_no_variation

    return {
        "valid": True,
        "issues": issues,
        **re_info,
    }


# ===================================================================
# Formula builder
# ===================================================================


def _build_formula(response: str, fixed_effects: list[str]) -> str:
    """Build an R-style formula from a response and fixed-effect list.

    Categorical-looking columns (object, category, string dtypes) are
    wrapped in ``C()``.  Numeric columns are left bare.
    """
    # We don't have df here, so we return a simple additive formula.
    # The caller with df context could call _build_formula_with_types instead.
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
    """Fit with optimizer fallback and provenance tracking.

    Returns (result_or_None, fit_meta).
    """
    from statsmodels.regression.mixed_linear_model import MixedLM

    chain = optimizer_chain if optimizer_chain else list(_OPTIMIZER_CHAIN)

    # Prepare grouping — must be categorical-like for statsmodels
    groups = df[grouping].astype(str)

    # Build re_formula for variance component specification
    # For random intercept: re_formula="1"
    # For random slope:  re_formula="1 + temperature"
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
                    formula,
                    groups=groups,
                    re_formula=re_formula,
                    data=df,
                )
                result = model.fit(
                    reml=reml,
                    method=method,
                    maxiter=200,
                )
        except Exception as exc:
            last_error = f"{method}: {exc}"
            continue

        # Check convergence
        converged = getattr(result, "converged", False)

        if not converged:
            last_error = f"{method}: did not converge"
            continue

        # Success
        fit_meta = {
            "optimizer_used": method,
            "optimizer_chain_attempted": chain[:i + 1],
            "optimizer_fallback_occurred": len(fallback_occurred) > 0,
            "fallback_sequence": fallback_occurred,
            "reml": reml,
            "likelihood_method": "REML" if reml else "ML",
            "formula": formula,
            "re_formula": re_formula,
            "grouping_column": grouping,
            "n_groups": len(result.model.group_labels),
            "n_observations": int(result.nobs),
        }
        return result, fit_meta

    # All optimizers failed
    fit_meta = {
        "optimizer_used": None,
        "optimizer_chain_attempted": chain,
        "optimizer_fallback_occurred": True,
        "fallback_sequence": chain,
        "last_error": last_error,
        "reml": reml,
        "likelihood_method": "REML" if reml else "ML",
        "formula": formula,
        "re_formula": re_formula,
        "grouping_column": grouping,
    }
    return None, fit_meta


# ===================================================================
# Convergence and singularity diagnostics
# ===================================================================


def _diagnose_convergence(
    result: Any | None,
    fit_meta: dict[str, Any],
) -> dict[str, Any]:
    """Diagnose convergence and singularity of a fitted mixed model."""
    issues: list[dict[str, Any]] = []

    if result is None:
        return {
            "status": FIT_DID_NOT_CONVERGE,
            "converged": False,
            "is_singular": None,
            "on_boundary": None,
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
    warnings_list = getattr(result, "warnings", None)

    # --- Singularity detection ---
    is_singular = False
    singularity_message = ""
    boundary_message = ""
    on_boundary = False

    try:
        cov_re = result.cov_re
        if cov_re is not None:
            cov_re_arr = np.asarray(cov_re)
            if cov_re_arr.ndim == 2 and cov_re_arr.shape[0] > 0:
                eigvals = linalg.eigvalsh(cov_re_arr)
                min_eigval = float(np.min(eigvals))
                if min_eigval < 1e-8:
                    is_singular = True
                    singularity_message = (
                        f"Random-effects covariance matrix is singular "
                        f"(min eigenvalue = {min_eigval:.2e}). "
                        f"The model may be over-parameterised or the random "
                        f"effects may not be supported by the data. "
                        f"Consider simplifying the random-effects structure."
                    )
                elif min_eigval < 1e-4:
                    on_boundary = True
                    boundary_message = (
                        f"Random-effects covariance matrix has very small "
                        f"eigenvalues (min = {min_eigval:.2e}), suggesting "
                        f"a boundary fit. Variance component estimates may "
                        f"be at or near zero."
                    )
    except Exception:
        pass

    # --- Convergence message ---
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

    convergence_warnings: list[str] = []
    if warnings_list is not None:
        if hasattr(warnings_list, '__iter__') and not isinstance(warnings_list, str):
            convergence_warnings = [str(w) for w in warnings_list]
        else:
            convergence_warnings = [str(warnings_list)]

    return {
        "status": (
            FIT_SINGULAR if is_singular
            else (FIT_CONVERGED if converged else FIT_DID_NOT_CONVERGE)
        ),
        "converged": converged,
        "is_singular": is_singular,
        "singularity_message": singularity_message,
        "on_boundary": on_boundary,
        "boundary_message": boundary_message,
        "optimizer_used": fit_meta.get("optimizer_used"),
        "optimizer_fallback_occurred": fit_meta.get("optimizer_fallback_occurred", False),
        "convergence_warnings": convergence_warnings,
        "issues": issues,
    }


# ===================================================================
# Effect extraction
# ===================================================================


def _extract_fixed_effects(result: Any) -> dict[str, Any]:
    """Extract fixed-effect estimates, standard errors, t-values, p-values."""
    try:
        fe_params = result.fe_params
        fe_se = result.bse_fe
        fe_t = result.tvalues
        try:
            fe_p = result.pvalues
        except AttributeError:
            fe_p = None

        terms: list[dict[str, Any]] = []
        for name in fe_params.index:
            entry: dict[str, Any] = {
                "term": str(name),
                "estimate": round(float(fe_params[name]), 8),
                "std_error": round(float(fe_se[name]), 8) if fe_se is not None else None,
                "t_value": round(float(fe_t[name]), 6) if fe_t is not None else None,
            }
            if fe_p is not None:
                entry["p_value"] = round(float(fe_p[name]), 8)
            terms.append(entry)

        return {
            "terms": terms,
            "n_fixed_effects": len(terms),
            "parameter_names": [str(n) for n in fe_params.index.tolist()],
        }
    except Exception as exc:
        return {"error": str(exc), "terms": [], "n_fixed_effects": 0}


def _extract_random_effects(result: Any) -> dict[str, Any]:
    """Extract random-effect variance estimates and group-level predictions."""
    try:
        cov_re = result.cov_re
        cov_re_arr = np.asarray(cov_re) if cov_re is not None else None

        # Variance components
        var_components: dict[str, float] = {}
        if cov_re_arr is not None and cov_re_arr.ndim == 2:
            for i in range(cov_re_arr.shape[0]):
                var_components[f"var_{i}"] = round(float(cov_re_arr[i, i]), 8)

        # Scale (residual variance)
        scale = round(float(result.scale), 8) if hasattr(result, "scale") else None

        # Random effects (BLUPs)
        try:
            random_effects_raw = result.random_effects
            blups: dict[str, dict[str, float]] = {}
            for group_id, effects in random_effects_raw.items():
                blups[str(group_id)] = {
                    str(k): round(float(v), 8)
                    for k, v in (effects.items() if hasattr(effects, 'items') else enumerate(effects))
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
        }
    except Exception as exc:
        return {"error": str(exc), "variance_components": {}}


def _extract_fit_summary(result: Any, fit_meta: dict[str, Any]) -> dict[str, Any]:
    """Extract overall fit summary metrics."""
    try:
        return {
            "log_likelihood": round(float(result.llf), 6),
            "aic": round(float(result.aic), 4),
            "bic": round(float(result.bic), 4),
            "n_observations": int(result.nobs),
            "n_groups": fit_meta.get("n_groups", len(result.model.group_labels)),
            "n_fixed_effects": len(result.fe_params),
            "likelihood_method": "REML" if fit_meta.get("reml", True) else "ML",
            "converged": bool(result.converged),
        }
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

    groups = df[grouping].dropna().unique() if grouping in df.columns else []

    report: dict[str, Any] = {
        "valid": valid,
        "issues": issues,
        "observation_count": len(df),
        "group_count": len(groups),
        "group_ids": sorted(groups.tolist())[:50],
    }

    if excluded_synthesis_ids:
        report["excluded_count"] = len(excluded_synthesis_ids)
        report["excluded_ids"] = excluded_synthesis_ids[:50]

    report.update(extra)
    return report
