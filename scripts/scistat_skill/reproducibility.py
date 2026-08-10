"""Reproducibility, Reliability & Agreement for v0.2 Phase 5.

Provides deterministic structure inspection, method recommendation,
variance decomposition, ICC (classical and variance-component),
CV, and Bland–Altman agreement analysis.

Core conceptual taxonomy
------------------------
* Repeatability — within-unit measurement variation (same object,
  same conditions)
* Reproducibility — between-unit / between-condition variation
  (independent preparations, different conditions)
* Reliability — ratio of true between-target variance to total
  variance (ICC family)
* Agreement — absolute numerical closeness of two methods/instruments
  (Bland–Altman)

Methods supported
-----------------
  * within/between variance decomposition (two-level random intercept)
  * variance-component ICC
  * classical ICC family (ICC(1,1), ICC(A,1), ICC(C,1), ICC(1,k),
    ICC(A,k), ICC(C,k))
  * CV (overall, per-unit, pooled within, between)
  * Bland–Altman two-method agreement with LoA confidence intervals
  * reproducibility decision engine (REP1–REP6)

Out of scope
------------
  * Gage R&R
  * full measurement-system analysis
  * multi-lab ISO reproducibility studies
  * GLMM
  * Bayesian hierarchical reliability
  * concordance correlation coefficient
  * DOE
  * SPC
  * repeated-measures Bland–Altman
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from .mixed import _classify_exclusions, fit_mixed_model, validate_mixed_model_spec

# ===================================================================
# Issue codes
# ===================================================================

ISSUE_BALANCED_DESIGN_REQUIRED = "CLASSICAL_ICC_REQUIRES_COMPLETE_BALANCED_DESIGN"
ISSUE_MISSING_CELLS = "MISSING_TARGET_RATER_CELLS_DETECTED"
ISSUE_UNBALANCED_MEASUREMENTS = "UNBALANCED_MEASUREMENTS_PER_TARGET"
ISSUE_DUPLICATE_TARGET_RATER = "UNBALANCED_OR_DUPLICATED_TARGET_RATER_MEASUREMENTS"
ISSUE_CV_NEAR_ZERO_MEAN = "CV_NOT_INTERPRETABLE_NEAR_ZERO_MEAN"
ISSUE_CV_NON_POSITIVE_MEAN = "CV_INTERPRETATION_REQUIRES_POSITIVE_RATIO_SCALE"
ISSUE_CV_SCALE_CONFIRMATION = "CV_RATIO_SCALE_CONFIRMATION_REQUIRED"
ISSUE_SYSTEMATIC_RATER_BIAS = "SYSTEMATIC_RATER_OR_METHOD_BIAS_SUSPECTED"
ISSUE_BLAND_ALTMAN_REPEATED = "BLAND_ALTMAN_REPEATED_MEASUREMENTS_REQUIRE_AGGREGATION"
ISSUE_BLAND_ALTMAN_UNPAIRED = "BLAND_ALTMAN_REQUIRES_ONE_PAIR_PER_TARGET"
ISSUE_NEEDS_INDEPENDENCE = "NEEDS_INDEPENDENCE_CONFIRMATION"
ISSUE_CORRELATION_NOT_AGREEMENT = "ASSOCIATION_NOT_AGREEMENT"
ISSUE_EXCLUDED_FAILED_SYNTHESIS = "EXCLUDED_FAILED_SYNTHESIS"
ISSUE_AGGREGATION_MEAN_APPLIED = "TECHNICAL_REPLICATES_AGGREGATED_MEAN"
ISSUE_AGGREGATION_MEDIAN_APPLIED = "TECHNICAL_REPLICATES_AGGREGATED_MEDIAN"

# ===================================================================
# Failed-synthesis provenance
# ===================================================================

# Reuses the status vocabulary already established in mixed.py
# (_classify_exclusions): FAILED, NO_PRODUCT, AMORPHOUS, WRONG_PHASE,
# plus OTHER_* for unrecognised non-success labels. Phase 5 does NOT
# introduce a competing third vocabulary.

CONDITIONAL_ESTIMATE_NOTE = (
    "Continuous reproducibility estimates are conditional on successful "
    "numeric outcomes. Failed syntheses are excluded from the numeric "
    "model but retained in the reported experimental universe."
)


def _build_exclusion_provenance(
    df: pd.DataFrame,
    *,
    experimental_unit: str | None,
    response: str | None,
    status_column: str | None,
) -> dict[str, Any]:
    """Separate failed syntheses from ordinary missing measurements.

    Returns structured provenance distinguishing:
      * failed-synthesis categories (FAILED / NO_PRODUCT / AMORPHOUS /
        WRONG_PHASE / OTHER_*), classified via mixed._classify_exclusions
      * ordinary missing measurements (NaN response, status success or
        status unknown)

    A failed synthesis is never silently collapsed into "just another NA".
    """
    provenance: dict[str, Any] = {
        "status_column": status_column,
        "conditional_note": CONDITIONAL_ESTIMATE_NOTE,
    }

    unit_ok = experimental_unit is not None and experimental_unit in df.columns
    original_units = int(df[experimental_unit].nunique()) if unit_ok else None

    failed_mask = pd.Series(False, index=df.index)
    failed_categories: dict[str, int] = {}

    if status_column and status_column in df.columns:
        classification = _classify_exclusions(df, status_column, None)
        failed_categories = dict(classification.get("reasons", {}))
        failed_categories.pop("EXPLICITLY_EXCLUDED", None)

        status_lower = df[status_column].fillna("").astype(str).str.strip().str.lower()
        success_labels = {"success", "ok", "pass", "good", ""}
        failed_mask = ~status_lower.isin(success_labels)

    # Ordinary missing = NaN response that is NOT attributable to a
    # recorded non-success status.
    if response is not None and response in df.columns:
        missing_mask = df[response].isna()
        ordinary_missing_mask = missing_mask & ~failed_mask
    else:
        missing_mask = pd.Series(False, index=df.index)
        ordinary_missing_mask = missing_mask

    analyzed_mask = ~failed_mask & ~missing_mask

    provenance["original_experimental_units"] = original_units
    provenance["failed_synthesis_categories"] = failed_categories
    provenance["failed_synthesis_row_count"] = int(failed_mask.sum())
    provenance["ordinary_missing_measurement_count"] = int(ordinary_missing_mask.sum())
    provenance["analyzed_row_count"] = int(analyzed_mask.sum())

    if unit_ok:
        analyzed_units = df.loc[analyzed_mask, experimental_unit].nunique()
        provenance["analyzed_experimental_units"] = int(analyzed_units)
        provenance["excluded_experimental_units"] = int(
            (original_units or 0) - int(analyzed_units)
        )
        failed_units = sorted(
            {str(u) for u in df.loc[failed_mask, experimental_unit].unique()}
        )
        provenance["failed_experimental_unit_ids"] = failed_units[:50]
    else:
        provenance["analyzed_experimental_units"] = None
        provenance["excluded_experimental_units"] = None
        provenance["failed_experimental_unit_ids"] = []

    issues: list[dict[str, Any]] = []
    if failed_categories:
        issues.append({
            "code": ISSUE_EXCLUDED_FAILED_SYNTHESIS,
            "severity": "info",
            "detail": (
                f"{provenance['failed_synthesis_row_count']} row(s) excluded as "
                f"non-success syntheses. Breakdown: {failed_categories}. "
                "These are reported, never silently dropped. "
                + CONDITIONAL_ESTIMATE_NOTE
            ),
            "failed_synthesis_categories": failed_categories,
            "ordinary_missing_measurement_count": provenance[
                "ordinary_missing_measurement_count"
            ],
        })
    provenance["issues"] = issues

    return provenance


def _drop_failed_and_missing(
    df: pd.DataFrame,
    *,
    response: str,
    status_column: str | None,
) -> pd.DataFrame:
    """Return only rows with a successful status and a numeric response."""
    work = df
    if status_column and status_column in work.columns:
        status_lower = work[status_column].fillna("").astype(str).str.strip().str.lower()
        success_labels = {"success", "ok", "pass", "good", ""}
        work = work[status_lower.isin(success_labels)]
    return work.dropna(subset=[response])

# ===================================================================
# Aggregation policy
# ===================================================================

AGGREGATION_NONE = "none"
AGGREGATION_MEAN = "mean"
AGGREGATION_MEDIAN = "median"

# ===================================================================
# Method labels
# ===================================================================

METHOD_VARIANCE = "variance_decomposition"
METHOD_VC_ICC = "variance_component_icc"
METHOD_ICC = "classical_icc"
METHOD_CV = "coefficient_of_variation"
METHOD_BLAND_ALTMAN = "bland_altman"

# ===================================================================
# Decision reasoning codes
# ===================================================================

REASON_SINGLE_UNIT_TECH_REPS = "SINGLE_UNIT_TECHNICAL_REPLICATES"
REASON_MULTI_UNIT_TECH_REPS = "MULTI_UNIT_WITH_TECHNICAL_REPLICATES"
REASON_BALANCED_TARGET_RATER = "COMPLETE_BALANCED_TARGET_RATER"
REASON_INCOMPLETE_UNBALANCED = "INCOMPLETE_OR_UNBALANCED_DESIGN"
REASON_TWO_METHOD_PAIRED = "TWO_METHOD_PAIRED_TARGETS"
REASON_INDEPENDENCE_NEEDS_CONFIRMATION = "INDEPENDENCE_NEEDS_CONFIRMATION"

# ===================================================================
# JSON sanitization
# ===================================================================


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace NaN/Infinity with None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return round(float(obj), 8)
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
            return None
        return round(float(val), 8) if isinstance(val, float) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _make_serializable(v: Any) -> Any:
    """Convert numpy values for JSON serialization."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        val = float(v)
        return None if np.isnan(val) or np.isinf(val) else round(val, 8)
    if isinstance(v, (dict,)):
        return {str(k): _make_serializable(val) for k, val in v.items()}
    if isinstance(v, (list,)):
        return [_make_serializable(x) for x in v]
    return v


# ===================================================================
# Structure inspection
# ===================================================================


def inspect_reproducibility_structure(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    target: str | None = None,
    measurement: str | None = None,
    method_column: str | None = None,
    instrument: str | None = None,
    operator: str | None = None,
    session: str | None = None,
    response: str | None = None,
    independence_status: str = "assumed",
    status_column: str | None = None,
) -> dict[str, Any]:
    """Inspect reproducibility structure in a DataFrame.

    Identifies experimental units, measurement replicates, methods,
    instruments, operators, sessions, and nesting/crossing patterns.

    Output contract
    ---------------
    ``measurements_per_unit`` is ALWAYS a summary dict with keys
    ``min`` / ``max`` / ``mean`` / ``distribution``. It never changes
    type based on which optional arguments were supplied. Distinct
    measurement identifiers are reported separately under
    ``unique_measurement_ids_per_unit``.

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
        Column identifying the experimental unit / synthesis batch.
    target : str or None
        Column identifying the measurement target (e.g. sample_id).
    measurement : str or None
        Column identifying individual measurement replicates.
    method_column : str or None
        Column identifying the method/instrument type for agreement.
    instrument : str or None
        Column identifying the instrument used.
    operator : str or None
        Column identifying the operator.
    session : str or None
        Column identifying day/session. Reported as session levels,
        sessions per target, and session nesting/crossing.
    response : str or None
        Numeric response column.
    status_column : str or None
        Column carrying synthesis status for failed-synthesis provenance.

    Returns
    -------
    dict
        Structured inspection output.
    """
    required = [c for c in [experimental_unit, response] if c is not None]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return {
            "error": "MISSING_REQUIRED_COLUMNS",
            "missing_columns": missing,
        }

    exclusion_provenance = _build_exclusion_provenance(
        df,
        experimental_unit=experimental_unit,
        response=response,
        status_column=status_column,
    )

    n_total = len(df)
    if response:
        valid = _drop_failed_and_missing(
            df, response=response, status_column=status_column
        )
    else:
        valid = df
    n_valid = len(valid)
    n_missing = n_total - n_valid

    n_units = valid[experimental_unit].nunique() if experimental_unit in valid.columns else 0

    # Measurements per experimental unit — ALWAYS a summary dict.
    if experimental_unit in valid.columns and n_valid > 0:
        counts = valid.groupby(experimental_unit).size()
        measurements_per_unit = {
            "min": int(counts.min()),
            "max": int(counts.max()),
            "mean": round(float(counts.mean()), 2),
            "distribution": {str(k): int(v) for k, v in counts.value_counts().items()},
        }
        balanced = counts.nunique() == 1
    else:
        measurements_per_unit = {"min": 0, "max": 0, "mean": 0.0, "distribution": {}}
        balanced = True

    # Distinct measurement identifiers per unit — SEPARATE field.
    unique_measurement_ids_per_unit: dict[str, Any] = {}
    has_tech_reps = False
    tech_rep_count = 0
    if (
        experimental_unit in valid.columns
        and measurement is not None
        and measurement in valid.columns
        and n_valid > 0
    ):
        unique_ids = valid.groupby(experimental_unit)[measurement].nunique()
        unique_measurement_ids_per_unit = {
            "min": int(unique_ids.min()),
            "max": int(unique_ids.max()),
            "mean": round(float(unique_ids.mean()), 2),
        }
        has_tech_reps = bool((unique_ids > 1).any())
        if has_tech_reps:
            tech_rep_count = int(unique_ids[unique_ids > 1].sum())

    # Duplicate-record detection.
    #
    # Two independent technical measurements may legitimately share the
    # same numeric value. Record duplication is therefore NEVER inferred
    # from response equality. It is determined by identity columns only.
    exact_duplicate_row_count = int(valid.duplicated(keep="first").sum()) if n_valid else 0

    duplicate_measurement_identity_count = 0
    duplicated_records: list[dict] = []
    if (
        experimental_unit in valid.columns
        and measurement is not None
        and measurement in valid.columns
        and n_valid > 0
    ):
        identity_cols = [experimental_unit, measurement]
        dup_mask = valid.duplicated(subset=identity_cols, keep="first")
        duplicate_measurement_identity_count = int(dup_mask.sum())
        if duplicate_measurement_identity_count:
            for _, row in valid.loc[dup_mask, identity_cols].drop_duplicates().iterrows():
                duplicated_records.append({
                    "unit": str(row[experimental_unit]),
                    "measurement": str(row[measurement]),
                })

    # Method/instrument/operator/session detection
    methods: list[str] = []
    instruments: list[str] = []
    operators: list[str] = []
    sessions: list[str] = []
    if method_column is not None and method_column in valid.columns:
        methods = valid[method_column].unique().tolist()
    if instrument is not None and instrument in valid.columns:
        instruments = valid[instrument].unique().tolist()
    if operator is not None and operator in valid.columns:
        operators = valid[operator].unique().tolist()
    if session is not None and session in valid.columns:
        sessions = valid[session].unique().tolist()

    # Nesting/crossing summary
    nesting_summary: dict[str, str] = {}
    if method_column and instrument and method_column in valid.columns and instrument in valid.columns:
        cross = valid.groupby(method_column)[instrument].nunique()
        if len(cross) and cross.max() == 1:
            nesting_summary["method_instrument"] = "nested"
        else:
            nesting_summary["method_instrument"] = "crossed_or_partial"

    # Session structure
    session_summary: dict[str, Any] = {}
    if session is not None and session in valid.columns and n_valid > 0:
        session_summary["n_sessions"] = int(valid[session].nunique())
        unit_key = target if (target and target in valid.columns) else experimental_unit
        if unit_key in valid.columns:
            per_target = valid.groupby(unit_key)[session].nunique()
            session_summary["sessions_per_target"] = {
                "min": int(per_target.min()),
                "max": int(per_target.max()),
                "mean": round(float(per_target.mean()), 2),
            }
            sessions_per_unit = valid.groupby(session)[unit_key].nunique()
            total_units = valid[unit_key].nunique()
            if int(per_target.max()) == 1:
                nesting_summary["session_target"] = "nested"
            elif len(sessions_per_unit) and int(sessions_per_unit.min()) == total_units:
                nesting_summary["session_target"] = "crossed"
            else:
                nesting_summary["session_target"] = "crossed_or_partial"

    # Target structure
    n_targets = n_units
    if target is not None and target in valid.columns:
        n_targets = valid[target].nunique()

    # Missing cells (target x rater/method)
    missing_cells = 0
    issues: list[dict[str, Any]] = list(exclusion_provenance.get("issues", []))
    if target is not None and method_column is not None and n_valid > 0:
        pivot = valid.pivot_table(
            index=target, columns=method_column, values=response, aggfunc="count"
        )
        missing_cells = int(pivot.isna().sum().sum())
        complete = missing_cells == 0
        if missing_cells:
            issues.append({
                "code": ISSUE_MISSING_CELLS,
                "severity": "warning",
                "detail": (
                    f"{missing_cells} target x rater cell(s) have no measurement. "
                    "Classical ICC requires a complete design."
                ),
                "missing_cells": missing_cells,
            })
        over_filled = int((pivot > 1).sum().sum()) if pivot.size else 0
        if over_filled:
            issues.append({
                "code": ISSUE_UNBALANCED_MEASUREMENTS,
                "severity": "warning",
                "detail": (
                    f"{over_filled} target x rater cell(s) contain more than one "
                    "measurement. Classical ICC requires exactly one observation "
                    "per cell; resolve technical replicates explicitly first."
                ),
                "cells_with_multiple_measurements": over_filled,
            })
    else:
        complete = True  # trivially complete if no target x rater structure

    if not balanced:
        issues.append({
            "code": ISSUE_UNBALANCED_MEASUREMENTS,
            "severity": "warning",
            "detail": "Experimental units do not all have the same number of measurements.",
        })

    return _sanitize_json_value({
        "n_observations": n_total,
        "n_valid": n_valid,
        "n_missing": n_missing,
        "n_experimental_units": n_units,
        "n_targets": n_targets,
        "measurements_per_unit": measurements_per_unit,
        "unique_measurement_ids_per_unit": unique_measurement_ids_per_unit,
        "balanced": balanced,
        "complete": complete,
        "missing_cells": missing_cells,
        "has_technical_replicates": has_tech_reps,
        "technical_replicate_count": tech_rep_count,
        "exact_duplicate_row_count": exact_duplicate_row_count,
        "duplicate_measurement_identity_count": duplicate_measurement_identity_count,
        "duplicated_measurement_identities": duplicated_records[:50],
        "methods": [str(m) for m in methods],
        "instruments": [str(i) for i in instruments],
        "operators": [str(o) for o in operators],
        "sessions": [str(s) for s in sessions],
        "session_summary": session_summary,
        "nesting_summary": nesting_summary,
        "independence_status": independence_status,
        "exclusion_provenance": exclusion_provenance,
        "issues": issues,
    })


# ===================================================================
# Variance decomposition
# ===================================================================


def estimate_variance_components(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    response: str,
    independence_status: str = "assumed",
    scale_type: str = "unknown",
    status_column: str | None = None,
) -> dict[str, Any]:
    """Estimate within/between variance components via two-level random intercept.

    Model:  y_ij = μ + u_i + ε_ij
    where u_i ~ N(0, σ_between²), ε_ij ~ N(0, σ_within²)

    Reuses the existing fit_mixed_model infrastructure.

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
        Column identifying the experimental unit.
    response : str
        Numeric response column.
    independence_status : str
    scale_type : str
        "ratio" or "unknown" — used for downstream CV interpretation.

    Returns
    -------
    dict
        Structured variance decomposition output.
    """
    if independence_status == "needs_confirmation":
        return {
            "fit_status": "blocked",
            "error": ISSUE_NEEDS_INDEPENDENCE,
            "hint": "Experimental-unit independence must be confirmed before variance decomposition.",
        }

    if experimental_unit not in df.columns or response not in df.columns:
        return {
            "fit_status": "invalid",
            "error": "MISSING_REQUIRED_COLUMNS",
            "missing": [c for c in [experimental_unit, response] if c not in df.columns],
        }

    exclusion_provenance = _build_exclusion_provenance(
        df,
        experimental_unit=experimental_unit,
        response=response,
        status_column=status_column,
    )
    valid = _drop_failed_and_missing(
        df, response=response, status_column=status_column
    ).copy()
    n_obs = len(valid)
    n_units = valid[experimental_unit].nunique()

    if n_units < 2:
        return {
            "fit_status": "invalid",
            "error": "INSUFFICIENT_UNITS",
            "hint": "At least 2 experimental units required for variance decomposition.",
            "number_of_units": n_units,
        }

    # Observations per unit
    obs_per_unit = valid.groupby(experimental_unit).size()
    obs_summary = {
        "min": int(obs_per_unit.min()),
        "max": int(obs_per_unit.max()),
        "mean": round(float(obs_per_unit.mean()), 2),
    }

    # Fit two-level random intercept: response ~ 1 + (1|unit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_result = fit_mixed_model(
            valid,
            response=response,
            fixed_effects=[],
            random_effects=["1"],
            grouping=experimental_unit,
            formula=f"{response} ~ 1",
            independence_status=independence_status,
        )

    if not fit_result.get("fitted"):
        return {
            "fit_status": "blocked",
            "validation": fit_result.get("validation"),
            "convergence": fit_result.get("convergence"),
        }

    # Extract variance components.
    # fit_mixed_model returns: re["variance_components"] = {name: variance_value}
    # and re["scale"] = residual variance (scale parameter).
    re = fit_result.get("random_effects", {})
    vc = re.get("variance_components", {})
    scale_param = float(re.get("scale", 0.0))

    # For a simple random-intercept model, the first component is the group variance
    group_var = None
    if vc:
        group_var = float(list(vc.values())[0])

    residual_var = scale_param

    if group_var is None or residual_var <= 0:
        return {
            "fit_status": "fitted_but_incomplete",
            "hint": "Could not extract clean variance components from mixed-model output.",
            "fit_result": _sanitize_json_value(fit_result),
        }

    between_sd = float(np.sqrt(max(group_var, 0)))
    within_sd = float(np.sqrt(max(residual_var, 0)))
    total_var = float(group_var + residual_var)
    fraction_between = float(group_var / total_var) if total_var > 0 else 0.0
    fraction_within = float(residual_var / total_var) if total_var > 0 else 0.0

    # Grand mean
    grand_mean = float(valid[response].mean())

    return _sanitize_json_value({
        "fit_status": "fitted",
        "model": "y_ij = μ + u_i + ε_ij  (two-level random intercept)",
        "between_unit_variance": float(group_var),
        "between_unit_sd": between_sd,
        "within_unit_variance": float(residual_var),
        "within_unit_sd": within_sd,
        "total_variance": total_var,
        "variance_fraction_between": fraction_between,
        "variance_fraction_within": fraction_within,
        "number_of_units": n_units,
        "number_of_observations": n_obs,
        "observations_per_unit": obs_summary,
        "grand_mean": grand_mean,
        "scale_type": scale_type,
        "exclusion_provenance": exclusion_provenance,
        "conditional_estimate_note": (
            CONDITIONAL_ESTIMATE_NOTE
            if exclusion_provenance.get("failed_synthesis_row_count", 0)
            else None
        ),
        "convergence": fit_result.get("convergence"),
        "convergence_warning": (
            not fit_result.get("convergence", {}).get("converged", True)
            if fit_result.get("convergence") else False
        ),
    })


# ===================================================================
# Variance-component ICC
# ===================================================================


def compute_variance_component_icc(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    response: str,
    independence_status: str = "assumed",
    scale_type: str = "unknown",
) -> dict[str, Any]:
    """Compute variance-component ICC from a two-level random intercept.

    ICC_VC = σ_between² / (σ_between² + σ_within²)

    This is NOT the same as classical ICC(A,1) or ICC(C,1) — it
    answers: what fraction of total variance is between units?

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
    response : str
    independence_status : str
    scale_type : str

    Returns
    -------
    dict
        Structured output with VC-ICC estimate.
    """
    vc_result = estimate_variance_components(
        df,
        experimental_unit=experimental_unit,
        response=response,
        independence_status=independence_status,
        scale_type=scale_type,
    )

    if vc_result.get("fit_status") not in ("fitted", "fitted_but_incomplete"):
        return {
            "fit_status": "blocked",
            "error": "Variance component estimation failed.",
            "variance_decomposition": vc_result,
        }

    between = vc_result.get("between_unit_variance")
    within = vc_result.get("within_unit_variance")
    total = vc_result.get("total_variance", 0)

    if between is None or within is None or total <= 0:
        return {
            "fit_status": "blocked",
            "error": "Invalid variance components — cannot compute ICC.",
            "variance_decomposition": vc_result,
        }

    icc_vc = float(between / total)

    return _sanitize_json_value({
        "fit_status": "fitted",
        "icc_type": "variance_component_icc",
        "estimate": icc_vc,
        "numerator_variance": "between_unit_variance",
        "numerator_value": between,
        "denominator_variance": "total_variance",
        "denominator_value": total,
        "model_specification": "y_ij = μ + u_i + ε_ij  (two-level random intercept)",
        "estimation_method": "REML via statsmodels MixedLM",
        "number_of_groups": vc_result.get("number_of_units"),
        "ci_status": "not_implemented",
        "note": (
            "VC-ICC answers: what fraction of total variance is between units? "
            "Not the same estimand as classical ICC(A,1) or ICC(C,1). "
            "Wald CI for variance-component ICC is not provided — "
            "bootstrap or profile-likelihood CI is deferred to a later version."
        ),
    })


# ===================================================================
# Classical ICC family
# ===================================================================


def compute_icc(
    df: pd.DataFrame,
    *,
    target: str,
    rater: str,
    response: str,
    nan_policy: str = "raise",
) -> dict[str, Any]:
    """Compute the six classical ICC variants via two-way ANOVA.

    Follows McGraw & Wong (1996) notation, validated against Pingouin 0.6.1.

    ICC(1,1), ICC(1,k) — one-way random effects
    ICC(A,1), ICC(A,k) — two-way random, absolute agreement
    ICC(C,1), ICC(C,k) — two-way random, consistency

    Requires complete, balanced target × rater design.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format data.
    target : str
        Column identifying subjects/items being measured.
    rater : str
        Column identifying raters/sessions/instruments.
    response : str
        Numeric response column.
    nan_policy : str
        "raise" (default) or "omit" (listwise deletion).

    Returns
    -------
    dict
        Structured output with all six ICC variants.
    """
    # Validate columns
    for col, label in [(target, "target"), (rater, "rater"), (response, "response")]:
        if col not in df.columns:
            return {
                "fit_status": "invalid",
                "error": "MISSING_REQUIRED_COLUMNS",
                "missing": col,
            }

    if nan_policy not in ("raise", "omit"):
        return {
            "fit_status": "invalid",
            "error": "INVALID_NAN_POLICY",
            "hint": "nan_policy must be 'raise' or 'omit'.",
        }

    # ------------------------------------------------------------------
    # Structural gate on RAW cells, BEFORE any pivot.
    #
    # pivot_table() silently aggregates with aggfunc="mean". Classical ICC
    # is not a technical-replicate aggregation engine, so a cell holding
    # more than one raw measurement must BLOCK rather than be averaged,
    # dropped, or reduced to first/median. The caller has to resolve the
    # replicate structure explicitly.
    # ------------------------------------------------------------------
    raw = df.dropna(subset=[response])
    if raw.empty:
        return {
            "fit_status": "invalid",
            "error": "INSUFFICIENT_DATA",
            "hint": "No non-missing response values.",
        }

    cell_counts = raw.groupby([target, rater], observed=True).size()
    over_filled = cell_counts[cell_counts > 1]
    if len(over_filled) > 0:
        return {
            "fit_status": "blocked",
            "error": ISSUE_DUPLICATE_TARGET_RATER,
            "hint": (
                "One or more target x rater cells contain more than one "
                "measurement. Classical ICC requires exactly one observation "
                "per cell. Aggregate technical replicates explicitly (or model "
                "them with variance components) before computing classical ICC. "
                "No silent mean/median/first aggregation is applied."
            ),
            "cells_with_multiple_measurements": int(len(over_filled)),
            "max_measurements_per_cell": int(cell_counts.max()),
            "example_cells": [
                {"target": str(t), "rater": str(r), "n_measurements": int(c)}
                for (t, r), c in list(over_filled.items())[:10]
            ],
        }

    # Every rater must rate the same set of targets for a complete design.
    rater_sets = raw.groupby(rater, observed=True)[target].apply(
        lambda s: frozenset(s.unique())
    )
    distinct_rater_sets = set(rater_sets.tolist())

    # Pivot to wide format to check balance (safe: one raw row per cell)
    pivot = raw.pivot_table(
        index=target, columns=rater, values=response, observed=True
    )

    has_missing = bool(pivot.isna().to_numpy().any())
    original_targets = pivot.shape[0]

    if len(distinct_rater_sets) > 1 and not has_missing:
        return {
            "fit_status": "blocked",
            "error": ISSUE_BALANCED_DESIGN_REQUIRED,
            "hint": (
                "Raters do not all cover the same set of targets. "
                "Classical ICC requires a complete crossed design."
            ),
            "n_distinct_rater_target_sets": int(len(distinct_rater_sets)),
        }

    if has_missing:
        if nan_policy == "omit":
            pivot = pivot.dropna(axis=0, how="any")
        else:
            return {
                "fit_status": "blocked",
                "error": ISSUE_BALANCED_DESIGN_REQUIRED,
                "hint": (
                    "Classical ANOVA-based ICC requires complete, balanced data. "
                    "Use nan_policy='omit' for listwise deletion, or use "
                    "variance_component_icc for unbalanced designs."
                ),
                "original_targets": original_targets,
                "targets_with_missing": int(pivot.isna().any(axis=1).to_numpy().sum()),
            }

    retained_targets = pivot.shape[0]
    dropped_targets = original_targets - retained_targets

    # Back to long format for ANOVA
    long_df = pivot.reset_index().melt(id_vars=target, value_name=response)
    long_df = long_df.dropna(subset=[response])

    # Reset has_missing if dropna successfully resolved the imbalance
    if nan_policy == "omit" and dropped_targets > 0:
        has_missing = False

    # Check balanced
    counts = long_df.groupby(rater)[response].count()
    if counts.nunique() != 1 or has_missing:
        return {
            "fit_status": "blocked",
            "error": ISSUE_BALANCED_DESIGN_REQUIRED,
            "hint": "Unbalanced design detected — classical ICC requires complete balance.",
            "counts_per_rater": {str(k): int(v) for k, v in counts.items()},
        }

    k = long_df[rater].nunique()
    n = long_df[target].nunique()

    if n < 2 or k < 2:
        return {
            "fit_status": "invalid",
            "error": "INSUFFICIENT_DATA",
            "hint": f"Need ≥2 targets and ≥2 raters; got n={n}, k={k}.",
        }

    # Two-way ANOVA: response ~ target + rater
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    formula = f"{response} ~ C({target}) + C({rater})"
    model = ols(formula, data=long_df).fit()
    aov = sm.stats.anova_lm(model, typ=2)

    # Extract mean squares (statsmodels produces sum_sq + df; compute mean_sq)
    msb = aov.loc[f"C({target})", "sum_sq"] / aov.loc[f"C({target})", "df"]
    msj = aov.loc[f"C({rater})", "sum_sq"] / aov.loc[f"C({rater})", "df"]
    mse = aov.loc["Residual", "sum_sq"] / aov.loc["Residual", "df"]

    # Within-target mean square (pooled for one-way ICC)
    msw = (aov.loc[f"C({rater})", "sum_sq"] + aov.loc["Residual", "sum_sq"]) / (
        aov.loc[f"C({rater})", "df"] + aov.loc["Residual", "df"]
    )

    # Compute six ICCs (McGraw & Wong 1996).
    #
    # Negative estimates are legitimate when within-target variance exceeds
    # between-target variance and are deliberately NOT clamped to [0, 1] —
    # flooring them would misrepresent the data.
    icc_11 = (msb - msw) / (msb + (k - 1) * msw)
    icc_a1 = (msb - mse) / (msb + (k - 1) * mse + k * (msj - mse) / n)
    icc_c1 = (msb - mse) / (msb + (k - 1) * mse)
    # msb == 0 => no between-target variance; the ratio is 0/0, and the
    # convention ICC = 0 (no reliability) is returned instead of NaN.
    icc_1k = (msb - msw) / msb if msb > 0 else 0
    icc_ak = (msb - mse) / (msb + (msj - mse) / n) if msb > 0 else 0
    icc_ck = (msb - mse) / msb if msb > 0 else 0

    # F statistics and p-values
    df1 = n - 1
    df1kd = n * (k - 1)
    df2kd = (n - 1) * (k - 1)

    f_1 = msb / msw if msw > 0 else float("inf")
    f_23 = msb / mse if mse > 0 else float("inf")
    p_1 = float(scipy_stats.f.sf(f_1, df1, df1kd)) if msw > 0 else None
    p_23 = float(scipy_stats.f.sf(f_23, df1, df2kd)) if mse > 0 else None

    # Confidence intervals (Shrout & Fleiss 1979; McGraw & Wong 1996)
    alpha = 0.05

    # Case 1 and 3: F-based CI
    f1l_val = f_1 / scipy_stats.f.ppf(1 - alpha / 2, df1, df1kd) if msw > 0 and not np.isinf(f_1) else None
    f1u_val = f_1 * scipy_stats.f.ppf(1 - alpha / 2, df1kd, df1) if msw > 0 and not np.isinf(f_1) else None
    l1 = (f1l_val - 1) / (f1l_val + (k - 1)) if f1l_val is not None else None
    u1 = (f1u_val - 1) / (f1u_val + (k - 1)) if f1u_val is not None else None

    f3l_val = f_23 / scipy_stats.f.ppf(1 - alpha / 2, df1, df2kd) if mse > 0 and not np.isinf(f_23) else None
    f3u_val = f_23 * scipy_stats.f.ppf(1 - alpha / 2, df2kd, df1) if mse > 0 and not np.isinf(f_23) else None
    l3 = (f3l_val - 1) / (f3l_val + (k - 1)) if f3l_val is not None else None
    u3 = (f3u_val - 1) / (f3u_val + (k - 1)) if f3u_val is not None else None

    # Case 2: Satterthwaite approximation (McGraw & Wong 1996, Eq. 8-9)
    l2 = None
    u2 = None
    try:
        if mse > 0 and msj > 0:
            fj = msj / mse
            vn = df2kd * (k * icc_a1 * fj + n * (1 + (k - 1) * icc_a1) - k * icc_a1) ** 2
            vd = df1 * k**2 * icc_a1**2 * fj**2 + (n * (1 + (k - 1) * icc_a1) - k * icc_a1) ** 2
            v = vn / vd if vd != 0 else float("inf")
            if v > 0 and not np.isinf(v):
                f2u_val = scipy_stats.f.ppf(1 - alpha / 2, n - 1, v)
                f2l_val = scipy_stats.f.ppf(1 - alpha / 2, v, n - 1)
                l2 = n * (msb - f2u_val * mse) / (f2u_val * (k * msj + (k * n - k - n) * mse) + n * msb)
                u2 = n * (f2l_val * msb - mse) / (k * msj + (k * n - k - n) * mse + n * f2l_val * msb)
    except (ZeroDivisionError, ValueError):
        pass

    # Average-measure CIs: ICC(*,k) = 1 - 1/F (increasing in F),
    # so lower CI uses lower F bound (f*l) and upper CI uses upper F (f*u)
    l1k = 1.0 - 1.0 / f1l_val if f1l_val is not None and f1l_val != 0 else None
    u1k = 1.0 - 1.0 / f1u_val if f1u_val is not None and f1u_val != 0 else None
    l2k = l2 * k / (1 + l2 * (k - 1)) if l2 is not None else None
    u2k = u2 * k / (1 + u2 * (k - 1)) if u2 is not None else None
    l3k = 1.0 - 1.0 / f3l_val if f3l_val is not None and f3l_val != 0 else None
    u3k = 1.0 - 1.0 / f3u_val if f3u_val is not None and f3u_val != 0 else None

    # Detect systematic rater bias
    rater_bias_suspected = False
    rater_means = long_df.groupby(rater)[response].mean()
    rater_mean_range = float(rater_means.max() - rater_means.min())
    grand_mean = float(long_df[response].mean())
    if grand_mean != 0:
        relative_range = rater_mean_range / abs(grand_mean)
        # Heuristic: >5% relative range suggests possible systematic bias
        if relative_range > 0.05:
            rater_bias_suspected = True

    variants = [
        {
            "type": "ICC(1,1)",
            "icc": round(float(icc_11), 8),
            "F": round(float(f_1), 8) if not np.isinf(f_1) else None,
            "df1": df1,
            "df2": df1kd,
            "p_value": p_1,
            "ci_lower": round(float(l1), 8) if l1 is not None else None,
            "ci_upper": round(float(u1), 8) if u1 is not None else None,
            "agreement_or_consistency": "one-way_random",
            "single_or_average": "single",
        },
        {
            "type": "ICC(A,1)",
            "icc": round(float(icc_a1), 8),
            "F": round(float(f_23), 8) if not np.isinf(f_23) else None,
            "df1": df1,
            "df2": df2kd,
            "p_value": p_23,
            "ci_lower": round(float(l2), 8) if l2 is not None else None,
            "ci_upper": round(float(u2), 8) if u2 is not None else None,
            "agreement_or_consistency": "absolute_agreement",
            "single_or_average": "single",
        },
        {
            "type": "ICC(C,1)",
            "icc": round(float(icc_c1), 8),
            "F": round(float(f_23), 8) if not np.isinf(f_23) else None,
            "df1": df1,
            "df2": df2kd,
            "p_value": p_23,
            "ci_lower": round(float(l3), 8) if l3 is not None else None,
            "ci_upper": round(float(u3), 8) if u3 is not None else None,
            "agreement_or_consistency": "consistency",
            "single_or_average": "single",
        },
        {
            "type": "ICC(1,k)",
            "icc": round(float(icc_1k), 8),
            "F": round(float(f_1), 8) if not np.isinf(f_1) else None,
            "df1": df1,
            "df2": df1kd,
            "p_value": p_1,
            "ci_lower": round(float(l1k), 8) if l1k is not None else None,
            "ci_upper": round(float(u1k), 8) if u1k is not None else None,
            "agreement_or_consistency": "one-way_random",
            "single_or_average": "average",
        },
        {
            "type": "ICC(A,k)",
            "icc": round(float(icc_ak), 8),
            "F": round(float(f_23), 8) if not np.isinf(f_23) else None,
            "df1": df1,
            "df2": df2kd,
            "p_value": p_23,
            "ci_lower": round(float(l2k), 8) if l2k is not None else None,
            "ci_upper": round(float(u2k), 8) if u2k is not None else None,
            "agreement_or_consistency": "absolute_agreement",
            "single_or_average": "average",
        },
        {
            "type": "ICC(C,k)",
            "icc": round(float(icc_ck), 8),
            "F": round(float(f_23), 8) if not np.isinf(f_23) else None,
            "df1": df1,
            "df2": df2kd,
            "p_value": p_23,
            "ci_lower": round(float(l3k), 8) if l3k is not None else None,
            "ci_upper": round(float(u3k), 8) if u3k is not None else None,
            "agreement_or_consistency": "consistency",
            "single_or_average": "average",
        },
    ]

    issues = []
    if rater_bias_suspected:
        issues.append({
            "code": ISSUE_SYSTEMATIC_RATER_BIAS,
            "severity": "warning",
            "detail": (
                "Rater mean differences suggest possible systematic bias. "
                "ICC(C,1) may be notably higher than ICC(A,1). "
                "Report both and interpret absolute agreement vs consistency."
            ),
        })

    return _sanitize_json_value({
        "fit_status": "fitted",
        "method": "two-way_anova_mcgraw_wong_1996",
        "n_targets": n,
        "n_raters": k,
        "original_targets": original_targets,
        "retained_targets": retained_targets,
        "dropped_targets": dropped_targets,
        "icc_variants": variants,
        "rater_means": {str(k): round(float(v), 8) for k, v in rater_means.items()},
        "rater_mean_range": round(rater_mean_range, 8),
        "systematic_rater_bias_suspected": rater_bias_suspected,
        "issues": issues,
        "reference": "McGraw & Wong (1996), Psychological Methods 1:30-46",
    })


# ===================================================================
# Coefficient of Variation
# ===================================================================


def compute_cv(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    response: str,
    scale_type: str = "unknown",
    overall: bool = True,
    per_unit: bool = False,
    pooled_within: bool = False,
    between: bool = False,
    variance_decomposition: dict[str, Any] | None = None,
    status_column: str | None = None,
) -> dict[str, Any]:
    """Compute coefficient(s) of variation.

    CV = SD / mean × 100%

    The mean is used directly, NOT |mean|. CV is only interpretable on a
    ratio scale with a positive mean; non-positive means are blocked
    rather than rescued by an absolute value.

    Requires ratio-scale measurement (meaningful zero, positive mean).
    NOT translation-invariant — CV changes if a constant is added.

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
    response : str
    scale_type : str
        "ratio" or "unknown".
    overall : bool
        Compute overall CV.
    per_unit : bool
        Compute per-unit CVs.
    pooled_within : bool
        Compute pooled within-unit CV.
    between : bool
        Compute between-unit CV (requires variance_decomposition).
    variance_decomposition : dict or None
        Result from estimate_variance_components().

    Returns
    -------
    dict
        Structured CV output.
    """
    if response not in df.columns:
        return {
            "fit_status": "invalid",
            "error": "MISSING_REQUIRED_COLUMNS",
            "missing": [response],
        }

    exclusion_provenance = _build_exclusion_provenance(
        df,
        experimental_unit=experimental_unit,
        response=response,
        status_column=status_column,
    )
    valid = _drop_failed_and_missing(
        df, response=response, status_column=status_column
    ).copy()
    values = np.asarray(valid[response].to_numpy(), dtype=float)
    grand_mean = float(np.mean(values))
    n = len(values)

    issues: list[dict[str, Any]] = list(exclusion_provenance.get("issues", []))

    # Scale type check
    if scale_type not in ("ratio",):
        issues.append({
            "code": ISSUE_CV_SCALE_CONFIRMATION,
            "severity": "warning",
            "detail": (
                "CV interpretation requires ratio-scale measurement "
                "(meaningful zero, positive values). scale_type='unknown' "
                "— user should confirm ratio-scale applicability."
            ),
        })

    # Near-zero mean check
    if abs(grand_mean) < 1e-10:
        return {
            "fit_status": "blocked",
            "error": ISSUE_CV_NEAR_ZERO_MEAN,
            "hint": (
                "Mean is effectively zero — CV is not interpretable. "
                "Consider absolute measures of variability (SD, IQR)."
            ),
            "grand_mean": grand_mean,
            "issues": issues,
        }

    # Non-positive mean check
    if grand_mean <= 0:
        return {
            "fit_status": "blocked",
            "error": ISSUE_CV_NON_POSITIVE_MEAN,
            "hint": (
                "Mean ≤ 0 — CV is not interpretable. "
                "CV requires positive ratio-scale measurements."
            ),
            "grand_mean": grand_mean,
            "issues": issues,
        }

    result: dict[str, Any] = {
        "fit_status": "fitted",
        "grand_mean": round(grand_mean, 8),
        "n_observations": n,
        "scale_type": scale_type,
        "exclusion_provenance": exclusion_provenance,
        "issues": issues,
    }

    # Overall CV
    if overall:
        overall_sd = float(np.std(values, ddof=1))
        overall_cv = overall_sd / grand_mean * 100.0
        result["overall_cv_percent"] = round(overall_cv, 6)
        result["overall_sd"] = round(overall_sd, 8)

    # Per-unit CV
    if per_unit and experimental_unit in valid.columns:
        per_unit_cvs = {}
        for unit, group in valid.groupby(experimental_unit):
            gv = np.asarray(group[response].to_numpy(), dtype=float)
            gmean = float(np.mean(gv))
            if gmean > 1e-10 and len(gv) >= 2:
                per_unit_cvs[str(unit)] = round(float(np.std(gv, ddof=1)) / gmean * 100.0, 6)
        result["per_unit_cv_percent"] = per_unit_cvs

    # Pooled within-unit CV
    if pooled_within and experimental_unit in valid.columns:
        within_vars = []
        within_weights = []
        for unit, group in valid.groupby(experimental_unit):
            gv = np.asarray(group[response].to_numpy(), dtype=float)
            if len(gv) >= 2:
                within_vars.append(float(np.var(gv, ddof=1)))
                within_weights.append(len(gv) - 1)
        if within_vars and sum(within_weights) > 0:
            pooled_var = sum(v * w for v, w in zip(within_vars, within_weights)) / sum(within_weights)
            pooled_sd = float(np.sqrt(max(pooled_var, 0)))
            result["pooled_within_cv_percent"] = round(pooled_sd / grand_mean * 100.0, 6)
            result["pooled_within_sd"] = round(pooled_sd, 8)

    # Between-unit CV (from variance decomposition)
    if between and variance_decomposition:
        between_sd = variance_decomposition.get("between_unit_sd")
        if between_sd is not None and between_sd >= 0:
            result["between_unit_cv_percent"] = round(float(between_sd) / grand_mean * 100.0, 6)
            result["between_unit_sd"] = round(float(between_sd), 8)

    return _sanitize_json_value(result)


# ===================================================================
# Bland–Altman agreement
# ===================================================================


def bland_altman_agreement(
    df: pd.DataFrame,
    *,
    target: str,
    method_column: str,
    method_a: str,
    method_b: str,
    response: str,
    agreement_multiplier: float = 1.96,
    confidence_level: float = 0.95,
    aggregation: str = AGGREGATION_NONE,
    acceptable_lower: float | None = None,
    acceptable_upper: float | None = None,
) -> dict[str, Any]:
    """Compute Bland–Altman agreement between two methods.

    Standard v0.2 Bland–Altman: one independent pair per target.
    Repeated measurements must be aggregated (mean/median).

    Parameters
    ----------
    df : pd.DataFrame
    target : str
        Column identifying the measurement target/subject.
    method_column : str
        Column identifying the method (must contain method_a and method_b).
    method_a : str
        Label of the first method. difference = method_a - method_b.
    method_b : str
        Label of the second method.
    response : str
        Numeric response column.
    agreement_multiplier : float
        Multiplier for LoA (default 1.96 for 95%).
    confidence_level : float
        Confidence level for CIs (default 0.95).
    aggregation : str
        "none", "mean", or "median" for repeated measurements.
    acceptable_lower : float or None
        User-defined lower acceptable bound.
    acceptable_upper : float or None
        User-defined upper acceptable bound.

    Returns
    -------
    dict
        Structured Bland–Altman agreement output.
    """
    # Validate columns
    for col, label in [(target, "target"), (method_column, "method"), (response, "response")]:
        if col not in df.columns:
            return {
                "fit_status": "invalid",
                "error": "MISSING_REQUIRED_COLUMNS",
                "missing": col,
            }

    # Filter to the two methods
    subset = df[df[method_column].isin([method_a, method_b])].copy()
    if len(subset) == 0:
        return {
            "fit_status": "invalid",
            "error": "NO_DATA_FOR_SPECIFIED_METHODS",
            "method_a": method_a,
            "method_b": method_b,
        }

    # Check for repeated measurements per target × method
    tm_counts = subset.groupby([target, method_column]).size()
    has_repeated = (tm_counts > 1).any()

    if has_repeated and aggregation == AGGREGATION_NONE:
        return {
            "fit_status": "blocked",
            "error": ISSUE_BLAND_ALTMAN_REPEATED,
            "hint": (
                "Multiple measurements per (target, method) detected. "
                "Bland–Altman requires one independent pair per target. "
                "Specify aggregation='mean' or 'median'."
            ),
            "repeated_count": int(tm_counts[tm_counts > 1].sum()),
        }

    # Aggregate if needed
    if has_repeated and aggregation in (AGGREGATION_MEAN, AGGREGATION_MEDIAN):
        agg_fn = "mean" if aggregation == AGGREGATION_MEAN else "median"
        subset = subset.groupby([target, method_column], as_index=False)[response].agg(agg_fn)
        agg_issue = (
            ISSUE_AGGREGATION_MEAN_APPLIED if aggregation == AGGREGATION_MEAN
            else ISSUE_AGGREGATION_MEDIAN_APPLIED
        )
    else:
        agg_issue = None

    # Pivot to get paired values
    pivot = subset.pivot_table(
        index=target, columns=method_column, values=response, aggfunc="first"
    )

    # Find targets missing one of the methods
    paired = pivot.dropna(subset=[method_a, method_b])
    unpaired = pivot[pivot[method_a].isna() | pivot[method_b].isna()]

    n_pairs = len(paired)
    n_original_targets = len(pivot)
    n_excluded = len(unpaired)

    if n_pairs < 2:
        return {
            "fit_status": "invalid",
            "error": "INSUFFICIENT_PAIRS",
            "hint": f"Need ≥2 paired targets; got {n_pairs}.",
        }

    # Compute differences
    x = np.asarray(paired[method_a].to_numpy(), dtype=float)
    y = np.asarray(paired[method_b].to_numpy(), dtype=float)
    diffs = x - y
    n = n_pairs

    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    dof = n - 1

    alpha = 1.0 - confidence_level
    t_crit = scipy_stats.t.ppf(1 - alpha / 2, dof)

    # SE of mean difference
    se_mean = std_diff / np.sqrt(n)
    ci_mean_lower = mean_diff - t_crit * se_mean
    ci_mean_upper = mean_diff + t_crit * se_mean

    # Limits of agreement
    loa_lower = mean_diff - agreement_multiplier * std_diff
    loa_upper = mean_diff + agreement_multiplier * std_diff

    # SE of LoA (Bland & Altman 1986)
    se_loa = np.sqrt(3 * std_diff**2 / n)
    ci_loa_lower_lower = loa_lower - t_crit * se_loa
    ci_loa_lower_upper = loa_lower + t_crit * se_loa
    ci_loa_upper_lower = loa_upper - t_crit * se_loa
    ci_loa_upper_upper = loa_upper + t_crit * se_loa

    # One-sample t-test for zero bias (not equivalence proof)
    t_stat = mean_diff / se_mean if se_mean > 0 else 0.0
    p_bias_zero = float(scipy_stats.t.sf(abs(t_stat), dof) * 2)

    # Pearson correlation (with explicit caveat)
    pearson_r = float(scipy_stats.pearsonr(x, y)[0])

    # Acceptable bounds check
    acceptable_check: dict[str, Any] | None = None
    if acceptable_lower is not None and acceptable_upper is not None:
        within_bounds = loa_lower >= acceptable_lower and loa_upper <= acceptable_upper
        outside_count = int(((diffs < acceptable_lower) | (diffs > acceptable_upper)).sum())
        acceptable_check = {
            "acceptable_lower": acceptable_lower,
            "acceptable_upper": acceptable_upper,
            "loa_within_acceptable_bounds": within_bounds,
            "observed_differences_outside_bounds": outside_count,
            "note": (
                "Acceptable bounds are user-defined. Python does not set "
                "or validate these thresholds."
            ),
        }

    # Assumption diagnostics
    diff_stats = {
        "mean": round(mean_diff, 8),
        "std": round(std_diff, 8),
        "skewness": round(float(scipy_stats.skew(diffs)), 6),
        "kurtosis": round(float(scipy_stats.kurtosis(diffs)), 6),
    }

    # Heteroscedasticity check: correlation between means and absolute differences
    means = (x + y) / 2.0
    abs_diffs = np.abs(diffs)
    hetero_r = float(scipy_stats.spearmanr(means, abs_diffs)[0])
    hetero_suspected = abs(hetero_r) > 0.3

    issues = []
    if hetero_suspected:
        issues.append({
            "code": "HETEROSCEDASTICITY_SUSPECTED",
            "severity": "warning",
            "detail": (
                f"Spearman ρ between means and |differences| = {hetero_r:.6f}. "
                "Possible heteroscedasticity — LoA may not be constant across range."
            ),
        })
    if agg_issue:
        issues.append({
            "code": agg_issue,
            "severity": "info",
            "detail": f"Technical replicates aggregated via {aggregation} before Bland–Altman.",
        })
    if n_excluded > 0:
        issues.append({
            "code": ISSUE_BLAND_ALTMAN_UNPAIRED,
            "severity": "warning",
            "detail": (
                f"{n_excluded} of {n_original_targets} target(s) were measured by "
                "only one method and were excluded. Bland–Altman requires one "
                "pair per target; the reported agreement describes the paired "
                "subset only."
            ),
            "n_original_targets": n_original_targets,
            "n_pairs": n_pairs,
            "n_unpaired_targets": n_excluded,
            "unpaired_targets": [str(t) for t in unpaired.index][:50],
        })
    if abs(pearson_r) > 0.9:
        issues.append({
            "code": ISSUE_CORRELATION_NOT_AGREEMENT,
            "severity": "warning",
            "detail": (
                f"Pearson r = {pearson_r:.6f} is high, but correlation measures "
                "association, not agreement. Two methods differing by a large "
                "constant offset correlate perfectly while disagreeing badly. "
                "Judge agreement from the bias and limits of agreement."
            ),
        })

    extreme_diffs = []
    for i, diff_val in enumerate(diffs):
        if abs(diff_val - mean_diff) > 3 * std_diff:
            extreme_diffs.append({
                "target": str(paired.index[i]),
                "difference": round(float(diff_val), 8),
            })

    return _sanitize_json_value({
        "fit_status": "fitted",
        "difference_definition": f"{method_a} - {method_b}",
        "method_a": method_a,
        "method_b": method_b,
        "n_pairs": n_pairs,
        "n_original_targets": n_original_targets,
        "n_unpaired_targets": n_excluded,
        "n_excluded": n_excluded,
        "excluded_targets": [str(t) for t in unpaired.index] if n_excluded > 0 else [],
        "mean_difference": round(mean_diff, 8),
        "sd_difference": round(std_diff, 8),
        "lower_limit_of_agreement": round(loa_lower, 8),
        "upper_limit_of_agreement": round(loa_upper, 8),
        "agreement_multiplier": agreement_multiplier,
        "confidence_level": confidence_level,
        "ci_mean_difference": {
            "lower": round(ci_mean_lower, 8),
            "upper": round(ci_mean_upper, 8),
        },
        "ci_lower_loa": {
            "lower": round(ci_loa_lower_lower, 8),
            "upper": round(ci_loa_lower_upper, 8),
        },
        "ci_upper_loa": {
            "lower": round(ci_loa_upper_lower, 8),
            "upper": round(ci_loa_upper_upper, 8),
        },
        "t_test_bias_zero": {
            "statistic": round(float(t_stat), 8),
            "p_value": round(float(p_bias_zero), 8),
            "note": (
                "p > 0.05 does NOT prove the methods agree. "
                "Absence of significant bias ≠ acceptable agreement."
            ),
        },
        "pearson_r": round(pearson_r, 8),
        "association_note": (
            "Pearson r measures association, not agreement. "
            "High correlation does NOT mean instruments are interchangeable."
        ),
        "difference_distribution": diff_stats,
        "heteroscedasticity_suspect_r": round(hetero_r, 6),
        "extreme_differences": extreme_diffs,
        "acceptable_bounds": acceptable_check,
        "issues": issues,
    })


# ===================================================================
# Reproducibility decision engine
# ===================================================================


def recommend_reproducibility_method(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    target: str | None = None,
    response: str,
    method_column: str | None = None,
    measurement: str | None = None,
    instrument: str | None = None,
    session: str | None = None,
    independence_status: str = "assumed",
    status_column: str | None = None,
) -> dict[str, Any]:
    """Deterministic reproducibility method recommendation.

    Analyses the experimental structure and returns structured
    recommendations with reasoning codes.

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
    target : str or None
        Column identifying measurement targets.
    response : str
        Numeric response column.
    method_column : str or None
        Column identifying methods/instruments for agreement.
    measurement : str or None
        Column identifying individual measurement replicates.
    instrument : str or None
        Column identifying instruments.
    independence_status : str

    Returns
    -------
    dict
        Structured decision output.
    """
    structure = inspect_reproducibility_structure(
        df,
        experimental_unit=experimental_unit,
        target=target,
        measurement=measurement,
        response=response,
        method_column=method_column,
        instrument=instrument,
        session=session,
        independence_status=independence_status,
        status_column=status_column,
    )

    if "error" in structure:
        return {
            "error": structure["error"],
            "status": "inspection_failed",
        }

    n_units = structure["n_experimental_units"]
    has_tech_reps = structure["has_technical_replicates"]
    balanced = structure["balanced"]
    complete = structure["complete"]
    n_methods = len(structure.get("methods", []))
    exclusion_provenance = structure.get("exclusion_provenance", {})

    candidate_methods: list[dict[str, Any]] = []
    blocked_methods: list[dict[str, Any]] = []
    reasoning_codes: list[str] = []
    warnings_list: list[str] = []

    # Rule REP1: Single unit with technical replicates
    if n_units == 1 and has_tech_reps:
        reasoning_codes.append(REASON_SINGLE_UNIT_TECH_REPS)
        candidate_methods.append({
            "method": METHOD_CV,
            "preference": "primary",
            "reason_code": REASON_SINGLE_UNIT_TECH_REPS,
            "detail": (
                "Single unit with technical replicates. "
                "Within-unit repeatability (SD, CV) is the appropriate metric. "
                "Between-unit ICC is not applicable with one unit."
            ),
        })

    # Rule REP2: Multiple units, technical replicates → variance decomposition
    if n_units >= 2 and has_tech_reps:
        reasoning_codes.append(REASON_MULTI_UNIT_TECH_REPS)
        candidate_methods.append({
            "method": METHOD_VARIANCE,
            "preference": "primary",
            "reason_code": REASON_MULTI_UNIT_TECH_REPS,
            "detail": (
                f"{n_units} experimental units with technical replicates. "
                "Between/within variance decomposition and VC-ICC are appropriate."
            ),
        })
        candidate_methods.append({
            "method": METHOD_VC_ICC,
            "preference": "primary",
            "reason_code": REASON_MULTI_UNIT_TECH_REPS,
            "detail": "Variance-component ICC estimated from two-level random intercept.",
        })

    # Rule REP3: Complete balanced target × rater → classical ICC
    if target is not None and method_column is not None and complete and balanced and n_methods >= 2:
        reasoning_codes.append(REASON_BALANCED_TARGET_RATER)
        candidate_methods.append({
            "method": METHOD_ICC,
            "preference": "primary",
            "reason_code": REASON_BALANCED_TARGET_RATER,
            "detail": (
                f"Complete, balanced target × rater design ({n_methods} methods). "
                "Full classical ICC family (ICC(1,1), ICC(A,1), ICC(C,1), "
                "ICC(1,k), ICC(A,k), ICC(C,k)) is available."
            ),
        })

    # Rule REP4: Incomplete/unbalanced → classical ICC blocked
    if target is not None and method_column is not None and (not complete or not balanced):
        reasoning_codes.append(REASON_INCOMPLETE_UNBALANCED)
        blocked_methods.append({
            "method": METHOD_ICC,
            "reason_code": REASON_INCOMPLETE_UNBALANCED,
            "detail": (
                "Classical ICC requires complete, balanced target × rater design. "
                "Consider variance_component_icc for unbalanced data."
            ),
        })
        if n_units >= 2:
            candidate_methods.append({
                "method": METHOD_VC_ICC,
                "preference": "alternative",
                "reason_code": REASON_INCOMPLETE_UNBALANCED,
                "detail": "Variance-component ICC is available for unbalanced designs.",
            })

    # Rule REP5: Two methods on same targets → Bland–Altman
    if target is not None and method_column is not None and n_methods == 2:
        reasoning_codes.append(REASON_TWO_METHOD_PAIRED)
        candidate_methods.append({
            "method": METHOD_BLAND_ALTMAN,
            "preference": "primary",
            "reason_code": REASON_TWO_METHOD_PAIRED,
            "detail": (
                "Two methods measuring the same targets. "
                "Bland–Altman agreement is the primary tool. "
                "ICC(A,1) and ICC(C,1) can supplement for reliability."
            ),
        })

    # Rule REP6: Independence check
    if independence_status == "needs_confirmation":
        reasoning_codes.append(REASON_INDEPENDENCE_NEEDS_CONFIRMATION)
        blocked_methods.append({
            "method": "all_inferential",
            "reason_code": REASON_INDEPENDENCE_NEEDS_CONFIRMATION,
            "detail": "Experimental-unit independence must be confirmed.",
        })

    # Determine preferred method
    preferred_method = None
    for preference in ("primary", "alternative"):
        for cm in candidate_methods:
            if cm.get("preference") == preference:
                preferred_method = cm["method"]
                break
        if preferred_method is not None:
            break
    if preferred_method is None and candidate_methods:
        preferred_method = candidate_methods[0]["method"]

    return _sanitize_json_value({
        "structure_summary": structure,
        "candidate_methods": candidate_methods,
        "preferred_method": preferred_method,
        "blocked_methods": blocked_methods,
        "reasoning_codes": reasoning_codes,
        "warnings": warnings_list,
        "independence_status": independence_status,
        "exclusion_provenance": exclusion_provenance,
    })
