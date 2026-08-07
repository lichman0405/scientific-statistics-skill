"""Repeated Measures Decision & Analysis for v0.2 Phase 4.

Provides deterministic structure inspection, method recommendation,
and fitting for repeated-measures experimental designs.

Core principle
--------------
Repeated measures share an experimental unit (e.g., synthesis batch).
Measurements across occasions within the same unit are correlated.
This module distinguishes:
  * experimental unit (e.g. synthesis_id)
  * repeated-measure occasion (e.g. time_point, cycle, condition)
  * technical replicate (same unit, same occasion, multiple measurements)

The decision engine recommends an analysis method based on the
structure, not by mechanically normality-test routing.

Methods supported
-----------------
  * paired t-test / Wilcoxon (2 occasions, complete pairs)
  * repeated-measures ANOVA with sphericity diagnostics (>=3 balanced occasions)
  * Friedman test (>=3 occasions, non-parametric)
  * linear mixed-effects model (reuses existing mixed.py)

Scope
-----
Out of scope: GLMM, ICC, Bland-Altman, Bayesian optimization,
crossed random effects, compound-symmetry structures.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from .mixed import fit_mixed_model, validate_mixed_model_spec

# ===================================================================
# Issue codes
# ===================================================================

ISSUE_NEEDS_INDEPENDENCE = "NEEDS_INDEPENDENCE_CONFIRMATION"
ISSUE_MISSING_OCCASIONS = "MISSING_REPEATED_OCCASIONS"
ISSUE_DUPLICATED_UNIT_OCCASION = "DUPLICATED_UNIT_OCCASION_RECORDS"
ISSUE_TECH_REPLICATE_AGGREGATION = "TECHNICAL_REPLICATE_AGGREGATION_REQUIRED"
ISSUE_SPHERICITY_VIOLATED = "SPHERICITY_VIOLATED"
ISSUE_UNBALANCED_DESIGN = "UNBALANCED_REPEATED_DESIGN"
ISSUE_NO_COMPLETE_UNITS = "NO_COMPLETE_CASE_UNITS"
ISSUE_MULTIPLE_TIME_TESTS_BLOCKED = "PER_TIMEPOINT_TTESTS_BLOCKED"
ISSUE_AGGREGATION_MEAN_APPLIED = "TECHNICAL_REPLICATES_AGGREGATED_MEAN"
ISSUE_AGGREGATION_MEDIAN_APPLIED = "TECHNICAL_REPLICATES_AGGREGATED_MEDIAN"
ISSUE_TECH_REPLICATE_POLICY_LMM = "TECHNICAL_REPLICATE_POLICY_REQUIRED_FOR_REPEATED_LMM"
ISSUE_TIME_REPRESENTATION_CONFIRMATION = "TIME_REPRESENTATION_CONFIRMATION_REQUIRED"

# ===================================================================
# Time representation
# ===================================================================

REPRESENTATION_CATEGORICAL = "categorical"
REPRESENTATION_CONTINUOUS = "continuous"
REPRESENTATION_UNSPECIFIED = "unspecified"

# ===================================================================
# Method labels
# ===================================================================

METHOD_PAIRED = "paired"
METHOD_RM_ANOVA = "rm_anova"
METHOD_FRIEDMAN = "friedman"
METHOD_LMM = "linear_mixed_effects"

# ===================================================================
# Paired method subtypes
# ===================================================================

PAIRED_T = "paired_t"
WILCOXON = "wilcoxon"

# ===================================================================
# Aggregation policy
# ===================================================================

AGGREGATION_NONE = "none"
AGGREGATION_MEAN = "mean"
AGGREGATION_MEDIAN = "median"

# ===================================================================
# Reasoning codes (deterministic, not natural language)
# ===================================================================

REASON_TWO_OCCASIONS = "TWO_OCCASIONS_COMPLETE_PAIRS"
REASON_THREE_PLUS_OCCASIONS = "THREE_PLUS_BALANCED_OCCASIONS"
REASON_MISSING_OCCASIONS = "MISSING_OCCASIONS_LMM_PREFERRED"
REASON_IRREGULAR_TIME = "IRREGULAR_TIME_LMM_PREFERRED"
REASON_TREATMENT_TIME = "TREATMENT_TIME_INTERACTION_LMM"
REASON_TECH_REPL_UNRESOLVED = "TECHNICAL_REPLICATE_AGGREGATION_BLOCKING"
REASON_NEEDS_INDEPENDENCE = "NEEDS_INDEPENDENCE_BLOCKING"


# ===================================================================
# Helper — orthonormal contrast matrix
# ===================================================================

def _orthonormal_contrast_matrix(k: int) -> np.ndarray:
    """Create (k-1) × k orthonormal contrast matrix, rows sum to zero.

    Uses Helmert-style orthonormal contrasts.

    Parameters
    ----------
    k : int
        Number of repeated occasions / levels (>= 2).

    Returns
    -------
    np.ndarray, shape (k-1, k)
    """
    if k < 2:
        raise ValueError("Need at least 2 levels for contrast matrix")
    C = np.zeros((k - 1, k))
    for i in range(k - 1):
        n_fill = i + 1
        C[i, :n_fill] = 1.0
        C[i, n_fill] = -float(n_fill)
    # Normalize rows
    for i in range(k - 1):
        nrm = np.sqrt(np.sum(C[i, :] ** 2))
        if nrm > 0:
            C[i, :] /= nrm
    return C


# ===================================================================
# Mauchly's test of sphericity + Greenhouse-Geisser / Huynh-Feldt
# ===================================================================

_SPHERICITY_REFERENCE = (
    "Rencher & Schaalje (2008), Linear Models in Statistics, Ch. 14; "
    "Greenhouse & Geisser (1959), Psychometrika 24:95–112; "
    "Huynh & Feldt (1976), J. Educ. Stat. 1:69–82."
)


def _compute_mauchly_sphericity(
    data_matrix: np.ndarray,
) -> dict[str, Any]:
    """Compute Mauchly's test of sphericity and Greenhouse-Geisser /
    Huynh-Feldt epsilons for a repeated-measures design.

    Parameters
    ----------
    data_matrix : np.ndarray, shape (n_units, k_occasions)
        Each row is one complete experimental unit's values across k
        repeated occasions.  All units must have all k values.

    Returns
    -------
    dict
        Keys: W, chi2, df, p_value, epsilon_gg, epsilon_hf,
        epsilon_lower_bound, status, reference
    """
    n, k = data_matrix.shape

    base: dict[str, Any] = {
        "W": None,
        "chi2": None,
        "df": None,
        "p_value": None,
        "epsilon_gg": None,
        "epsilon_hf": None,
        "epsilon_lower_bound": round(1.0 / (k - 1), 8) if k > 1 else 1.0,
        "status": "not_computed",
        "reference": _SPHERICITY_REFERENCE,
    }

    if k < 2:
        base["status"] = "not_applicable_single_occasion"
        base["epsilon_lower_bound"] = 1.0
        return base

    if n <= k:
        base["status"] = "insufficient_subjects"
        base["epsilon_gg"] = round(1.0 / (k - 1), 8)
        base["epsilon_hf"] = round(1.0 / (k - 1), 8)
        return base

    # Sample covariance of the k repeated measures
    S = np.cov(data_matrix, rowvar=False, ddof=1)  # shape (k, k)

    C = _orthonormal_contrast_matrix(k)  # (k-1, k)

    # M = C S C' — covariance of orthonormal contrasts
    M = C @ S @ C.T  # shape (k-1, k-1)

    det_M = np.linalg.det(M)
    trace_M = np.trace(M)

    if trace_M <= 0 or det_M <= 0:
        base["status"] = "degenerate_covariance"
        base["W"] = 0.0
        base["epsilon_gg"] = round(1.0 / (k - 1), 8)
        base["epsilon_hf"] = round(1.0 / (k - 1), 8)
        return base

    # Mauchly's W
    W = det_M / (trace_M / (k - 1)) ** (k - 1)
    W = float(np.clip(W, 0.0, 1.0))

    # Degrees of freedom
    df_mauchly = (k - 1) * k // 2 - 1

    if df_mauchly > 0:
        # Box (1954) correction for small samples.
        # Reference: Rencher & Schaalje (2008) §14.3.3:
        #   c = (2k² - 3k + 3) / (6(k-1))
        #   χ² = -(n - 1 - c) × ln(W)  ~  χ²(k(k-1)/2 - 1)
        correction = (2.0 * k * k - 3.0 * k + 3.0) / (6.0 * (k - 1))
        # Test statistic
        chi2 = -(n - 1.0 - correction) * np.log(max(W, 1e-15))
        p_value = float(1.0 - scipy_stats.chi2.cdf(chi2, df_mauchly))
    else:
        chi2 = None
        p_value = None

    # Greenhouse-Geisser epsilon
    M_sq = M @ M
    trace_M_sq = np.trace(M_sq)
    if trace_M_sq <= 0:
        epsilon_gg = 1.0 / (k - 1)
    else:
        epsilon_gg = (trace_M ** 2) / ((k - 1) * trace_M_sq)
    epsilon_gg = max(1.0 / (k - 1), min(1.0, float(epsilon_gg)))

    # Huynh-Feldt epsilon
    num = n * (k - 1) * epsilon_gg - 2.0
    denom = (k - 1) * (n - 1.0 - (k - 1) * epsilon_gg)
    if denom <= 0:
        epsilon_hf = 1.0
    else:
        epsilon_hf = num / denom
    epsilon_hf = max(1.0 / (k - 1), min(1.0, float(epsilon_hf)))

    base.update({
        "W": round(W, 8),
        "chi2": round(float(chi2), 8) if chi2 is not None else None,
        "df": int(df_mauchly) if df_mauchly > 0 else None,
        "p_value": round(p_value, 8) if p_value is not None else None,
        "epsilon_gg": round(epsilon_gg, 8),
        "epsilon_hf": round(epsilon_hf, 8),
        "status": "computed",
    })

    return base


# ===================================================================
# Structure inspection
# ===================================================================

def _make_serializable(val: Any) -> Any:
    """Convert numpy types to Python native types for JSON output."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def inspect_repeated_structure(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    occasion: str,
    response: str,
    treatment: str | None = None,
    independence_status: str = "assumed",
) -> dict[str, Any]:
    """Inspect repeated-measures structure in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Observation-level data.
    experimental_unit : str
        Column identifying the experimental unit (e.g. synthesis_id).
    occasion : str
        Column identifying the repeated-measure occasion (e.g. time_point).
    response : str
        Numeric response column.
    treatment : str or None
        Optional treatment/group column for treatment × time designs.
    independence_status : str
        One of "confirmed", "assumed", "needs_confirmation".

    Returns
    -------
    dict
        Structured inspection output.
    """
    # Validate required columns exist
    missing_cols = []
    for col, label in [
        (experimental_unit, "experimental_unit"),
        (occasion, "occasion"),
        (response, "response"),
    ]:
        if col not in df.columns:
            missing_cols.append(col)
    if missing_cols:
        return {
            "error": "MISSING_REQUIRED_COLUMNS",
            "missing_columns": missing_cols,
            "hint": (
                f"Required: experimental_unit='{experimental_unit}', "
                f"occasion='{occasion}', response='{response}'"
            ),
        }

    # Drop rows with missing response or occasion
    valid = df.dropna(subset=[response, occasion]).copy()
    n_total = len(df)
    n_missing = n_total - len(valid)

    # --- Basic counts ---
    unit_ids = valid[experimental_unit].unique()
    n_units = len(unit_ids)
    occasion_levels_raw = valid[occasion].unique()
    # Sort occasion levels: numeric sort if numeric, else string sort
    try:
        occasion_levels = sorted(occasion_levels_raw, key=lambda x: float(x))
    except (ValueError, TypeError):
        occasion_levels = sorted(occasion_levels_raw, key=str)
    n_occasions = len(occasion_levels)

    # --- Determine if time is numeric and equally spaced ---
    time_is_numeric = False
    equally_spaced = None
    try:
        occasion_numeric = valid[occasion].astype(float)
        time_is_numeric = True
        unique_times = sorted(occasion_numeric.unique())
        if len(unique_times) >= 3:
            diffs = np.diff(unique_times)
            equally_spaced = bool(np.allclose(diffs, diffs[0]))
        elif len(unique_times) == 2:
            equally_spaced = True  # two points trivially equally spaced
    except (ValueError, TypeError):
        pass

    # --- Per-unit occasion coverage ---
    occasion_set = set(occasion_levels)
    unit_occasion_map: dict[str, set] = {}
    for uid in unit_ids:
        unit_occasion_map[str(uid)] = set(
            valid.loc[valid[experimental_unit] == uid, occasion].values
        )

    complete_units = []
    incomplete_units = []
    for uid, occs in unit_occasion_map.items():
        if occasion_set.issubset(occs):
            complete_units.append(uid)
        else:
            missing = occasion_set - occs
            incomplete_units.append({
                "unit": uid,
                "present_occasions": sorted(occs, key=str),
                "missing_occasions": sorted(missing, key=str),
            })

    n_complete = len(complete_units)
    n_incomplete = len(incomplete_units)

    # --- Observations per unit ---
    obs_per_unit = (
        valid.groupby(experimental_unit).size().describe().to_dict()
    )

    # --- Technical replicate detection ---
    # Duplicated (unit, occasion) pairs indicate technical replicates
    tech_replicate_check = valid.groupby(
        [experimental_unit, occasion]
    ).size()
    max_reps = int(tech_replicate_check.max())
    has_technical_replicates = max_reps > 1

    # Per (unit, occasion) replicate counts
    tech_reps_per_unit_occasion: dict[str, Any] = {}
    if has_technical_replicates:
        rep_series = tech_replicate_check[tech_replicate_check > 1]
        rep_describe = rep_series.describe().to_dict()
        tech_reps_per_unit_occasion = {
            "max": int(max_reps),
            "n_duplicated_pairs": int(len(rep_series)),
            "count_distribution": {str(k): int(v) for k, v in rep_series.value_counts().items()},
            "stats": {str(k): _make_serializable(v) for k, v in rep_describe.items()},
        }

    # --- Duplicate (unit, occasion) record details ---
    duplicated_unit_occasion_records: list[dict] = []
    if has_technical_replicates:
        dup_mask = valid.duplicated(
            subset=[experimental_unit, occasion], keep=False
        )
        dup_ids = valid.loc[dup_mask, [experimental_unit, occasion]].drop_duplicates()
        for _, row in dup_ids.iterrows():
            duplicated_unit_occasion_records.append({
                "unit": str(row[experimental_unit]),
                "occasion": str(row[occasion]),
            })

    # --- Balance check ---
    balanced = n_incomplete == 0 and not has_technical_replicates

    # --- Treatment info ---
    treatment_info: dict[str, Any] | None = None
    if treatment is not None and treatment in df.columns:
        treatment_levels = valid[treatment].unique().tolist()
        treatment_info = {
            "column": treatment,
            "levels": [str(l) for l in treatment_levels],
            "has_multiple_levels": len(treatment_levels) > 1,
        }

    # --- Count semantics ---
    # raw_measurement_count = every row (including technical reps)
    # experimental_unit_count = unique units (does NOT increase with tech reps)
    # repeated_occasion_count = unique occasions
    # technical_measurement_count = number of rows that are technical replicates
    n_technical_rows = (
        int(tech_replicate_check[tech_replicate_check > 1].sum() - len(tech_replicate_check[tech_replicate_check > 1]))
        if has_technical_replicates else 0
    )

    return {
        "experimental_unit_id": experimental_unit,
        "experimental_unit_count": n_units,
        "occasion_variable": occasion,
        "occasion_levels": [str(o) for o in occasion_levels],
        "repeated_occasion_count": n_occasions,
        "occasion_storage_type": "numeric" if time_is_numeric else "string",
        "raw_measurement_count": n_total,
        "valid_observations": len(valid),
        "missing_observations": n_missing,
        "technical_measurement_count": n_technical_rows,
        "observations_per_unit": {
            str(k): _make_serializable(v) for k, v in obs_per_unit.items()
        },
        "technical_replicates_per_unit_occasion": tech_reps_per_unit_occasion,
        "has_technical_replicates": has_technical_replicates,
        "complete_units": n_complete,
        "incomplete_units": n_incomplete,
        "incomplete_unit_details": incomplete_units[:50],  # cap for large datasets
        "balanced": balanced,
        "time_is_numeric": time_is_numeric,
        "equally_spaced": equally_spaced,
        "duplicated_unit_occasion_records": duplicated_unit_occasion_records[:50],
        "independence_status": independence_status,
        "treatment_info": treatment_info,
    }


# ===================================================================
# Technical replicate aggregation
# ===================================================================

def _aggregate_technical_replicates(
    df: pd.DataFrame,
    experimental_unit: str,
    occasion: str,
    response: str,
    aggregation: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate technical replicates within each (unit, occasion) cell.

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
    occasion : str
    response : str
    aggregation : str
        "mean" or "median".

    Returns
    -------
    (aggregated_df, metadata_dict)
    """
    if aggregation == AGGREGATION_MEAN:
        agg_df = df.groupby([experimental_unit, occasion], as_index=False)[
            response
        ].mean()
        note = ISSUE_AGGREGATION_MEAN_APPLIED
    elif aggregation == AGGREGATION_MEDIAN:
        agg_df = df.groupby([experimental_unit, occasion], as_index=False)[
            response
        ].median()
        note = ISSUE_AGGREGATION_MEDIAN_APPLIED
    else:
        raise ValueError(
            f"Unsupported aggregation: {aggregation}. Use 'mean' or 'median'."
        )

    # Preserve treatment column if present
    extra_cols = [c for c in df.columns if c not in (response,) and c not in agg_df.columns]
    if extra_cols:
        unit_info = df[[experimental_unit] + [c for c in extra_cols if c in df.columns]].drop_duplicates(subset=[experimental_unit])
        agg_df = agg_df.merge(unit_info, on=experimental_unit, how="left")

    return agg_df, {
        "aggregation_method": aggregation,
        "issue_code": note,
        "n_before": len(df),
        "n_after": len(agg_df),
    }


# ===================================================================
# Paired two-occasion comparison
# ===================================================================

def compare_two_paired_occasions(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    occasion: str,
    response: str,
    occasion_levels: list[str] | None = None,
    method: str = "paired_t",
    aggregation: str = AGGREGATION_NONE,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compare two repeated occasions via paired t-test or Wilcoxon.

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
    occasion : str
    response : str
    occasion_levels : list of str or None
        The two occasion level labels.  If None, the two levels present
        are used.
    method : str
        "paired_t" or "wilcoxon".
    aggregation : str
        "none", "mean", or "median" for technical replicates.
    confidence : float
        Confidence level for paired t CI.

    Returns
    -------
    dict
        Paired comparison results.
    """
    # Validate
    required = [experimental_unit, occasion, response]
    for col in required:
        if col not in df.columns:
            return {"error": f"Column '{col}' not found", "status": "invalid"}

    if method not in (PAIRED_T, WILCOXON):
        return {
            "error": f"Unsupported paired method: {method}",
            "supported": [PAIRED_T, WILCOXON],
            "status": "invalid",
        }

    if aggregation not in (AGGREGATION_NONE, AGGREGATION_MEAN, AGGREGATION_MEDIAN):
        return {
            "error": f"Unsupported aggregation: {aggregation}",
            "supported": [AGGREGATION_NONE, AGGREGATION_MEAN, AGGREGATION_MEDIAN],
            "status": "invalid",
        }

    work = df[[experimental_unit, occasion, response]].dropna()

    # Detect and handle technical replicates
    agg_meta: dict[str, Any] | None = None
    unit_occ_counts = work.groupby([experimental_unit, occasion]).size()
    has_tech_reps = (unit_occ_counts > 1).any()

    if has_tech_reps and aggregation == AGGREGATION_NONE:
        return {
            "fit_status": "blocked",
            "error": ISSUE_TECH_REPLICATE_AGGREGATION,
            "hint": (
                "Technical replicates detected. Specify aggregation='mean' or "
                "aggregation='median' to aggregate within each (unit, occasion) cell."
            ),
            "technical_replicate_counts": {
                "max_per_cell": int(unit_occ_counts.max()),
                "n_cells_with_replicates": int((unit_occ_counts > 1).sum()),
            },
        }

    if has_tech_reps:
        work, agg_meta = _aggregate_technical_replicates(
            work, experimental_unit, occasion, response, aggregation
        )

    # Determine occasion levels
    levels_present = sorted(work[occasion].unique().astype(str).tolist())
    if occasion_levels is None:
        if len(levels_present) != 2:
            return {
                "error": f"Expected exactly 2 occasion levels, found {levels_present}",
                "status": "invalid",
            }
        a, b = levels_present
    else:
        a, b = str(occasion_levels[0]), str(occasion_levels[1])

    # Pivot to wide
    pivot = work.pivot_table(
        index=experimental_unit,
        columns=occasion,
        values=response,
        aggfunc="mean",
    )
    if a not in pivot.columns or b not in pivot.columns:
        missing = []
        if a not in pivot.columns:
            missing.append(a)
        if b not in pivot.columns:
            missing.append(b)
        return {
            "error": f"Occasion level(s) {missing} not found in data",
            "available": list(pivot.columns),
            "status": "invalid",
        }

    pivot = pivot.dropna(subset=[a, b])
    x = pd.to_numeric(pivot[a], errors="coerce").to_numpy(float)
    y = pd.to_numeric(pivot[b], errors="coerce").to_numpy(float)
    diff = x - y

    n_pairs = len(diff)
    if n_pairs < 2:
        return {
            "error": "At least two complete pairs are required for paired analysis",
            "complete_pairs": n_pairs,
            "status": "insufficient_data",
        }

    # Incomplete units (had data but missing one occasion)
    all_units_in = set(df[experimental_unit].dropna().unique())
    complete_unit_set = set(pivot.index)
    incomplete_ids = all_units_in - complete_unit_set

    result: dict[str, Any] = {
        "analysis": "paired_repeated_occasions",
        "method": method,
        "response": response,
        "occasion": occasion,
        "occasion_levels": [a, b],
        "experimental_unit": experimental_unit,
        "complete_pairs": n_pairs,
        "incomplete_units_excluded": len(incomplete_ids),
        "mean_difference": round(float(np.mean(diff)), 8),
        "median_difference": round(float(np.median(diff)), 8),
        "fit_status": "fitted",
    }

    if agg_meta:
        result["aggregation"] = agg_meta

    if method == PAIRED_T:
        res = scipy_stats.ttest_rel(x, y)
        sd_diff = float(np.std(diff, ddof=1))
        se = sd_diff / np.sqrt(n_pairs)
        t_crit = scipy_stats.t.ppf(1 - (1 - confidence) / 2, n_pairs - 1)
        dz = float(np.mean(diff) / sd_diff) if sd_diff > 0 else None

        result.update({
            "statistic": round(float(res.statistic), 8),
            "p_value": round(float(res.pvalue), 8),
            "df": n_pairs - 1,
            "difference_sd": round(sd_diff, 8),
            "difference_se": round(se, 8),
            "confidence_level": confidence,
            "mean_difference_ci": [
                round(float(np.mean(diff) - t_crit * se), 8),
                round(float(np.mean(diff) + t_crit * se), 8),
            ],
            "effect_size": {
                "name": "Cohen dz",
                "value": round(dz, 8) if dz is not None else None,
                "note": "dz = mean_difference / SD(differences)",
            },
            "direction": (
                f"{a} > {b}" if np.mean(diff) > 0
                else f"{b} > {a}" if np.mean(diff) < 0
                else f"{a} ≈ {b}"
            ),
        })
    elif method == WILCOXON:
        # Use non-zero differences only (Wilcoxon handles zeros differently)
        res = scipy_stats.wilcoxon(
            x, y, alternative="two-sided", method="auto"
        )
        # Rank-biserial correlation effect size
        non_zero = diff != 0
        if non_zero.sum() > 0:
            ranks = scipy_stats.rankdata(np.abs(diff[non_zero]))
            W_pos = ranks[diff[non_zero] > 0].sum()
            W_neg = ranks[diff[non_zero] < 0].sum()
            n_nz = non_zero.sum()
            rbc = float((W_pos - W_neg) / (W_pos + W_neg)) if (W_pos + W_neg) > 0 else None
        else:
            rbc = None

        result.update({
            "statistic": round(float(res.statistic), 8),
            "p_value": round(float(res.pvalue), 8),
            "n_nonzero_differences": int(non_zero.sum()) if non_zero.any() else 0,
            "effect_size": {
                "name": "matched-pairs rank-biserial correlation",
                "value": round(rbc, 8) if rbc is not None else None,
                "note": "Range [-1, 1]; magnitude indicates effect size.",
            },
        })

    return result


# ===================================================================
# RM-ANOVA
# ===================================================================

def fit_repeated_anova(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    occasion: str,
    response: str,
    aggregation: str = AGGREGATION_NONE,
) -> dict[str, Any]:
    """Fit a one-way repeated-measures ANOVA with sphericity diagnostics.

    Uses statsmodels.stats.anova.AnovaRM internally.

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
    occasion : str
    response : str
    aggregation : str
        "none", "mean", or "median" for technical replicates.

    Returns
    -------
    dict
        RM-ANOVA results with sphericity diagnostics.
    """
    # Validate columns
    for col, label in [(experimental_unit, "experimental_unit"),
                        (occasion, "occasion"),
                        (response, "response")]:
        if col not in df.columns:
            return {"error": f"Column '{col}' not found", "status": "invalid"}

    if aggregation not in (AGGREGATION_NONE, AGGREGATION_MEAN, AGGREGATION_MEDIAN):
        return {
            "error": f"Unsupported aggregation: {aggregation}",
            "status": "invalid",
        }

    work = df[[experimental_unit, occasion, response]].dropna().copy()

    # Detect and handle technical replicates
    unit_occ_counts = work.groupby([experimental_unit, occasion]).size()
    has_tech_reps = (unit_occ_counts > 1).any()

    if has_tech_reps and aggregation == AGGREGATION_NONE:
        return {
            "fit_status": "blocked",
            "error": ISSUE_TECH_REPLICATE_AGGREGATION,
            "hint": (
                "Technical replicates detected. Specify aggregation='mean' or "
                "aggregation='median' to aggregate within each (unit, occasion) cell."
            ),
        }

    agg_meta: dict[str, Any] | None = None
    if has_tech_reps:
        work, agg_meta = _aggregate_technical_replicates(
            work, experimental_unit, occasion, response, aggregation
        )

    # Identify complete-case units
    occasion_levels_all = sorted(work[occasion].unique(), key=str)
    n_occasions = len(occasion_levels_all)

    if n_occasions < 3:
        return {
            "error": (
                f"RM-ANOVA requires at least 3 occasions. "
                f"Found {n_occasions}. Use paired methods for 2 occasions."
            ),
            "status": "invalid",
        }

    # Complete-case: units with all occasions present
    pivot_check = work.pivot_table(
        index=experimental_unit,
        columns=occasion,
        values=response,
        aggfunc="mean",
    )
    complete_mask = pivot_check.notna().all(axis=1)
    complete_units = pivot_check.index[complete_mask]
    n_complete = len(complete_units)
    all_units_count = work[experimental_unit].nunique()
    n_incomplete = all_units_count - n_complete

    incomplete_ids = set(work[experimental_unit].unique()) - set(complete_units)

    if n_complete < 3:
        return {
            "fit_status": "insufficient_complete_units",
            "error": (
                f"RM-ANOVA requires at least 3 complete-case units. "
                f"Found {n_complete} complete, {n_incomplete} incomplete."
            ),
            "complete_units": n_complete,
            "incomplete_units": n_incomplete,
        }

    # Use only complete-case data for RM-ANOVA
    work_complete = work[work[experimental_unit].isin(complete_units)].copy()

    # Build data matrix for sphericity: shape (n_complete, n_occasions)
    pivot_matrix = work_complete.pivot_table(
        index=experimental_unit,
        columns=occasion,
        values=response,
        aggfunc="mean",
    )
    data_matrix = pivot_matrix[occasion_levels_all].to_numpy(float)

    # Compute sphericity
    sphericity = _compute_mauchly_sphericity(data_matrix)

    # Fit RM-ANOVA via statsmodels
    try:
        from statsmodels.stats.anova import AnovaRM
        # statsmodels AnovaRM expects 'subject', 'within' column names
        work_complete_renamed = work_complete.rename(
            columns={
                experimental_unit: "subject",
                occasion: "within_factor",
                response: "depvar",
            }
        )
        model = AnovaRM(
            work_complete_renamed,
            depvar="depvar",
            subject="subject",
            within=["within_factor"],
        )
        anova_result = model.fit()
    except Exception as exc:
        return {
            "fit_status": "error",
            "error": f"AnovaRM fitting failed: {exc}",
            "complete_units": n_complete,
            "incomplete_units": n_incomplete,
        }

    # Extract ANOVA table
    anova_table = anova_result.anova_table
    # The table has index = within_factor levels
    f_value = float(anova_table.loc[:, "F Value"].iloc[0])
    num_df = float(anova_table.loc[:, "Num DF"].iloc[0])
    den_df = float(anova_table.loc[:, "Den DF"].iloc[0])
    p_uncorrected = float(anova_table.loc[:, "Pr > F"].iloc[0])

    # Partial eta squared
    # eta^2_p = SS_effect / (SS_effect + SS_error)
    # AnovaRM anova_table has 'F Value', 'Num DF', 'Den DF', 'Pr > F'
    # We can back out: F = (SS_effect/df_effect) / (SS_error/df_error)
    # But for partial eta^2: = (F * df_effect) / (F * df_effect + df_error)
    partial_eta2 = (
        (f_value * num_df) / (f_value * num_df + den_df)
        if (f_value * num_df + den_df) > 0
        else None
    )

    # Corrected p-values based on sphericity epsilons
    epsilon_gg = sphericity.get("epsilon_gg")
    epsilon_hf = sphericity.get("epsilon_hf")

    def _correct_df_p(eps, f_val, df_num, df_den):
        """Apply epsilon correction to df and compute corrected p-value."""
        if eps is None:
            return None
        df_num_corr = df_num * eps
        df_den_corr = df_den * eps
        p_corr = 1.0 - scipy_stats.f.cdf(f_val, df_num_corr, df_den_corr)
        return round(float(p_corr), 8)

    p_gg = _correct_df_p(epsilon_gg, f_value, num_df, den_df)
    p_hf = _correct_df_p(epsilon_hf, f_value, num_df, den_df)

    # Determine sphericity violation and recommend primary result
    sphericity_violated = False
    primary_p = "uncorrected"
    if sphericity.get("p_value") is not None and sphericity["p_value"] < 0.05:
        sphericity_violated = True
        primary_p = "greenhouse_geisser"

    return {
        "analysis": "repeated_measures_anova",
        "response": response,
        "occasion": occasion,
        "occasion_levels": [str(o) for o in occasion_levels_all],
        "number_of_occasions": n_occasions,
        "experimental_unit": experimental_unit,
        "complete_units": n_complete,
        "incomplete_units_excluded": n_incomplete,
        "fit_status": "fitted",
        "anova": {
            "f_value": round(f_value, 8),
            "num_df": round(num_df, 8),
            "den_df": round(den_df, 8),
            "p_uncorrected": round(p_uncorrected, 8),
            "p_greenhouse_geisser": p_gg,
            "p_huynh_feldt": p_hf,
            "primary_result": primary_p,
            "effect_size": {
                "name": "partial_eta_squared",
                "value": round(float(partial_eta2), 8) if partial_eta2 is not None else None,
                "note": (
                    "Partial eta² = SS_effect / (SS_effect + SS_error). "
                    "Generalized eta² may be preferred for multi-factor designs."
                ),
            },
        },
        "sphericity": sphericity,
        "sphericity_violated": sphericity_violated,
        "issues": [ISSUE_SPHERICITY_VIOLATED] if sphericity_violated else [],
        "aggregation": agg_meta,
    }


# ===================================================================
# Friedman test
# ===================================================================

def fit_friedman(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    occasion: str,
    response: str,
    aggregation: str = AGGREGATION_NONE,
) -> dict[str, Any]:
    """Fit the Friedman test for repeated measures (non-parametric).

    Uses scipy.stats.friedmanchisquare.

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
    occasion : str
    response : str
    aggregation : str
        "none", "mean", or "median" for technical replicates.

    Returns
    -------
    dict
        Friedman test results with Kendall's W effect size.
    """
    for col, label in [(experimental_unit, "experimental_unit"),
                        (occasion, "occasion"),
                        (response, "response")]:
        if col not in df.columns:
            return {"error": f"Column '{col}' not found", "status": "invalid"}

    if aggregation not in (AGGREGATION_NONE, AGGREGATION_MEAN, AGGREGATION_MEDIAN):
        return {
            "error": f"Unsupported aggregation: {aggregation}",
            "status": "invalid",
        }

    work = df[[experimental_unit, occasion, response]].dropna().copy()

    # Detect and handle technical replicates
    unit_occ_counts = work.groupby([experimental_unit, occasion]).size()
    has_tech_reps = (unit_occ_counts > 1).any()

    if has_tech_reps and aggregation == AGGREGATION_NONE:
        return {
            "fit_status": "blocked",
            "error": ISSUE_TECH_REPLICATE_AGGREGATION,
            "hint": (
                "Technical replicates detected. Specify aggregation='mean' or "
                "aggregation='median' to aggregate within each (unit, occasion) cell."
            ),
        }

    agg_meta: dict[str, Any] | None = None
    if has_tech_reps:
        work, agg_meta = _aggregate_technical_replicates(
            work, experimental_unit, occasion, response, aggregation
        )

    # Get occasion levels
    occasion_levels_all = sorted(work[occasion].unique(), key=str)
    n_occasions = len(occasion_levels_all)

    if n_occasions < 3:
        return {
            "error": (
                f"Friedman test requires at least 3 occasions. "
                f"Found {n_occasions}."
            ),
            "status": "invalid",
        }

    # Build complete-case data matrix (n_units × n_occasions)
    pivot = work.pivot_table(
        index=experimental_unit,
        columns=occasion,
        values=response,
        aggfunc="mean",
    )
    pivot = pivot[occasion_levels_all]  # enforce column order
    complete_mask = pivot.notna().all(axis=1)
    pivot_complete = pivot[complete_mask]
    n_complete = len(pivot_complete)
    n_total_units = work[experimental_unit].nunique()
    n_incomplete = n_total_units - n_complete

    if n_complete < 3:
        return {
            "fit_status": "insufficient_complete_units",
            "error": (
                f"Friedman test requires at least 3 complete blocks. "
                f"Found {n_complete}."
            ),
        }

    if n_occasions > n_complete:
        return {
            "fit_status": "error",
            "error": (
                f"Fewer complete blocks ({n_complete}) than conditions "
                f"({n_occasions}). Friedman cannot be computed."
            ),
        }

    # Prepare arrays for scipy.stats.friedmanchisquare
    arrays = []
    for occ in occasion_levels_all:
        arrays.append(pivot_complete[occ].to_numpy(float))

    try:
        res = scipy_stats.friedmanchisquare(*arrays)
    except Exception as exc:
        return {
            "fit_status": "error",
            "error": f"Friedman test computation failed: {exc}",
        }

    # Kendall's W effect size
    # W = chi2 / (n * (k - 1))  where n = blocks, k = conditions
    chi2 = float(res.statistic)
    kendall_w = chi2 / (n_complete * (n_occasions - 1)) if n_occasions > 1 else None

    return {
        "analysis": "friedman_test",
        "response": response,
        "occasion": occasion,
        "occasion_levels": [str(o) for o in occasion_levels_all],
        "number_of_occasions": n_occasions,
        "experimental_unit": experimental_unit,
        "number_of_blocks": n_complete,
        "incomplete_units_excluded": n_incomplete,
        "statistic": round(chi2, 8),
        "p_value": round(float(res.pvalue), 8),
        "effect_size": {
            "name": "Kendall W",
            "value": round(float(kendall_w), 8) if kendall_w is not None else None,
            "note": (
                "Kendall's W ranges [0, 1]; 0 = no agreement, 1 = perfect agreement. "
                "Confidence interval not available — use with appropriate caution."
            ),
        },
        "fit_status": "fitted",
        "aggregation": agg_meta,
    }


# ===================================================================
# LMM reuse
# ===================================================================

def fit_repeated_lmm(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    occasion: str,
    response: str,
    fixed_effects: list[str] | None = None,
    occasion_numeric: bool = False,
    random_slope: str | None = None,
    independence_status: str = "assumed",
    treat_occasion_as_categorical: bool = True,
    treatment: str | None = None,
    status_column: str | None = None,
    reml: bool = True,
    confidence_level: float = 0.95,
    aggregation: str = AGGREGATION_NONE,
) -> dict[str, Any]:
    """Fit a linear mixed-effects model for repeated measures.

    Reuses the existing ``fit_mixed_model()`` from mixed.py.
    Does NOT re-implement MixedLM internals.

    **Technical replicate policy**: If multiple measurements exist for the
    same (experimental_unit, occasion), LMM fitting is blocked unless
    explicit aggregation (mean/median) is specified.  A ``(1|unit)``
    random intercept does NOT automatically model technical-replicate
    nesting within (unit × occasion).

    Parameters
    ----------
    df : pd.DataFrame
    experimental_unit : str
    occasion : str
    response : str
    fixed_effects : list of str
        Fixed-effect terms. If None, uses [occasion] for categorical or
        [occasion] for numeric time.
    occasion_numeric : bool
        If True, treat occasion as numeric continuous.  If False, treat as
        categorical (default).
    random_slope : str or None
        If provided, adds a random slope for this column (e.g. occasion).
    independence_status : str
    treat_occasion_as_categorical : bool
        Whether to use C(occasion) formula syntax.
    treatment : str or None
        Optional treatment column for treatment × time designs.
    status_column : str or None
        Column with synthesis status for exclusion.
    reml : bool
        Use REML (default) or ML.
    confidence_level : float
        Confidence level for fixed-effect CIs.
    aggregation : str
        "none", "mean", or "median" for technical replicates.  Default "none"
        blocks LMM fitting when technical replicates exist.

    Returns
    -------
    dict
        Mixed-model results with repeated-measure provenance.
    """
    # --- Technical replicate detection and blocking ---
    work = df[[experimental_unit, occasion, response]].dropna().copy()
    unit_occ_counts = work.groupby([experimental_unit, occasion]).size()
    has_tech_reps = (unit_occ_counts > 1).any()
    n_units = work[experimental_unit].nunique()
    n_occasions = work[occasion].nunique()
    raw_n = len(df)
    tech_n = (
        int(unit_occ_counts[unit_occ_counts > 1].sum() - len(unit_occ_counts[unit_occ_counts > 1]))
        if has_tech_reps else 0
    )

    agg_meta: dict[str, Any] | None = None
    analysis_row_count = raw_n
    if has_tech_reps and aggregation == AGGREGATION_NONE:
        return {
            "fit_status": "blocked",
            "error": ISSUE_TECH_REPLICATE_POLICY_LMM,
            "hint": (
                "Technical replicates detected in repeated LMM. "
                "A (1|unit) random intercept does NOT automatically model "
                "technical-replicate nesting within (unit × occasion). "
                "Specify aggregation='mean' or 'median' to aggregate within "
                "each (unit, occasion) cell before fitting. "
                "Measurement-level hierarchical modeling of technical "
                "replicates is deferred to a later version."
            ),
            "raw_measurement_count": raw_n,
            "technical_measurement_count": tech_n,
            "experimental_unit_count": n_units,
            "repeated_occasion_count": n_occasions,
            "analysis_context": {
                "repeated_measures": True,
                "occasion_variable": occasion,
            },
        }

    if has_tech_reps:
        work, agg_meta = _aggregate_technical_replicates(
            work, experimental_unit, occasion, response, aggregation
        )
        analysis_row_count = len(work)

    # If aggregation was applied, use the aggregated dataframe
    if has_tech_reps:
        df = df.copy()
        # Merge aggregated response back, preserving other columns
        df = work.merge(
            df[[c for c in df.columns if c != response]].drop_duplicates(),
            on=[experimental_unit, occasion],
            how="left",
        )
        # Actually, simpler: just use the aggregated work and merge any extra columns
        keep_cols = [experimental_unit, occasion, response]
        extra_cols = [c for c in df.columns if c not in keep_cols]
        if extra_cols:
            unit_info = df[[experimental_unit] + [c for c in extra_cols if c in df.columns]].drop_duplicates(subset=experimental_unit)
            work = work.merge(unit_info, on=experimental_unit, how="left")
        df = work

    # Build formula terms
    if fixed_effects is None:
        if occasion_numeric:
            fixed_effects = [occasion]
        else:
            fixed_effects = [f"C({occasion})"]

    # For treatment × time designs, include interaction
    if treatment is not None and treatment in df.columns:
        if occasion_numeric:
            fixed_effects = [treatment, occasion, f"{treatment}:{occasion}"]
        else:
            fixed_effects = [
                f"C({treatment})", f"C({occasion})",
                f"C({treatment}):C({occasion})"
            ]

    # Random effects: always random intercept per unit
    random_effects = ["1"]
    if random_slope is not None:
        random_effects.append(random_slope)

    # Validate independence
    if independence_status == "needs_confirmation":
        return {
            "fit_status": "blocked",
            "error": ISSUE_NEEDS_INDEPENDENCE,
            "hint": "Experimental-unit independence must be confirmed before fitting.",
            "analysis_context": {
                "repeated_measures": True,
                "occasion_variable": occasion,
            },
        }

    # Validate spec first
    validation = validate_mixed_model_spec(
        df,
        response=response,
        fixed_effects=fixed_effects,
        random_effects=random_effects,
        grouping=experimental_unit,
        independence_status=independence_status,
        random_slope=random_slope,
        status_column=status_column,
    )

    # Check validation gates
    if validation.get("issues"):
        blocking = [
            i for i in validation["issues"]
            if isinstance(i, dict) and i.get("severity") == "blocking"
        ]
        if blocking:
            return {
                "fit_status": "blocked",
                "validation": validation,
                "raw_measurement_count": raw_n,
                "technical_measurement_count": tech_n,
                "experimental_unit_count": n_units,
                "repeated_occasion_count": n_occasions,
                "analysis_context": {
                    "repeated_measures": True,
                    "occasion_variable": occasion,
                },
            }

    # Fit via existing mixed.py
    fit_result = fit_mixed_model(
        df,
        response=response,
        fixed_effects=fixed_effects,
        random_effects=random_effects,
        grouping=experimental_unit,
        reml=reml,
        independence_status=independence_status,
        random_slope=random_slope,
        status_column=status_column,
        confidence_level=confidence_level,
    )

    # Attach repeated-measures provenance
    fit_result["analysis_context"] = {
        "repeated_measures": True,
        "occasion_variable": occasion,
        "occasion_numeric": occasion_numeric,
        "experimental_unit": experimental_unit,
    }
    fit_result["raw_measurement_count"] = raw_n
    fit_result["technical_measurement_count"] = tech_n
    fit_result["experimental_unit_count"] = n_units
    fit_result["repeated_occasion_count"] = n_occasions
    fit_result["analysis_row_count_after_aggregation"] = analysis_row_count
    if agg_meta is not None:
        fit_result["aggregation"] = agg_meta

    return fit_result


# ===================================================================
# Decision engine — recommend_repeated_method()
# ===================================================================

def recommend_repeated_method(
    df: pd.DataFrame,
    *,
    experimental_unit: str = "experimental_unit_id",
    occasion: str,
    response: str,
    treatment: str | None = None,
    independence_status: str = "assumed",
    time_is_numeric: bool | None = None,
    occasion_representation: str = REPRESENTATION_UNSPECIFIED,
) -> dict[str, Any]:
    """Deterministic repeated-measures method recommendation.

    Analyses the experimental structure and returns a structured
    recommendation with reasoning codes — NOT natural-language advice.

    Python NEVER auto-decides the scientific representation of time
    from the pandas dtype.  The caller must explicitly specify
    ``occasion_representation``.

    Parameters
    ----------
    df : pd.DataFrame
        Observation-level data.
    experimental_unit : str
    occasion : str
    response : str
    treatment : str or None
        Treatment/group column for treatment × time designs.
    independence_status : str
    time_is_numeric : bool or None
        Deprecated.  Use occasion_representation instead.
    occasion_representation : str
        One of "categorical", "continuous", "unspecified" (default).
        "categorical" — occasion labels are discrete conditions;
            irregular spacing does NOT affect method selection.
        "continuous" — occasion values are numeric scientific
            quantities; irregular spacing matters for method choice.
        "unspecified" — triggers a confirmation request before
            method selection proceeds.

    Returns
    -------
    dict
        Structured decision output with reasoning codes.
    """
    # Resolve occasion representation
    # Backward compat: time_is_numeric=True maps to "continuous"
    if occasion_representation == REPRESENTATION_UNSPECIFIED and time_is_numeric is True:
        occasion_representation = REPRESENTATION_CONTINUOUS

    # Step 1 — structure inspection
    structure = inspect_repeated_structure(
        df,
        experimental_unit=experimental_unit,
        occasion=occasion,
        response=response,
        treatment=treatment,
        independence_status=independence_status,
    )

    if "error" in structure:
        return {
            "error": structure["error"],
            "status": "inspection_failed",
            "details": structure,
        }

    # Extract key features
    n_occasions = structure["repeated_occasion_count"]
    n_complete = structure["complete_units"]
    n_incomplete = structure["incomplete_units"]
    n_units = structure["experimental_unit_count"]
    has_tech_reps = structure["has_technical_replicates"]
    balanced = structure["balanced"]
    time_numeric = structure["time_is_numeric"]  # storage type only — not a scientific decision
    equally_spaced = structure.get("equally_spaced")
    has_treatment = (
        treatment is not None
        and structure.get("treatment_info") is not None
        and structure["treatment_info"].get("has_multiple_levels", False)
    )
    occasion_storage_type = structure.get("occasion_storage_type", "unknown")

    # --- Build candidate lists ---
    candidate_methods: list[dict[str, Any]] = []
    blocked_methods: list[dict[str, Any]] = []
    warnings_list: list[str] = []
    reasoning_codes: list[str] = []

    # --- Rule RMD7: Independence ---
    if independence_status == "needs_confirmation":
        blocked_methods.append({
            "method": "all_inferential",
            "reason_code": REASON_NEEDS_INDEPENDENCE,
            "detail": "Experimental-unit independence must be confirmed before any inferential analysis.",
        })
        return {
            "structure_summary": {
                "n_units": n_units,
                "n_occasions": n_occasions,
                "n_complete": n_complete,
                "n_incomplete": n_incomplete,
                "has_technical_replicates": has_tech_reps,
                "balanced": balanced,
                "occasion_storage_type": occasion_storage_type,
                "occasion_representation": occasion_representation,
                "equally_spaced": equally_spaced,
            },
            "candidate_methods": [],
            "preferred_method": None,
            "blocked_methods": blocked_methods,
            "reasoning_codes": [REASON_NEEDS_INDEPENDENCE],
            "assumptions_to_confirm": [
                "Independence of experimental units must be verified before analysis.",
            ],
            "warnings": [],
            "issues": [],
            "independence_status": independence_status,
        }

    # --- Rule RMD6: Technical replicates unresolved ---
    tech_reps_block_classical = has_tech_reps
    if tech_reps_block_classical:
        # Classical methods need aggregation; LMM can model measurement level
        reasoning_codes.append(REASON_TECH_REPL_UNRESOLVED)

    # --- Exact 2 occasions ---
    if n_occasions == 2:
        # Rule RMD1
        reasoning_codes.append(REASON_TWO_OCCASIONS)

        if n_complete < 2:
            warnings_list.append(
                f"Only {n_complete} complete pair(s) — paired analysis cannot proceed."
            )
        else:
            candidate_methods.append({
                "method": METHOD_PAIRED,
                "subtypes": [PAIRED_T, WILCOXON],
                "preference": "primary",
                "reason_code": REASON_TWO_OCCASIONS,
                "detail": (
                    f"Exactly 2 repeated occasions with {n_complete} complete pairs. "
                    "Paired t-test is preferred for approximately symmetric differences; "
                    "Wilcoxon signed-rank for robustness concerns."
                ),
                "n_pairs": n_complete,
                "blocked_by_tech_reps": tech_reps_block_classical,
                "tech_reps_note": (
                    "Requires aggregation (mean/median) before paired analysis."
                    if tech_reps_block_classical else None
                ),
            })

        if n_incomplete > 0:
            warnings_list.append(
                f"{n_incomplete} unit(s) have missing occasions. "
                "Paired analysis will use complete cases only."
            )
            candidate_methods.append({
                "method": METHOD_LMM,
                "preference": "alternative_for_missing",
                "reason_code": REASON_MISSING_OCCASIONS,
                "detail": (
                    f"LMM can use all {n_units} units "
                    f"despite {n_incomplete} incomplete unit(s)."
                ),
                "blocked_by_tech_reps": False,
            })

    # --- >=3 occasions ---
    elif n_occasions >= 3:
        reasoning_codes.append(REASON_THREE_PLUS_OCCASIONS)

        # Rule RMD4: Irregular time — only matters for continuous representation.
        # Categorical time with irregular spacing (e.g., Day 0, 1, 7, 30 as
        # discrete labels) does NOT block RM-ANOVA.
        if occasion_representation == REPRESENTATION_CONTINUOUS and equally_spaced is False and n_occasions >= 3:
            reasoning_codes.append(REASON_IRREGULAR_TIME)
            warnings_list.append(
                f"Irregular time spacing detected with continuous representation "
                f"({n_occasions} occasions). LMM is preferred for irregularly "
                f"spaced continuous time."
            )

        # Rule RMD5: treatment × time
        if has_treatment:
            reasoning_codes.append(REASON_TREATMENT_TIME)
            warnings_list.append(
                "Per-timepoint separate t-tests are NOT recommended as primary analysis. "
                "Use treatment × time interaction model with appropriate multiplicity correction."
            )

        # Rule RMD3: Missing occasions
        if n_incomplete > 0:
            reasoning_codes.append(REASON_MISSING_OCCASIONS)
            warnings_list.append(
                f"{n_incomplete} unit(s) have missing occasions. "
                "Classical RM-ANOVA/Friedman will exclude these."
            )

        # Classical RM-ANOVA candidate
        if n_complete >= 3 and balanced and not has_tech_reps:
            candidate_methods.append({
                "method": METHOD_RM_ANOVA,
                "preference": "primary_if_sphericity_holds",
                "reason_code": REASON_THREE_PLUS_OCCASIONS,
                "detail": (
                    f"Balanced complete design with {n_complete} units × "
                    f"{n_occasions} occasions. Requires sphericity assumption; "
                    f"if violated, use Greenhouse-Geisser correction or switch to LMM."
                ),
                "n_complete_units": n_complete,
                "n_occasions": n_occasions,
                "blocked_by_tech_reps": tech_reps_block_classical,
            })
        elif n_complete >= 3 and has_tech_reps:
            candidate_methods.append({
                "method": METHOD_RM_ANOVA,
                "preference": "requires_aggregation",
                "reason_code": REASON_TECH_REPL_UNRESOLVED,
                "detail": (
                    f"RM-ANOVA candidate but technical replicates detected. "
                    f"Aggregate to mean/median per (unit, occasion) first."
                ),
                "n_complete_units": n_complete,
                "n_occasions": n_occasions,
                "blocked_by_tech_reps": True,
            })

        # Friedman candidate
        if n_complete >= 3 and not has_tech_reps:
            candidate_methods.append({
                "method": METHOD_FRIEDMAN,
                "preference": "non_parametric_alternative",
                "reason_code": REASON_THREE_PLUS_OCCASIONS,
                "detail": (
                    f"Non-parametric alternative for {n_complete} complete blocks × "
                    f"{n_occasions} conditions. Uses rank-based inference."
                ),
                "n_complete_units": n_complete,
                "n_occasions": n_occasions,
                "blocked_by_tech_reps": tech_reps_block_classical,
            })
        elif n_complete >= 3 and has_tech_reps:
            candidate_methods.append({
                "method": METHOD_FRIEDMAN,
                "preference": "requires_aggregation",
                "reason_code": REASON_TECH_REPL_UNRESOLVED,
                "detail": (
                    f"Friedman candidate but technical replicates detected. "
                    f"Aggregate to mean/median per (unit, occasion) first."
                ),
                "n_complete_units": n_complete,
                "n_occasions": n_occasions,
                "blocked_by_tech_reps": True,
            })

        # LMM candidate (always a candidate for >=3 occasions)
        lmm_pref = "primary_if_lmm_features"
        if n_incomplete > 0:
            lmm_pref = "primary"
        if occasion_representation == REPRESENTATION_CONTINUOUS and equally_spaced is False:
            lmm_pref = "primary"
        if has_treatment:
            lmm_pref = "primary"

        candidate_methods.append({
            "method": METHOD_LMM,
            "preference": lmm_pref,
            "reason_codes": [
                code for code in [
                    REASON_MISSING_OCCASIONS if n_incomplete > 0 else None,
                    REASON_IRREGULAR_TIME if (occasion_representation == REPRESENTATION_CONTINUOUS and equally_spaced is False) else None,
                    REASON_TREATMENT_TIME if has_treatment else None,
                ] if code is not None
            ] or [REASON_THREE_PLUS_OCCASIONS],
            "detail": (
                "Linear mixed-effects model: flexible for unbalanced designs, "
                "irregular time, missing data (under MAR), and treatment × time "
                "interactions. Handles measurement-level data without aggregation."
            ),
            "blocked_by_tech_reps": False,
        })

    # --- Classical methods blocked by tech reps ---
    if tech_reps_block_classical:
        blocked_methods.append({
            "method": "classical_paired_rm_friedman",
            "reason_code": REASON_TECH_REPL_UNRESOLVED,
            "detail": (
                "Classical paired/RM-ANOVA/Friedman methods require one value per "
                "(unit, occasion). Specify aggregation='mean' or 'median' to resolve."
            ),
        })

    # --- Determine preferred method ---
    # Preference priority: "primary" > "primary_if_sphericity_holds" >
    # "primary_if_lmm_features" > others.
    # This ensures that LMM (preference="primary") is preferred over
    # RM-ANOVA (preference="primary_if_sphericity_holds") when continuous
    # irregular time, missing data, or treatment×time favor LMM.
    preferred_method = None
    for preference in ("primary", "primary_if_sphericity_holds",
                       "primary_if_lmm_features"):
        for cm in candidate_methods:
            if cm.get("preference") == preference:
                preferred_method = cm["method"]
                break
        if preferred_method is not None:
            break
    if preferred_method is None and candidate_methods:
        preferred_method = candidate_methods[0]["method"]

    # --- Assumptions to confirm ---
    assumptions: list[str] = []
    if METHOD_PAIRED in [cm["method"] for cm in candidate_methods]:
        assumptions.append(
            "Paired t-test: within-unit differences should be approximately "
            "normally distributed (not each occasion separately)."
        )
        assumptions.append(
            "Wilcoxon: differences should be symmetrically distributed "
            "(or at minimum, sign of differences is meaningful)."
        )
    if METHOD_RM_ANOVA in [cm["method"] for cm in candidate_methods]:
        assumptions.append("RM-ANOVA: sphericity assumption should be checked.")
    if METHOD_FRIEDMAN in [cm["method"] for cm in candidate_methods]:
        assumptions.append("Friedman: assumes complete block structure.")
    if METHOD_LMM in [cm["method"] for cm in candidate_methods]:
        assumptions.append("LMM: assumes residuals are approximately normal.")
        assumptions.append("LMM: random effects are assumed normally distributed.")

    # --- Representation confirmation ---
    issues: list[dict[str, Any]] = []
    if occasion_representation == REPRESENTATION_UNSPECIFIED:
        issues.append({
            "code": ISSUE_TIME_REPRESENTATION_CONFIRMATION,
            "severity": "blocking",
            "detail": (
                "Occasion representation must be specified: "
                "'categorical' (discrete labels) or 'continuous' (numeric scientific quantity). "
                "Python never auto-decides scientific representation from dtype. "
                "Set occasion_representation='categorical' or 'continuous'."
            ),
        })

    return {
        "structure_summary": {
            "n_units": n_units,
            "n_occasions": n_occasions,
            "n_complete": n_complete,
            "n_incomplete": n_incomplete,
            "has_technical_replicates": has_tech_reps,
            "balanced": balanced,
            "occasion_storage_type": occasion_storage_type,
            "occasion_representation": occasion_representation,
            "equally_spaced": equally_spaced,
            "has_treatment": has_treatment,
        },
        "candidate_methods": candidate_methods,
        "preferred_method": preferred_method,
        "blocked_methods": blocked_methods,
        "reasoning_codes": reasoning_codes,
        "assumptions_to_confirm": assumptions,
        "warnings": warnings_list,
        "issues": issues,
        "independence_status": independence_status,
    }
