"""Batch and confounding diagnostics for v0.2 Phase 2.1.

Detects structural confounding between a factor of interest (e.g., treatment)
and nuisance variables (e.g., batch, operator, instrument, reagent lot).

Key design principles
---------------------
1. Diagnostics operate on EXPERIMENTAL UNITS, not technical measurements.
   Two synthesis batches with 10 technical measurements each still count as
   2 experimental units in every cross-tabulation.

2. Diagnostic deduplication must NEVER be reused blindly for mixed-model
   fitting.  Mixed models require observation-level data with
   experimental-unit grouping preserved.  The diagnostic experimental-unit
   table and the model observation table serve different purposes.

3. This module is diagnostic only — it identifies structural design
   problems.  It does NOT fit models, apply corrections, or estimate
   batch effects.

experimental_unit_count semantics
---------------------------------
``experimental_unit_count`` = number of independent experimental units /
clusters.  It is used for:

* independent-cluster counting;
* random-effect grouping support assessment;
* design coverage analysis;
* inference-stability warnings.

It must NOT be equated to "effective sample size for fixed effects" in
mixed models.  Mixed-effects fixed-effect precision depends on the full
observation structure and covariance model, not just the cluster count.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Constants — confounding classifications
# ---------------------------------------------------------------------------

NO_APPARENT_CONFOUNDING = "NO_APPARENT_TREATMENT_BATCH_CONFOUNDING"
COMPLETE_CONFOUNDING = "COMPLETE_TREATMENT_BATCH_CONFOUNDING"
PARTIAL_CONFOUNDING = "PARTIAL_TREATMENT_BATCH_CONFOUNDING"
SINGLE_BATCH_DESIGN = "SINGLE_BATCH_DESIGN"
SINGLE_FACTOR_LEVEL_DESIGN = "SINGLE_FACTOR_LEVEL_DESIGN"

CONFOUNDING_CLASSIFICATIONS = frozenset({
    NO_APPARENT_CONFOUNDING,
    COMPLETE_CONFOUNDING,
    PARTIAL_CONFOUNDING,
    SINGLE_BATCH_DESIGN,
    SINGLE_FACTOR_LEVEL_DESIGN,
})

# ---------------------------------------------------------------------------
# Column-name heuristics
# ---------------------------------------------------------------------------

_TREATMENT_CANDIDATES = [
    "treatment", "condition", "group", "arm", "protocol",
]
_BATCH_CANDIDATES = [
    "batch", "batch_id", "lot", "reagent_lot", "processing_batch",
    "date", "run", "plate", "reactor",
    # Batch/block-like metadata.  A column named "synthesis_batch" is a
    # container, NOT an automatic experimental unit — a name containing
    # "synthesis" must never force the unit definition.
    "synthesis_batch", "experimental_batch", "block", "block_id",
]
_SYNTHESIS_CANDIDATES = [
    "synthesis_id", "synthesis", "synth_id", "batch_id",
]
_OPERATOR_CANDIDATES = ["operator", "experimenter", "technician"]
_INSTRUMENT_CANDIDATES = ["instrument", "device", "machine", "instrument_id"]
_OBSERVATION_LEVEL_CANDIDATES = [
    "time_point", "time", "day", "hour", "cycle", "measurement_id",
    "measurement", "meas_id", "run_id",
    # Time/occasion-like names allowed to vary within an experimental unit
    "storage_day", "storage_time", "elapsed_day", "elapsed_time",
]


def _guess_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    col_lower_map = {str(c).lower().replace(" ", "_"): str(c) for c in df.columns}
    for cand in candidates:
        if cand in col_lower_map:
            return col_lower_map[cand]
    return None


# ===================================================================
# Public API
# ===================================================================


def _unit_incompatibility_issue() -> dict[str, Any]:
    """Blocking issue for a proposed experimental unit that is
    incompatible with the factor/nuisance assignment."""
    return {
        "code": "EXPERIMENTAL_UNIT_INCOMPATIBLE_WITH_ASSIGNMENT",
        "severity": "blocking",
        "message": (
            "The proposed experimental unit is incompatible with the "
            "factor/nuisance assignment. The unit may be too coarse. "
            "Resolve the scientific experimental unit before "
            "interpreting confounding."
        ),
    }


def _nested_factor_nuisance_diagnostic(
    df: pd.DataFrame,
    factor_col: str | None,
    nested_col: str | None,
    factor_name: str,
    nested_label: str,
    synth_col: str | None,
    eu_col: str | None,
    obs_level_cols: list[str],
    ind_status: str,
    ind_source: str,
) -> dict[str, Any]:
    """Run a nested factor-vs-nuisance diagnostic WITH its own
    unit-level consistency gate (e.g. treatment × operator,
    treatment × instrument).

    The nested diagnostic must never block a valid primary diagnostic:
    when factor + nested column are inconsistent within the declared
    experimental unit, only this nested report becomes non-evaluable
    (no deduplication, no cross-tab, null classification).
    """
    nested_issues, nested_valid = _validate_unit_consistency(
        df, factor_col, nested_col, synth_col, eu_col,
        obs_level_cols, factor_name, nested_label,
    )
    if not nested_valid:
        return _build_blocked_report(
            df, factor_name, nested_label, ind_status, ind_source,
            nested_issues + [_unit_incompatibility_issue()], nested_issues,
        )
    nested_eu = _build_experimental_unit_table(df, synth_col, eu_col)
    nested_report = _check_factor_nuisance(
        nested_eu, factor_col, nested_col, factor_name, nested_label,
    )
    nested_report["independence_status"] = ind_status
    nested_report["independence_status_source"] = ind_source
    nested_report["observation_count"] = len(df)
    return nested_report


def _build_blocked_report(
    df: pd.DataFrame,
    factor_name: str,
    nuisance_name: str,
    ind_status: str,
    ind_source: str,
    all_issues: list[dict[str, Any]],
    consistency_issues: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the report returned when unit-level consistency blocks diagnostics.

    The proposed experimental unit is incompatible with the factor/nuisance
    assignment.  No representative-row deduplication, no cross-tab, and no
    confounding classification are produced: every diagnostic that depends
    on the invalid unit definition is left null so the Agent cannot read a
    fabricated design verdict.
    """
    return {
        "experimental_unit_count": None,
        "observation_count": len(df),
        "factor": factor_name,
        "nuisance_variable": nuisance_name,
        "factor_levels": None,
        "nuisance_levels": None,
        "cross_tab": None,
        "empty_cells": None,
        "empty_cell_count": None,
        "coverage": None,
        "balance_summary": None,
        "confounding_classification": None,
        "identifiability": {"treatment_effect_identifiable": None},
        "diagnostic_evaluable": False,
        "experimental_unit_consistency": {
            "valid": False,
            "issues": consistency_issues,
        },
        "issues": all_issues,
        "independence_status": ind_status,
        "independence_status_source": ind_source,
    }


def check_batch_confounding(
    df: pd.DataFrame,
    *,
    treatment_column: str | None = None,
    batch_column: str | None = None,
    synthesis_column: str | None = None,
    experimental_unit_column: str | None = None,
    operator_column: str | None = None,
    instrument_column: str | None = None,
    # Generic factor-vs-nuisance overrides
    factor: str | None = None,
    factor_column: str | None = None,
    nuisance: str | None = None,
    nuisance_column: str | None = None,
    # Phase 2.1 — independence propagation and observation-level awareness
    independence_status: str | None = None,
    observation_level_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Diagnose treatment × batch confounding in an experimental design.

    This is the primary public entry point.  For operator or instrument
    diagnostics use ``check_factor_nuisance_confounding`` directly.

    Parameters
    ----------
    df : pd.DataFrame
        Tabular experimental data — the full observation table, including
        technical replicates and repeated measures.
    treatment_column : str, optional
        Column identifying treatment / condition assignment.
    batch_column : str, optional
        Column identifying batch / processing-run / reagent-lot.
    synthesis_column : str, optional
        Column identifying the independent synthesis unit.  Rows sharing
        the same synthesis_id are deduplicated to one experimental unit
        for diagnostic cross-tabulation.
    experimental_unit_column : str, optional
        Explicit column whose unique values define experimental units.
        Takes precedence over ``synthesis_column`` when both are provided.
    operator_column : str, optional
        Column identifying the operator.  When provided, also runs
        treatment × operator diagnostics.
    instrument_column : str, optional
        Column identifying the instrument.  When provided, also runs
        treatment × instrument diagnostics.
    factor / factor_column : str, optional
        Generic name/column for the factor of interest.  When both
        ``treatment_column`` and ``factor_column`` are given,
        ``factor_column`` wins.
    nuisance / nuisance_column : str, optional
        Generic name/column for the nuisance variable.  When both
        ``batch_column`` and ``nuisance_column`` are given,
        ``nuisance_column`` wins.
    independence_status : str, optional
        Scientific independence status propagated from hierarchy module
        or explicit input.  One of ``"confirmed"``, ``"assumed"``,
        ``"needs_confirmation"``.  When not provided, defaults to
        ``"assumed"`` with source ``"inferred_default"``.
    observation_level_columns : list[str], optional
        Columns that are allowed to vary within an experimental unit
        (e.g. ``time_point``, ``cycle``, ``measurement_id``).  These are
        NOT checked for unit-level consistency.  Auto-detected from
        column-name heuristics when not provided.

    Returns
    -------
    dict
        Structured diagnostic report with keys:
        ``experimental_unit_count``, ``observation_count``,
        ``factor``, ``nuisance_variable``,
        ``factor_levels``, ``nuisance_levels``, ``cross_tab``,
        ``empty_cells``, ``coverage``, ``balance_summary``,
        ``confounding_classification``, ``identifiability``,
        ``issues``, ``independence_status``,
        ``independence_status_source``,
        ``experimental_unit_consistency``.

        Note: ``experimental_unit_count`` is the number of independent
        clusters, NOT the effective sample size for fixed effects in a
        mixed model.
    """
    # Resolve primary factor/nuisance
    factor_name = factor or "treatment"
    nuisance_name = nuisance or "batch"

    factor_col = factor_column or treatment_column or _guess_column(df, _TREATMENT_CANDIDATES)
    nuisance_col = nuisance_column or batch_column or _guess_column(df, _BATCH_CANDIDATES)
    synth_col = synthesis_column or _guess_column(df, _SYNTHESIS_CANDIDATES)
    eu_col = experimental_unit_column

    # Resolve independence status
    ind_status, ind_source = _resolve_independence_status(independence_status)

    # Resolve observation-level columns (allowed to vary within unit)
    obs_level_cols = _resolve_observation_level_columns(df, observation_level_columns)

    # --- Step 1: Validate unit-level consistency before deduplication ---
    consistency_issues, consistency_valid = _validate_unit_consistency(
        df, factor_col, nuisance_col, synth_col, eu_col,
        obs_level_cols, factor_name, nuisance_name,
    )

    # --- Step 1b: Blocking consistency issues STOP diagnostics ---
    # A proposed experimental unit inside which the factor/nuisance
    # assignment varies is scientifically invalid for cross-tabulation.
    # Deduplicating to a representative row would fabricate a design that
    # does not exist — the outcome would depend on row order.
    if not consistency_valid:
        return _build_blocked_report(
            df, factor_name, nuisance_name, ind_status, ind_source,
            consistency_issues + [_unit_incompatibility_issue()], consistency_issues,
        )

    # --- Step 2: Build diagnostic experimental-unit table ---
    eu_df = _build_experimental_unit_table(df, synth_col, eu_col)

    # --- Step 3: Core factor-vs-nuisance diagnostics ---
    report = _check_factor_nuisance(
        eu_df, factor_col, nuisance_col, factor_name, nuisance_name,
    )

    # --- Step 4: Attach consistency, independence, and observation info ---
    report["experimental_unit_consistency"] = {
        "valid": consistency_valid,
        "issues": consistency_issues,
    }
    report["independence_status"] = ind_status
    report["independence_status_source"] = ind_source
    report["observation_count"] = len(df)

    # Merge consistency issues into main issue list
    all_issues = consistency_issues + report.get("issues", [])
    report["issues"] = all_issues

    # --- Operator diagnostics (own unit-level consistency gate) ---
    # An invalid operator diagnostic must NOT block a valid primary
    # treatment × batch diagnostic — only the nested report is affected.
    op_col = operator_column or _guess_column(df, _OPERATOR_CANDIDATES)
    if op_col and op_col in df.columns and op_col != factor_col and op_col != nuisance_col:
        report["operator_diagnostics"] = _nested_factor_nuisance_diagnostic(
            df, factor_col, op_col, factor_name, "operator",
            synth_col, eu_col, obs_level_cols, ind_status, ind_source,
        )

    # --- Instrument diagnostics (own unit-level consistency gate) ---
    inst_col = instrument_column or _guess_column(df, _INSTRUMENT_CANDIDATES)
    if inst_col and inst_col in df.columns and inst_col != factor_col and inst_col != nuisance_col:
        report["instrument_diagnostics"] = _nested_factor_nuisance_diagnostic(
            df, factor_col, inst_col, factor_name, "instrument",
            synth_col, eu_col, obs_level_cols, ind_status, ind_source,
        )

    return report


def check_factor_nuisance_confounding(
    df: pd.DataFrame,
    *,
    factor_column: str,
    nuisance_column: str,
    factor_label: str = "factor",
    nuisance_label: str = "nuisance",
) -> dict[str, Any]:
    """Generic factor-vs-nuisance confounding diagnostics.

    Use this directly for non-standard pairs (e.g. temperature × reagent_lot).
    """
    return _check_factor_nuisance(
        df, factor_column, nuisance_column, factor_label, nuisance_label,
    )


# ===================================================================
# Independence status resolution
# ===================================================================


def _resolve_independence_status(
    explicit: str | None,
) -> tuple[str, str]:
    """Resolve independence_status and its source.

    Returns (status, source).
    source is one of: "explicit", "inferred_default".
    The caller (batch-check) does not override hierarchy's needs_confirmation.
    """
    if explicit is not None:
        valid = {"confirmed", "assumed", "needs_confirmation"}
        if explicit in valid:
            return explicit, "explicit"
    return "assumed", "inferred_default"


def _resolve_observation_level_columns(
    df: pd.DataFrame,
    explicit: list[str] | None,
) -> list[str]:
    """Determine which columns are observation-level (allowed to vary within unit)."""
    if explicit is not None:
        return [c for c in explicit if c in df.columns]
    # Auto-detect from heuristics
    return [
        c for c in df.columns
        if str(c).lower().replace(" ", "_") in _OBSERVATION_LEVEL_CANDIDATES
    ]


# ===================================================================
# Unit-level consistency validation
# ===================================================================


def _validate_unit_consistency(
    df: pd.DataFrame,
    factor_col: str | None,
    nuisance_col: str | None,
    synthesis_col: str | None,
    eu_col: str | None,
    obs_level_cols: list[str],
    factor_label: str,
    nuisance_label: str,
) -> tuple[list[dict[str, Any]], bool]:
    """Validate that unit-level variables are consistent within each unit.

    Factor and nuisance are treated as unit-level assignments by default.
    If they vary within an experimental unit (and are not marked as
    observation-level), that is a blocking data error.

    Returns (issues, valid).
    """
    issues: list[dict[str, Any]] = []

    if df.empty:
        return issues, True

    # Determine the grouping column
    group_col: str | None = None
    if eu_col and eu_col in df.columns:
        group_col = eu_col
    elif synthesis_col and synthesis_col in df.columns:
        group_col = synthesis_col

    if group_col is None:
        # No grouping column — cannot validate consistency
        return issues, True

    # --- Check factor consistency ---
    # Only check if factor_col exists and is NOT observation-level
    if factor_col and factor_col in df.columns and factor_col not in obs_level_cols:
        _, inconsistent = _find_inconsistent_groups(df, group_col, factor_col)
        if inconsistent:
            n_bad = len(inconsistent)
            example = list(inconsistent)[:5]
            issues.append({
                "code": "INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT",
                "severity": "blocking",
                "message": (
                    f"{factor_label} column '{factor_col}' has multiple "
                    f"different values within the same experimental unit "
                    f"for {n_bad} unit(s): {example}. "
                    f"{factor_label} is a unit-level assignment and must be "
                    f"consistent within each {group_col}. "
                    f"If {factor_label} legitimately varies within units, "
                    f"declare it as an observation-level column."
                ),
                "affected_unit_count": n_bad,
                "affected_units": sorted(example)[:10],
            })

    # --- Check nuisance consistency ---
    if nuisance_col and nuisance_col in df.columns and nuisance_col not in obs_level_cols:
        _, inconsistent = _find_inconsistent_groups(df, group_col, nuisance_col)
        if inconsistent:
            n_bad = len(inconsistent)
            example = list(inconsistent)[:5]
            issues.append({
                "code": "INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT",
                "severity": "blocking",
                "message": (
                    f"{nuisance_label} column '{nuisance_col}' has multiple "
                    f"different values within the same experimental unit "
                    f"for {n_bad} unit(s): {example}. "
                    f"{nuisance_label} is a unit-level nuisance variable and "
                    f"must be consistent within each {group_col}. "
                    f"If {nuisance_label} legitimately varies within units, "
                    f"declare it as an observation-level column."
                ),
                "affected_unit_count": n_bad,
                "affected_units": sorted(example)[:10],
            })

    valid = not any(i["severity"] == "blocking" for i in issues)
    return issues, valid


def _find_inconsistent_groups(
    df: pd.DataFrame,
    group_col: str,
    check_col: str,
) -> tuple[set[str], set[str]]:
    """Find groups where check_col has multiple distinct non-null values.

    Returns (consistent_group_ids, inconsistent_group_ids).
    """
    # A column is trivially consistent with itself: when the user declares
    # the same column as batch AND synthesis (batch == synthesis is a
    # legitimate design), building df[[group_col, check_col]] would create
    # duplicate column names and crash the groupby.
    if group_col == check_col:
        return {str(v) for v in df[group_col].dropna().unique()}, set()

    # Drop rows where check_col is null — missing values are handled separately
    valid = df[[group_col, check_col]].dropna(subset=[check_col])
    if valid.empty:
        return set(), set()

    grouped = valid.groupby(group_col)[check_col].nunique()
    consistent = set(grouped[grouped <= 1].index)
    inconsistent = set(grouped[grouped > 1].index)
    return consistent, inconsistent


# ===================================================================
# Table builders — diagnostic vs model observation
# ===================================================================


def _build_experimental_unit_table(
    df: pd.DataFrame,
    synthesis_col: str | None,
    eu_col: str | None,
) -> pd.DataFrame:
    """Build the DIAGNOSTIC experimental-unit table.

    One experimental unit = one row.  Technical / repeated measurements
    sharing the same experimental-unit identifier are collapsed to a
    single representative row.

    **This table is for diagnostic purposes only** (cross-tabulation,
    confounding detection, coverage analysis).  It must NOT be used as
    the default fitting dataset for mixed-effects models.

    For model fitting, use the full observation table with
    experimental_unit_id preserved as a grouping variable.
    """
    if df.empty:
        return df

    if eu_col and eu_col in df.columns:
        eu_df = df.drop_duplicates(subset=[eu_col]).copy()
        return eu_df

    if synthesis_col and synthesis_col in df.columns:
        eu_df = df.drop_duplicates(subset=[synthesis_col]).copy()
        return eu_df

    # No deduplication key — each row is treated as one experimental unit
    return df.copy()


def experimental_unit_column_issue(
    df: pd.DataFrame,
    experimental_unit_column: str | None,
) -> dict[str, Any] | None:
    """Blocking issue when an EXPLICITLY declared experimental-unit column
    is missing from the data; None when present (or not declared).

    An explicitly declared experimental unit must exist.  It is never
    silently replaced by a synthesis column or row pseudo-units.
    """
    if experimental_unit_column is None or experimental_unit_column in df.columns:
        return None
    return {
        "code": "EXPERIMENTAL_UNIT_COLUMN_NOT_FOUND",
        "severity": "blocking",
        "message": (
            f"Explicit experimental-unit column '{experimental_unit_column}' "
            f"not found in data. Available columns: {list(df.columns)}. "
            f"An explicitly declared experimental unit must exist — no "
            f"fallback to synthesis or row pseudo-units is applied."
        ),
        "declared_column": experimental_unit_column,
    }


def build_model_observation_table(
    df: pd.DataFrame,
    *,
    synthesis_column: str | None = None,
    experimental_unit_column: str | None = None,
) -> pd.DataFrame:
    """Build the MODEL observation table for Phase 3 mixed-effects fitting.

    Unlike the diagnostic experimental-unit table, this preserves ALL
    valid observation rows with their experimental-unit grouping intact.
    Every row keeps its original response, time/cycle, and measurement
    metadata.

    Parameters
    ----------
    df : pd.DataFrame
        Full observation table including technical replicates and
        repeated measures.
    synthesis_column : str, optional
        Column identifying the experimental unit.
    experimental_unit_column : str, optional
        Explicit experimental-unit column.  Takes precedence.

    Raises
    ------
    ValueError
        When ``experimental_unit_column`` is provided but missing from
        the data.  An explicit declaration is a hard contract: it never
        falls back to the synthesis column or to row pseudo-units.

    Returns
    -------
    pd.DataFrame
        The full observation table with an ``experimental_unit_id``
        column added (or the existing one preserved).
    """
    issue = experimental_unit_column_issue(df, experimental_unit_column)
    if issue is not None:
        raise ValueError(issue["message"])

    result = df.copy()

    if experimental_unit_column and experimental_unit_column in result.columns:
        result["experimental_unit_id"] = result[experimental_unit_column]
    elif synthesis_column and synthesis_column in result.columns:
        result["experimental_unit_id"] = result[synthesis_column]
    else:
        # Fallback: use row index as pseudo-unit (with warning in docs).
        # Reached ONLY when no explicit experimental-unit column was
        # declared (experimental_unit_column is None).
        result["experimental_unit_id"] = [f"row_{i}" for i in range(len(result))]

    return result


# ===================================================================
# Core diagnostic engine
# ===================================================================


def _check_factor_nuisance(
    df: pd.DataFrame,
    factor_col: str | None,
    nuisance_col: str | None,
    factor_label: str,
    nuisance_label: str,
) -> dict[str, Any]:
    """Core factor-vs-nuisance diagnostic engine.

    Operates on a diagnostic experimental-unit table (one row per unit).
    """
    issues: list[dict[str, Any]] = []

    # --- Guard: missing columns ---
    if factor_col is None or factor_col not in df.columns:
        return {
            "experimental_unit_count": len(df),
            "factor": factor_label,
            "nuisance_variable": nuisance_label,
            "error": (
                f"Factor column '{factor_col}' not found in data. "
                f"Available columns: {list(df.columns)}"
            ),
            "issues": [{
                "code": "MISSING_FACTOR_COLUMN",
                "severity": "error",
                "message": f"Cannot perform diagnostics: factor column '{factor_col}' not found.",
            }],
            "confounding_classification": None,
            "identifiability": {"treatment_effect_identifiable": None},
        }
    if nuisance_col is None or nuisance_col not in df.columns:
        return {
            "experimental_unit_count": len(df),
            "factor": factor_label,
            "nuisance_variable": nuisance_label,
            "error": (
                f"Nuisance column '{nuisance_col}' not found in data. "
                f"Available columns: {list(df.columns)}"
            ),
            "issues": [{
                "code": "MISSING_NUISANCE_COLUMN",
                "severity": "error",
                "message": f"Cannot perform diagnostics: nuisance column '{nuisance_col}' not found.",
            }],
            "confounding_classification": None,
            "identifiability": {"treatment_effect_identifiable": None},
        }

    # --- Clean data: drop rows with missing factor or nuisance ---
    clean = df[[factor_col, nuisance_col]].dropna().copy()
    n_total = len(df)
    n_missing = n_total - len(clean)
    if n_missing > 0:
        issues.append({
            "code": "MISSING_FACTOR_OR_NUISANCE_VALUES",
            "severity": "warning",
            "message": (
                f"{n_missing} of {n_total} experimental unit(s) have missing "
                f"{factor_label} or {nuisance_label} values and were excluded "
                f"from confounding diagnostics."
            ),
            "excluded_count": n_missing,
        })

    factor_levels_raw = sorted(clean[factor_col].dropna().unique().tolist())
    nuisance_levels_raw = sorted(clean[nuisance_col].dropna().unique().tolist())

    # --- Build cross-tab (experimental-unit counts per cell) ---
    # Keys are STRINGS for both axes.  Level values may be numeric (e.g.
    # storage_day as a factor); the classification / identifiability
    # engines index cross_tab with str() keys, so raw types would make
    # the diagnostics KeyError or, worse, silently skip cells.
    cross_tab: dict[str, dict[str, int]] = {}
    for fl in factor_levels_raw:
        cross_tab[str(fl)] = {}
        for nl in nuisance_levels_raw:
            count = int(((clean[factor_col] == fl) & (clean[nuisance_col] == nl)).sum())
            cross_tab[str(fl)][str(nl)] = count

    # --- Empty cells ---
    empty_cells: list[dict[str, str]] = []
    for fl in factor_levels_raw:
        for nl in nuisance_levels_raw:
            if cross_tab[str(fl)][str(nl)] == 0:
                empty_cells.append({"factor_level": str(fl), "nuisance_level": str(nl)})

    # --- Coverage ---
    factor_coverage: dict[str, list[str]] = {}
    for fl in factor_levels_raw:
        factor_coverage[str(fl)] = sorted([
            str(nl) for nl in nuisance_levels_raw if cross_tab[str(fl)][str(nl)] > 0
        ])
    nuisance_coverage: dict[str, list[str]] = {}
    for nl in nuisance_levels_raw:
        nuisance_coverage[str(nl)] = sorted([
            str(fl) for fl in factor_levels_raw if cross_tab[str(fl)][str(nl)] > 0
        ])

    # --- Balance summary ---
    cell_counts = [cross_tab[str(fl)][str(nl)] for fl in factor_levels_raw for nl in nuisance_levels_raw]
    nonzero_cell_counts = [c for c in cell_counts if c > 0]
    min_per_cell = min(nonzero_cell_counts) if nonzero_cell_counts else 0
    max_per_cell = max(nonzero_cell_counts) if nonzero_cell_counts else 0
    imbalance_ratio = (max_per_cell / min_per_cell) if min_per_cell > 0 else float("inf")

    # --- Confounding classification ---
    classification, class_issues = _classify_confounding(
        cross_tab,
        [str(fl) for fl in factor_levels_raw],
        [str(nl) for nl in nuisance_levels_raw],
        factor_label,
        nuisance_label,
    )
    issues.extend(class_issues)

    # --- Identifiability diagnostics ---
    identifiability = _diagnose_identifiability(
        cross_tab,
        [str(fl) for fl in factor_levels_raw],
        [str(nl) for nl in nuisance_levels_raw],
        factor_label,
        nuisance_label,
    )

    # --- Independence status ---
    independence_status = "assumed"

    return {
        "experimental_unit_count": len(clean),
        "factor": factor_label,
        "nuisance_variable": nuisance_label,
        "factor_levels": [str(fl) for fl in factor_levels_raw],
        "nuisance_levels": [str(nl) for nl in nuisance_levels_raw],
        "cross_tab": cross_tab,
        "empty_cells": empty_cells,
        "empty_cell_count": len(empty_cells),
        "coverage": {
            "factor_coverage": factor_coverage,
            "nuisance_coverage": nuisance_coverage,
        },
        "balance_summary": {
            "cell_counts": [[cross_tab[str(fl)][str(nl)] for nl in nuisance_levels_raw] for fl in factor_levels_raw],
            "min_per_cell": min_per_cell,
            "max_per_cell": max_per_cell,
            "imbalance_ratio": round(imbalance_ratio, 2) if imbalance_ratio != float("inf") else None,
            "total_experimental_units": len(clean),
        },
        "confounding_classification": classification,
        "identifiability": identifiability,
        "diagnostic_evaluable": True,
        "issues": issues,
        "independence_status": independence_status,
    }


def _classify_confounding(
    cross_tab: dict[str, dict[str, int]],
    factor_levels: list[str],
    nuisance_levels: list[str],
    factor_label: str,
    nuisance_label: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Classify the type and severity of factor-nuisance confounding."""
    issues: list[dict[str, Any]] = []
    n_nuisance = len(nuisance_levels)
    n_factor = len(factor_levels)

    # --- Edge cases ---
    if n_factor <= 1:
        return SINGLE_FACTOR_LEVEL_DESIGN, [{
            "code": "SINGLE_FACTOR_LEVEL",
            "severity": "review",
            "message": (
                f"Only {n_factor} {factor_label} level(s) present. "
                f"No {factor_label} comparison is possible."
            ),
        }]

    if n_nuisance == 0:
        return NO_APPARENT_CONFOUNDING, issues

    # --- Single-batch design ---
    if n_nuisance == 1:
        return SINGLE_BATCH_DESIGN, [{
            "code": "SINGLE_NUISANCE_LEVEL_DESIGN",
            "severity": "warning",
            "message": (
                f"All experimental units come from a single {nuisance_label} "
                f"('{nuisance_levels[0]}'). {nuisance_label}-to-{nuisance_label} "
                f"variability cannot be estimated from this design. "
                f"This is NOT the same as complete {factor_label}-{nuisance_label} "
                f"confounding, but limits generalisability."
            ),
        }]

    # --- Per-nuisance treatments and per-factor nuisance levels ---
    treatments_per_nuisance: dict[str, list[str]] = {}
    for nl in nuisance_levels:
        treatments_per_nuisance[nl] = sorted([
            fl for fl in factor_levels if cross_tab[fl][nl] > 0
        ])

    nuisances_per_treatment: dict[str, list[str]] = {}
    for fl in factor_levels:
        nuisances_per_treatment[fl] = sorted([
            nl for nl in nuisance_levels if cross_tab[fl][nl] > 0
        ])

    # --- COMPLETE confounding ---
    all_batches_single_treatment = all(
        len(treatments_per_nuisance[nl]) == 1 for nl in nuisance_levels
    )
    all_treatments_single_batch = all(
        len(nuisances_per_treatment[fl]) == 1 for fl in factor_levels
    )

    if all_batches_single_treatment and all_treatments_single_batch:
        issues.append({
            "code": "COMPLETE_CONFOUNDING",
            "severity": "blocking",
            "message": (
                f"{factor_label} and {nuisance_label} are perfectly aliased. "
                f"Each {nuisance_label} level contains exactly one "
                f"{factor_label} level and vice versa. "
                f"{factor_label} effect and {nuisance_label} effect are "
                f"not separately identifiable from this design. "
                f"Statistical correction cannot rescue this — the design "
                f"itself must be altered to disentangle these effects."
            ),
            "aliased_pairs": [
                {"factor_level": fl, "nuisance_level": nuisances_per_treatment[fl][0]}
                for fl in factor_levels
            ],
        })
        return COMPLETE_CONFOUNDING, issues

    # --- PARTIAL confounding ---
    has_empty = len([
        (fl, nl) for fl in factor_levels for nl in nuisance_levels
        if cross_tab[fl][nl] == 0
    ]) > 0

    some_factor_single_nuisance = any(
        len(nuisances_per_treatment[fl]) == 1 for fl in factor_levels
    )
    some_nuisance_single_factor = any(
        len(treatments_per_nuisance[nl]) == 1 for nl in nuisance_levels
    )

    if has_empty or some_factor_single_nuisance or some_nuisance_single_factor:
        if some_nuisance_single_factor:
            single_treatment_batches = [
                nl for nl in nuisance_levels
                if len(treatments_per_nuisance[nl]) == 1
            ]
            issues.append({
                "code": "NUISANCE_WITH_SINGLE_FACTOR_LEVEL",
                "severity": "critical",
                "message": (
                    f"{len(single_treatment_batches)} {nuisance_label} level(s) "
                    f"contain only one {factor_label} level: "
                    f"{single_treatment_batches}. Within these {nuisance_label}s, "
                    f"{factor_label} effect cannot be separated from "
                    f"{nuisance_label} effect."
                ),
                "affected_nuisance_levels": single_treatment_batches,
            })

        if some_factor_single_nuisance:
            single_batch_treatments = [
                fl for fl in factor_levels
                if len(nuisances_per_treatment[fl]) == 1
            ]
            issues.append({
                "code": "FACTOR_LEVEL_IN_SINGLE_NUISANCE",
                "severity": "critical",
                "message": (
                    f"{factor_label} level(s) {single_batch_treatments} "
                    f"observed in only one {nuisance_label} level. "
                    f"The estimated {factor_label} effect for "
                    f"{'these levels' if len(single_batch_treatments) > 1 else 'this level'} "
                    f"is confounded with {nuisance_label}."
                ),
                "affected_factor_levels": single_batch_treatments,
            })

        if has_empty:
            n_empty = len([
                (fl, nl) for fl in factor_levels for nl in nuisance_levels
                if cross_tab[fl][nl] == 0
            ])
            issues.append({
                "code": "EMPTY_CELLS_IN_DESIGN",
                "severity": "warning",
                "message": (
                    f"{n_empty} empty cell(s) in the "
                    f"{factor_label} × {nuisance_label} design matrix. "
                    f"Imbalanced coverage may make {factor_label} effect "
                    f"estimates sensitive to {nuisance_label}."
                ),
            })

        # Check imbalance
        counts: list[int] = []
        for fl in factor_levels:
            for nl in nuisance_levels:
                if cross_tab[fl][nl] > 0:
                    counts.append(cross_tab[fl][nl])
        if counts:
            ratio = max(counts) / min(counts) if min(counts) > 0 else float("inf")
            if ratio >= 3.0:
                issues.append({
                    "code": "SEVERE_DESIGN_IMBALANCE",
                    "severity": "warning",
                    "message": (
                        f"Experimental unit counts per cell range from "
                        f"{min(counts)} to {max(counts)} (ratio {ratio:.1f}:1). "
                        f"Downstream estimates may be sensitive to "
                        f"{nuisance_label}."
                    ),
                })

        return PARTIAL_CONFOUNDING, issues

    # --- No apparent confounding ---
    return NO_APPARENT_CONFOUNDING, issues


def _diagnose_identifiability(
    cross_tab: dict[str, dict[str, int]],
    factor_levels: list[str],
    nuisance_levels: list[str],
    factor_label: str,
    nuisance_label: str,
) -> dict[str, Any]:
    """Diagnose whether the factor effect is identifiable given the design structure.

    Uses contingency-based analysis rather than raw design-matrix rank
    to produce interpretable diagnostic output.
    """
    factor_nested_in_nuisance = all(
        sum(1 for nl in nuisance_levels if cross_tab[fl][nl] > 0) == 1
        for fl in factor_levels
    )

    nuisance_nested_in_factor = all(
        sum(1 for fl in factor_levels if cross_tab[fl][nl] > 0) == 1
        for nl in nuisance_levels
    )

    complete_aliasing = factor_nested_in_nuisance and nuisance_nested_in_factor

    empty_pairs: list[dict[str, str]] = []
    for fl in factor_levels:
        for nl in nuisance_levels:
            if cross_tab[fl][nl] == 0:
                empty_pairs.append({"factor_level": fl, "nuisance_level": nl})

    if complete_aliasing:
        treatment_effect_identifiable = False
        reason = (
            f"{factor_label} is perfectly aliased with {nuisance_label}. "
            f"Each {factor_label} level uniquely maps to one {nuisance_label} "
            f"level and vice versa. {factor_label} effect cannot be "
            f"separated from {nuisance_label} effect without additional "
            f"experimental data or external assumptions."
        )
    elif factor_nested_in_nuisance and not nuisance_nested_in_factor:
        treatment_effect_identifiable = True
        reason = (
            f"{factor_label} is nested in {nuisance_label} (each "
            f"{factor_label} level appears in only one {nuisance_label} "
            f"level), but some {nuisance_label} levels contain multiple "
            f"{factor_label} levels. {factor_label} effect can be estimated "
            f"within those {nuisance_label}s, and between-{nuisance_label} "
            f"comparisons of the same {factor_label} level are possible. "
            f"Caution: within-{nuisance_label} comparisons of "
            f"{factor_label} confound with {nuisance_label}."
        )
    elif len(empty_pairs) > 0:
        treatment_effect_identifiable = True
        reason = (
            f"Design has {len(empty_pairs)} empty cell(s) but "
            f"{factor_label} is not completely aliased with "
            f"{nuisance_label}. {factor_label} effect is identifiable "
            f"under standard linear-model assumptions, but estimates "
            f"in sparse cells may have high uncertainty."
        )
    else:
        treatment_effect_identifiable = True
        reason = (
            f"{factor_label} levels are distributed across multiple "
            f"{nuisance_label} levels. {factor_label} effect is "
            f"identifiable under standard assumptions. Balanced designs "
            f"do not guarantee absence of bias — interpret with caution."
        )

    cell_counts: dict[str, int] = {}
    for fl in factor_levels:
        for nl in nuisance_levels:
            c = cross_tab[fl][nl]
            if c > 0:
                cell_counts[f"{fl} × {nl}"] = c

    aliasing: list[dict[str, Any]] = []
    if factor_nested_in_nuisance:
        for fl in factor_levels:
            nls = [nl for nl in nuisance_levels if cross_tab[fl][nl] > 0]
            aliasing.append({
                "type": "factor_nested_in_nuisance",
                "factor_level": fl,
                "nuisance_levels": nls,
                "description": (
                    f"{factor_label} '{fl}' only appears in "
                    f"{nuisance_label}(s) {nls}"
                ),
            })
    if nuisance_nested_in_factor:
        for nl in nuisance_levels:
            fls = [fl for fl in factor_levels if cross_tab[fl][nl] > 0]
            aliasing.append({
                "type": "nuisance_nested_in_factor",
                "nuisance_level": nl,
                "factor_levels": fls,
                "description": (
                    f"{nuisance_label} '{nl}' only contains "
                    f"{factor_label}(s) {fls}"
                ),
            })

    return {
        "treatment_effect_identifiable": treatment_effect_identifiable,
        "reason": reason,
        "factor_nested_in_nuisance": factor_nested_in_nuisance,
        "nuisance_nested_in_factor": nuisance_nested_in_factor,
        "complete_aliasing": complete_aliasing,
        "empty_cell_pairs": empty_pairs,
        "cell_experimental_unit_counts": cell_counts,
        "factor_coverage": {
            fl: [nl for nl in nuisance_levels if cross_tab[fl][nl] > 0]
            for fl in factor_levels
        },
        "nuisance_coverage": {
            nl: [fl for fl in factor_levels if cross_tab[fl][nl] > 0]
            for nl in nuisance_levels
        },
        "design_aliasing_details": aliasing,
    }
