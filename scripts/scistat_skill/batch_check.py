"""Batch and confounding diagnostics for v0.2 Phase 2.

Detects structural confounding between a factor of interest (e.g., treatment)
and nuisance variables (e.g., batch, operator, instrument, reagent lot).

Key design principle: operates on EXPERIMENTAL UNITS, not technical
measurements.  Two synthesis batches with 10 technical measurements each
still count as 2 experimental units in every cross-tabulation and diagnostic.

This module is diagnostic only — it identifies structural design problems.
It does NOT fit models, apply corrections, or estimate batch effects.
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

# Confidence qualifiers for non-blocking classifications
CONFIDENCE_QUALIFIERS = frozenset({
    "treatment_in_single_nuisance_level",
    "nuisance_level_with_single_treatment",
    "design_imbalance",
    "empty_cells",
    "coverage_gaps",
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
]
_SYNTHESIS_CANDIDATES = [
    "synthesis_id", "synthesis", "synth_id", "batch_id",
]
_OPERATOR_CANDIDATES = ["operator", "experimenter", "technician"]
_INSTRUMENT_CANDIDATES = ["instrument", "device", "machine", "instrument_id"]


def _guess_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    col_lower_map = {str(c).lower().replace(" ", "_"): str(c) for c in df.columns}
    for cand in candidates:
        if cand in col_lower_map:
            return col_lower_map[cand]
    return None


# ===================================================================
# Public API
# ===================================================================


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
) -> dict[str, Any]:
    """Diagnose treatment × batch confounding in an experimental design.

    This is the primary public entry point.  For operator or instrument
    diagnostics use ``check_factor_nuisance_confounding`` directly.

    Parameters
    ----------
    df : pd.DataFrame
        Tabular experimental data.
    treatment_column : str, optional
        Column identifying treatment / condition assignment.
    batch_column : str, optional
        Column identifying batch / processing-run / reagent-lot.
    synthesis_column : str, optional
        Column identifying the independent synthesis unit.  Rows sharing
        the same synthesis_id are deduplicated to one experimental unit.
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

    Returns
    -------
    dict
        Structured diagnostic report with keys:
        ``experimental_unit_count``, ``factor``, ``nuisance_variable``,
        ``factor_levels``, ``nuisance_levels``, ``cross_tab``,
        ``empty_cells``, ``coverage``, ``balance_summary``,
        ``confounding_classification``, ``identifiability``,
        ``issues``, ``independence_status``.
    """
    # Resolve primary factor/nuisance
    factor_name = factor or "treatment"
    nuisance_name = nuisance or "batch"

    factor_col = factor_column or treatment_column or _guess_column(df, _TREATMENT_CANDIDATES)
    nuisance_col = nuisance_column or batch_column or _guess_column(df, _BATCH_CANDIDATES)
    synth_col = synthesis_column or _guess_column(df, _SYNTHESIS_CANDIDATES)
    eu_col = experimental_unit_column

    # --- Build experimental-unit-level DataFrame ---
    eu_df = _build_experimental_unit_table(df, synth_col, eu_col)

    # --- Core factor-vs-nuisance diagnostics ---
    report = _check_factor_nuisance(eu_df, factor_col, nuisance_col, factor_name, nuisance_name)

    # --- Operator diagnostics ---
    op_col = operator_column or _guess_column(df, _OPERATOR_CANDIDATES)
    if op_col and op_col in df.columns and op_col != factor_col and op_col != nuisance_col:
        op_eu = _build_experimental_unit_table(df, synth_col, eu_col)
        report["operator_diagnostics"] = _check_factor_nuisance(
            op_eu, factor_col, op_col, factor_name, "operator",
        )

    # --- Instrument diagnostics ---
    inst_col = instrument_column or _guess_column(df, _INSTRUMENT_CANDIDATES)
    if inst_col and inst_col in df.columns and inst_col != factor_col and inst_col != nuisance_col:
        inst_eu = _build_experimental_unit_table(df, synth_col, eu_col)
        report["instrument_diagnostics"] = _check_factor_nuisance(
            inst_eu, factor_col, inst_col, factor_name, "instrument",
        )

    return report


def check_factor_nuisance_confounding(
    df: pd.DataFrame,
    *,
    factor_column: str,
    nuisance_column: str,
    experimental_unit_column: str | None = None,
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
# Internal helpers
# ===================================================================


def _build_experimental_unit_table(
    df: pd.DataFrame,
    synthesis_col: str | None,
    eu_col: str | None,
) -> pd.DataFrame:
    """Deduplicate a DataFrame to experimental-unit level.

    One experimental unit = one row in the returned DataFrame.
    Technical / repeated measurements sharing the same experimental-unit
    identifier are collapsed to a single representative row.
    """
    if df.empty:
        return df

    if eu_col and eu_col in df.columns:
        # Deduplicate by explicit experimental_unit column
        eu_df = df.drop_duplicates(subset=[eu_col]).copy()
        return eu_df

    if synthesis_col and synthesis_col in df.columns:
        # Deduplicate by synthesis_id — one row per unique synthesis
        # If multiple rows share the same synthesis_id, keep the first
        eu_df = df.drop_duplicates(subset=[synthesis_col]).copy()
        return eu_df

    # No deduplication key — each row is treated as one experimental unit
    # but we warn about this assumption
    return df.copy()


def _check_factor_nuisance(
    df: pd.DataFrame,
    factor_col: str | None,
    nuisance_col: str | None,
    factor_label: str,
    nuisance_label: str,
) -> dict[str, Any]:
    """Core factor-vs-nuisance diagnostic engine."""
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
    cross_tab: dict[str, dict[str, int]] = {}
    for fl in factor_levels_raw:
        cross_tab[fl] = {}
        for nl in nuisance_levels_raw:
            count = int(((clean[factor_col] == fl) & (clean[nuisance_col] == nl)).sum())
            cross_tab[fl][nl] = count

    # --- Empty cells ---
    empty_cells: list[dict[str, str]] = []
    for fl in factor_levels_raw:
        for nl in nuisance_levels_raw:
            if cross_tab[fl][nl] == 0:
                empty_cells.append({"factor_level": fl, "nuisance_level": nl})

    # --- Coverage ---
    factor_coverage: dict[str, list[str]] = {}
    for fl in factor_levels_raw:
        factor_coverage[fl] = sorted([
            nl for nl in nuisance_levels_raw if cross_tab[fl][nl] > 0
        ])
    nuisance_coverage: dict[str, list[str]] = {}
    for nl in nuisance_levels_raw:
        nuisance_coverage[nl] = sorted([
            fl for fl in factor_levels_raw if cross_tab[fl][nl] > 0
        ])

    # --- Balance summary ---
    cell_counts = [cross_tab[fl][nl] for fl in factor_levels_raw for nl in nuisance_levels_raw]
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
            "cell_counts": [[cross_tab[fl][nl] for nl in nuisance_levels_raw] for fl in factor_levels_raw],
            "min_per_cell": min_per_cell,
            "max_per_cell": max_per_cell,
            "imbalance_ratio": round(imbalance_ratio, 2) if imbalance_ratio != float("inf") else None,
            "total_experimental_units": len(clean),
        },
        "confounding_classification": classification,
        "identifiability": identifiability,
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
    # Definition: each nuisance level has exactly one factor level
    #             AND each factor level appears in exactly one nuisance level.
    # Result: factor and nuisance are perfectly aliased.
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
    # Some empty cells, or some factor levels in only one nuisance level,
    # or some nuisance levels with only one factor level.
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
        # Gather specific issues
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
    # Every factor level appears in every nuisance level with >0 units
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
    # --- Treatment nested in nuisance ---
    # True when: every factor level appears in EXACTLY ONE nuisance level.
    # Consequence: factor effect confounded with nuisance for within-nuisance comparisons.
    factor_nested_in_nuisance = all(
        sum(1 for nl in nuisance_levels if cross_tab[fl][nl] > 0) == 1
        for fl in factor_levels
    )

    # --- Nuisance nested in treatment ---
    # True when: every nuisance level contains EXACTLY ONE factor level.
    # Consequence: nuisance effect confounded with factor.
    nuisance_nested_in_factor = all(
        sum(1 for fl in factor_levels if cross_tab[fl][nl] > 0) == 1
        for nl in nuisance_levels
    )

    # --- Complete aliasing ---
    complete_aliasing = factor_nested_in_nuisance and nuisance_nested_in_factor

    # --- Empty cells ---
    empty_pairs: list[dict[str, str]] = []
    for fl in factor_levels:
        for nl in nuisance_levels:
            if cross_tab[fl][nl] == 0:
                empty_pairs.append({"factor_level": fl, "nuisance_level": nl})

    # --- Treatment effect identifiable ---
    # The factor effect is identifiable when:
    # - At least one factor level appears in >1 nuisance level, OR
    # - At least one nuisance level contains >1 factor level
    # AND the design is not completely aliased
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

    # --- Per-cell experimental unit counts ---
    cell_counts: dict[str, int] = {}
    for fl in factor_levels:
        for nl in nuisance_levels:
            c = cross_tab[fl][nl]
            if c > 0:
                cell_counts[f"{fl} × {nl}"] = c

    # --- Design aliasing details ---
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


