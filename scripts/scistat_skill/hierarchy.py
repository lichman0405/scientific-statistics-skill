"""Experimental hierarchy model and validation for v0.2.

Provides deterministic validation and summarization of nested experimental
structures: experiment -> synthesis_batch -> sample -> measurement -> sub_observation.

This module is structural: it validates IDs, parent-child relationships,
replicate types, and reports potential pseudo-replication. It does NOT
decide scientific independence — that remains the agent's responsibility
when the data are ambiguous.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import pandas as pd

# Ordered from most independent (root) to most nested (leaf).
LEVEL_ORDER: dict[str, int] = {
    "experiment": 0,
    "synthesis_batch": 1,
    "sample": 2,
    "measurement": 3,
    "sub_observation": 4,
}

VALID_LEVELS = frozenset(LEVEL_ORDER)
VALID_REPLICATE_TYPES = frozenset({"independent", "technical", "unknown"})

# ---------------------------------------------------------------------------
# Column-name heuristics for from_dataframe auto-detection
# ---------------------------------------------------------------------------

_SYNTHESIS_CANDIDATES = ["synthesis_id", "synthesis", "synth_id", "batch_id"]
_SAMPLE_CANDIDATES = ["sample_id", "sample", "aliquot_id", "specimen_id"]
_MEASUREMENT_CANDIDATES = [
    "measurement_id", "measurement", "meas_id", "run_id", "technical_replicate",
]
_BATCH_CANDIDATES = ["batch", "batch_id", "lot", "reagent_lot", "processing_batch"]
_OPERATOR_CANDIDATES = ["operator", "experimenter", "technician"]
_INSTRUMENT_CANDIDATES = ["instrument", "device", "machine", "instrument_id"]


def _guess_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first DataFrame column whose lowercased name matches a candidate."""
    col_lower_map = {str(c).lower().replace(" ", "_"): str(c) for c in df.columns}
    for cand in candidates:
        if cand in col_lower_map:
            return col_lower_map[cand]
    return None


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _check_missing_ids(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    missing = [
        i for i, obs in enumerate(observations)
        if obs.get("observation_id") is None
        or (isinstance(obs.get("observation_id"), str) and obs["observation_id"].strip() == "")
    ]
    if missing:
        issues.append({
            "severity": "error",
            "code": "MISSING_OBSERVATION_ID",
            "message": (
                f"{len(missing)} observation(s) have missing observation_id "
                f"at row indices {missing[:10]}"
            ),
            "count": len(missing),
        })
    return issues


def _check_duplicate_ids(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    valid_ids = [
        obs["observation_id"] for obs in observations
        if obs.get("observation_id") is not None
    ]
    counts = Counter(valid_ids)
    dupes = {k: v for k, v in counts.items() if v > 1}
    if dupes:
        dupe_list = sorted(str(k) for k in dupes)[:10]
        issues.append({
            "severity": "error",
            "code": "DUPLICATE_OBSERVATION_ID",
            "message": (
                f"{len(dupes)} observation_id(s) appear more than once: "
                f"{dupe_list}"
            ),
            "duplicates": dupe_list,
        })
    return issues


def _check_invalid_levels(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    invalid = []
    for obs in observations:
        level = obs.get("level")
        if level not in VALID_LEVELS:
            invalid.append({"observation_id": obs.get("observation_id"), "level": level})
    if invalid:
        levels_seen = sorted({str(i["level"]) for i in invalid})
        issues.append({
            "severity": "error",
            "code": "INVALID_LEVEL",
            "message": (
                f"{len(invalid)} observation(s) have invalid level(s): {levels_seen}. "
                f"Must be one of: {sorted(VALID_LEVELS)}"
            ),
            "count": len(invalid),
        })
    return issues


def _check_parent_validity(
    observations: list[dict[str, Any]],
    id_set: set[Any],
    id_to_level: dict[Any, str],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []

    for obs in observations:
        oid = obs.get("observation_id")
        level = obs.get("level")
        parent_id = obs.get("parent_id")

        # experiment level must have null parent
        if level == "experiment" and parent_id is not None:
            issues.append({
                "severity": "error",
                "code": "EXPERIMENT_HAS_PARENT",
                "message": (
                    f"Observation '{oid}' at experiment level references "
                    f"parent_id '{parent_id}'. Experiment must have null parent_id."
                ),
            })

        # Non-root observations without parent or synthesis_id
        if level not in (None, "experiment") and parent_id is None:
            synth = obs.get("synthesis_id")
            if synth is None:
                issues.append({
                    "severity": "warning",
                    "code": "ORPHAN_OBSERVATION",
                    "message": (
                        f"Observation '{oid}' at level '{level}' has no parent_id "
                        f"and no synthesis_id. It cannot be linked to the hierarchy."
                    ),
                })

        # Parent must exist
        if parent_id is not None and parent_id not in id_set:
            issues.append({
                "severity": "error",
                "code": "ORPHAN_OBSERVATION",
                "message": (
                    f"Observation '{oid}' references parent_id '{parent_id}' "
                    f"which does not exist in the observation set."
                ),
            })

        # Parent must be a higher-level (lower index) level
        if parent_id is not None and parent_id in id_to_level and level in LEVEL_ORDER:
            parent_level = id_to_level[parent_id]
            if parent_level in LEVEL_ORDER:
                if LEVEL_ORDER[parent_level] >= LEVEL_ORDER[level]:
                    issues.append({
                        "severity": "error",
                        "code": "INVALID_HIERARCHY_ORDER",
                        "message": (
                            f"Observation '{oid}' at level '{level}' has parent "
                            f"'{parent_id}' at level '{parent_level}'. "
                            f"Parent must be at a higher (less nested) level."
                        ),
                    })

    return issues


def _check_replicate_types(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []

    # Missing or invalid replicate_type
    unknown_rt: list[Any] = []
    for obs in observations:
        rt = obs.get("replicate_type")
        if rt not in VALID_REPLICATE_TYPES:
            unknown_rt.append(obs.get("observation_id"))

    if unknown_rt:
        issues.append({
            "severity": "warning",
            "code": "NEEDS_EXPERIMENTAL_UNIT_CONFIRMATION",
            "message": (
                f"{len(unknown_rt)} observation(s) have missing or invalid "
                f"replicate_type. Independent vs technical replication must be "
                f"confirmed before inferential testing. "
                f"Affected (first 10): {unknown_rt[:10]}"
            ),
            "count": len(unknown_rt),
        })

    # Technical replicates grouped by synthesis — flag as potential pseudo-replication
    tech_by_synthesis: dict[str, list[Any]] = defaultdict(list)
    for obs in observations:
        if obs.get("replicate_type") == "technical":
            sid = obs.get("synthesis_id")
            if sid:
                tech_by_synthesis[str(sid)].append(obs.get("observation_id"))

    for sid, obs_ids in tech_by_synthesis.items():
        if len(obs_ids) >= 2:
            issues.append({
                "severity": "critical-review",
                "code": "TECHNICAL_REPLICATES_NOT_INDEPENDENT",
                "message": (
                    f"Synthesis batch '{sid}' has {len(obs_ids)} technical "
                    f"replicate measurement(s) ({obs_ids[:5]}...). These must "
                    f"NOT be treated as independent synthesis replicates."
                ),
                "synthesis_id": sid,
                "technical_replicate_count": len(obs_ids),
            })

    return issues


def _check_cross_mapping(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect when a measurement_id maps to multiple synthesis_ids (data error)."""
    issues: list[dict[str, Any]] = []
    synth_by_meas: dict[str, set[str]] = defaultdict(set)
    for obs in observations:
        mid = obs.get("measurement_id")
        sid = obs.get("synthesis_id")
        if mid is not None and sid is not None:
            synth_by_meas[str(mid)].add(str(sid))

    for mid, sids in synth_by_meas.items():
        if len(sids) > 1:
            issues.append({
                "severity": "error",
                "code": "MEASUREMENT_MAPPED_TO_MULTIPLE_SYNTHESES",
                "message": (
                    f"measurement_id '{mid}' is associated with multiple "
                    f"synthesis_ids: {sorted(sids)}. Each measurement must "
                    f"belong to exactly one synthesis batch."
                ),
            })
    return issues


def _check_cycles(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect cycles in parent_id chains via DFS."""
    parent_map: dict[Any, Any] = {}
    for obs in observations:
        oid = obs.get("observation_id")
        pid = obs.get("parent_id")
        if oid is not None:
            parent_map[oid] = pid

    visited: set[Any] = set()
    rec_stack: set[Any] = set()

    def _dfs(node: Any) -> bool:
        if node is None:
            return False
        visited.add(node)
        rec_stack.add(node)
        parent = parent_map.get(node)
        if parent is not None and parent in parent_map:
            if parent in rec_stack:
                return True
            if parent not in visited:
                if _dfs(parent):
                    return True
        rec_stack.discard(node)
        return False

    for oid in parent_map:
        if oid not in visited:
            if _dfs(oid):
                return [{
                    "severity": "error",
                    "code": "HIERARCHY_CYCLE",
                    "message": "Circular parent_id reference detected in hierarchy.",
                }]
    return []


# ---------------------------------------------------------------------------
# Core public API
# ---------------------------------------------------------------------------


def validate(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate an experimental hierarchy and return a structured report.

    Parameters
    ----------
    observations : list[dict]
        Each dict must have at minimum ``observation_id`` and ``level``.
        See ``schemas/hierarchy.schema.json`` for the full contract.

    Returns
    -------
    dict
        ``valid`` (bool), ``issues`` (list), ``summary`` (dict),
        ``hard_guardrail`` (str).
    """
    if not observations:
        return {
            "valid": False,
            "issues": [{
                "severity": "error",
                "code": "EMPTY_HIERARCHY",
                "message": "No observations provided.",
            }],
            "summary": {"total_observations": 0},
            "hard_guardrail": (
                "Do not infer statistical independence from observation count. "
                "Sub-observations, technical replicates, and nested measurements "
                "are not independent experimental units."
            ),
        }

    all_issues: list[dict[str, Any]] = []

    # --- Structural checks ---
    all_issues.extend(_check_missing_ids(observations))
    all_issues.extend(_check_duplicate_ids(observations))
    all_issues.extend(_check_invalid_levels(observations))

    # Build lookup maps (skip if ID errors would make lookups unreliable)
    id_set: set[Any] = {
        obs["observation_id"] for obs in observations
        if obs.get("observation_id") is not None
    }
    id_to_level: dict[Any, str] = {
        obs["observation_id"]: obs["level"]
        for obs in observations
        if obs.get("observation_id") is not None and obs.get("level") in VALID_LEVELS
    }

    all_issues.extend(_check_parent_validity(observations, id_set, id_to_level))
    all_issues.extend(_check_cycles(observations))
    all_issues.extend(_check_cross_mapping(observations))
    all_issues.extend(_check_replicate_types(observations))

    errors = [i for i in all_issues if i["severity"] == "error"]
    valid = len(errors) == 0

    return {
        "valid": valid,
        "issues": all_issues,
        "summary": _summarize(observations, all_issues),
        "hard_guardrail": (
            "Do not infer statistical independence from observation count. "
            "Sub-observations, technical replicates, and nested measurements "
            "are not independent experimental units."
        ),
    }


def _summarize(
    observations: list[dict[str, Any]],
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a structured hierarchy summary (not a public API — use validate())."""
    level_counts: dict[str, int] = {}
    for obs in observations:
        level = obs.get("level")
        if level:
            level_counts[level] = level_counts.get(level, 0) + 1

    # Unique synthesis batches (by synthesis_id)
    synthesis_ids: set[str] = set()
    for obs in observations:
        sid = obs.get("synthesis_id")
        if sid is not None:
            synthesis_ids.add(str(sid))

    # Unique samples / measurements
    sample_ids: set[str] = {
        str(obs["sample_id"]) for obs in observations
        if obs.get("sample_id") is not None
    }
    measurement_ids: set[str] = {
        str(obs["measurement_id"]) for obs in observations
        if obs.get("measurement_id") is not None
    }

    # Replicate type distribution
    rt_dist: dict[str, int] = {"independent": 0, "technical": 0, "unknown": 0}
    for obs in observations:
        rt = obs.get("replicate_type")
        if rt in rt_dist:
            rt_dist[rt] += 1
        else:
            rt_dist["unknown"] += 1

    # Infer the independent unit level
    ind_level = _infer_independent_unit_level(observations)

    needs_confirmation = any(
        i["code"] == "NEEDS_EXPERIMENTAL_UNIT_CONFIRMATION" for i in issues
    )

    experiment_ids = sorted({
        str(obs["observation_id"]) for obs in observations
        if obs.get("level") == "experiment"
    })

    return {
        "total_observations": len(observations),
        "number_of_experiments": level_counts.get("experiment", len(experiment_ids) or 0),
        "number_of_synthesis_batches": len(synthesis_ids),
        "number_of_samples": len(sample_ids),
        "number_of_measurements": level_counts.get("measurement", len(measurement_ids)),
        "number_of_subobservations": level_counts.get("sub_observation", 0),
        "independent_unit_level": ind_level,
        "level_distribution": level_counts,
        "replicate_type_distribution": rt_dist,
        "needs_experimental_unit_confirmation": needs_confirmation,
        "warning_codes": sorted({
            i["code"] for i in issues
            if i["severity"] in ("warning", "critical-review", "review")
        }),
        "error_codes": sorted({
            i["code"] for i in issues if i["severity"] == "error"
        }),
        "experiment_ids": experiment_ids[:20] if experiment_ids else None,
    }


def _infer_independent_unit_level(
    observations: list[dict[str, Any]],
) -> str | None:
    """Conservative heuristic for which level carries independent replication.

    Returns the highest (least nested) level where ``replicate_type`` is
    explicitly ``"independent"``.  Returns ``None`` when no observations are
    explicitly marked — the caller should treat this as
    ``NEEDS_EXPERIMENTAL_UNIT_CONFIRMATION``.
    """
    ind_at_level: dict[str, int] = {}
    for obs in observations:
        if obs.get("replicate_type") == "independent":
            level = obs.get("level", "")
            ind_at_level[level] = ind_at_level.get(level, 0) + 1

    if ind_at_level:
        # Return the highest (least nested) level with independent entries
        for level in sorted(LEVEL_ORDER, key=LEVEL_ORDER.get):  # type: ignore[arg-type]
            if level in ind_at_level:
                return level

    # All rows at synthesis_batch level with unique IDs → plausible independent unit
    levels = [obs.get("level") for obs in observations if obs.get("level")]
    if levels and all(l == "synthesis_batch" for l in levels):
        synth_ids = {obs.get("synthesis_id") for obs in observations}
        if len(synth_ids) == len(observations) and None not in synth_ids:
            return "synthesis_batch"

    return None


# ---------------------------------------------------------------------------
# from_dataframe — build hierarchy from flat CSV/DataFrame
# ---------------------------------------------------------------------------


def from_dataframe(
    df: pd.DataFrame,
    *,
    id_column: str | None = None,
    synthesis_column: str | None = None,
    sample_column: str | None = None,
    measurement_column: str | None = None,
    replicate_type_column: str | None = None,
    batch_column: str | None = None,
    operator_column: str | None = None,
    instrument_column: str | None = None,
    response_column: str | None = None,
    time_column: str | None = None,
    cycle_column: str | None = None,
    status_column: str | None = None,
) -> dict[str, Any]:
    """Build and validate a hierarchy from a flat pandas DataFrame.

    Column mappings default to ``None`` (auto-detection from column names).
    Pass explicit column names to override auto-detection.
    """
    # Resolve column mappings
    syn_col = synthesis_column or _guess_column(df, _SYNTHESIS_CANDIDATES)
    samp_col = sample_column or _guess_column(df, _SAMPLE_CANDIDATES)
    meas_col = measurement_column or _guess_column(df, _MEASUREMENT_CANDIDATES)
    batch_col = batch_column or _guess_column(df, _BATCH_CANDIDATES)
    op_col = operator_column or _guess_column(df, _OPERATOR_CANDIDATES)
    inst_col = instrument_column or _guess_column(df, _INSTRUMENT_CANDIDATES)

    # Build observation dicts
    observations: list[dict[str, Any]] = []
    for i, (_, row) in enumerate(df.iterrows()):
        obs_id = (
            str(row[id_column])
            if (id_column and id_column in df.columns and pd.notna(row.get(id_column)))
            else f"row_{i}"
        )
        level = _infer_row_level(row, df, syn_col, samp_col, meas_col)

        def _str(val: Any) -> str | None:
            return str(val) if pd.notna(val) else None

        raw_synth = _str(row[syn_col]) if syn_col and syn_col in df.columns else None
        raw_samp = _str(row[samp_col]) if samp_col and samp_col in df.columns else None
        raw_meas = _str(row[meas_col]) if meas_col and meas_col in df.columns else None

        # Scope measurement_id by synthesis_id to avoid false cross-mapping
        # when flat CSV uses scoped measurement labels (e.g. M1 per batch).
        scoped_meas: str | None = None
        if raw_meas is not None:
            scoped_meas = f"{raw_synth}/{raw_meas}" if raw_synth else raw_meas
        scoped_samp: str | None = None
        if raw_samp is not None:
            scoped_samp = f"{raw_synth}/{raw_samp}" if raw_synth else raw_samp

        obs: dict[str, Any] = {
            "observation_id": obs_id,
            "level": level,
            "parent_id": None,  # filled by _link_parents
            "synthesis_id": raw_synth,
            "sample_id": scoped_samp,
            "measurement_id": scoped_meas,
            "replicate_type": (
                str(row[replicate_type_column]).strip().lower()
                if (replicate_type_column and replicate_type_column in df.columns
                    and pd.notna(row.get(replicate_type_column))
                    and str(row[replicate_type_column]).strip().lower() in VALID_REPLICATE_TYPES)
                else None
            ),
            "batch_id": _str(row[batch_col]) if batch_col and batch_col in df.columns else None,
            "operator": _str(row[op_col]) if op_col and op_col in df.columns else None,
            "instrument": _str(row[inst_col]) if inst_col and inst_col in df.columns else None,
            "time_point": (
                float(row[time_column])
                if (time_column and time_column in df.columns and pd.notna(row.get(time_column)))
                else None
            ),
            "cycle": (
                int(row[cycle_column])
                if (cycle_column and cycle_column in df.columns and pd.notna(row.get(cycle_column)))
                else None
            ),
            "response": (
                float(row[response_column])
                if (response_column and response_column in df.columns and pd.notna(row.get(response_column)))
                else None
            ),
            "status": _str(row[status_column]) if status_column and status_column in df.columns else None,
        }
        observations.append(obs)

    # Link parents
    _link_parents(observations)

    # Detect and set replicate_type for clear-cut technical replicates
    _auto_detect_technical_replicates(observations)

    return validate(observations)


def _infer_row_level(
    row: pd.Series,
    df: pd.DataFrame,
    syn_col: str | None,
    samp_col: str | None,
    meas_col: str | None,
) -> str:
    """Infer hierarchy level for a single DataFrame row.

    Measurements and samples are scoped within their parent synthesis.
    A measurement_id "M1" under synthesis "S001" is distinct from "M1" under "S002".
    """
    meas_val = row.get(meas_col) if meas_col and meas_col in df.columns else None
    samp_val = row.get(samp_col) if samp_col and samp_col in df.columns else None
    synth_val = row.get(syn_col) if syn_col and syn_col in df.columns else None

    has_meas = meas_val is not None and pd.notna(meas_val)
    has_samp = samp_val is not None and pd.notna(samp_val)
    has_synth = synth_val is not None and pd.notna(synth_val)

    # Check for sub_observation: a (synthesis, measurement) pair appears
    # multiple times, indicating sub-observations nested within a measurement.
    if has_meas and meas_col:
        if has_synth and syn_col:
            meas_count = ((df[syn_col] == synth_val) & (df[meas_col] == meas_val)).sum()
        else:
            meas_count = (df[meas_col] == meas_val).sum()
        if meas_count > 1 and (has_synth or has_samp):
            return "sub_observation"
        return "measurement"

    if has_samp:
        if has_synth and syn_col and samp_col:
            samp_count = ((df[syn_col] == synth_val) & (df[samp_col] == samp_val)).sum()
        elif samp_col:
            samp_count = (df[samp_col] == samp_val).sum()
        else:
            samp_count = 0
        if samp_count > 1 and has_synth:
            return "measurement"  # multiple rows per sample → likely measurements
        return "sample"

    if has_synth:
        if syn_col:
            synth_count = (df[syn_col] == synth_val).sum()
            if synth_count > 1:
                return "measurement"  # repeats within a synthesis → measurements
        return "synthesis_batch"

    return "measurement"  # default fallback


def _link_parents(observations: list[dict[str, Any]]) -> None:
    """Wire parent_id links between observations based on ID columns.

    Hierarchy chain: experiment -> synthesis_batch -> sample -> measurement
    -> sub_observation.
    """
    # Index observations by their level and identifier keys
    by_synthesis: dict[str, Any] = {}
    by_sample: dict[str, Any] = {}
    by_measurement: dict[str, Any] = {}

    for obs in observations:
        sid = obs.get("synthesis_id")
        smp = obs.get("sample_id")
        mid = obs.get("measurement_id")
        lvl = obs.get("level")

        if lvl == "synthesis_batch" and sid:
            by_synthesis[str(sid)] = obs
        elif lvl == "sample" and smp:
            by_sample[str(smp)] = obs
        elif lvl == "measurement" and mid:
            by_measurement[str(mid)] = obs

    for obs in observations:
        lvl = obs.get("level")

        if lvl == "sub_observation":
            mid = obs.get("measurement_id")
            if mid and str(mid) in by_measurement:
                obs["parent_id"] = by_measurement[str(mid)]["observation_id"]
            elif (sid := obs.get("synthesis_id")) and str(sid) in by_synthesis:
                obs["parent_id"] = by_synthesis[str(sid)]["observation_id"]

        elif lvl == "measurement":
            smp = obs.get("sample_id")
            if smp and str(smp) in by_sample:
                obs["parent_id"] = by_sample[str(smp)]["observation_id"]
            elif (sid := obs.get("synthesis_id")) and str(sid) in by_synthesis:
                obs["parent_id"] = by_synthesis[str(sid)]["observation_id"]

        elif lvl == "sample":
            sid = obs.get("synthesis_id")
            if sid and str(sid) in by_synthesis:
                obs["parent_id"] = by_synthesis[str(sid)]["observation_id"]

        elif lvl == "synthesis_batch":
            # synthesis_batch has no parent unless experiment level is added
            pass


def _auto_detect_technical_replicates(observations: list[dict[str, Any]]) -> None:
    """Auto-detect and mark obvious technical replicates.

    When multiple observations share the same synthesis_id but each has a
    distinct measurement_id, and no explicit replicate_type is set, mark them
    as ``"technical"``.

    When observations have unique synthesis_ids and are at synthesis_batch
    level with no explicit replicate_type, mark them as ``"independent"``.
    """
    # Group by synthesis_id
    by_synth: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        sid = obs.get("synthesis_id")
        if sid:
            by_synth[str(sid)].append(obs)

    for sid, group in by_synth.items():
        unmarked = [
            obs for obs in group
            if obs.get("replicate_type") not in VALID_REPLICATE_TYPES
        ]
        if len(group) > 1 and unmarked:
            # Multiple observations per synthesis — check if they have distinct measurements
            meas_ids = {
                obs.get("measurement_id") for obs in group
                if obs.get("measurement_id") is not None
            }
            if len(meas_ids) > 1:
                # They are technical replicates (different measurements of same batch)
                for obs in unmarked:
                    if obs.get("level") != "synthesis_batch":
                        obs["replicate_type"] = "technical"

    # Mark synthesis_batch rows with unique synthesis_ids as independent
    for obs in observations:
        if (
            obs.get("replicate_type") not in VALID_REPLICATE_TYPES
            and obs.get("level") == "synthesis_batch"
        ):
            sid = obs.get("synthesis_id")
            if sid and len(by_synth.get(str(sid), [])) == 1:
                obs["replicate_type"] = "independent"
