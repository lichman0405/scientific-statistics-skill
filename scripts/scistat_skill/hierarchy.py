"""Experimental hierarchy model and validation for v0.2.

Provides deterministic validation and summarization of nested experimental
structures: experiment -> synthesis_batch -> sample -> measurement -> sub_observation.

Two orthogonal concepts:
1. **Observation role** — what role does this observation play?
   experimental_unit | technical_replicate | repeated_measure |
   sub_observation | container | unknown
2. **Independence status** — for experimental units, is scientific
   independence confirmed? confirmed | assumed | needs_confirmation

`container` is an upper structural grouping (e.g. a synthesis batch under a
sample-level experimental-unit override): NOT an independent experimental
unit for the current claim; its independence_status should normally be null.

These are separate because a synthesis_batch can BE an experimental unit
while all its child measurements are technical_replicates.  The existence
of technical replicates does not erase the experimental unit.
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

# Observation role — what kind of observation is this?
OBSERVATION_ROLES = frozenset({
    "experimental_unit",     # this observation IS an independent unit
    "technical_replicate",   # repeated measurement, same unit, same conditions
    "repeated_measure",      # repeated observation across time/cycle/condition
    "sub_observation",       # nested within a measurement (e.g. SEM particle)
    "container",             # upper structural container (e.g. synthesis batch
                             # under a sample-level experimental-unit override);
                             # NOT an independent unit for the current claim
    "unknown",               # role cannot be determined
})

# Independence status — only meaningful for observations with
# observation_role == "experimental_unit"
INDEPENDENCE_STATUSES = frozenset({
    "confirmed",             # independence verified by experimental design
    "assumed",               # plausible but not explicitly verified
    "needs_confirmation",    # must be confirmed before inference
})

# Backward-compat alias for old field name; deprecated, remove after Phase 2.
_REPLICATE_TYPE_MAP: dict[str, str] = {
    "independent": "experimental_unit",
    "technical": "technical_replicate",
}

# ---------------------------------------------------------------------------
# Column-name heuristics for from_dataframe auto-detection
# ---------------------------------------------------------------------------

_SYNTHESIS_CANDIDATES = ["synthesis_id", "synthesis", "synth_id", "batch_id"]
_SAMPLE_CANDIDATES = ["sample_id", "sample", "aliquot_id", "specimen_id"]
_MEASUREMENT_CANDIDATES = [
    "measurement_id", "measurement", "meas_id", "run_id", "technical_replicate",
]
_BATCH_CANDIDATES = [
    "batch", "batch_id", "lot", "reagent_lot", "processing_batch",
    # Batch/block-like metadata.  A column named "synthesis_batch" is a
    # container, NOT an automatic experimental unit — a name containing
    # "synthesis" must never force the unit definition.
    "synthesis_batch", "experimental_batch", "block", "block_id",
]
_OPERATOR_CANDIDATES = ["operator", "experimenter", "technician"]
_INSTRUMENT_CANDIDATES = ["instrument", "device", "machine", "instrument_id"]
_TIME_CANDIDATES = [
    "time_point", "time", "day", "hour", "cycle",
    "storage_day", "storage_time", "elapsed_day", "elapsed_time",
]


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

        if level == "experiment" and parent_id is not None:
            issues.append({
                "severity": "error",
                "code": "EXPERIMENT_HAS_PARENT",
                "message": (
                    f"Observation '{oid}' at experiment level references "
                    f"parent_id '{parent_id}'. Experiment must have null parent_id."
                ),
            })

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

        if parent_id is not None and parent_id not in id_set:
            issues.append({
                "severity": "error",
                "code": "ORPHAN_OBSERVATION",
                "message": (
                    f"Observation '{oid}' references parent_id '{parent_id}' "
                    f"which does not exist in the observation set."
                ),
            })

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


def _check_observation_roles(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Check observation_role and independence_status semantics.

    Two orthogonal checks:
    1. Missing / invalid observation_role
    2. Independence status consistency
    """
    issues: list[dict[str, Any]] = []

    # --- observation_role checks ---

    unknown_role: list[Any] = []
    for obs in observations:
        role = _resolve_role(obs)
        if role not in OBSERVATION_ROLES or role == "unknown":
            unknown_role.append(obs.get("observation_id"))

    if unknown_role:
        issues.append({
            "severity": "warning",
            "code": "UNDETERMINED_OBSERVATION_ROLE",
            "message": (
                f"{len(unknown_role)} observation(s) have undetermined "
                f"observation_role. Role must be confirmed before inferential "
                f"testing. Affected (first 10): {unknown_role[:10]}"
            ),
            "count": len(unknown_role),
        })

    # --- Technical replicate warnings ---
    tech_by_synth: dict[str, list[Any]] = defaultdict(list)
    for obs in observations:
        if _resolve_role(obs) == "technical_replicate":
            sid = obs.get("synthesis_id")
            if sid:
                tech_by_synth[str(sid)].append(obs.get("observation_id"))

    for sid, obs_ids in tech_by_synth.items():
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

    # --- Independence status check ---
    exp_units = _find_experimental_units(observations)
    needs_ind_conf: list[Any] = []
    has_status_confirmed = False
    for unit in exp_units:
        istatus = unit.get("independence_status")
        if istatus is None or istatus not in INDEPENDENCE_STATUSES:
            needs_ind_conf.append(unit.get("observation_id"))
        elif istatus == "confirmed":
            has_status_confirmed = True

    if needs_ind_conf:
        issues.append({
            "severity": "warning",
            "code": "NEEDS_INDEPENDENCE_CONFIRMATION",
            "message": (
                f"{len(needs_ind_conf)} experimental unit(s) have undefined "
                f"independence_status. Scientific independence must be confirmed "
                f"before inferential testing. "
                f"Affected (first 10): {needs_ind_conf[:10]}"
            ),
            "count": len(needs_ind_conf),
        })

    # If no experimental units have confirmed independence, add a structural note
    if exp_units and not has_status_confirmed:
        issues.append({
            "severity": "review",
            "code": "INDEPENDENCE_ASSUMED_NOT_CONFIRMED",
            "message": (
                f"{len(exp_units)} experimental unit(s) identified structurally "
                f"but none have confirmed independence_status. Inference proceeds "
                f"under the assumption of independence."
            ),
        })

    return issues


def _resolve_role(obs: dict[str, Any]) -> str | None:
    """Resolve observation_role, falling back to deprecated replicate_type."""
    role = obs.get("observation_role")
    if role is not None:
        return str(role)
    # Backward compat: map old replicate_type values
    rt = obs.get("replicate_type")
    if rt is not None:
        return _REPLICATE_TYPE_MAP.get(str(rt), "unknown")
    return None


def _find_experimental_units(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return observations whose role is experimental_unit."""
    return [obs for obs in observations if _resolve_role(obs) == "experimental_unit"]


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
                "observation count != independent sample size. "
                "Experimental unit identity is separate from measurement replicate type. "
                "Sub-observations, technical replicates, and repeated measures "
                "are not independent experimental units."
            ),
        }

    all_issues: list[dict[str, Any]] = []

    all_issues.extend(_check_missing_ids(observations))
    all_issues.extend(_check_duplicate_ids(observations))
    all_issues.extend(_check_invalid_levels(observations))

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
    all_issues.extend(_check_observation_roles(observations))

    errors = [i for i in all_issues if i["severity"] == "error"]
    valid = len(errors) == 0

    return {
        "valid": valid,
        "issues": all_issues,
        "summary": _summarize(observations, all_issues),
        "hard_guardrail": (
            "observation count != independent sample size. "
            "Experimental unit identity is separate from measurement replicate type. "
            "Sub-observations, technical replicates, and repeated measures "
            "are not independent experimental units."
        ),
    }


def _summarize(
    observations: list[dict[str, Any]],
    issues: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a structured hierarchy summary."""
    level_counts: dict[str, int] = {}
    for obs in observations:
        level = obs.get("level")
        if level:
            level_counts[level] = level_counts.get(level, 0) + 1

    # Unique synthesis batches
    synthesis_ids: set[str] = set()
    for obs in observations:
        sid = obs.get("synthesis_id")
        if sid is not None:
            synthesis_ids.add(str(sid))

    sample_ids: set[str] = {
        str(obs["sample_id"]) for obs in observations
        if obs.get("sample_id") is not None
    }
    measurement_ids: set[str] = {
        str(obs["measurement_id"]) for obs in observations
        if obs.get("measurement_id") is not None
    }

    # --- Observation role distribution ---
    role_dist: dict[str, int] = {r: 0 for r in OBSERVATION_ROLES}
    for obs in observations:
        role = _resolve_role(obs) or "unknown"
        if role in role_dist:
            role_dist[role] += 1
        else:
            role_dist["unknown"] += 1

    # --- Experimental unit info ---
    exp_units = _find_experimental_units(observations)
    exp_unit_level = _infer_experimental_unit_level(observations, exp_units)
    exp_unit_ids = sorted({str(u["observation_id"]) for u in exp_units})

    # --- Independence status ---
    ind_statuses: dict[str, int] = {"confirmed": 0, "assumed": 0, "needs_confirmation": 0}
    for unit in exp_units:
        s = unit.get("independence_status", "needs_confirmation")
        if s in ind_statuses:
            ind_statuses[s] += 1
        else:
            ind_statuses["needs_confirmation"] += 1

    # Determine overall independence status
    if ind_statuses["needs_confirmation"] > 0 or not exp_units:
        overall_ind_status = "needs_confirmation"
    elif ind_statuses["confirmed"] >= ind_statuses["assumed"]:
        overall_ind_status = "confirmed"
    else:
        overall_ind_status = "assumed"

    # Needs confirmation if any INDEPENDENCE_CONFIRMATION issues exist
    needs_ind_conf = any(
        i["code"] in ("NEEDS_INDEPENDENCE_CONFIRMATION", "UNDETERMINED_OBSERVATION_ROLE")
        for i in issues
        if i["severity"] in ("warning", "critical-review", "review")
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
        "experimental_unit_level": exp_unit_level,
        "experimental_unit_count": len(exp_units),
        "experimental_unit_ids": exp_unit_ids[:50] if exp_unit_ids else None,
        "independence_status": overall_ind_status,
        "independence_status_distribution": ind_statuses,
        "level_distribution": level_counts,
        "observation_role_distribution": role_dist,
        "needs_experimental_unit_confirmation": needs_ind_conf,
        "warning_codes": sorted({
            i["code"] for i in issues
            if i["severity"] in ("warning", "critical-review", "review")
        }),
        "error_codes": sorted({
            i["code"] for i in issues if i["severity"] == "error"
        }),
        "experiment_ids": experiment_ids[:20] if experiment_ids else None,
    }


def _infer_experimental_unit_level(
    observations: list[dict[str, Any]],
    exp_units: list[dict[str, Any]],
) -> str | None:
    """Infer the hierarchy level at which experimental units reside."""
    if exp_units:
        levels = {u.get("level") for u in exp_units if u.get("level")}
        if len(levels) == 1:
            return levels.pop()
        # Multiple levels → return the highest (least nested)
        for level in sorted(LEVEL_ORDER, key=lambda k: LEVEL_ORDER[k]):
            if level in levels:
                return level

    # Heuristic: all observations at synthesis_batch with unique IDs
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
    observation_role_column: str | None = None,
    batch_column: str | None = None,
    operator_column: str | None = None,
    instrument_column: str | None = None,
    response_column: str | None = None,
    time_column: str | None = None,
    cycle_column: str | None = None,
    status_column: str | None = None,
    # Deprecated — mapped to observation_role for backward compat
    replicate_type_column: str | None = None,
    # Explicit experimental-unit override (v0.2 regression hardening)
    experimental_unit_column: str | None = None,
) -> dict[str, Any]:
    """Build and validate a hierarchy from a flat pandas DataFrame.

    Column mappings default to ``None`` (auto-detection from column names).
    Pass explicit column names to override auto-detection.

    ``experimental_unit_column`` explicitly declares the grouping candidate
    for the experimental unit (e.g. ``sample_id`` when treatment is assigned
    at sample level).  It takes precedence over the automatic MOF heuristic
    (synthesis-batch-as-unit).  Python uses the column structurally, but
    scientific independence remains ``assumed`` unless explicitly confirmed
    via an observation-role/independence input — never auto-confirmed.
    """
    syn_col = synthesis_column or _guess_column(df, _SYNTHESIS_CANDIDATES)
    samp_col = sample_column or _guess_column(df, _SAMPLE_CANDIDATES)
    meas_col = measurement_column or _guess_column(df, _MEASUREMENT_CANDIDATES)
    batch_col = batch_column or _guess_column(df, _BATCH_CANDIDATES)
    op_col = operator_column or _guess_column(df, _OPERATOR_CANDIDATES)
    inst_col = instrument_column or _guess_column(df, _INSTRUMENT_CANDIDATES)
    time_col = time_column or _guess_column(df, _TIME_CANDIDATES)

    def _str(val: Any) -> str | None:
        return str(val) if pd.notna(val) else None

    # --- Step 1: Create per-row observations ---
    observations: list[dict[str, Any]] = []
    # Track whether any rows classify as measurement/sample (child of synthesis)
    seen_synth_ids: set[str] = set()
    has_explicit_child_levels = False

    for i, (_, row) in enumerate(df.iterrows()):
        obs_id = (
            str(row[id_column])
            if (id_column and id_column in df.columns and pd.notna(row.get(id_column)))
            else f"row_{i}"
        )
        raw_synth = _str(row[syn_col]) if syn_col and syn_col in df.columns else None
        raw_samp = _str(row[samp_col]) if samp_col and samp_col in df.columns else None
        raw_meas = _str(row[meas_col]) if meas_col and meas_col in df.columns else None

        level = _infer_row_level_for_df(row, df, syn_col, samp_col, meas_col, time_col, cycle_column)

        if level in ("measurement", "sample", "sub_observation"):
            has_explicit_child_levels = True

        if raw_synth:
            seen_synth_ids.add(raw_synth)

        scoped_meas = f"{raw_synth}/{raw_meas}" if raw_meas and raw_synth else raw_meas
        scoped_samp = f"{raw_synth}/{raw_samp}" if raw_samp and raw_synth else raw_samp

        explicit_role = _read_role_column(row, observation_role_column, replicate_type_column)

        obs: dict[str, Any] = {
            "observation_id": obs_id,
            "level": level,
            "parent_id": None,
            "synthesis_id": raw_synth,
            "sample_id": scoped_samp,
            "measurement_id": scoped_meas,
            "observation_role": explicit_role,
            "independence_status": None,
            "batch_id": _str(row[batch_col]) if batch_col and batch_col in df.columns else None,
            "operator": _str(row[op_col]) if op_col and op_col in df.columns else None,
            "instrument": _str(row[inst_col]) if inst_col and inst_col in df.columns else None,
            "time_point": (
                float(row[time_col])
                if (time_col and time_col in df.columns and pd.notna(row.get(time_col)))
                else None
            ),
            "cycle": (
                int(row[cycle_column])
                if (cycle_column and cycle_column in df.columns and pd.notna(row.get(cycle_column)))
                else None
            ),
            "response": (
                float(row[response_column])
                if (response_column and response_column in df.columns
                    and pd.notna(row.get(response_column)))
                else None
            ),
            "status": (
                _str(row[status_column])
                if status_column and status_column in df.columns else None
            ),
        }
        observations.append(obs)

    # --- Step 2: Create synthesis_batch observations for orphan parents ---
    # When rows have measurement / sample identifiers the synthesis_batch
    # level may not be represented by any row.  We synthesise one
    # observation per unique synthesis_id so that child rows can be
    # linked to a genuine experimental unit.
    existing_synth_ids: set[str] = {
        str(o["synthesis_id"])
        for o in observations
        if o.get("level") == "synthesis_batch" and o.get("synthesis_id")
    }
    missing_synth_ids = seen_synth_ids - existing_synth_ids

    if has_explicit_child_levels and missing_synth_ids:
        synth_observations: list[dict[str, Any]] = []
        for synth_id in sorted(missing_synth_ids):
            synth_observations.append({
                "observation_id": f"synthesis_{synth_id}",
                "level": "synthesis_batch",
                "parent_id": None,
                "synthesis_id": synth_id,
                "sample_id": None,
                "measurement_id": None,
                "observation_role": "experimental_unit",
                "independence_status": "assumed",
                "batch_id": None,
                "operator": None,
                "instrument": None,
                "time_point": None,
                "cycle": None,
                "response": None,
                "status": None,
            })
        observations = synth_observations + observations

    _link_parents(observations)
    _auto_detect_roles(observations)

    # Set default independence_status on experimental units
    for obs in observations:
        if _resolve_role(obs) == "experimental_unit":
            if obs.get("independence_status") is None:
                obs["independence_status"] = "assumed"

    # Explicit experimental-unit override — wins over the automatic
    # MOF heuristic when provided.
    override_info: dict[str, Any] | None = None
    if experimental_unit_column is not None:
        observations, override_info = _apply_experimental_unit_override(
            observations, df, experimental_unit_column, syn_col, samp_col, meas_col,
        )

    result = validate(observations)
    if override_info is not None:
        result["summary"]["experimental_unit_override"] = override_info
    if experimental_unit_column is not None and override_info is None:
        # Column could not be mapped to any hierarchy level — surface it
        # instead of silently ignoring the override.
        result["issues"].append({
            "severity": "review",
            "code": "EXPERIMENTAL_UNIT_COLUMN_UNMAPPED",
            "message": (
                f"experimental_unit_column '{experimental_unit_column}' "
                f"does not map 1:1 to any hierarchy level column. "
                f"The override was ignored and the default heuristic applied. "
                f"Declare the column as --sample-column / --synthesis-column "
                f"/ --measurement-column to map it explicitly."
            ),
        })
        result["summary"]["experimental_unit_override"] = {
            "explicit": True,
            "column": experimental_unit_column,
            "level": None,
            "mapped": False,
        }
    return result


def _read_role_column(
    row: pd.Series,
    role_column: str | None,
    legacy_rt_column: str | None,
) -> str | None:
    """Read observation_role from explicit column, falling back to legacy replicate_type."""
    if role_column and role_column in row.index and pd.notna(row.get(role_column)):
        val = str(row[role_column]).strip().lower()
        if val in OBSERVATION_ROLES:
            return val
    if legacy_rt_column and legacy_rt_column in row.index and pd.notna(row.get(legacy_rt_column)):
        val = str(row[legacy_rt_column]).strip().lower()
        return _REPLICATE_TYPE_MAP.get(val, val if val in OBSERVATION_ROLES else None)
    return None


def _infer_row_level_for_df(
    row: pd.Series,
    df: pd.DataFrame,
    syn_col: str | None,
    samp_col: str | None,
    meas_col: str | None,
    time_col: str | None = None,
    cycle_col: str | None = None,
) -> str:
    """Infer hierarchy level for a single DataFrame row.

    Rules (first matching wins):
    1. Has measurement_id → measurement (or sub_observation if same
       measurement_id repeats >1× under the same synthesis).
    2. Has sample_id but no measurement_id → sample.
    3. Has synthesis_id BUT also has time/cycle → measurement (repeated
       measures are always measurement-level).
    4. Has synthesis_id only → synthesis_batch.
    5. Fallback → measurement.
    """
    meas_val = row.get(meas_col) if meas_col and meas_col in df.columns else None
    samp_val = row.get(samp_col) if samp_col and samp_col in df.columns else None
    synth_val = row.get(syn_col) if syn_col and syn_col in df.columns else None

    has_meas = meas_val is not None and pd.notna(meas_val)
    has_samp = samp_val is not None and pd.notna(samp_val)
    has_synth = synth_val is not None and pd.notna(synth_val)

    # Check for time / cycle presence — these make a row measurement-level
    # even when no explicit measurement_id column exists.
    row_has_time = (
        time_col and time_col in df.columns
        and row.get(time_col) is not None
        and pd.notna(row.get(time_col))
    )
    row_has_cycle = (
        cycle_col and cycle_col in df.columns
        and row.get(cycle_col) is not None
        and pd.notna(row.get(cycle_col))
    )
    has_repeated_measure = row_has_time or row_has_cycle

    if has_meas:
        # Sub-observation when the same measurement_id appears multiple
        # times under the same synthesis (e.g. particle rows in SEM).
        if has_synth and syn_col and meas_col:
            meas_count = int(
                ((df[syn_col] == synth_val) & (df[meas_col] == meas_val)).sum()
            )
        elif meas_col:
            meas_count = int((df[meas_col] == meas_val).sum())
        else:
            meas_count = 0
        if meas_count > 1 and (has_synth or has_samp):
            return "sub_observation"
        return "measurement"

    if has_samp:
        return "sample"

    # Repeated-measure rows: have synthesis + time/cycle but no measurement_id
    if has_synth and has_repeated_measure:
        return "measurement"

    if has_synth:
        return "synthesis_batch"

    return "measurement"


def _link_parents(observations: list[dict[str, Any]]) -> None:
    """Wire parent_id links between observations based on ID columns."""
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


def _auto_detect_roles(observations: list[dict[str, Any]]) -> None:
    """Auto-detect observation_role based on hierarchy position and time/cycle.

    Rules (in order of application):
    1. Explicit observation_role or legacy replicate_type → skip
    2. synthesis_batch rows → experimental_unit
    3. Measurements/samples with different time_points under same parent → repeated_measure
    4. Measurements/samples under same parent, same time → technical_replicate
    5. sub_observations → sub_observation
    6. Everything else → unknown
    """
    # Group by synthesis_id for context
    by_synth: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        sid = obs.get("synthesis_id")
        if sid:
            by_synth[str(sid)].append(obs)

    # Step 1: Mark synthesis_batch rows as experimental_units
    for obs in observations:
        if _resolve_role(obs) in OBSERVATION_ROLES - {"unknown"}:
            continue  # already has an explicit role
        if obs.get("level") == "synthesis_batch":
            obs["observation_role"] = "experimental_unit"
            # Set independence_status based on uniqueness
            sid = obs.get("synthesis_id")
            if sid and len(by_synth.get(str(sid), [])) == 1:
                obs["independence_status"] = "assumed"

    # Step 2: Detect repeated_measure vs technical_replicate for child observations
    for sid, group in by_synth.items():
        # Find the parent synthesis_batch observation_id for this group
        parent_obs = next(
            (obs for obs in observations
             if obs.get("level") == "synthesis_batch"
             and str(obs.get("synthesis_id")) == sid),
            None,
        )
        parent_id = parent_obs["observation_id"] if parent_obs else None

        # Collect child observations that need role assignment
        unmarked_children = [
            obs for obs in group
            if _resolve_role(obs) not in (OBSERVATION_ROLES - {"unknown"})
            and obs.get("level") != "synthesis_batch"
        ]

        if not unmarked_children:
            continue

        # Check for time/cycle variation → repeated_measure
        time_values = {obs.get("time_point") for obs in unmarked_children if obs.get("time_point") is not None}
        cycle_values = {obs.get("cycle") for obs in unmarked_children if obs.get("cycle") is not None}

        has_time_variation = len(time_values) > 1
        has_cycle_variation = len(cycle_values) > 1

        if has_time_variation or has_cycle_variation:
            # Group by (time_point, cycle) — each distinct time occasion
            occasions: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
            for obs in unmarked_children:
                key = (obs.get("time_point"), obs.get("cycle"))
                occasions[key].append(obs)

            if len(occasions) > 1:
                # Multiple distinct time/cycle occasions → repeated_measure
                for obs in unmarked_children:
                    if obs.get("observation_role") is None:
                        obs["observation_role"] = "repeated_measure"
                        obs["parent_id"] = parent_id

                # Within each occasion, if multiple measurements → technical_replicate
                for occasion_obs in occasions.values():
                    if len(occasion_obs) > 1:
                        for obs in occasion_obs:
                            obs["observation_role"] = "technical_replicate"
                continue

        # No time variation → all are technical_replicates or sub_observations
        for obs in unmarked_children:
            if obs.get("observation_role") is None:
                if obs.get("level") == "sub_observation":
                    obs["observation_role"] = "sub_observation"
                else:
                    obs["observation_role"] = "technical_replicate"
                obs["parent_id"] = parent_id

    # Step 3: Mark sub_observation level observations
    for obs in observations:
        if _resolve_role(obs) in OBSERVATION_ROLES - {"unknown"}:
            continue
        if obs.get("level") == "sub_observation":
            obs["observation_role"] = "sub_observation"


# ---------------------------------------------------------------------------
# Explicit experimental-unit override (v0.2 regression hardening)
# ---------------------------------------------------------------------------


def _is_one_to_one(a: pd.Series, b: pd.Series) -> bool:
    """True when non-null pairs of ``a``/``b`` map 1:1 in both directions."""
    work = pd.DataFrame({"a": a, "b": b}).dropna()
    if work.empty:
        return False
    return bool(
        (work.groupby("a")["b"].nunique() == 1).all()
        and (work.groupby("b")["a"].nunique() == 1).all()
    )


def _map_eu_column_to_level(
    df: pd.DataFrame,
    eu_col: str,
    syn_col: str | None,
    samp_col: str | None,
    meas_col: str | None,
) -> tuple[str | None, str | None]:
    """Map an explicit experimental-unit column to a hierarchy level.

    Identity mapping first (eu column IS the sample/synthesis/measurement
    column), then a 1:1 value-equivalence fallback (e.g. a 'vial' column
    that labels exactly the same groups as sample_id).  Returns
    ``(level, observation_field)`` or ``(None, None)`` when unmapped.
    """
    if eu_col not in df.columns:
        return None, None
    if eu_col == samp_col:
        return "sample", "sample_id"
    if eu_col == syn_col:
        return "synthesis_batch", "synthesis_id"
    if eu_col == meas_col:
        return "measurement", "measurement_id"
    # Value-equivalence fallback
    eu_series = df[eu_col]
    if samp_col and samp_col in df.columns:
        if _is_one_to_one(eu_series, df[samp_col]):
            return "sample", "sample_id"
    if syn_col and syn_col in df.columns:
        if _is_one_to_one(eu_series, df[syn_col]):
            return "synthesis_batch", "synthesis_id"
    return None, None


def _apply_experimental_unit_override(
    observations: list[dict[str, Any]],
    df: pd.DataFrame,
    eu_col: str,
    syn_col: str | None,
    samp_col: str | None,
    meas_col: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Apply an explicit experimental-unit column override.

    The declared column identifies a grouping candidate that Python may
    use structurally; scientific independence remains ``assumed`` (never
    auto-confirmed).  Upper structural containers (e.g. synthesis batches)
    are demoted to ``container`` metadata so they no longer count as
    independent n for the current claim.

    Returns ``(observations, override_info)``; ``override_info`` is None
    when the column cannot be mapped to a hierarchy level.
    """
    level, field = _map_eu_column_to_level(df, eu_col, syn_col, samp_col, meas_col)
    if level is None:
        return observations, None

    if level == "synthesis_batch":
        # The default heuristic already treats the synthesis column as the
        # experimental unit — record provenance, no restructure needed.
        return observations, {
            "explicit": True, "column": eu_col, "level": level, "mapped": True,
        }

    # Group observations by the mapped unit field (scoped ids).
    units: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        val = obs.get(field)
        if val is not None:
            units[str(val)].append(obs)

    for unit_id, group in units.items():
        candidates = [o for o in group if o.get("level") == level]
        if not candidates:
            # No row sits at the mapped level — synthesize one container
            # observation so the unit exists in the hierarchy.
            parent = next(
                (str(o.get("observation_id")) for o in group
                 if o.get("level") == "synthesis_batch"),
                None,
            )
            first = group[0]
            candidates = [{
                "observation_id": f"{level}_{unit_id}",
                "level": level,
                "parent_id": parent,
                "synthesis_id": first.get("synthesis_id"),
                "sample_id": first.get("sample_id"),
                "measurement_id": first.get("measurement_id"),
                "observation_role": "experimental_unit",
                "independence_status": "assumed",
                "batch_id": None,
                "operator": None,
                "instrument": None,
                "time_point": None,
                "cycle": None,
                "response": None,
                "status": None,
            }]
            observations.append(candidates[0])
        # One experimental unit per unique unit id — technical repeats and
        # repeated occasions can never inflate independent n.
        unit_obs = sorted(candidates, key=lambda o: str(o.get("observation_id")))[0]
        unit_obs["observation_role"] = "experimental_unit"
        unit_obs["independence_status"] = "assumed"

    # Demote upper structural containers: they remain metadata for the
    # current claim, not independent experimental units.
    for obs in observations:
        if obs.get("level") == "synthesis_batch" and _resolve_role(obs) == "experimental_unit":
            obs["observation_role"] = "container"
            obs["independence_status"] = None

    return observations, {
        "explicit": True, "column": eu_col, "level": level, "mapped": True,
    }
