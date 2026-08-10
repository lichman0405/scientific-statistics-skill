"""Tests for experimental hierarchy model and validation (v0.2 Phase 1.1).

Covers: observation_role vs independence_status separation,
experimental unit identification, technical replicate, repeated measure,
sub-observation, and ambiguous independence.
"""

import json
import random

import pandas as pd

from scistat_skill.hierarchy import (
    from_dataframe,
    validate,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _codes(issues: list[dict]) -> set[str]:
    return {i["code"] for i in issues}


# ===================================================================
# Corrected scenarios — experimental unit != observation role
# ===================================================================


# ---------------------------------------------------------------------------
# Scenario G — 2 syntheses x 3 BET technical replicates
# ---------------------------------------------------------------------------


def test_scenario_g_two_syntheses_three_tech_reps():
    """2 independent syntheses, each with 3 BET measurements.
    Must identify: 2 experimental units, 6 technical measurements.
    Independent n = 2, NOT 0, NOT 6."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1", "S2", "S2", "S2"],
        "measurement_id": ["M1", "M2", "M3", "M4", "M5", "M6"],
        "BET": [900, 905, 898, 1000, 1005, 998],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    summary = result["summary"]

    # Structural counts — 6 row observations + 2 synthesised synthesis_batch obs
    assert summary["total_observations"] == 8
    assert summary["number_of_synthesis_batches"] == 2

    # Experimental units
    assert summary["experimental_unit_count"] == 2
    assert summary["experimental_unit_level"] == "synthesis_batch"
    assert summary["experimental_unit_ids"] is not None
    assert len(summary["experimental_unit_ids"]) == 2

    # Observation role distribution
    role_dist = summary["observation_role_distribution"]
    assert role_dist["experimental_unit"] == 2
    assert role_dist["technical_replicate"] == 6

    # Independence status
    assert summary["independence_status"] == "assumed"
    assert summary["independence_status_distribution"]["assumed"] == 2

    # Must warn about technical replicates
    assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in _codes(result["issues"])

    # Must NOT lose experimental unit information
    assert summary["experimental_unit_count"] > 0


def test_scenario_g_no_explicit_measurement_id():
    """2 synthesis IDs x 3 repeated rows, no measurement_id column.
    Without measurement_id each row is a synthesis_batch-level observation;
    6 rows report 6 experimental_units (all assumed independent)."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1", "S2", "S2", "S2"],
        "BET": [900, 905, 898, 1000, 1005, 998],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    summary = result["summary"]
    # No measurement_id → every row is a synthesis_batch → 6 rows, 6 synth obs
    assert summary["total_observations"] == 6
    assert summary["number_of_synthesis_batches"] == 2  # unique synth IDs
    assert summary["experimental_unit_count"] == 6  # one per row
    assert summary["observation_role_distribution"]["experimental_unit"] == 6
    assert summary["independence_status"] == "assumed"


# ---------------------------------------------------------------------------
# Scenario H — repeated time points
# ---------------------------------------------------------------------------


def test_scenario_h_repeated_time_points():
    """3 synthesis units, each measured at Day 0, 1, 3.
    Must identify: 3 experimental units, 9 repeated measures.
    NOT 9 independent units."""
    df = pd.DataFrame({
        "synthesis_id": (
            ["S1", "S1", "S1"] + ["S2", "S2", "S2"] + ["S3", "S3", "S3"]
        ),
        "time_point": [0, 1, 3, 0, 1, 3, 0, 1, 3],
        "BET": [900, 905, 910, 800, 802, 808, 950, 948, 955],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    summary = result["summary"]

    # 9 row observations + 3 synthesised synthesis_batch observations
    assert summary["total_observations"] == 12
    assert summary["number_of_synthesis_batches"] == 3
    assert summary["experimental_unit_count"] == 3

    role_dist = summary["observation_role_distribution"]
    assert role_dist["experimental_unit"] == 3
    assert role_dist["repeated_measure"] >= 6  # measurement rows with time variation

    assert summary["independence_status"] == "assumed"


def test_scenario_h_repeated_cycles():
    """3 synthesis units, each measured at cycle 1, 5, 10."""
    df = pd.DataFrame({
        "synthesis_id": (
            ["S1", "S1", "S1"] + ["S2", "S2", "S2"] + ["S3", "S3", "S3"]
        ),
        "cycle": [1, 5, 10, 1, 5, 10, 1, 5, 10],
        "BET": [900, 905, 910, 800, 802, 808, 950, 948, 955],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    summary = result["summary"]
    assert summary["experimental_unit_count"] == 3
    role_dist = summary["observation_role_distribution"]
    assert role_dist["experimental_unit"] == 3
    assert role_dist["repeated_measure"] >= 6


# ---------------------------------------------------------------------------
# Scenario I — repeated measures + technical replicates
# ---------------------------------------------------------------------------


def test_scenario_i_repeated_measures_with_tech_reps():
    """2 synthesis units, each at Day 0, 1, 3, with 2 measurements per day.
    Must represent: 2 experimental units, nested repeated measures with
    technical replicates."""
    rows = []
    for synth in ["S1", "S2"]:
        for day in [0, 1, 3]:
            for rep in [1, 2]:
                rows.append({
                    "synthesis_id": synth,
                    "time_point": day,
                    "measurement_id": f"{synth}_d{day}_r{rep}",
                    "BET": 900 + random.uniform(-10, 10),
                })
    df = pd.DataFrame(rows)
    result = from_dataframe(df)
    assert result["valid"] is True
    summary = result["summary"]

    # 12 row observations + 2 synthesised synthesis_batch observations
    assert summary["total_observations"] == 14
    assert summary["number_of_synthesis_batches"] == 2
    assert summary["experimental_unit_count"] == 2

    role_dist = summary["observation_role_distribution"]
    assert role_dist["experimental_unit"] == 2
    # Measurements with time variation → some repeated_measure AND technical_replicate
    assert role_dist["repeated_measure"] + role_dist["technical_replicate"] >= 10


# ---------------------------------------------------------------------------
# Scenario J — ambiguous independence
# ---------------------------------------------------------------------------


def test_scenario_j_ambiguous_independence():
    """Clear synthesis IDs but no information about scientific independence.
    Must preserve experimental_unit_count while flagging independence
    as needing confirmation."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit"},
        {"observation_id": "S2", "level": "synthesis_batch",
         "synthesis_id": "S2", "observation_role": "experimental_unit"},
        {"observation_id": "S3", "level": "synthesis_batch",
         "synthesis_id": "S3", "observation_role": "experimental_unit"},
        {"observation_id": "M1", "level": "measurement",
         "synthesis_id": "S1", "parent_id": "S1",
         "measurement_id": "S1/M1", "observation_role": "technical_replicate"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    summary = result["summary"]

    # Structural identification preserved
    assert summary["experimental_unit_count"] == 3
    assert summary["experimental_unit_level"] == "synthesis_batch"

    # Independence needs confirmation (no explicit independence_status)
    assert "NEEDS_INDEPENDENCE_CONFIRMATION" in _codes(result["issues"])
    assert summary["needs_experimental_unit_confirmation"] is True


def test_scenario_j_confirmed_vs_assumed():
    """One unit with confirmed independence, one with assumed.
    Overall status should be 'confirmed' when confirmed >= assumed."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit",
         "independence_status": "confirmed"},
        {"observation_id": "S2", "level": "synthesis_batch",
         "synthesis_id": "S2", "observation_role": "experimental_unit",
         "independence_status": "assumed"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    summary = result["summary"]
    assert summary["experimental_unit_count"] == 2
    assert summary["independence_status"] == "confirmed"
    assert summary["independence_status_distribution"]["confirmed"] == 1
    assert summary["independence_status_distribution"]["assumed"] == 1


# ===================================================================
# Updated Phase 1 tests with corrected semantics
# ===================================================================


# ---------------------------------------------------------------------------
# Scenario A — Correct independent replicates
# ---------------------------------------------------------------------------


def test_scenario_a_independent_syntheses():
    """3 independent synthesis batches, each with 1 BET summary."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3"],
        "BET": [900, 950, 1000],
        "treatment": ["A", "A", "B"],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    summary = result["summary"]
    assert summary["total_observations"] == 3
    assert summary["number_of_synthesis_batches"] == 3
    assert summary["experimental_unit_count"] == 3
    assert summary["experimental_unit_level"] == "synthesis_batch"
    assert summary["observation_role_distribution"]["experimental_unit"] == 3
    assert not summary["needs_experimental_unit_confirmation"]


def test_scenario_a_independent_syntheses_explicit_columns():
    """Same as A, but with explicit column names."""
    df = pd.DataFrame({
        "synth": ["S1", "S2", "S3"],
        "value": [900, 950, 1000],
    })
    result = from_dataframe(df, synthesis_column="synth")
    assert result["valid"] is True
    assert result["summary"]["number_of_synthesis_batches"] == 3
    assert result["summary"]["observation_role_distribution"]["experimental_unit"] == 3


# ---------------------------------------------------------------------------
# Scenario B — BET technical replicates
# ---------------------------------------------------------------------------


def test_scenario_b_technical_replicates():
    """1 synthesis batch with 3 BET technical measurements.
    Must identify: 1 experimental unit, 3 technical measurements."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1"],
        "measurement_id": ["M1", "M2", "M3"],
        "BET": [900, 905, 898],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    summary = result["summary"]
    # 3 measurement rows + 1 synthesised synthesis_batch observation
    assert summary["total_observations"] == 4
    assert summary["number_of_synthesis_batches"] == 1
    assert summary["experimental_unit_count"] == 1

    role_dist = summary["observation_role_distribution"]
    assert role_dist["experimental_unit"] == 1
    assert role_dist["technical_replicate"] == 3

    assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in _codes(result["issues"])


# ---------------------------------------------------------------------------
# Scenario C — SEM nested particles
# ---------------------------------------------------------------------------


def test_scenario_c_sem_nested_particles():
    """2 independent synthesis batches, each with 3 SEM images,
    each with 20 particle measurements. Must report n=2 experimental units,
    not n=120."""
    rows = []
    for batch in ["B1", "B2"]:
        for img in range(1, 4):
            image_id = f"{batch}_img_{img}"
            for particle in range(1, 21):
                rows.append({
                    "synthesis_id": batch,
                    "image_id": image_id,
                    "particle_id": f"{image_id}_p{particle}",
                    "diameter": random.uniform(50, 200),
                })

    df = pd.DataFrame(rows)
    result = from_dataframe(
        df,
        synthesis_column="synthesis_id",
        measurement_column="image_id",
    )
    assert result["valid"] is True
    summary = result["summary"]
    # 120 row observations + 2 synthesised synthesis_batch observations
    assert summary["total_observations"] == 122
    assert summary["number_of_synthesis_batches"] == 2
    assert summary["experimental_unit_count"] == 2
    assert summary["experimental_unit_level"] == "synthesis_batch"

    role_dist = summary["observation_role_distribution"]
    assert role_dist["experimental_unit"] == 2


# ---------------------------------------------------------------------------
# Scenario D — Orphan measurement
# ---------------------------------------------------------------------------


def test_scenario_d_orphan_measurement():
    """A measurement_id references a non-existent parent synthesis."""
    observations = [
        {"observation_id": "M_orphan", "level": "measurement",
         "parent_id": "S_nonexistent", "measurement_id": "M1", "BET": 900},
    ]
    result = validate(observations)
    assert result["valid"] is False
    assert "ORPHAN_OBSERVATION" in _codes(result["issues"])


def test_scenario_d_orphan_no_synthesis_no_parent():
    """A measurement with no parent_id and no synthesis_id."""
    observations = [
        {"observation_id": "M1", "level": "measurement",
         "measurement_id": "M1", "BET": 900},
    ]
    result = validate(observations)
    assert "ORPHAN_OBSERVATION" in _codes(result["issues"])


# ---------------------------------------------------------------------------
# Scenario E — Duplicate identifier
# ---------------------------------------------------------------------------


def test_scenario_e_duplicate_id():
    """Two observations share the same observation_id."""
    observations = [
        {"observation_id": "dup", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit"},
        {"observation_id": "dup", "level": "synthesis_batch",
         "synthesis_id": "S2", "observation_role": "experimental_unit"},
    ]
    result = validate(observations)
    assert result["valid"] is False
    assert "DUPLICATE_OBSERVATION_ID" in _codes(result["issues"])


def test_scenario_e_missing_id():
    """An observation has no observation_id."""
    observations = [
        {"observation_id": "ok", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit"},
        {"level": "measurement", "measurement_id": "M1"},
    ]
    result = validate(observations)
    assert result["valid"] is False
    assert "MISSING_OBSERVATION_ID" in _codes(result["issues"])


# ---------------------------------------------------------------------------
# Scenario F — Ambiguous replicate structure
# ---------------------------------------------------------------------------


def test_scenario_f_ambiguous_structure():
    """Multiple measurements but observation_role is unknown.
    Each row has synthesis_id + measurement_id → synth obs created.
    Both S1 and S2 should be identified as experimental units."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2"],
        "measurement_id": ["M1", "M2"],
        "BET": [900, 910],
    })
    result = from_dataframe(df)
    summary = result["summary"]
    # 2 measurement rows + 2 synthesised synthesis_batch observations
    assert summary["total_observations"] == 4
    assert summary["experimental_unit_count"] == 2
    assert summary["independence_status"] == "assumed"


def test_scenario_f_all_unknown_observation_role():
    """Explicit JSON hierarchy with unknown observation_role."""
    observations = [
        {"observation_id": "o1", "level": "measurement",
         "measurement_id": "M1", "synthesis_id": "S1",
         "observation_role": "unknown"},
        {"observation_id": "o2", "level": "measurement",
         "measurement_id": "M2", "synthesis_id": "S1",
         "observation_role": "unknown"},
    ]
    result = validate(observations)
    assert "UNDETERMINED_OBSERVATION_ROLE" in _codes(result["issues"])


# ---------------------------------------------------------------------------
# Invariant tests
# ---------------------------------------------------------------------------


def test_row_order_invariance():
    """Hierarchy summary should be identical regardless of row order."""
    rows = [
        {"synthesis_id": "S1", "measurement_id": "M1_1", "BET": 900},
        {"synthesis_id": "S1", "measurement_id": "M1_2", "BET": 905},
        {"synthesis_id": "S2", "measurement_id": "M2_1", "BET": 1000},
        {"synthesis_id": "S2", "measurement_id": "M2_2", "BET": 1005},
    ]
    df1 = pd.DataFrame(rows)
    shuffled = rows.copy()
    random.seed(42)
    random.shuffle(shuffled)
    df2 = pd.DataFrame(shuffled)

    r1 = from_dataframe(df1)
    r2 = from_dataframe(df2)

    for key in ("total_observations", "number_of_synthesis_batches",
                "experimental_unit_count", "observation_role_distribution"):
        assert r1["summary"][key] == r2["summary"][key], f"Mismatch in {key}"

    assert _codes(r1["issues"]) == _codes(r2["issues"])


def test_row_order_invariance_json():
    """JSON validate output should be invariant under row shuffling."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit",
         "independence_status": "confirmed"},
        {"observation_id": "S2", "level": "synthesis_batch",
         "synthesis_id": "S2", "observation_role": "experimental_unit",
         "independence_status": "confirmed"},
        {"observation_id": "M1", "level": "measurement",
         "measurement_id": "S1/M1", "synthesis_id": "S1", "parent_id": "S1",
         "observation_role": "technical_replicate"},
        {"observation_id": "M2", "level": "measurement",
         "measurement_id": "S1/M2", "synthesis_id": "S1", "parent_id": "S1",
         "observation_role": "technical_replicate"},
    ]
    shuffled = observations.copy()
    random.seed(42)
    random.shuffle(shuffled)

    r1 = validate(observations)
    r2 = validate(shuffled)

    assert r1["valid"] == r2["valid"]
    assert r1["summary"]["total_observations"] == r2["summary"]["total_observations"]
    assert r1["summary"]["experimental_unit_count"] == r2["summary"]["experimental_unit_count"]
    assert _codes(r1["issues"]) == _codes(r2["issues"])


# ---------------------------------------------------------------------------
# Hierarchy structure validation
# ---------------------------------------------------------------------------


def test_experiment_must_not_have_parent():
    """Experiment level must have null parent_id."""
    observations = [
        {"observation_id": "E1", "level": "experiment",
         "parent_id": "something", "observation_role": "experimental_unit"},
        {"observation_id": "S1", "level": "synthesis_batch",
         "parent_id": "E1", "synthesis_id": "S1",
         "observation_role": "experimental_unit"},
    ]
    result = validate(observations)
    assert "EXPERIMENT_HAS_PARENT" in _codes(result["issues"])


def test_valid_two_level_hierarchy():
    """A simple experiment -> synthesis_batch hierarchy should validate."""
    observations = [
        {"observation_id": "E1", "level": "experiment",
         "observation_role": "experimental_unit",
         "independence_status": "confirmed"},
        {"observation_id": "S1", "level": "synthesis_batch",
         "parent_id": "E1", "synthesis_id": "S1",
         "observation_role": "experimental_unit",
         "independence_status": "assumed"},
        {"observation_id": "S2", "level": "synthesis_batch",
         "parent_id": "E1", "synthesis_id": "S2",
         "observation_role": "experimental_unit",
         "independence_status": "assumed"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    assert result["summary"]["number_of_experiments"] == 1
    assert result["summary"]["number_of_synthesis_batches"] == 2
    assert result["summary"]["experimental_unit_count"] == 3


def test_invalid_hierarchy_order():
    """A measurement cannot be the parent of a synthesis_batch."""
    observations = [
        {"observation_id": "M1", "level": "measurement",
         "observation_role": "technical_replicate"},
        {"observation_id": "S1", "level": "synthesis_batch",
         "parent_id": "M1", "synthesis_id": "S1",
         "observation_role": "experimental_unit"},
    ]
    result = validate(observations)
    assert "INVALID_HIERARCHY_ORDER" in _codes(result["issues"])


def test_invalid_level():
    """Unknown hierarchy levels should be rejected."""
    observations = [
        {"observation_id": "x", "level": "not_a_valid_level",
         "observation_role": "unknown"},
    ]
    result = validate(observations)
    assert "INVALID_LEVEL" in _codes(result["issues"])


def test_empty_observations():
    """Empty observation list returns not valid."""
    result = validate([])
    assert result["valid"] is False
    assert "EMPTY_HIERARCHY" in _codes(result["issues"])
    assert result["summary"]["total_observations"] == 0


def test_cycle_detection():
    """A -> B -> A creates a cycle."""
    observations = [
        {"observation_id": "A", "level": "experiment",
         "parent_id": "B", "observation_role": "experimental_unit"},
        {"observation_id": "B", "level": "synthesis_batch",
         "parent_id": "A", "synthesis_id": "S1",
         "observation_role": "experimental_unit"},
    ]
    result = validate(observations)
    assert "HIERARCHY_CYCLE" in _codes(result["issues"])


# ---------------------------------------------------------------------------
# Cross-mapping detection
# ---------------------------------------------------------------------------


def test_measurement_mapped_to_multiple_syntheses():
    """A measurement_id cannot belong to multiple synthesis_ids."""
    observations = [
        {"observation_id": "M1", "level": "measurement",
         "measurement_id": "M1", "synthesis_id": "S1",
         "observation_role": "technical_replicate"},
        {"observation_id": "M2", "level": "measurement",
         "measurement_id": "M1", "synthesis_id": "S2",
         "observation_role": "technical_replicate"},
    ]
    result = validate(observations)
    assert "MEASUREMENT_MAPPED_TO_MULTIPLE_SYNTHESES" in _codes(result["issues"])


# ---------------------------------------------------------------------------
# from_dataframe tests
# ---------------------------------------------------------------------------


def test_from_dataframe_auto_detect_synthesis():
    """Auto-detection should find synthesis_id column."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3"],
        "BET": [100, 200, 300],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    assert result["summary"]["number_of_synthesis_batches"] == 3
    assert result["summary"]["experimental_unit_count"] == 3


def test_from_dataframe_auto_detect_with_measurements():
    """Auto-detection with synthesis_id and measurement_id.
    3 rows + 2 synthesised synthesis_batch observations = 5 total."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S2"],
        "measurement_id": ["M1", "M2", "M3"],
        "BET": [100, 105, 200],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    assert result["summary"]["number_of_synthesis_batches"] == 2
    assert result["summary"]["experimental_unit_count"] == 2
    assert result["summary"]["total_observations"] == 5  # 3 row + 2 synth
    assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in _codes(result["issues"])


def test_from_dataframe_with_batch_and_operator():
    """Batch and operator columns should be included in observations."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2"],
        "batch": ["B1", "B2"],
        "operator": ["Alice", "Bob"],
        "BET": [100, 200],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    assert result["summary"]["number_of_synthesis_batches"] == 2
    assert result["summary"]["experimental_unit_count"] == 2


def test_from_dataframe_all_explicit_columns():
    """Pass every optional column explicitly."""
    df = pd.DataFrame({
        "row_id": ["R1", "R2"],
        "synth": ["S1", "S2"],
        "samp": ["SP1", "SP2"],
        "meas": ["M1", "M2"],
        "role": ["experimental_unit", "experimental_unit"],
        "batch_col": ["B1", "B2"],
        "op": ["Alice", "Bob"],
        "inst": ["SEM1", "SEM2"],
        "resp": [1.5, 2.5],
        "t": [0.0, 1.0],
        "cyc": [1, 2],
        "stat": ["SUCCESS", "NO_PRODUCT"],
    })
    result = from_dataframe(
        df,
        id_column="row_id",
        synthesis_column="synth",
        sample_column="samp",
        measurement_column="meas",
        observation_role_column="role",
        batch_column="batch_col",
        operator_column="op",
        instrument_column="inst",
        response_column="resp",
        time_column="t",
        cycle_column="cyc",
        status_column="stat",
    )
    assert result["valid"] is True
    assert result["summary"]["number_of_synthesis_batches"] == 2
    assert result["summary"]["experimental_unit_count"] == 4  # 2 synth obs + 2 explicit row units


# ---------------------------------------------------------------------------
# Backward compatibility — legacy replicate_type
# ---------------------------------------------------------------------------


def test_legacy_replicate_type_mapped_to_experimental_unit():
    """replicate_type='independent' maps to observation_role='experimental_unit'."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "replicate_type": "independent"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    assert result["summary"]["experimental_unit_count"] == 1
    assert result["summary"]["observation_role_distribution"]["experimental_unit"] == 1


def test_legacy_replicate_type_mapped_to_technical():
    """replicate_type='technical' maps to observation_role='technical_replicate'."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "replicate_type": "independent",
         "independence_status": "confirmed"},
        {"observation_id": "M1", "level": "measurement",
         "synthesis_id": "S1", "parent_id": "S1",
         "measurement_id": "S1/M1", "replicate_type": "technical"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    role_dist = result["summary"]["observation_role_distribution"]
    assert role_dist["experimental_unit"] == 1
    assert role_dist["technical_replicate"] == 1


def test_legacy_replicate_type_column_in_df():
    """Legacy --replicate-type-column still works in from_dataframe."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2"],
        "repl_type": ["independent", "independent"],
        "BET": [100, 200],
    })
    result = from_dataframe(df, replicate_type_column="repl_type")
    assert result["valid"] is True
    assert result["summary"]["experimental_unit_count"] == 2


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_single_row():
    """A single observation is valid."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit",
         "independence_status": "confirmed"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    assert result["summary"]["total_observations"] == 1
    assert result["summary"]["experimental_unit_count"] == 1


def test_all_same_synthesis_with_explicit_technical():
    """All measurements explicitly technical, parent explicit experimental unit."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit",
         "independence_status": "confirmed"},
        {"observation_id": "M1", "level": "measurement",
         "synthesis_id": "S1", "measurement_id": "S1/M1", "parent_id": "S1",
         "observation_role": "technical_replicate"},
        {"observation_id": "M2", "level": "measurement",
         "synthesis_id": "S1", "measurement_id": "S1/M2", "parent_id": "S1",
         "observation_role": "technical_replicate"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    assert result["summary"]["experimental_unit_count"] == 1
    role_dist = result["summary"]["observation_role_distribution"]
    assert role_dist["technical_replicate"] == 2
    assert role_dist["experimental_unit"] == 1


def test_deterministic_output():
    """Same input should produce identical output."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit",
         "independence_status": "confirmed"},
        {"observation_id": "S2", "level": "synthesis_batch",
         "synthesis_id": "S2", "observation_role": "experimental_unit",
         "independence_status": "confirmed"},
        {"observation_id": "M1", "level": "measurement",
         "synthesis_id": "S1", "measurement_id": "S1/M1", "parent_id": "S1",
         "observation_role": "technical_replicate"},
    ]
    r1 = validate(observations)
    r2 = validate(observations)
    assert r1 == r2


# ---------------------------------------------------------------------------
# Sub-observation semantics
# ---------------------------------------------------------------------------


def test_sub_observation_role():
    """Explicit sub_observation role is preserved."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "observation_role": "experimental_unit"},
        {"observation_id": "IMG1", "level": "measurement",
         "synthesis_id": "S1", "parent_id": "S1",
         "measurement_id": "S1/IMG1", "observation_role": "technical_replicate"},
        {"observation_id": "P1", "level": "sub_observation",
         "synthesis_id": "S1", "parent_id": "IMG1",
         "measurement_id": "S1/IMG1", "observation_role": "sub_observation"},
        {"observation_id": "P2", "level": "sub_observation",
         "synthesis_id": "S1", "parent_id": "IMG1",
         "measurement_id": "S1/IMG1", "observation_role": "sub_observation"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    role_dist = result["summary"]["observation_role_distribution"]
    assert role_dist["experimental_unit"] == 1
    assert role_dist["sub_observation"] == 2


# ---------------------------------------------------------------------------
# CLI integration tests
# ---------------------------------------------------------------------------


def test_cli_hierarchy_csv(tmp_path):
    """CLI hierarchy command with CSV input."""
    from scistat_skill.cli import main

    data = tmp_path / "d.csv"
    data.write_text("synthesis_id,BET\nS1,900\nS2,1000\nS3,950\n", encoding="utf-8")
    out = tmp_path / "result.json"
    rc = main(["hierarchy", str(data), "--output", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["valid"] is True
    assert payload["summary"]["number_of_synthesis_batches"] == 3
    assert payload["summary"]["experimental_unit_count"] == 3


def test_cli_hierarchy_json_explicit(tmp_path):
    """CLI hierarchy command with explicit JSON hierarchy."""
    from scistat_skill.cli import main

    hierarchy = {
        "schema_version": "0.2",
        "observations": [
            {"observation_id": "S1", "level": "synthesis_batch",
             "synthesis_id": "S1", "observation_role": "experimental_unit",
             "independence_status": "confirmed"},
            {"observation_id": "S2", "level": "synthesis_batch",
             "synthesis_id": "S2", "observation_role": "experimental_unit",
             "independence_status": "confirmed"},
        ],
    }
    data = tmp_path / "h.json"
    data.write_text(json.dumps(hierarchy), encoding="utf-8")
    out = tmp_path / "result.json"
    rc = main(["hierarchy", str(data), "--output", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["valid"] is True
    assert payload["summary"]["number_of_synthesis_batches"] == 2
    assert payload["summary"]["experimental_unit_count"] == 2


def test_cli_hierarchy_technical_replicates_csv(tmp_path):
    """CLI hierarchy detects technical replicates in CSV.
    4 rows + 2 synthesised synthesis_batch observations = 6 total."""
    from scistat_skill.cli import main

    data = tmp_path / "d.csv"
    data.write_text(
        "synthesis_id,measurement_id,BET\n"
        "S1,M1,900\nS1,M2,905\nS1,M3,898\n"
        "S2,M4,1000\n",
        encoding="utf-8",
    )
    out = tmp_path / "result.json"
    rc = main(["hierarchy", str(data), "--output", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    codes = {i["code"] for i in payload["issues"]}
    assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in codes
    assert payload["summary"]["number_of_synthesis_batches"] == 2
    assert payload["summary"]["experimental_unit_count"] == 2
    assert payload["summary"]["total_observations"] == 6  # 4 rows + 2 synth


# ---------------------------------------------------------------------------
# Integration with QC
# ---------------------------------------------------------------------------


def test_hierarchy_integrates_with_qc():
    """Hierarchy findings and QC findings should be consistent."""
    from scistat_skill.qc import inspect_dataframe

    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S2"],
        "measurement_id": ["M1", "M2", "M3"],
        "BET": [900, 905, 1000],
    })

    qc_result = inspect_dataframe(df)
    qc_codes = {r["code"] for r in qc_result["risks"]}
    assert "PSEUDOREPLICATION_RISK" in qc_codes

    hier_result = from_dataframe(df)
    hier_codes = {i["code"] for i in hier_result["issues"]}
    assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in hier_codes

    assert hier_result["summary"]["total_observations"] == 5  # 3 rows + 2 synth
    assert hier_result["summary"]["number_of_synthesis_batches"] == 2
    assert hier_result["summary"]["experimental_unit_count"] == 2


def test_hierarchy_and_qc_independent_data():
    """For truly independent data, QC should not flag pseudo-replication."""
    from scistat_skill.qc import inspect_dataframe

    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3"],
        "BET": [900, 950, 1000],
    })

    qc_result = inspect_dataframe(df)
    qc_codes = {r["code"] for r in qc_result["risks"]}
    assert "PSEUDOREPLICATION_RISK" not in qc_codes

    hier_result = from_dataframe(df)
    assert hier_result["valid"] is True
    assert hier_result["summary"]["number_of_synthesis_batches"] == 3
    assert hier_result["summary"]["experimental_unit_count"] == 3
    assert hier_result["summary"]["observation_role_distribution"]["experimental_unit"] == 3


# ===================================================================
# E1 — Explicit experimental-unit override (P0-2 regression hardening)
# ===================================================================


def _longitudinal_sample_fixture() -> pd.DataFrame:
    """Longitudinal synthetic fixture: 2 synthesis batches, 4 samples,
    treatment assigned at sample level, storage days 0/1/7 with two
    technical repeats per sample per day (24 rows)."""
    rows = []
    sample_assignments = [
        ("B1", "S1", "Control"), ("B1", "S2", "Treatment"),
        ("B2", "S3", "Control"), ("B2", "S4", "Treatment"),
    ]
    for synth, sample, trt in sample_assignments:
        for day in (0, 1, 7):
            for rep in (1, 2):
                rows.append({
                    "synthesis_batch": synth,
                    "sample_id": sample,
                    "treatment": trt,
                    "storage_day": day,
                    "response": float(100.0 + 5.0 * day + 10.0 * (trt == "Treatment") + rep),
                })
    return pd.DataFrame(rows)


def test_e1_explicit_sample_unit_override():
    """--experimental-unit-column sample_id → 4 experimental units at
    sample level; technical repeats and repeated occasions must not
    inflate independent n."""
    df = _longitudinal_sample_fixture()
    result = from_dataframe(
        df,
        synthesis_column="synthesis_batch",
        sample_column="sample_id",
        time_column="storage_day",
        experimental_unit_column="sample_id",
    )
    assert result["valid"] is True
    s = result["summary"]
    # Independent n = 4 samples, NOT 2 synthesis batches, NOT 24 rows
    assert s["experimental_unit_count"] == 4
    assert s["experimental_unit_level"] == "sample"
    assert s["number_of_synthesis_batches"] == 2
    # Observation count stays separated from independent n
    assert s["total_observations"] != s["experimental_unit_count"]
    # Repeated occasions / technical repeats are not units
    assert s["observation_role_distribution"]["experimental_unit"] == 4
    # Independence is structurally ASSUMED, never auto-confirmed
    assert s["independence_status"] == "assumed"
    # Provenance recorded
    assert s["experimental_unit_override"]["explicit"] is True
    assert s["experimental_unit_override"]["column"] == "sample_id"
    assert s["experimental_unit_override"]["level"] == "sample"


def test_e1_no_override_keeps_synthesis_default():
    """Without the override the v0.2 default (synthesis batch as unit)
    is preserved — backward compatibility."""
    df = _longitudinal_sample_fixture()
    result = from_dataframe(
        df,
        synthesis_column="synthesis_batch",
        sample_column="sample_id",
        time_column="storage_day",
    )
    s = result["summary"]
    assert s["experimental_unit_count"] == 2
    assert s["experimental_unit_level"] == "synthesis_batch"
    assert "experimental_unit_override" not in s


def test_e1_synthesis_becomes_container_metadata():
    """Under the sample override, synthesis batches are demoted to
    upper-level container metadata and no longer count as units."""
    df = _longitudinal_sample_fixture()
    result = from_dataframe(
        df,
        synthesis_column="synthesis_batch",
        sample_column="sample_id",
        time_column="storage_day",
        experimental_unit_column="sample_id",
    )
    dist = result["summary"]["observation_role_distribution"]
    assert dist["container"] == 2
    # Only the 4 sample units carry experimental_unit role
    assert dist["experimental_unit"] == 4


def test_e1_technical_repeats_do_not_inflate_units():
    """Duplicating every technical repeat must not change the number of
    experimental units under the explicit sample override."""
    df = _longitudinal_sample_fixture()
    doubled = pd.concat([df, df], ignore_index=True)
    r1 = from_dataframe(
        df, synthesis_column="synthesis_batch", sample_column="sample_id",
        time_column="storage_day", experimental_unit_column="sample_id",
    )
    r2 = from_dataframe(
        doubled, synthesis_column="synthesis_batch", sample_column="sample_id",
        time_column="storage_day", experimental_unit_column="sample_id",
    )
    assert r1["summary"]["experimental_unit_count"] == 4
    assert r2["summary"]["experimental_unit_count"] == 4
    assert r2["summary"]["experimental_unit_level"] == "sample"


# ===================================================================
# E2 — Column-name heuristics + CLI (P1-1 / P0-3)
# ===================================================================


def test_e2_column_name_heuristics():
    """'synthesis_batch' is batch/block-like metadata; storage/elapsed
    time names are time-like. Heuristics must improve recognition, never
    force scientific decisions."""
    from scistat_skill.hierarchy import (
        _BATCH_CANDIDATES,
        _SYNTHESIS_CANDIDATES,
        _TIME_CANDIDATES,
        _guess_column,
    )
    df = pd.DataFrame({
        "synthesis_batch": ["B1", "B1", "B2", "B2"],
        "sample_id": ["S1", "S2", "S3", "S4"],
        "storage_day": [0, 1, 0, 1],
        "response": [1.0, 2.0, 3.0, 4.0],
    })
    for name in ("synthesis_batch", "experimental_batch", "block", "block_id"):
        assert name in _BATCH_CANDIDATES
    assert "synthesis_batch" not in _SYNTHESIS_CANDIDATES
    for name in ("storage_day", "storage_time", "elapsed_day", "elapsed_time"):
        assert name in _TIME_CANDIDATES
    # Auto-detection behavior with only those columns present
    assert _guess_column(df, _SYNTHESIS_CANDIDATES) is None
    assert _guess_column(df, _BATCH_CANDIDATES) == "synthesis_batch"
    assert _guess_column(df, _TIME_CANDIDATES) == "storage_day"


def test_cli_hierarchy_experimental_unit_column(tmp_path):
    """CLI: hierarchy --experimental-unit-column sample_id → 4 units at
    sample level, strict JSON output."""
    import json as _json

    from scistat_skill.cli import main

    df = _longitudinal_sample_fixture()
    path = tmp_path / "longitudinal.csv"
    df.to_csv(path, index=False)
    out = tmp_path / "hier.json"
    rc = main([
        "hierarchy", str(path),
        "--synthesis-column", "synthesis_batch",
        "--sample-column", "sample_id",
        "--time-column", "storage_day",
        "--experimental-unit-column", "sample_id",
        "--output", str(out),
    ])
    assert rc == 0
    payload = _json.loads(out.read_text(encoding="utf-8"))
    assert payload["summary"]["experimental_unit_count"] == 4
    assert payload["summary"]["experimental_unit_level"] == "sample"
    assert payload["summary"]["experimental_unit_override"]["column"] == "sample_id"


# ===================================================================
# F3 — Schema / runtime consistency (independent review fix)
# ===================================================================


def _load_hierarchy_schema():
    import json as _json
    from pathlib import Path

    schema_path = Path(__file__).resolve().parents[1] / "schemas" / "hierarchy.schema.json"
    return _json.loads(schema_path.read_text(encoding="utf-8"))


def test_f3_schema_observation_role_enum_contains_container():
    """schemas/hierarchy.schema.json must include 'container' in the
    observation_role enum, matching hierarchy.py's OBSERVATION_ROLES."""
    schema = _load_hierarchy_schema()
    role_enum = schema["properties"]["observations"]["items"]["properties"]["observation_role"]["enum"]
    assert "container" in role_enum
    # Existing roles remain valid
    for role in ("experimental_unit", "technical_replicate",
                 "repeated_measure", "sub_observation", "unknown", None):
        assert role in role_enum
    # schema_version stays 0.2
    assert schema["properties"]["schema_version"]["const"] == "0.2"


def test_f3_schema_validates_container_payload():
    """A hierarchy payload with observation_role='container' must satisfy
    the schema contract.

    Verified WITHOUT the jsonschema dependency (the CI test environment
    has no such package): required fields, enums, and property types are
    checked against the schema JSON directly.
    """
    schema = _load_hierarchy_schema()
    payload = {
        "schema_version": "0.2",
        "observations": [
            {
                "observation_id": "synthesis_B1",
                "level": "synthesis_batch",
                "parent_id": None,
                "synthesis_id": "B1",
                "sample_id": None,
                "measurement_id": None,
                "observation_role": "container",
                "independence_status": None,
                "batch_id": None,
                "operator": None,
                "instrument": None,
                "time_point": None,
                "cycle": None,
                "response": None,
                "status": None,
            },
            {
                "observation_id": "S1",
                "level": "sample",
                "parent_id": "synthesis_B1",
                "synthesis_id": "B1",
                "sample_id": "B1/S1",
                "measurement_id": None,
                "observation_role": "experimental_unit",
                "independence_status": "assumed",
                "batch_id": None,
                "operator": None,
                "instrument": None,
                "time_point": None,
                "cycle": None,
                "response": 10.0,
                "status": "SUCCESS",
            },
        ],
    }
    # Direct contract check (no jsonschema dependency): required fields,
    # enums, and property types are verified against the schema JSON.
    item_props = schema["properties"]["observations"]["items"]
    level_enum = item_props["properties"]["level"]["enum"]
    role_enum = item_props["properties"]["observation_role"]["enum"]
    ind_enum = item_props["properties"]["independence_status"]["enum"]

    assert payload["schema_version"] == schema["properties"]["schema_version"]["const"]
    assert len(payload["observations"]) >= schema["properties"]["observations"]["minItems"]

    for obs in payload["observations"]:
        # Required observation fields
        for req in item_props["required"]:
            assert req in obs, f"missing required observation field: {req}"
        # observation_id: string or integer
        assert isinstance(obs["observation_id"], (str, int))
        # level enum
        assert obs["level"] in level_enum, f"level {obs['level']!r} not in enum"
        # observation_role enum — container is part of the contract
        assert obs["observation_role"] in role_enum, (
            f"observation_role {obs['observation_role']!r} not in enum"
        )
        # independence_status enum (null allowed for non-unit observations)
        assert obs["independence_status"] in ind_enum
        # container semantics: NOT an independent unit — independence null
        if obs["observation_role"] == "container":
            assert obs["independence_status"] is None
