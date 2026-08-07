"""Tests for experimental hierarchy model and validation (v0.2 Phase 1)."""

import json
import random

import pandas as pd
import pytest

from scistat_skill.hierarchy import (
    LEVEL_ORDER,
    VALID_LEVELS,
    VALID_REPLICATE_TYPES,
    from_dataframe,
    validate,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _codes(issues: list[dict]) -> set[str]:
    return {i["code"] for i in issues}


def _code_issues(issues: list[dict], code: str) -> list[dict]:
    return [i for i in issues if i["code"] == code]


# ---------------------------------------------------------------------------
# Scenario A — Correct independent replicates
# ---------------------------------------------------------------------------


def test_scenario_a_independent_syntheses():
    """3 independent synthesis batches, each with 1 BET summary.
    Should identify independent n = 3."""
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
    assert summary["independent_unit_level"] == "synthesis_batch"
    assert summary["replicate_type_distribution"]["independent"] == 3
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
    assert result["summary"]["replicate_type_distribution"]["independent"] == 3


# ---------------------------------------------------------------------------
# Scenario B — BET technical replicates
# ---------------------------------------------------------------------------


def test_scenario_b_technical_replicates():
    """1 synthesis batch with 3 BET technical measurements.
    Must identify independent synthesis n = 1, not n = 3."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1"],
        "measurement_id": ["M1", "M2", "M3"],
        "BET": [900, 905, 898],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    summary = result["summary"]
    # 3 observations total, but only 1 independent synthesis
    assert summary["total_observations"] == 3
    assert summary["number_of_synthesis_batches"] == 1
    # Should detect technical replicates
    assert summary["replicate_type_distribution"]["technical"] >= 2
    assert summary["replicate_type_distribution"]["independent"] <= 1
    # Should have a warning about technical replicates not being independent
    assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in _codes(result["issues"])
    tech_warnings = _code_issues(result["issues"], "TECHNICAL_REPLICATES_NOT_INDEPENDENT")
    assert any("S1" in str(w.get("synthesis_id", "")) for w in tech_warnings)
    assert any(w.get("technical_replicate_count", 0) >= 2 for w in tech_warnings)


# ---------------------------------------------------------------------------
# Scenario C — SEM nested particles
# ---------------------------------------------------------------------------


def test_scenario_c_sem_nested_particles():
    """2 independent synthesis batches, each with 3 SEM images,
    each with 20 particle measurements. Must preserve hierarchy,
    not report n = 120."""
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
    assert summary["total_observations"] == 120
    # Only 2 independent synthesis batches
    assert summary["number_of_synthesis_batches"] == 2
    # Most observations should be marked as technical/sub_observation
    rt = summary["replicate_type_distribution"]
    assert rt["independent"] <= 2  # at most 2 independent (one per batch)
    # Should NOT say n=120 independent
    assert summary["independent_unit_level"] != "sub_observation"
    # Should warn about pseudo-replication risk
    assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in _codes(result["issues"])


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
    # Should have orphan warning
    assert "ORPHAN_OBSERVATION" in _codes(result["issues"])


# ---------------------------------------------------------------------------
# Scenario E — Duplicate identifier
# ---------------------------------------------------------------------------


def test_scenario_e_duplicate_id():
    """Two observations share the same observation_id."""
    observations = [
        {"observation_id": "dup", "level": "synthesis_batch",
         "synthesis_id": "S1", "replicate_type": "independent"},
        {"observation_id": "dup", "level": "synthesis_batch",
         "synthesis_id": "S2", "replicate_type": "independent"},
    ]
    result = validate(observations)
    assert result["valid"] is False
    assert "DUPLICATE_OBSERVATION_ID" in _codes(result["issues"])


def test_scenario_e_missing_id():
    """An observation has no observation_id."""
    observations = [
        {"observation_id": "ok", "level": "synthesis_batch",
         "synthesis_id": "S1", "replicate_type": "independent"},
        {"level": "measurement", "measurement_id": "M1"},
    ]
    result = validate(observations)
    assert result["valid"] is False
    assert "MISSING_OBSERVATION_ID" in _codes(result["issues"])


# ---------------------------------------------------------------------------
# Scenario F — Ambiguous replicate structure
# ---------------------------------------------------------------------------


def test_scenario_f_ambiguous_structure():
    """Multiple measurements but no way to determine independent unit.
    Must require experimental unit confirmation."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2"],
        "measurement_id": ["M1", "M2"],
        "BET": [900, 910],
    })
    result = from_dataframe(df)
    summary = result["summary"]
    assert summary["needs_experimental_unit_confirmation"] is True
    assert "NEEDS_EXPERIMENTAL_UNIT_CONFIRMATION" in _codes(result["issues"])


def test_scenario_f_all_unknown_replicate_types():
    """Observations with no explicit replicate_type."""
    observations = [
        {"observation_id": "o1", "level": "measurement",
         "measurement_id": "M1", "synthesis_id": "S1"},
        {"observation_id": "o2", "level": "measurement",
         "measurement_id": "M2", "synthesis_id": "S1"},
    ]
    result = validate(observations)
    assert result["summary"]["needs_experimental_unit_confirmation"] is True
    assert "NEEDS_EXPERIMENTAL_UNIT_CONFIRMATION" in _codes(result["issues"])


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

    # Summary fields that must be invariant
    for key in ("total_observations", "number_of_synthesis_batches",
                "replicate_type_distribution"):
        assert r1["summary"][key] == r2["summary"][key], f"Mismatch in {key}"

    # Same warnings should appear
    assert _codes(r1["issues"]) == _codes(r2["issues"])


def test_row_order_invariance_json():
    """JSON validate output should be invariant under row shuffling."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "replicate_type": "independent"},
        {"observation_id": "S2", "level": "synthesis_batch",
         "synthesis_id": "S2", "replicate_type": "independent"},
        {"observation_id": "M1", "level": "measurement",
         "measurement_id": "M1", "synthesis_id": "S1", "parent_id": "S1",
         "replicate_type": "technical"},
        {"observation_id": "M2", "level": "measurement",
         "measurement_id": "M2", "synthesis_id": "S1", "parent_id": "S1",
         "replicate_type": "technical"},
    ]
    shuffled = observations.copy()
    random.seed(42)
    random.shuffle(shuffled)

    r1 = validate(observations)
    r2 = validate(shuffled)

    assert r1["valid"] == r2["valid"]
    assert r1["summary"]["total_observations"] == r2["summary"]["total_observations"]
    assert r1["summary"]["number_of_synthesis_batches"] == r2["summary"]["number_of_synthesis_batches"]
    assert _codes(r1["issues"]) == _codes(r2["issues"])


# ---------------------------------------------------------------------------
# Hierarchy structure validation
# ---------------------------------------------------------------------------


def test_experiment_must_not_have_parent():
    """Experiment level must have null parent_id."""
    observations = [
        {"observation_id": "E1", "level": "experiment",
         "parent_id": "something", "replicate_type": "independent"},
        {"observation_id": "S1", "level": "synthesis_batch",
         "parent_id": "E1", "synthesis_id": "S1", "replicate_type": "independent"},
    ]
    result = validate(observations)
    assert "EXPERIMENT_HAS_PARENT" in _codes(result["issues"])


def test_valid_two_level_hierarchy():
    """A simple experiment → synthesis_batch hierarchy should validate."""
    observations = [
        {"observation_id": "E1", "level": "experiment",
         "replicate_type": "independent"},
        {"observation_id": "S1", "level": "synthesis_batch",
         "parent_id": "E1", "synthesis_id": "S1", "replicate_type": "independent"},
        {"observation_id": "S2", "level": "synthesis_batch",
         "parent_id": "E1", "synthesis_id": "S2", "replicate_type": "independent"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    assert result["summary"]["number_of_experiments"] == 1
    assert result["summary"]["number_of_synthesis_batches"] == 2


def test_invalid_hierarchy_order():
    """A measurement cannot be the parent of a synthesis_batch."""
    observations = [
        {"observation_id": "M1", "level": "measurement",
         "replicate_type": "technical"},
        {"observation_id": "S1", "level": "synthesis_batch",
         "parent_id": "M1", "synthesis_id": "S1", "replicate_type": "independent"},
    ]
    result = validate(observations)
    assert "INVALID_HIERARCHY_ORDER" in _codes(result["issues"])


def test_invalid_level():
    """Unknown hierarchy levels should be rejected."""
    observations = [
        {"observation_id": "x", "level": "not_a_valid_level",
         "replicate_type": "unknown"},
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
         "parent_id": "B", "replicate_type": "independent"},
        {"observation_id": "B", "level": "synthesis_batch",
         "parent_id": "A", "synthesis_id": "S1", "replicate_type": "independent"},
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
         "replicate_type": "technical"},
        {"observation_id": "M2", "level": "measurement",
         "measurement_id": "M1", "synthesis_id": "S2",
         "replicate_type": "technical"},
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


def test_from_dataframe_auto_detect_with_measurements():
    """Auto-detection with synthesis_id and measurement_id."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S2"],
        "measurement_id": ["M1", "M2", "M3"],
        "BET": [100, 105, 200],
    })
    result = from_dataframe(df)
    assert result["valid"] is True
    assert result["summary"]["number_of_synthesis_batches"] == 2
    # S1 has 2 measurements → technical replicates warning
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


def test_from_dataframe_all_explicit_columns():
    """Pass every optional column explicitly."""
    df = pd.DataFrame({
        "row_id": ["R1", "R2"],
        "synth": ["S1", "S2"],
        "samp": ["SP1", "SP2"],
        "meas": ["M1", "M2"],
        "repl": ["independent", "technical"],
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
        replicate_type_column="repl",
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


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_single_row():
    """A single observation is valid."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "replicate_type": "independent"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    assert result["summary"]["total_observations"] == 1
    assert result["summary"]["number_of_synthesis_batches"] == 1


def test_all_same_synthesis_with_explicit_technical():
    """If all observations explicitly marked as technical, no independent unit confusion."""
    observations = [
        {"observation_id": "M1", "level": "measurement",
         "synthesis_id": "S1", "replicate_type": "technical"},
        {"observation_id": "M2", "level": "measurement",
         "synthesis_id": "S1", "replicate_type": "technical"},
    ]
    result = validate(observations)
    assert result["valid"] is True
    assert result["summary"]["replicate_type_distribution"]["technical"] == 2
    assert result["summary"]["replicate_type_distribution"]["independent"] == 0
    # Still needs confirmation because no independent unit is defined
    # (this is the correct behavior — without at least one independent observation,
    #  you can't do inference)


def test_deterministic_output():
    """Same input should produce identical output."""
    observations = [
        {"observation_id": "S1", "level": "synthesis_batch",
         "synthesis_id": "S1", "replicate_type": "independent"},
        {"observation_id": "S2", "level": "synthesis_batch",
         "synthesis_id": "S2", "replicate_type": "independent"},
        {"observation_id": "M1", "level": "measurement",
         "synthesis_id": "S1", "measurement_id": "M1", "parent_id": "S1",
         "replicate_type": "technical"},
    ]
    r1 = validate(observations)
    r2 = validate(observations)

    assert r1 == r2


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


def test_cli_hierarchy_json_explicit(tmp_path):
    """CLI hierarchy command with explicit JSON hierarchy."""
    from scistat_skill.cli import main

    hierarchy = {
        "schema_version": "0.2",
        "observations": [
            {"observation_id": "S1", "level": "synthesis_batch",
             "synthesis_id": "S1", "replicate_type": "independent"},
            {"observation_id": "S2", "level": "synthesis_batch",
             "synthesis_id": "S2", "replicate_type": "independent"},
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


def test_cli_hierarchy_technical_replicates_csv(tmp_path):
    """CLI hierarchy detects technical replicates in CSV."""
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


# ---------------------------------------------------------------------------
# Integration with QC: hierarchy + existing inspection
# ---------------------------------------------------------------------------


def test_hierarchy_integrates_with_qc():
    """Hierarchy findings and QC findings should be consistent,
    not contradictory, for the same data."""
    from scistat_skill.qc import inspect_dataframe

    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S2"],
        "measurement_id": ["M1", "M2", "M3"],
        "BET": [900, 905, 1000],
    })

    # QC flags synthesis_id repetition as pseudo-replication risk
    qc_result = inspect_dataframe(df)
    qc_codes = {r["code"] for r in qc_result["risks"]}
    assert "PSEUDOREPLICATION_RISK" in qc_codes

    # Hierarchy confirms technical replicates exist
    hier_result = from_dataframe(df)
    hier_codes = {i["code"] for i in hier_result["issues"]}
    assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in hier_codes

    # Both agree: n=3 rows, but not 3 independent syntheses
    assert hier_result["summary"]["total_observations"] == 3
    assert hier_result["summary"]["number_of_synthesis_batches"] == 2


def test_hierarchy_and_qc_independent_data():
    """For truly independent data, QC should not flag pseudo-replication
    and hierarchy should identify independent units."""
    from scistat_skill.qc import inspect_dataframe

    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3"],
        "BET": [900, 950, 1000],
    })

    qc_result = inspect_dataframe(df)
    qc_codes = {r["code"] for r in qc_result["risks"]}
    # Should NOT flag pseudo-replication because each synthesis_id is unique
    assert "PSEUDOREPLICATION_RISK" not in qc_codes

    hier_result = from_dataframe(df)
    assert hier_result["valid"] is True
    assert hier_result["summary"]["number_of_synthesis_batches"] == 3
    assert hier_result["summary"]["replicate_type_distribution"]["independent"] == 3
