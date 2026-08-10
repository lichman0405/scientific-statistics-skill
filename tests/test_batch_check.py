"""Tests for batch and confounding diagnostics (v0.2 Phase 2).

Covers: treatment-batch cross-tabulation, confounding classification,
experimental-unit deduplication, identifiability diagnostics,
operator/instrument confounding, row-order invariance, and CLI integration.
"""

import json

import pandas as pd
import pytest

from scistat_skill.batch_check import (
    COMPLETE_CONFOUNDING,
    NO_APPARENT_CONFOUNDING,
    PARTIAL_CONFOUNDING,
    SINGLE_BATCH_DESIGN,
    check_batch_confounding,
    check_factor_nuisance_confounding,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _codes(issues: list[dict]) -> set[str]:
    return {i["code"] for i in issues}


def _severities(issues: list[dict]) -> dict[str, str]:
    return {i["code"]: i["severity"] for i in issues}


# ===================================================================
# Scenario B1 — Balanced treatment across 3 batches
# ===================================================================


def test_b1_balanced_treatment_across_batches():
    """3 treatments, 3 batches. Each treatment appears in each batch.
    Expected: no apparent confounding."""
    df = pd.DataFrame({
        "synthesis_id": [
            "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9",
        ],
        "treatment": [
            "Control", "Control", "Control",
            "Drug_A", "Drug_A", "Drug_A",
            "Drug_B", "Drug_B", "Drug_B",
        ],
        "batch": [
            "B1", "B2", "B3",
            "B1", "B2", "B3",
            "B1", "B2", "B3",
        ],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING
    assert result["empty_cell_count"] == 0
    assert result["identifiability"]["treatment_effect_identifiable"] is True
    assert result["identifiability"]["complete_aliasing"] is False
    assert result["experimental_unit_count"] == 9


def test_b1_balanced_no_synthesis_column():
    """Without synthesis column, each row is one experimental unit."""
    df = pd.DataFrame({
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B2", "B1", "B2"],
    })
    result = check_batch_confounding(df)
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING
    assert result["experimental_unit_count"] == 4


def test_b1_balanced_with_auto_detect():
    """Auto-detection of treatment and batch columns from column names."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["A", "A", "B", "B"],
        "batch_id": ["B1", "B2", "B1", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING
    assert result["factor"] == "treatment"
    assert result["nuisance_variable"] == "batch"


# ===================================================================
# Scenario B2 — Perfect / complete confounding
# ===================================================================


def test_b2_complete_confounding():
    """Control only B1, Treatment only B2.
    Expected: complete confounding + blocking."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B1", "B2", "B2"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
    )
    assert result["confounding_classification"] == COMPLETE_CONFOUNDING
    assert result["identifiability"]["treatment_effect_identifiable"] is False
    assert result["identifiability"]["complete_aliasing"] is True
    assert result["identifiability"]["factor_nested_in_nuisance"] is True
    assert result["identifiability"]["nuisance_nested_in_factor"] is True

    # Blocking issue must be present
    codes = _codes(result["issues"])
    assert "COMPLETE_CONFOUNDING" in codes
    sev = _severities(result["issues"])
    assert sev["COMPLETE_CONFOUNDING"] == "blocking"


def test_b2_complete_confounding_three_levels():
    """3 treatments, 3 batches — each treatment goes to exactly one batch."""
    df = pd.DataFrame({
        "synthesis_id": [
            "S1", "S2", "S3", "S4", "S5", "S6",
        ],
        "treatment": [
            "Control", "Control", "Drug_A", "Drug_A", "Drug_B", "Drug_B",
        ],
        "batch": [
            "B1", "B1", "B2", "B2", "B3", "B3",
        ],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["confounding_classification"] == COMPLETE_CONFOUNDING
    assert result["identifiability"]["treatment_effect_identifiable"] is False


# ===================================================================
# Scenario B3 — Partial confounding
# ===================================================================


def test_b3_partial_confounding():
    """Drug missing from B1. Coverage imbalanced.
    Expected: partial confounding warning."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "treatment": ["Control", "Control", "Drug", "Drug", "Drug", "Control"],
        "batch": ["B1", "B1", "B2", "B2", "B2", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["confounding_classification"] == PARTIAL_CONFOUNDING
    assert result["empty_cell_count"] >= 1
    codes = _codes(result["issues"])
    assert "EMPTY_CELLS_IN_DESIGN" in codes or "FACTOR_LEVEL_IN_SINGLE_NUISANCE" in codes


def test_b3_partial_some_batches_have_one_treatment():
    """B1 has only Control, B2 has both Control and Drug."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4", "S5"],
        "treatment": ["Control", "Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B1", "B2", "B2", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["confounding_classification"] == PARTIAL_CONFOUNDING
    codes = _codes(result["issues"])
    assert "NUISANCE_WITH_SINGLE_FACTOR_LEVEL" in codes


# ===================================================================
# Scenario B4 — Single-batch design
# ===================================================================


def test_b4_single_batch_design():
    """All experiments in B1. NOT complete confounding."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B1", "B1", "B1"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
    )
    assert result["confounding_classification"] == SINGLE_BATCH_DESIGN
    # Must NOT be classified as complete confounding
    assert result["confounding_classification"] != COMPLETE_CONFOUNDING
    codes = _codes(result["issues"])
    assert "SINGLE_NUISANCE_LEVEL_DESIGN" in codes
    # Treatment effect IS identifiable within this design
    assert result["identifiability"]["treatment_effect_identifiable"] is True


# ===================================================================
# Scenario B5 — Technical replicate inflation
# ===================================================================


def test_b5_technical_replicate_deduplication():
    """2 independent syntheses, each with 5 technical measurements.
    Cross-tab must use 2 experimental units, NOT 10 observations."""
    rows = []
    for synth in ["S1", "S2"]:
        for rep in range(5):
            rows.append({
                "synthesis_id": synth,
                "measurement_id": f"{synth}_r{rep}",
                "treatment": "Control" if synth == "S1" else "Drug",
                "batch": "B1" if synth == "S1" else "B2",
                "BET": 900 + rep,
            })
    df = pd.DataFrame(rows)
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
    )
    # Must count 2 experimental units, not 10
    assert result["experimental_unit_count"] == 2
    # Cross-tab counts must sum to 2
    cross_tab = result["cross_tab"]
    total = sum(cross_tab[fl][nl] for fl in result["factor_levels"] for nl in result["nuisance_levels"])
    assert total == 2
    # Each cell should have at most 1 (since 2 units, 2 batches, 2 treatments → complete confounding)
    assert result["confounding_classification"] == COMPLETE_CONFOUNDING


def test_b5_deduplication_with_experimental_unit_column():
    """Explicit experimental_unit column overrides synthesis_id dedup.

    The unit assignment must be internally consistent: the previous
    version of this fixture placed treatments A and B inside the same
    declared unit (EU2), which is precisely the invalid-unit case that
    now BLOCKS diagnostics instead of deduplicating to a representative
    row.  See D1 tests for the blocking contract.
    """
    df = pd.DataFrame({
        "experimental_unit": ["EU1", "EU1", "EU2", "EU2", "EU3"],
        "treatment": ["A", "A", "A", "A", "B"],
        "batch": ["B1", "B1", "B2", "B2", "B1"],
    })
    result = check_batch_confounding(
        df,
        experimental_unit_column="experimental_unit",
    )
    assert result["experimental_unit_count"] == 3


# ===================================================================
# Scenario B6 — Treatment in one batch only
# ===================================================================


def test_b6_treatment_in_single_batch():
    """Treatment A in B1+B2, Treatment B only in B2. Not complete confounding
    but B's effect is confounded with batch."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4", "S5"],
        "treatment": ["A", "A", "B", "B", "B"],
        "batch": ["B1", "B2", "B2", "B2", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["confounding_classification"] == PARTIAL_CONFOUNDING
    codes = _codes(result["issues"])
    assert "FACTOR_LEVEL_IN_SINGLE_NUISANCE" in codes


# ===================================================================
# Scenario B7 — Operator confounding
# ===================================================================


def test_b7_operator_confounding():
    """Treatment A → only Alice, Treatment B → only Bob.
    Expected: TREATMENT_OPERATOR_CONFOUNDING."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B2", "B1", "B2"],
        "operator": ["Alice", "Alice", "Bob", "Bob"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
        operator_column="operator",
    )
    # Main batch diagnostics should be clean
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING

    # Operator diagnostics should flag confounding
    op = result.get("operator_diagnostics")
    assert op is not None
    assert op["confounding_classification"] == COMPLETE_CONFOUNDING
    assert op["identifiability"]["treatment_effect_identifiable"] is False


def test_b7_operator_no_confounding():
    """Both treatments done by both operators."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "operator": ["Alice", "Bob", "Alice", "Bob"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        synthesis_column="synthesis_id",
        operator_column="operator",
    )
    op = result.get("operator_diagnostics")
    assert op is not None
    assert op["confounding_classification"] == NO_APPARENT_CONFOUNDING


# ===================================================================
# Scenario B8 — Instrument confounding
# ===================================================================


def test_b8_instrument_confounding():
    """Control BET all on Instrument A, Treatment BET all on Instrument B."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B2", "B1", "B2"],
        "instrument": ["Inst_A", "Inst_A", "Inst_B", "Inst_B"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
        instrument_column="instrument",
    )
    # Batch is balanced
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING

    # Instrument is confounded
    inst = result.get("instrument_diagnostics")
    assert inst is not None
    assert inst["confounding_classification"] == COMPLETE_CONFOUNDING


# ===================================================================
# Scenario B9 — Row-order invariance
# ===================================================================


def test_b9_row_order_invariance():
    """Shuffled rows produce identical diagnostic output."""
    import random
    rows = [
        {"synthesis_id": "S1", "treatment": "Control", "batch": "B1"},
        {"synthesis_id": "S2", "treatment": "Control", "batch": "B2"},
        {"synthesis_id": "S3", "treatment": "Drug", "batch": "B1"},
        {"synthesis_id": "S4", "treatment": "Drug", "batch": "B2"},
        {"synthesis_id": "S5", "treatment": "Drug", "batch": "B3"},
    ]
    df1 = pd.DataFrame(rows)
    shuffled = rows.copy()
    random.seed(42)
    random.shuffle(shuffled)
    df2 = pd.DataFrame(shuffled)

    r1 = check_batch_confounding(df1, synthesis_column="synthesis_id")
    r2 = check_batch_confounding(df2, synthesis_column="synthesis_id")

    for key in (
        "experimental_unit_count", "confounding_classification",
        "empty_cell_count", "factor_levels", "nuisance_levels",
    ):
        assert r1[key] == r2[key], f"Mismatch in {key}"

    assert r1["cross_tab"] == r2["cross_tab"]
    assert r1["identifiability"]["treatment_effect_identifiable"] == \
        r2["identifiability"]["treatment_effect_identifiable"]
    assert _codes(r1["issues"]) == _codes(r2["issues"])


# ===================================================================
# Scenario B10 — Duplicating technical rows must not change cross-tab
# ===================================================================


def test_b10_technical_row_duplication_invariant():
    """Duplicating all rows 3× (simulating technical replicates) must NOT
    change the experimental-unit cross-tab."""
    base = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B2", "B1", "B2"],
    })
    # Triplicate each row
    tripled = pd.concat([base, base, base], ignore_index=True)

    r_base = check_batch_confounding(base, synthesis_column="synthesis_id")
    r_triple = check_batch_confounding(tripled, synthesis_column="synthesis_id")

    # Cross-tab must be identical (deduplication works)
    assert r_base["cross_tab"] == r_triple["cross_tab"]
    assert r_base["experimental_unit_count"] == r_triple["experimental_unit_count"]
    assert r_base["empty_cell_count"] == r_triple["empty_cell_count"]
    assert r_base["confounding_classification"] == r_triple["confounding_classification"]

    # Triplicating adds more rows, but dedup keeps count at 4
    assert r_base["experimental_unit_count"] == 4


def test_b10_technical_replicates_dont_change_balance():
    """8 rows → duplicate to 24 rows. Balance summary must be identical."""
    df = pd.DataFrame({
        "synthesis_id": [f"S{i}" for i in range(8)],
        "treatment": ["A"] * 4 + ["B"] * 4,
        "batch": ["B1", "B2", "B1", "B2", "B1", "B2", "B1", "B2"],
    })
    tripled = pd.concat([df, df, df], ignore_index=True)

    r1 = check_batch_confounding(df, synthesis_column="synthesis_id")
    r2 = check_batch_confounding(tripled, synthesis_column="synthesis_id")

    assert r1["balance_summary"]["min_per_cell"] == r2["balance_summary"]["min_per_cell"]
    assert r1["balance_summary"]["max_per_cell"] == r2["balance_summary"]["max_per_cell"]
    assert r1["balance_summary"]["total_experimental_units"] == \
        r2["balance_summary"]["total_experimental_units"]


# ===================================================================
# Generic factor-vs-nuisance tests
# ===================================================================


def test_generic_factor_nuisance():
    """Generic interface: temperature × reagent_lot."""
    df = pd.DataFrame({
        "temperature": ["Low", "Low", "High", "High"],
        "reagent_lot": ["L1", "L2", "L1", "L2"],
    })
    result = check_factor_nuisance_confounding(
        df,
        factor_column="temperature",
        nuisance_column="reagent_lot",
        factor_label="temperature",
        nuisance_label="reagent_lot",
    )
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING
    assert result["factor"] == "temperature"
    assert result["nuisance_variable"] == "reagent_lot"
    assert result["experimental_unit_count"] == 4


def test_generic_factor_nuisance_confounded():
    """High temp → L2 only, Low temp → L1 only."""
    df = pd.DataFrame({
        "temperature": ["Low", "Low", "High", "High"],
        "reagent_lot": ["L1", "L1", "L2", "L2"],
    })
    result = check_factor_nuisance_confounding(
        df,
        factor_column="temperature",
        nuisance_column="reagent_lot",
        factor_label="temperature",
        nuisance_label="reagent_lot",
    )
    assert result["confounding_classification"] == COMPLETE_CONFOUNDING
    assert result["identifiability"]["treatment_effect_identifiable"] is False


# ===================================================================
# MOF-specific scenarios
# ===================================================================


def test_m1_synthesis_day_confounding():
    """Day 1: all Control. Day 2: all Treatment.
    Must block interpreting difference as treatment effect."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "synthesis_day": ["Day1", "Day1", "Day2", "Day2"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="synthesis_day",
        synthesis_column="synthesis_id",
    )
    assert result["confounding_classification"] == COMPLETE_CONFOUNDING
    assert result["identifiability"]["treatment_effect_identifiable"] is False
    codes = _codes(result["issues"])
    assert "COMPLETE_CONFOUNDING" in codes


def test_m2_reagent_lot_confounding():
    """Ligand lot A: all Low temp. Lot B: all High temp.
    Temperature confounded with reagent lot."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "temperature": ["Low", "Low", "High", "High"],
        "reagent_lot": ["LotA", "LotA", "LotB", "LotB"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="temperature",
        batch_column="reagent_lot",
        synthesis_column="synthesis_id",
    )
    assert result["confounding_classification"] == COMPLETE_CONFOUNDING
    assert result["identifiability"]["treatment_effect_identifiable"] is False


def test_m3_instrument_confounding_bet():
    """Control BET all on Instrument A, Treatment BET all on Instrument B."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B2", "B1", "B2"],
        "instrument": ["Inst_A", "Inst_A", "Inst_B", "Inst_B"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
        instrument_column="instrument",
    )
    # Batch is NOT confounded (balanced)
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING

    # Instrument IS confounded
    inst = result.get("instrument_diagnostics")
    assert inst is not None
    assert inst["confounding_classification"] == COMPLETE_CONFOUNDING
    assert inst["identifiability"]["treatment_effect_identifiable"] is False


def test_m4_balanced_batches():
    """Each synthesis batch contains multiple treatments.
    Design is better than M1-M3 but we don't claim no bias."""
    df = pd.DataFrame({
        "synthesis_id": [
            "S1", "S2", "S3", "S4", "S5", "S6",
        ],
        "treatment": [
            "Control", "Drug_A", "Drug_B",
            "Control", "Drug_A", "Drug_B",
        ],
        "batch": [
            "B1", "B1", "B1",
            "B2", "B2", "B2",
        ],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING
    # Balanced but we don't claim no bias
    reason = result["identifiability"]["reason"]
    assert "do not guarantee" in reason.lower() or "caution" in reason.lower()


# ===================================================================
# Cross-tab structure tests
# ===================================================================


def test_cross_tab_structure():
    """Cross-tab must have correct keys and values."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "treatment": ["A", "A", "A", "B", "B", "B"],
        "batch": ["B1", "B1", "B2", "B2", "B3", "B3"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    ct = result["cross_tab"]
    assert set(ct.keys()) == {"A", "B"}
    assert set(ct["A"].keys()) == {"B1", "B2", "B3"}
    assert ct["A"]["B1"] == 2
    assert ct["A"]["B2"] == 1
    assert ct["A"]["B3"] == 0
    assert ct["B"]["B3"] == 2


def test_cross_tab_counts_sum_to_experimental_units():
    """The sum of all cells in the cross-tab should match the number
    of experimental units (after removing missing values)."""
    df = pd.DataFrame({
        "synthesis_id": [f"S{i}" for i in range(12)],
        "treatment": ["A", "A", "A", "B", "B", "B", "C", "C", "C", "A", "B", "C"],
        "batch": ["B1"] * 4 + ["B2"] * 4 + ["B3"] * 4,
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    ct = result["cross_tab"]
    total = sum(
        ct[fl][nl]
        for fl in result["factor_levels"]
        for nl in result["nuisance_levels"]
    )
    assert total == result["experimental_unit_count"]
    assert total == 12


# ===================================================================
# Empty cells detection
# ===================================================================


def test_empty_cells_list():
    """Empty cells must be reported as a structured list."""
    df = pd.DataFrame({
        "treatment": ["A", "A", "B", "B"],
        "batch": ["B1", "B1", "B2", "B2"],
    })
    result = check_batch_confounding(df)
    empty = result["empty_cells"]
    assert len(empty) == 2  # A×B2 and B×B1 are empty
    empty_pairs = {(e["factor_level"], e["nuisance_level"]) for e in empty}
    assert ("A", "B2") in empty_pairs
    assert ("B", "B1") in empty_pairs


# ===================================================================
# Coverage tests
# ===================================================================


def test_factor_coverage():
    """Factor coverage reports which nuisance levels each factor appears in."""
    df = pd.DataFrame({
        "treatment": ["A", "A", "B"],
        "batch": ["B1", "B2", "B2"],
    })
    result = check_batch_confounding(df)
    cov = result["coverage"]["factor_coverage"]
    assert cov["A"] == ["B1", "B2"]
    assert cov["B"] == ["B2"]


def test_nuisance_coverage():
    """Nuisance coverage reports which factor levels appear in each nuisance."""
    df = pd.DataFrame({
        "treatment": ["A", "A", "B"],
        "batch": ["B1", "B2", "B2"],
    })
    result = check_batch_confounding(df)
    cov = result["coverage"]["nuisance_coverage"]
    assert cov["B1"] == ["A"]
    assert cov["B2"] == ["A", "B"]


# ===================================================================
# Balance summary tests
# ===================================================================


def test_balance_summary_min_max():
    """Balance summary reports per-cell experimental unit counts."""
    df = pd.DataFrame({
        "treatment": ["A", "A", "A", "A", "B", "B"],
        "batch": ["B1", "B1", "B1", "B2", "B2", "B2"],
    })
    result = check_batch_confounding(df)
    bs = result["balance_summary"]
    assert bs["min_per_cell"] >= 1
    assert bs["max_per_cell"] >= bs["min_per_cell"]
    assert bs["total_experimental_units"] == 6


def test_imbalance_ratio():
    """Severely imbalanced design should have high imbalance ratio.
    Must be PARTIAL confounding, not COMPLETE, to trigger the imbalance check."""
    df = pd.DataFrame({
        "treatment": ["A"] * 20 + ["B"] * 2 + ["A"],
        "batch": ["B1"] * 20 + ["B2"] * 2 + ["B2"],
    })
    result = check_batch_confounding(df)
    # A×B1=20, A×B2=1, B×B1=0, B×B2=2
    # This is PARTIAL (B missing from B1)
    assert result["confounding_classification"] == PARTIAL_CONFOUNDING
    # Nonzero cells: 20, 1, 2 → max/min = 20
    assert result["balance_summary"]["imbalance_ratio"] >= 3.0
    assert "SEVERE_DESIGN_IMBALANCE" in _codes(result["issues"])


# ===================================================================
# Missing data handling
# ===================================================================


def test_missing_treatment_values():
    """Rows with missing treatment are excluded with a warning."""
    df = pd.DataFrame({
        "treatment": ["A", None, "B", "B"],
        "batch": ["B1", "B1", "B2", "B2"],
    })
    result = check_batch_confounding(df)
    codes = _codes(result["issues"])
    assert "MISSING_FACTOR_OR_NUISANCE_VALUES" in codes
    assert result["experimental_unit_count"] == 3  # 4 rows - 1 missing


# ===================================================================
# Edge cases
# ===================================================================


def test_single_row():
    """A single experimental unit should not crash."""
    df = pd.DataFrame({
        "treatment": ["A"],
        "batch": ["B1"],
    })
    result = check_batch_confounding(df)
    assert result["experimental_unit_count"] == 1
    assert result["confounding_classification"] is not None


def test_single_treatment_level():
    """Only one treatment level — no comparison possible."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3"],
        "treatment": ["A", "A", "A"],
        "batch": ["B1", "B2", "B3"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert "SINGLE_FACTOR_LEVEL" in _codes(result["issues"])


def test_empty_dataframe():
    """Empty DataFrame should not crash."""
    df = pd.DataFrame({"treatment": [], "batch": []})
    result = check_batch_confounding(df)
    assert result["experimental_unit_count"] == 0


def test_explicit_column_names():
    """All explicit column names are respected."""
    df = pd.DataFrame({
        "eu": ["U1", "U2", "U3", "U4"],
        "cond": ["C", "C", "T", "T"],
        "run": ["R1", "R2", "R1", "R2"],
        "op": ["Alice", "Bob", "Alice", "Bob"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="cond",
        batch_column="run",
        experimental_unit_column="eu",
        operator_column="op",
    )
    assert result["factor"] == "treatment"
    assert result["nuisance_variable"] == "batch"
    assert result["experimental_unit_count"] == 4


def test_generic_factor_label_override():
    """Factor/nuisance labels propagate through to output."""
    df = pd.DataFrame({
        "temperature": ["Low", "Low", "High", "High"],
        "reagent_lot": ["L1", "L2", "L1", "L2"],
    })
    result = check_batch_confounding(
        df,
        factor="Temperature",
        nuisance="Reagent Lot",
        factor_column="temperature",
        nuisance_column="reagent_lot",
    )
    assert result["factor"] == "Temperature"
    assert result["nuisance_variable"] == "Reagent Lot"


# ===================================================================
# Identifiability tests
# ===================================================================


def test_factor_nested_in_nuisance():
    """A→B1, B→B1, C→B2. Each factor level in exactly one nuisance.
    Factor IS nested in nuisance. But B1 has both A and B, so
    nuisance is NOT nested in factor. Not completely aliased."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["A", "A", "B", "C"],
        "batch": ["B1", "B1", "B1", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    ident = result["identifiability"]
    # Each treatment appears in exactly one batch → factor nested in nuisance
    assert ident["factor_nested_in_nuisance"] is True
    # B1 has both A and B → nuisance NOT nested in factor
    assert ident["nuisance_nested_in_factor"] is False
    # NOT completely aliased (C→B2 but B2 doesn't map back to just C... wait,
    # B2 only has C, so B2 IS nested. But B1 has A and B, so NOT fully nested)
    assert ident["complete_aliasing"] is False


def test_factor_not_nested_in_nuisance():
    """Treatment A appears in B1 and B2, so factor is NOT nested in nuisance."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["A", "A", "B", "B"],
        "batch": ["B1", "B2", "B1", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    ident = result["identifiability"]
    assert ident["factor_nested_in_nuisance"] is False
    assert ident["nuisance_nested_in_factor"] is False
    assert ident["complete_aliasing"] is False


def test_design_aliasing_details():
    """Aliasing details provide structured per-level information."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B1", "B2", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    details = result["identifiability"]["design_aliasing_details"]
    assert len(details) > 0  # Complete confounding produces aliasing details


# ===================================================================
# Independence status
# ===================================================================


def test_independence_status_in_output():
    """independence_status must be present in the output."""
    df = pd.DataFrame({
        "treatment": ["A", "B"],
        "batch": ["B1", "B1"],
    })
    result = check_batch_confounding(df)
    assert "independence_status" in result
    assert result["independence_status"] == "assumed"


# ===================================================================
# CLI integration tests
# ===================================================================


def test_cli_batch_check_basic(tmp_path):
    """CLI batch-check with basic input."""
    from scistat_skill.cli import main

    data = tmp_path / "d.csv"
    data.write_text(
        "synthesis_id,treatment,batch\n"
        "S1,Control,B1\nS2,Control,B1\nS3,Drug,B2\nS4,Drug,B2\n",
        encoding="utf-8",
    )
    out = tmp_path / "result.json"
    rc = main([
        "batch-check", str(data),
        "--treatment", "treatment",
        "--batch", "batch",
        "--synthesis", "synthesis_id",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["confounding_classification"] == COMPLETE_CONFOUNDING
    assert payload["identifiability"]["treatment_effect_identifiable"] is False
    assert payload["experimental_unit_count"] == 4


def test_cli_batch_check_auto_detect(tmp_path):
    """CLI batch-check with auto-detected columns."""
    from scistat_skill.cli import main

    data = tmp_path / "d.csv"
    data.write_text(
        "synthesis_id,treatment,batch_id\n"
        "S1,Control,B1\nS2,Control,B2\nS3,Drug,B1\nS4,Drug,B2\n",
        encoding="utf-8",
    )
    out = tmp_path / "result.json"
    rc = main([
        "batch-check", str(data),
        "--synthesis", "synthesis_id",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["confounding_classification"] == NO_APPARENT_CONFOUNDING


def test_cli_batch_check_with_operator(tmp_path):
    """CLI batch-check with operator diagnostics."""
    from scistat_skill.cli import main

    data = tmp_path / "d.csv"
    data.write_text(
        "synthesis_id,treatment,batch,operator\n"
        "S1,Control,B1,Alice\nS2,Control,B2,Alice\n"
        "S3,Drug,B1,Bob\nS4,Drug,B2,Bob\n",
        encoding="utf-8",
    )
    out = tmp_path / "result.json"
    rc = main([
        "batch-check", str(data),
        "--synthesis", "synthesis_id",
        "--operator", "operator",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "operator_diagnostics" in payload
    op = payload["operator_diagnostics"]
    assert op["confounding_classification"] == COMPLETE_CONFOUNDING


def test_cli_batch_check_generic_factor(tmp_path):
    """CLI batch-check with generic factor/nuisance labels."""
    from scistat_skill.cli import main

    data = tmp_path / "d.csv"
    data.write_text(
        "temperature,reagent_lot\n"
        "Low,L1\nLow,L1\nHigh,L2\nHigh,L2\n",
        encoding="utf-8",
    )
    out = tmp_path / "result.json"
    rc = main([
        "batch-check", str(data),
        "--factor", "temperature",
        "--nuisance", "reagent_lot",
        "--factor-label", "Temperature",
        "--nuisance-label", "Reagent Lot",
        "--output", str(out),
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["factor"] == "Temperature"
    assert payload["nuisance_variable"] == "Reagent Lot"
    assert payload["confounding_classification"] == COMPLETE_CONFOUNDING


# ===================================================================
# Integration: hierarchy + batch_check consistency
# ===================================================================


def test_batch_check_and_hierarchy_agree_on_experimental_units():
    """Batch check and hierarchy should agree on experimental unit count
    when synthesis_ids are used for deduplication."""
    from scistat_skill.hierarchy import from_dataframe

    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1", "S2", "S2"],
        "measurement_id": ["M1", "M2", "M3", "M4", "M5"],
        "treatment": ["A", "A", "A", "B", "B"],
        "batch": ["B1", "B1", "B1", "B2", "B2"],
        "BET": [100, 105, 98, 200, 203],
    })
    hier = from_dataframe(df)
    batch = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
    )

    # Hierarchy says 2 experimental units (2 synth batches)
    assert hier["summary"]["experimental_unit_count"] == 2
    # Batch check deduplicates to same 2 units
    assert batch["experimental_unit_count"] == 2


# ===================================================================
# Phase 2.1 — Correction tests
# ===================================================================


# -------------------------------------------------------------------
# C1 — Inconsistent treatment within experimental unit
# -------------------------------------------------------------------


def test_c1_inconsistent_treatment_within_unit():
    """S001 has row 1 treatment=A, row 2 treatment=B.
    Must be blocking with INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT."""
    df = pd.DataFrame({
        "synthesis_id": ["S001", "S001", "S002", "S002"],
        "treatment": ["A", "B", "Control", "Control"],
        "batch": ["B1", "B1", "B2", "B2"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
    )
    codes = _codes(result["issues"])
    assert "INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT" in codes
    sev = _severities(result["issues"])
    assert sev["INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT"] == "blocking"


def test_c1_inconsistent_treatment_explicit_eu_column():
    """Same inconsistency detected via explicit experimental_unit column."""
    df = pd.DataFrame({
        "eu": ["EU1", "EU1", "EU2", "EU2"],
        "treatment": ["A", "B", "Control", "Control"],
        "batch": ["B1", "B1", "B2", "B2"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        experimental_unit_column="eu",
    )
    assert "INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT" in _codes(result["issues"])


# -------------------------------------------------------------------
# C2 — Inconsistent batch within experimental unit
# -------------------------------------------------------------------


def test_c2_inconsistent_batch_within_unit():
    """Same experimental unit labeled B1 and B2 → blocking."""
    df = pd.DataFrame({
        "synthesis_id": ["S001", "S001", "S002", "S002"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B2", "B1", "B1"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
    )
    codes = _codes(result["issues"])
    assert "INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT" in codes
    sev = _severities(result["issues"])
    assert sev["INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT"] == "blocking"


# -------------------------------------------------------------------
# C3 — Repeated time is allowed (not an inconsistency error)
# -------------------------------------------------------------------


def test_c3_repeated_time_allowed_within_unit():
    """Same synthesis, Day 0/1/3, treatment and batch consistent.
    Time variation must NOT produce unit-consistency errors."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1", "S2", "S2", "S2"],
        "treatment": ["Control", "Control", "Control", "Drug", "Drug", "Drug"],
        "batch": ["B1", "B1", "B1", "B2", "B2", "B2"],
        "time_point": [0, 1, 3, 0, 1, 3],
        "BET": [900, 905, 910, 800, 802, 808],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
    )
    # No consistency errors
    codes = _codes(result["issues"])
    assert "INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT" not in codes
    assert "INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT" not in codes
    # Consistency is valid
    assert result["experimental_unit_consistency"]["valid"] is True


# ===================================================================
# D1 — Invalid experimental-unit definition blocks confounding diagnostics
# ===================================================================


def _d1_data(block_first: str = "Control") -> pd.DataFrame:
    """Synthetic data: treatment varies INSIDE the declared block unit.

    Block B1 contains both Control and Treatment samples; the proposed
    experimental unit (block) is therefore incompatible with the factor
    assignment.
    """
    if block_first == "Control":
        treatments = ["Control", "Treatment", "Control", "Treatment"]
    else:
        treatments = ["Treatment", "Control", "Treatment", "Control"]
    return pd.DataFrame({
        "block_id": ["B1", "B1", "B2", "B2"],
        "sample_id": ["S1", "S2", "S3", "S4"],
        "treatment": treatments,
    })


def test_d1_invalid_unit_blocks_confounding_diagnostics():
    """A declared experimental unit inside which the factor varies must
    stop batch/confounding classification: no deduplicated representative
    row, no fake cross-tab, no COMPLETE/PARTIAL/NO_APPARENT verdict."""
    df = _d1_data()
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="block_id",
        experimental_unit_column="block_id",
    )
    codes = _codes(result["issues"])
    assert "INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT" in codes
    assert result["experimental_unit_consistency"]["valid"] is False
    # Diagnostics must be stopped, not faked
    assert result["diagnostic_evaluable"] is False
    assert result["confounding_classification"] is None
    assert result["identifiability"]["treatment_effect_identifiable"] is None
    # No fake treatment × nuisance cross-tab
    assert result["cross_tab"] is None
    assert result["factor_levels"] is None
    assert result["nuisance_levels"] is None
    # Blocking semantics preserved
    sev = _severities(result["issues"])
    assert sev["INCONSISTENT_FACTOR_WITHIN_EXPERIMENTAL_UNIT"] == "blocking"
    # Agent-facing guidance message present
    msgs = " ".join(str(i.get("message", "")) for i in result["issues"])
    assert "incompatible with the factor/nuisance assignment" in msgs
    assert "may be too coarse" in msgs


def test_d1_blocking_semantics_row_order_invariant():
    """Swapping which treatment sits on the first row of each block must
    not change the blocking outcome — row order can never decide results."""
    r1 = check_batch_confounding(
        _d1_data(block_first="Control"),
        treatment_column="treatment",
        batch_column="block_id",
        experimental_unit_column="block_id",
    )
    r2 = check_batch_confounding(
        _d1_data(block_first="Treatment"),
        treatment_column="treatment",
        batch_column="block_id",
        experimental_unit_column="block_id",
    )
    assert r1["diagnostic_evaluable"] is False
    assert r2["diagnostic_evaluable"] is False
    assert r1["confounding_classification"] is None
    assert r2["confounding_classification"] is None
    assert r1["experimental_unit_consistency"] == r2["experimental_unit_consistency"]
    assert _codes(r1["issues"]) == _codes(r2["issues"])


def test_d1_invalid_nuisance_within_unit_blocks():
    """Nuisance varying inside the declared unit also blocks diagnostics."""
    df = pd.DataFrame({
        "block_id": ["B1", "B1", "B2", "B2"],
        "sample_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Control", "Treatment", "Treatment"],
        "batch": ["L1", "L2", "L3", "L3"],  # batch varies within B1
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        experimental_unit_column="block_id",
    )
    codes = _codes(result["issues"])
    assert "INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT" in codes
    assert result["diagnostic_evaluable"] is False
    assert result["confounding_classification"] is None
    assert result["identifiability"]["treatment_effect_identifiable"] is None


def test_d1_finer_unit_recovers_diagnostics():
    """Same rows with sample_id as the experimental unit: 4 units,
    treatment × batch overlap, contrast structurally identifiable."""
    df = _d1_data()
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="block_id",
        experimental_unit_column="sample_id",
    )
    assert result["experimental_unit_consistency"]["valid"] is True
    assert result["diagnostic_evaluable"] is True
    assert result["experimental_unit_count"] == 4
    assert result["cross_tab"] is not None
    # Each block contains both treatments → overlap, not aliasing
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING
    assert result["identifiability"]["treatment_effect_identifiable"] is True


def test_c3_time_variation_with_explicit_obs_level():
    """Explicit observation_level_columns marks time as allowed."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1"],
        "treatment": ["Control", "Control", "Control"],
        "day": [0, 1, 3],
        "score": [10, 12, 15],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        synthesis_column="synthesis_id",
        observation_level_columns=["day"],
    )
    assert result["experimental_unit_consistency"]["valid"] is True


# -------------------------------------------------------------------
# C4 — Technical row duplication: diagnostic vs model tables
# -------------------------------------------------------------------


def test_c4_diagnostic_table_unchanged_by_duplication():
    """Duplicating technical measurement rows must not change the
    diagnostic experimental-unit table."""
    from scistat_skill.batch_check import build_model_observation_table

    base = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "measurement_id": ["M1", "M2", "M3", "M4"],
        "treatment": ["Control", "Control", "Drug", "Drug"],
        "batch": ["B1", "B2", "B1", "B2"],
        "BET": [100, 105, 200, 203],
    })
    tripled = pd.concat([base, base, base], ignore_index=True)

    # Diagnostic cross-tab unchanged
    r1 = check_batch_confounding(base, synthesis_column="synthesis_id")
    r2 = check_batch_confounding(tripled, synthesis_column="synthesis_id")
    assert r1["experimental_unit_count"] == r2["experimental_unit_count"]
    assert r1["cross_tab"] == r2["cross_tab"]
    assert r1["observation_count"] == 4
    assert r2["observation_count"] == 12

    # Model observation table preserves all rows
    model_base = build_model_observation_table(base, synthesis_column="synthesis_id")
    model_trip = build_model_observation_table(tripled, synthesis_column="synthesis_id")
    assert len(model_base) == 4
    assert len(model_trip) == 12
    assert "experimental_unit_id" in model_base.columns
    assert "experimental_unit_id" in model_trip.columns
    # All original response values preserved
    assert list(model_trip["BET"]) == list(tripled["BET"])


def test_c4_model_table_preserves_observations():
    """2 experimental units × 3 measurements → model table = 6 rows."""
    from scistat_skill.batch_check import build_model_observation_table

    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1", "S2", "S2", "S2"],
        "measurement_id": ["M1", "M2", "M3", "M4", "M5", "M6"],
        "treatment": ["A", "A", "A", "B", "B", "B"],
        "batch": ["B1", "B1", "B1", "B2", "B2", "B2"],
        "BET": [100, 105, 98, 200, 203, 199],
    })
    # Diagnostic table = 2 rows
    diag = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert diag["experimental_unit_count"] == 2

    # Model observation table = 6 rows (all measurements preserved)
    model = build_model_observation_table(df, synthesis_column="synthesis_id")
    assert len(model) == 6
    assert set(model["experimental_unit_id"].unique()) == {"S1", "S2"}
    # All BET values intact
    assert list(model["BET"]) == [100, 105, 98, 200, 203, 199]


# -------------------------------------------------------------------
# C5 — Independence status propagation
# -------------------------------------------------------------------


def test_c5_independence_needs_confirmation_preserved():
    """hierarchy status needs_confirmation → batch-check must keep it."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2"],
        "treatment": ["A", "B"],
        "batch": ["B1", "B2"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        synthesis_column="synthesis_id",
        independence_status="needs_confirmation",
    )
    assert result["independence_status"] == "needs_confirmation"
    assert result["independence_status_source"] == "explicit"


def test_c5_independence_default_is_inferred():
    """Without explicit status, default is assumed with inferred_default source."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2"],
        "treatment": ["A", "B"],
        "batch": ["B1", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["independence_status"] == "assumed"
    assert result["independence_status_source"] == "inferred_default"


def test_c5_independence_confirmed_propagated():
    """Explicit confirmed status is preserved."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2"],
        "treatment": ["A", "B"],
        "batch": ["B1", "B2"],
    })
    result = check_batch_confounding(
        df,
        synthesis_column="synthesis_id",
        independence_status="confirmed",
    )
    assert result["independence_status"] == "confirmed"
    assert result["independence_status_source"] == "explicit"


def test_c5_operator_diagnostics_inherit_independence():
    """Operator diagnostics must inherit the same independence status."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["A", "A", "B", "B"],
        "batch": ["B1", "B2", "B1", "B2"],
        "operator": ["Alice", "Alice", "Bob", "Bob"],
    })
    result = check_batch_confounding(
        df,
        synthesis_column="synthesis_id",
        operator_column="operator",
        independence_status="needs_confirmation",
    )
    assert result["independence_status"] == "needs_confirmation"
    op = result.get("operator_diagnostics")
    assert op is not None
    assert op["independence_status"] == "needs_confirmation"
    assert op["independence_status_source"] == "explicit"


# -------------------------------------------------------------------
# C6 — Observation table preservation
# -------------------------------------------------------------------


def test_c6_observation_count_reflects_all_rows():
    """observation_count should equal the total input DataFrame rows."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S1", "S2", "S2"],
        "measurement_id": ["M1", "M2", "M3", "M4", "M5"],
        "treatment": ["A", "A", "A", "B", "B"],
        "batch": ["B1", "B1", "B1", "B2", "B2"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    assert result["observation_count"] == 5
    # experimental_unit_count is deduplicated
    assert result["experimental_unit_count"] == 2


def test_c6_experimental_unit_count_semantics():
    """experimental_unit_count is cluster count, NOT effective n for fixed effects.
    This test ensures the field name and semantics are consistent."""
    df = pd.DataFrame({
        "synthesis_id": [f"S{i}" for i in range(6)],
        "treatment": ["A", "A", "A", "B", "B", "B"],
        "batch": ["B1", "B1", "B2", "B2", "B3", "B3"],
    })
    result = check_batch_confounding(df, synthesis_column="synthesis_id")
    # 6 independent clusters
    assert result["experimental_unit_count"] == 6
    # observation_count is also 6 (no technical replicates in this data)
    assert result["observation_count"] == 6
    # The key semantic check: experimental_unit_count is present and counts clusters
    assert isinstance(result["experimental_unit_count"], int)
    assert result["experimental_unit_count"] > 0


# ===================================================================
# Phase 2.1 — build_model_observation_table edge cases
# ===================================================================


def test_model_observation_table_no_synthesis_column():
    """Without synthesis or eu column, falls back to row index."""
    from scistat_skill.batch_check import build_model_observation_table

    df = pd.DataFrame({
        "treatment": ["A", "B", "A"],
        "BET": [100, 200, 150],
    })
    model = build_model_observation_table(df)
    assert len(model) == 3
    assert "experimental_unit_id" in model.columns
    assert list(model["experimental_unit_id"]) == ["row_0", "row_1", "row_2"]


def test_model_observation_table_with_explicit_eu():
    """Explicit experimental_unit_column is preserved as experimental_unit_id."""
    from scistat_skill.batch_check import build_model_observation_table

    df = pd.DataFrame({
        "unit": ["U1", "U1", "U2"],
        "BET": [100, 105, 200],
    })
    model = build_model_observation_table(df, experimental_unit_column="unit")
    assert list(model["experimental_unit_id"]) == ["U1", "U1", "U2"]


# ===================================================================
# D2 — Column-name heuristics (P1-1 regression hardening)
# ===================================================================


def test_d2_synthesis_batch_column_is_batch_not_unit():
    """Auto-detection: a column named 'synthesis_batch' must be treated as
    batch/block-like metadata, never as the experimental unit just because
    its name contains 'synthesis'."""
    df = pd.DataFrame({
        "synthesis_batch": ["B1", "B1", "B2", "B2"],
        "sample_id": ["S1", "S2", "S3", "S4"],
        "treatment": ["Control", "Treatment", "Control", "Treatment"],
    })
    result = check_batch_confounding(df, treatment_column="treatment")
    # synthesis_batch auto-detects as the nuisance (batch), not the unit
    assert result["nuisance_variable"] == "batch"
    assert result["nuisance_levels"] == ["B1", "B2"]
    assert result["experimental_unit_count"] == 4  # each sample row is a unit
    assert result["diagnostic_evaluable"] is True
    assert result["confounding_classification"] == NO_APPARENT_CONFOUNDING


def test_d2_storage_day_factor_allowed_within_unit():
    """A factor column whose name matches storage/elapsed time auto-detects
    as observation-level: within-unit variation is legitimate, not a
    consistency error."""
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S2", "S2"],
        "storage_day": [0, 1, 0, 1],
        "batch": ["B1", "B1", "B2", "B2"],
        "response": [1.0, 2.0, 3.0, 4.0],
    })
    result = check_batch_confounding(
        df,
        factor_column="storage_day",
        batch_column="batch",
        synthesis_column="synthesis_id",
    )
    assert result["experimental_unit_consistency"]["valid"] is True
    assert result["diagnostic_evaluable"] is True


def test_d2_batch_block_heuristic_candidates():
    """The batch/block candidate lists must contain the documented names
    and must NOT contain 'synthesis_batch' as a synthesis/unit candidate."""
    from scistat_skill.batch_check import (
        _BATCH_CANDIDATES,
        _OBSERVATION_LEVEL_CANDIDATES,
        _SYNTHESIS_CANDIDATES,
    )
    for name in ("synthesis_batch", "experimental_batch", "block", "block_id"):
        assert name in _BATCH_CANDIDATES
    assert "synthesis_batch" not in _SYNTHESIS_CANDIDATES
    for name in ("storage_day", "storage_time", "elapsed_day", "elapsed_time"):
        assert name in _OBSERVATION_LEVEL_CANDIDATES


# ===================================================================
# D3 — Operator / instrument diagnostics consistency gate
# ===================================================================


def _d3_operator_fixture(operator_first: bool = True) -> pd.DataFrame:
    """Operator varies INSIDE the declared experimental unit (S1 has both
    Alice and Bob).  Primary treatment × batch is consistent per unit."""
    if operator_first:
        operators = ["Alice", "Bob", "Alice", "Bob"]
    else:
        operators = ["Bob", "Alice", "Bob", "Alice"]
    return pd.DataFrame({
        "sample_id": ["S1", "S1", "S2", "S2"],
        "treatment": ["Control", "Control", "Treatment", "Treatment"],
        "batch": ["B1", "B1", "B1", "B1"],
        "operator": operators,
    })


def test_d3_operator_varies_within_unit_blocks_nested_only():
    """Operator varying inside the declared unit blocks the OPERATOR
    diagnostic only — the primary treatment × batch diagnostic still runs."""
    df = _d3_operator_fixture()
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        experimental_unit_column="sample_id",
        operator_column="operator",
    )
    # Primary diagnostic unaffected
    assert result["diagnostic_evaluable"] is True
    assert result["confounding_classification"] == SINGLE_BATCH_DESIGN
    # Nested operator diagnostic not evaluable
    op = result["operator_diagnostics"]
    assert op["diagnostic_evaluable"] is False
    assert op["confounding_classification"] is None
    assert op["cross_tab"] is None
    assert op["identifiability"]["treatment_effect_identifiable"] is None
    op_codes = _codes(op["issues"])
    assert "INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT" in op_codes
    assert any(i.get("severity") == "blocking" for i in op["issues"])


def test_d3_operator_blocking_row_order_invariant():
    """Swapping the operator labels across rows must not change the nested
    blocking outcome."""
    r1 = check_batch_confounding(
        _d3_operator_fixture(operator_first=True),
        treatment_column="treatment", batch_column="batch",
        experimental_unit_column="sample_id", operator_column="operator",
    )
    r2 = check_batch_confounding(
        _d3_operator_fixture(operator_first=False),
        treatment_column="treatment", batch_column="batch",
        experimental_unit_column="sample_id", operator_column="operator",
    )
    assert r1["operator_diagnostics"]["diagnostic_evaluable"] is False
    assert r2["operator_diagnostics"]["diagnostic_evaluable"] is False
    assert _codes(r1["operator_diagnostics"]["issues"]) == _codes(r2["operator_diagnostics"]["issues"])


def test_d3_instrument_varies_within_unit_blocks_nested_only():
    """Instrument varying inside the declared unit blocks the INSTRUMENT
    diagnostic only."""
    df = pd.DataFrame({
        "sample_id": ["S1", "S1", "S2", "S2"],
        "treatment": ["Control", "Control", "Treatment", "Treatment"],
        "batch": ["B1", "B1", "B1", "B1"],
        "instrument": ["Inst1", "Inst2", "Inst1", "Inst2"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        experimental_unit_column="sample_id",
        instrument_column="instrument",
    )
    assert result["diagnostic_evaluable"] is True
    inst = result["instrument_diagnostics"]
    assert inst["diagnostic_evaluable"] is False
    assert inst["confounding_classification"] is None
    assert inst["cross_tab"] is None
    inst_codes = _codes(inst["issues"])
    assert "INCONSISTENT_NUISANCE_WITHIN_EXPERIMENTAL_UNIT" in inst_codes


def test_d3_stable_operator_diagnostic_works():
    """Operator consistent within each unit: the nested diagnostic runs
    normally and remains evaluable."""
    df = pd.DataFrame({
        "sample_id": ["S1", "S1", "S2", "S2"],
        "treatment": ["Control", "Control", "Treatment", "Treatment"],
        "batch": ["B1", "B1", "B1", "B1"],
        "operator": ["Alice", "Alice", "Bob", "Bob"],
    })
    result = check_batch_confounding(
        df,
        treatment_column="treatment",
        batch_column="batch",
        experimental_unit_column="sample_id",
        operator_column="operator",
    )
    op = result["operator_diagnostics"]
    assert op["diagnostic_evaluable"] is True
    assert op["cross_tab"] is not None
    assert op["confounding_classification"] is not None


# ===================================================================
# G2 — Explicit experimental-unit column must exist (review fix)
# ===================================================================


def test_g2_explicit_eu_column_missing_blocks_python_api():
    """An explicitly declared experimental-unit column that is missing
    must block — never fall back to synthesis or row pseudo-units."""
    from scistat_skill.batch_check import (
        build_model_observation_table,
        experimental_unit_column_issue,
    )

    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S2"],
        "treatment": ["A", "A", "B"],
    })
    issue = experimental_unit_column_issue(df, "sampl_id")
    assert issue is not None
    assert issue["code"] == "EXPERIMENTAL_UNIT_COLUMN_NOT_FOUND"
    assert issue["severity"] == "blocking"
    # Missing explicit column + valid synthesis → still blocked, no fallback
    with pytest.raises(ValueError):
        build_model_observation_table(
            df, experimental_unit_column="sampl_id", synthesis_column="synthesis_id",
        )
    # Missing explicit column + no synthesis → blocked, no row pseudo-units
    with pytest.raises(ValueError):
        build_model_observation_table(df, experimental_unit_column="sampl_id")
    # Valid explicit column works normally
    out = build_model_observation_table(df, experimental_unit_column="synthesis_id")
    assert list(out["experimental_unit_id"]) == ["S1", "S1", "S2"]
    # experimental_unit_column=None keeps the legacy synthesis fallback
    out2 = build_model_observation_table(df, synthesis_column="synthesis_id")
    assert list(out2["experimental_unit_id"]) == ["S1", "S1", "S2"]
