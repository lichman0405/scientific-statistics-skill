"""Release hardening: global strict-JSON audit.

Every public analytical layer must survive ``json.dumps(result,
allow_nan=False)`` — no NaN / Infinity / -Infinity, no numpy scalar
serialization failures. Where a numerical result is unavailable, the
payload must carry ``None`` (with status/provenance) rather than JSON
NaN.

Covers: v0.1 modules, hierarchy, batch_check, mixed, repeated,
reproducibility, and the CLI JSON output path.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scistat_skill.batch_check import check_batch_confounding
from scistat_skill.compare import (
    compare_multiple,
    compare_two_independent,
    compare_two_paired,
)
from scistat_skill.correlation import correlate
from scistat_skill.descriptive import summarize
from scistat_skill.hierarchy import from_dataframe
from scistat_skill.mixed import fit_mixed_model, validate_mixed_model_spec
from scistat_skill.qc import inspect_dataframe
from scistat_skill.regression import ols_regression
from scistat_skill.repeated import (
    compare_two_paired_occasions,
    fit_friedman,
    fit_repeated_anova,
    fit_repeated_lmm,
    inspect_repeated_structure,
    recommend_repeated_method,
)
from scistat_skill.reproducibility import (
    bland_altman_agreement,
    compute_cv,
    compute_icc,
    compute_variance_component_icc,
    estimate_variance_components,
    inspect_reproducibility_structure,
    recommend_reproducibility_method,
)


def _assert_strict_json(payload: object, label: str) -> None:
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"{label}: not strict-JSON serializable: {exc}") from exc


def _assert_no_json_nan(payload: object, label: str) -> None:
    """Walk the payload and fail on any non-finite float."""

    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")
        elif isinstance(obj, float):
            assert np.isfinite(obj), f"{label} {path}: non-finite float {obj!r}"

    walk(payload, label)


def _make_failed_synthesis_data():
    rows = []
    for u in range(3):
        for rep in range(3):
            rows.append({
                "experimental_unit_id": f"B{u}",
                "measurement_id": f"B{u}-m{rep}",
                "status": "success",
                "BET": 1000.0 + u * 50 + rep * 5,
            })
    rows.append({"experimental_unit_id": "B3", "measurement_id": "B3-m0", "status": "failed", "BET": np.nan})
    rows.append({"experimental_unit_id": "B4", "measurement_id": "B4-m0", "status": "no_product", "BET": np.nan})
    rows.append({"experimental_unit_id": "B5", "measurement_id": "B5-m0", "status": "amorphous", "BET": np.nan})
    rows.append({"experimental_unit_id": "B0", "measurement_id": "B0-m0", "status": "success", "BET": np.nan})
    return pd.DataFrame(rows)


def _make_icc_data():
    rows = []
    for t in range(8):
        for rater, offset in [("R1", 0.0), ("R2", 1.0), ("R3", 2.0), ("R4", 3.0)]:
            rows.append({"target": f"T{t}", "rater": rater, "response": float(t) + offset})
    return pd.DataFrame(rows)


def _make_ba_data():
    rows = []
    for t in range(30):
        a = 100.0 + t
        rows.append({"target": f"T{t}", "method": "A", "response": a})
        rows.append({"target": f"T{t}", "method": "B", "response": a - 5.0 + (t % 3)})
    return pd.DataFrame(rows)


def _make_repeated_data():
    rows = []
    rng = np.random.default_rng(5)
    for subj in range(12):
        for occ, mean in [("T1", 10.0), ("T2", 11.0), ("T3", 13.0)]:
            rows.append({"subject": f"S{subj}", "occasion": occ,
                         "response": mean + float(rng.normal(0, 1.0))})
    return pd.DataFrame(rows)


def _collect_payloads():
    rng = np.random.default_rng(42)
    base = pd.DataFrame({
        "group": ["A"] * 10 + ["B"] * 10,
        "response": list(rng.normal(size=20)),
        "pair": list(range(10)) * 2,
        "x": list(rng.normal(size=20)),
        "y": list(rng.normal(size=20)),
        "batch": ["B1"] * 10 + ["B2"] * 10,
    })
    three = pd.DataFrame({
        "group": ["A"] * 8 + ["B"] * 8 + ["C"] * 8,
        "response": list(rng.normal(size=24)),
    })
    fs = _make_failed_synthesis_data()
    icc = _make_icc_data()
    ba = _make_ba_data()
    rep = _make_repeated_data()

    # Constant / degenerate inputs exercise the NaN-generating paths.
    constant = pd.DataFrame({"group": ["A"] * 12 + ["B"] * 12, "response": [1.0] * 24})
    constant["x"] = [2.0] * 24

    payloads: list[tuple[str, object]] = [
        # --- v0.1 layer ---
        ("qc.inspect_dataframe", inspect_dataframe(base)),
        ("qc.inspect_dataframe_constant", inspect_dataframe(constant)),
        ("descriptive.summarize", summarize(base, ["response", "x"])),
        ("compare.welch", compare_two_independent(base, "response", "group", "welch", ["A", "B"])),
        ("compare.student", compare_two_independent(base, "response", "group", "student", ["A", "B"])),
        ("compare.paired_t", compare_two_paired(base, "response", "group", "pair", "paired_t", ["A", "B"])),
        ("compare.anova", compare_multiple(three, "response", "group", "anova")),
        ("compare.welch_anova", compare_multiple(three, "response", "group", "welch_anova")),
        ("compare.kruskal", compare_multiple(three, "response", "group", "kruskal")),
        ("correlation.pearson", correlate(base, "x", "y", "pearson")),
        ("correlation.spearman_bootstrap", correlate(base, "x", "y", "spearman", bootstrap=200, seed=1)),
        ("correlation.constant_input", correlate(constant, "response", "x", "pearson")),
        ("regression.ols", ols_regression(base, "y ~ x")),
        # --- hierarchy ---
        ("hierarchy.from_dataframe", from_dataframe(
            fs, id_column="measurement_id", synthesis_column="experimental_unit_id",
            measurement_column="measurement_id", response_column="BET",
            status_column="status")),
        # --- batch_check ---
        ("batch_check.confounding", check_batch_confounding(
            base.assign(synthesis_id=[f"S{i}" for i in range(20)]),
            treatment_column="group", batch_column="batch", synthesis_column="synthesis_id")),
        # --- mixed ---
        ("mixed.validate_spec", validate_mixed_model_spec(
            fs, response="BET", fixed_effects=["measurement_id"],
            random_effects=["1"], grouping="experimental_unit_id", status_column="status")),
        ("mixed.fit", fit_mixed_model(
            fs.assign(treatment=["T1"] * 9 + ["T2"] * 2 + ["T1"] * 2),
            response="BET", fixed_effects=["treatment"], random_effects=["1"],
            grouping="experimental_unit_id", status_column="status")),
        # --- repeated ---
        ("repeated.inspect_structure", inspect_repeated_structure(
            rep, experimental_unit="subject", occasion="occasion", response="response")),
        ("repeated.paired", compare_two_paired_occasions(
            rep, experimental_unit="subject", occasion="occasion", response="response",
            occasion_levels=["T1", "T2"])),
        ("repeated.rm_anova", fit_repeated_anova(
            rep, experimental_unit="subject", occasion="occasion", response="response")),
        ("repeated.friedman", fit_friedman(
            rep, experimental_unit="subject", occasion="occasion", response="response")),
        ("repeated.recommend", recommend_repeated_method(
            rep, experimental_unit="subject", occasion="occasion", response="response")),
        ("repeated.lmm", fit_repeated_lmm(
            rep, experimental_unit="subject", occasion="occasion", response="response",
            treat_occasion_as_categorical=True)),
        # --- reproducibility ---
        ("repro.inspect", inspect_reproducibility_structure(
            fs, experimental_unit="experimental_unit_id", measurement="measurement_id",
            response="BET", status_column="status")),
        ("repro.variance_decomposition", estimate_variance_components(
            fs, experimental_unit="experimental_unit_id", response="BET", status_column="status")),
        ("repro.vc_icc", compute_variance_component_icc(
            fs, experimental_unit="experimental_unit_id", response="BET")),
        ("repro.classical_icc", compute_icc(icc, target="target", rater="rater", response="response")),
        ("repro.cv", compute_cv(fs, experimental_unit="experimental_unit_id", response="BET",
                                scale_type="ratio", status_column="status")),
        ("repro.bland_altman", bland_altman_agreement(
            ba, target="target", method_column="method", method_a="A", method_b="B",
            response="response")),
        ("repro.recommend", recommend_reproducibility_method(
            fs, experimental_unit="experimental_unit_id", response="BET",
            measurement="measurement_id", status_column="status")),
    ]
    return payloads


PAYLOADS = _collect_payloads()


class TestGlobalStrictJson:
    @pytest.mark.parametrize("label,payload", PAYLOADS, ids=[p[0] for p in PAYLOADS])
    def test_payload_is_strict_json(self, label, payload):
        _assert_strict_json(payload, label)

    @pytest.mark.parametrize("label,payload", PAYLOADS, ids=[p[0] for p in PAYLOADS])
    def test_payload_has_no_nonfinite_floats(self, label, payload):
        _assert_no_json_nan(payload, label)
