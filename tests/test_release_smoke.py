"""Release hardening: installed-package CLI smoke matrix.

Each test executes the `scistat` CLI as a subprocess and asserts that a
real analysis ran (not merely that argparse accepted the arguments):
exit code 0, strict-JSON output, and representative payload fields.

The CLI executable is resolved in this order:
  1. $SCISTAT_BIN (used by the release harness to point at the
     console script installed in the fresh .release-venv);
  2. `scistat` on PATH;
  3. the in-repo `scripts/scistat.py` fallback (normal dev suite).

Run against the installed package with:
  SCISTAT_BIN=.release-venv/Scripts/scistat.exe python -m pytest tests/test_release_smoke.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _scistat_command() -> list[str]:
    env_bin = os.environ.get("SCISTAT_BIN")
    if env_bin:
        return [env_bin]
    which = shutil.which("scistat")
    if which:
        return [which]
    # Dev-suite fallback: run the in-repo script with scripts/ on the path.
    return [sys.executable, str(REPO_ROOT / "scripts" / "scistat.py")]


def run_scistat(tmp_path, *args: str) -> dict:
    cmd = [*_scistat_command(), *args]
    env = dict(os.environ)
    if os.environ.get("SCISTAT_BIN") is None and shutil.which("scistat") is None:
        env["PYTHONPATH"] = str(REPO_ROOT / "scripts") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("MPLBACKEND", "Agg")
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", timeout=180, env=env, cwd=tmp_path
    )
    assert proc.returncode == 0, (
        f"CLI failed: {' '.join(cmd)}\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
    payload = json.loads(proc.stdout)
    return payload


@pytest.fixture()
def two_group_csv(tmp_path) -> Path:
    rng = np.random.default_rng(42)
    rows = []
    for group, mean in [("A", 10.0), ("B", 12.5), ("C", 15.0)]:
        for _ in range(12):
            rows.append({
                "group": group,
                "response": float(rng.normal(mean, 1.0)),
                "covariate": float(rng.normal(5.0, 1.5)),
            })
    p = tmp_path / "two_group.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


@pytest.fixture()
def synthesis_csv(tmp_path) -> Path:
    """4 synthesis batches x 3 technical BET repeats, 2 treatments."""
    rng = np.random.default_rng(7)
    rows = []
    for batch in range(4):
        treatment = "T1" if batch < 2 else "T2"
        base = 100.0 + batch * 10 + (0.0 if treatment == "T1" else 5.0)
        for rep in range(3):
            rows.append({
                "batch_id": f"B{batch}",
                "treatment": treatment,
                "measurement_id": f"B{batch}-m{rep}",
                "BET": float(rng.normal(base, 2.0)),
            })
    p = tmp_path / "synthesis.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


@pytest.fixture()
def rater_csv(tmp_path) -> Path:
    """8 targets x 2 raters — complete balanced design for classical ICC."""
    rng = np.random.default_rng(11)
    rows = []
    for t in range(8):
        true_val = float(rng.normal(50.0, 5.0))
        rows.append({"target": f"T{t}", "rater": "R1", "response": true_val})
        rows.append({"target": f"T{t}", "rater": "R2", "response": true_val + 2.0})
    p = tmp_path / "raters.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


@pytest.fixture()
def two_method_csv(tmp_path) -> Path:
    """30 paired targets measured by method A and method B."""
    rng = np.random.default_rng(3)
    rows = []
    for t in range(30):
        a = float(rng.normal(100.0, 20.0))
        rows.append({"target": f"T{t:02d}", "method": "A", "response": a})
        rows.append({"target": f"T{t:02d}", "method": "B", "response": a + float(rng.normal(-1.0, 3.0))})
    p = tmp_path / "two_method.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


@pytest.fixture()
def repeated_csv(tmp_path) -> Path:
    """12 subjects measured at 3 occasions."""
    rng = np.random.default_rng(5)
    rows = []
    for subj in range(12):
        subj_effect = float(rng.normal(0, 1))
        for occ, mean in [("T1", 10.0), ("T2", 11.0), ("T3", 13.0)]:
            rows.append({
                "subject": f"S{subj}",
                "occasion": occ,
                "response": mean + subj_effect + float(rng.normal(0, 1.0)),
            })
    p = tmp_path / "repeated.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


# ===================================================================
# v0.1 legacy
# ===================================================================


class TestV01Legacy:
    def test_inspect(self, tmp_path, two_group_csv):
        p = run_scistat(tmp_path, "inspect", str(two_group_csv))
        assert p["n_rows"] == 36
        assert isinstance(p["risks"], list)

    def test_describe(self, tmp_path, two_group_csv):
        p = run_scistat(tmp_path, "describe", str(two_group_csv), "--columns", "response")
        assert "response" in p["overall"]
        assert p["overall"]["response"]["n"] == 36
        assert p["overall"]["response"]["mean"] > 0

    def test_welch(self, tmp_path, two_group_csv):
        p = run_scistat(
            tmp_path, "compare", str(two_group_csv),
            "--response", "response", "--group", "group",
            "--method", "welch", "--levels", "A", "B",
        )
        assert p["analysis"] == "two_independent_groups"
        assert p["method"] == "welch"
        assert "statistic" in p and "p_value" in p
        assert p["effect"]["name"] == "Hedges g"

    def test_multigroup_anova(self, tmp_path, two_group_csv):
        p = run_scistat(
            tmp_path, "compare", str(two_group_csv),
            "--response", "response", "--group", "group",
            "--method", "anova",
        )
        assert p["analysis"] == "multiple_independent_groups"
        assert p["method"] == "anova"
        assert "statistic" in p and "p_value" in p

    def test_spearman(self, tmp_path, two_group_csv):
        p = run_scistat(
            tmp_path, "correlate", str(two_group_csv),
            "--x", "response", "--y", "covariate",
        )
        assert p["analysis"] == "correlation"
        assert p["method"] == "pearson"  # default; numeric pair
        assert "coefficient" in p

    def test_invalid_input_returns_clean_json_error(self, tmp_path):
        """REGRESSION: a user-data ValueError must produce a clean JSON
        payload (exit 1), not a raw traceback."""
        import os as _os
        import subprocess as _subprocess
        # Only 2 groups -> multi-group ANOVA raises ValueError.
        two_only = pd.DataFrame({
            "group": ["A"] * 6 + ["B"] * 6,
            "response": list(range(12)),
        })
        pth = tmp_path / "two_only.csv"
        two_only.to_csv(pth, index=False)
        cmd = [*_scistat_command(), "compare", str(pth),
               "--response", "response", "--group", "group",
               "--method", "anova"]
        env = dict(_os.environ)
        if _os.environ.get("SCISTAT_BIN") is None and shutil.which("scistat") is None:
            env["PYTHONPATH"] = str(REPO_ROOT / "scripts") + _os.pathsep + env.get("PYTHONPATH", "")
        proc = _subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=180, env=env, cwd=tmp_path)
        assert proc.returncode == 1, proc.stderr
        assert "Traceback" not in proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["error"] == "INVALID_INPUT"

    def test_ols(self, tmp_path, two_group_csv):
        p = run_scistat(
            tmp_path, "regress", str(two_group_csv),
            "--formula", "response ~ C(group)",
        )
        assert "r_squared" in p
        assert "coefficients" in p
        assert "f_p_value" in p

    def test_group_plot(self, tmp_path, two_group_csv):
        out = tmp_path / "plot.png"
        cmd = [*_scistat_command(), "plot-group", str(two_group_csv),
               "--response", "response", "--group", "group", "--output", str(out)]
        env = dict(os.environ)
        if os.environ.get("SCISTAT_BIN") is None and shutil.which("scistat") is None:
            env["PYTHONPATH"] = str(REPO_ROOT / "scripts") + os.pathsep + env.get("PYTHONPATH", "")
        env["MPLBACKEND"] = "Agg"
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=180, env=env, cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        assert out.exists() and out.stat().st_size > 0


# ===================================================================
# hierarchy
# ===================================================================


class TestHierarchyCli:
    def test_independent_syntheses(self, tmp_path, synthesis_csv):
        p = run_scistat(
            tmp_path, "hierarchy", str(synthesis_csv),
            "--id", "measurement_id",
            "--synthesis", "batch_id",
            "--measurement", "measurement_id",
            "--response", "BET",
        )
        # 4 independent syntheses, 12 technical measurements
        assert p["summary"]["experimental_unit_count"] == 4
        assert p["summary"]["number_of_synthesis_batches"] == 4
        assert p["summary"]["number_of_measurements"] == 12

    def test_technical_replicates(self, tmp_path, synthesis_csv):
        p = run_scistat(
            tmp_path, "hierarchy", str(synthesis_csv),
            "--id", "measurement_id",
            "--synthesis", "batch_id",
            "--measurement", "measurement_id",
            "--response", "BET",
        )
        codes = {i["code"] for i in p["issues"]}
        # 3 technical measurements per synthesis must be flagged, not
        # counted as independent syntheses.
        assert "TECHNICAL_REPLICATES_NOT_INDEPENDENT" in codes
        assert p["summary"]["experimental_unit_count"] == 4

    def test_ambiguous_hierarchy(self, tmp_path, two_group_csv):
        # No synthesis column -> hierarchy cannot establish independence.
        p = run_scistat(
            tmp_path, "hierarchy", str(two_group_csv),
            "--id", "group",
            "--response", "response",
        )
        issues = {i["code"] for i in p["issues"]}
        assert "HIERARCHY_INSUFFICIENT" in issues or len(p["issues"]) > 0


# ===================================================================
# batch
# ===================================================================


class TestBatchCli:
    @pytest.fixture()
    def balanced_batch_csv(self, tmp_path) -> Path:
        """2 treatments x 2 batches, fully crossed: each batch contains
        both treatments, each treatment appears in both batches."""
        rng = np.random.default_rng(9)
        rows = []
        synth_idx = 0
        for batch in ["B1", "B2"]:
            for treatment in ["T1", "T2"]:
                for rep in range(3):
                    rows.append({
                        "synthesis_id": f"S{synth_idx}",
                        "batch_id": batch,
                        "treatment": treatment,
                        "BET": float(rng.normal(100.0, 2.0)),
                    })
                synth_idx += 1
        p = tmp_path / "balanced.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        return p

    def test_balanced_design(self, tmp_path, balanced_batch_csv):
        p = run_scistat(
            tmp_path, "batch-check", str(balanced_batch_csv),
            "--treatment", "treatment", "--batch", "batch_id",
            "--synthesis", "synthesis_id",
        )
        assert p["confounding_classification"] == "NO_APPARENT_TREATMENT_BATCH_CONFOUNDING"
        assert p["experimental_unit_count"] == 4

    def test_batch_equals_synthesis_does_not_crash(self, tmp_path, synthesis_csv):
        """REGRESSION: --batch <col> --synthesis <same col> (one synthesis
        per batch) must not crash on duplicate-column groupby."""
        p = run_scistat(
            tmp_path, "batch-check", str(synthesis_csv),
            "--treatment", "treatment", "--batch", "batch_id",
            "--synthesis", "batch_id",
        )
        assert "confounding_classification" in p

    def test_complete_confounding(self, tmp_path):
        rows = []
        for batch in range(4):
            rows.append({"treatment": f"T{batch}", "batch_id": f"B{batch}", "measurement_id": f"B{batch}-m0", "BET": 100.0 + batch})
            rows.append({"treatment": f"T{batch}", "batch_id": f"B{batch}", "measurement_id": f"B{batch}-m1", "BET": 101.0 + batch})
            rows.append({"treatment": f"T{batch}", "batch_id": f"B{batch}", "measurement_id": f"B{batch}-m2", "BET": 102.0 + batch})
        pth = tmp_path / "confounded.csv"
        pd.DataFrame(rows).to_csv(pth, index=False)
        p = run_scistat(
            tmp_path, "batch-check", str(pth),
            "--treatment", "treatment", "--batch", "batch_id",
        )
        sev = {i["code"]: i["severity"] for i in p["issues"]}
        # Note: the emitted issue code is the short form "COMPLETE_CONFOUNDING"
        # while the classification value is "COMPLETE_TREATMENT_BATCH_CONFOUNDING"
        # — a pre-existing naming drift documented in the output-contract audit.
        assert sev.get("COMPLETE_CONFOUNDING") == "blocking"


# ===================================================================
# mixed
# ===================================================================


class TestMixedCli:
    def test_random_intercept(self, tmp_path, synthesis_csv):
        p = run_scistat(
            tmp_path, "mixed", str(synthesis_csv),
            "--response", "BET",
            "--fixed-effects", "treatment",
            "--random-effects", "1",
            "--grouping", "batch_id",
            "--synthesis", "batch_id",
        )
        assert p["fitted"] is True
        assert p["convergence"]["converged"] is True
        assert p["fit_summary"]["n_groups"] == 4

    def test_random_slope(self, tmp_path, repeated_csv):
        p = run_scistat(
            tmp_path, "mixed", str(repeated_csv),
            "--response", "response",
            "--fixed-effects", "occasion",
            "--random-effects", "1",
            "--random-slope", "occasion",
            "--grouping", "subject",
        )
        assert p["fitted"] is True

    def test_blocked_invalid_design(self, tmp_path):
        # Non-numeric response -> blocking validation issue, no crash.
        rows = [
            {"unit": f"U{i}", "treatment": "T1", "response": "not-a-number"}
            for i in range(20)
        ]
        pth = tmp_path / "bad_response.csv"
        pd.DataFrame(rows).to_csv(pth, index=False)
        p = run_scistat(
            tmp_path, "mixed", str(pth),
            "--response", "response",
            "--fixed-effects", "treatment",
            "--random-effects", "1",
            "--grouping", "unit",
        )
        assert p["fitted"] is False
        assert p["validation"]["valid"] is False
        blocking = [i for i in p["validation"]["issues"] if i["severity"] == "blocking"]
        assert any(i["code"] == "NON_NUMERIC_RESPONSE" for i in blocking)


# ===================================================================
# repeated
# ===================================================================


class TestRepeatedCli:
    def test_recommend(self, tmp_path, repeated_csv):
        p = run_scistat(
            tmp_path, "repeated", str(repeated_csv),
            "--response", "response", "--occasion", "occasion",
            "--experimental-unit", "subject",
            "--method", "recommend",
        )
        assert "reasoning_codes" in p
        assert "candidate_methods" in p

    def test_paired(self, tmp_path, repeated_csv):
        p = run_scistat(
            tmp_path, "repeated", str(repeated_csv),
            "--response", "response", "--occasion", "occasion",
            "--experimental-unit", "subject",
            "--method", "paired_t",
            "--occasion-levels", "T1", "T2",
        )
        assert p["analysis"] == "paired_repeated_occasions"
        assert p["fit_status"] == "fitted"
        assert "statistic" in p and "p_value" in p

    def test_rm_anova(self, tmp_path, repeated_csv):
        p = run_scistat(
            tmp_path, "repeated", str(repeated_csv),
            "--response", "response", "--occasion", "occasion",
            "--experimental-unit", "subject",
            "--method", "rm_anova",
        )
        assert p["analysis"] == "repeated_measures_anova"
        assert "anova" in p and p["anova"]["f_value"] > 0
        assert "sphericity" in p

    def test_friedman(self, tmp_path, repeated_csv):
        p = run_scistat(
            tmp_path, "repeated", str(repeated_csv),
            "--response", "response", "--occasion", "occasion",
            "--experimental-unit", "subject",
            "--method", "friedman",
        )
        assert "statistic" in p and "p_value" in p

    def test_repeated_lmm(self, tmp_path, repeated_csv):
        p = run_scistat(
            tmp_path, "repeated", str(repeated_csv),
            "--response", "response", "--occasion", "occasion",
            "--experimental-unit", "subject",
            "--method", "lmm",
            "--occasion-representation", "categorical",
        )
        assert p["fitted"] is True


# ===================================================================
# reproducibility
# ===================================================================


class TestReproducibilityCli:
    def test_inspect(self, tmp_path, synthesis_csv):
        p = run_scistat(
            tmp_path, "reproducibility", str(synthesis_csv),
            "--response", "BET", "--experimental-unit", "batch_id",
            "--measurement", "measurement_id",
            "--method", "inspect",
        )
        assert p["n_experimental_units"] == 4
        assert "measurements_per_unit" in p

    def test_recommend(self, tmp_path, synthesis_csv):
        p = run_scistat(
            tmp_path, "reproducibility", str(synthesis_csv),
            "--response", "BET", "--experimental-unit", "batch_id",
            "--measurement", "measurement_id",
            "--method", "recommend",
        )
        assert "reasoning_codes" in p

    def test_variance_decomposition(self, tmp_path, synthesis_csv):
        p = run_scistat(
            tmp_path, "reproducibility", str(synthesis_csv),
            "--response", "BET", "--experimental-unit", "batch_id",
            "--method", "variance_decomposition",
        )
        assert "between_unit_variance" in p
        assert "within_unit_variance" in p

    def test_vc_icc(self, tmp_path, synthesis_csv):
        p = run_scistat(
            tmp_path, "reproducibility", str(synthesis_csv),
            "--response", "BET", "--experimental-unit", "batch_id",
            "--method", "vc_icc",
        )
        assert p["fit_status"] == "fitted"
        assert 0.0 <= p["estimate"] <= 1.0

    def test_classical_icc(self, tmp_path, rater_csv):
        p = run_scistat(
            tmp_path, "reproducibility", str(rater_csv),
            "--response", "response",
            "--target", "target", "--rater", "rater",
            "--method", "classical_icc",
        )
        assert p["fit_status"] == "fitted"
        types = {v["type"] for v in p["icc_variants"]}
        assert types == {"ICC(1,1)", "ICC(A,1)", "ICC(C,1)", "ICC(1,k)", "ICC(A,k)", "ICC(C,k)"}

    def test_cv(self, tmp_path, synthesis_csv):
        p = run_scistat(
            tmp_path, "reproducibility", str(synthesis_csv),
            "--response", "BET", "--experimental-unit", "batch_id",
            "--method", "cv", "--scale-type", "ratio",
        )
        assert p["fit_status"] == "fitted"
        assert "overall_cv_percent" in p

    def test_bland_altman(self, tmp_path, two_method_csv):
        p = run_scistat(
            tmp_path, "reproducibility", str(two_method_csv),
            "--response", "response",
            "--target", "target", "--method-column", "method",
            "--method-a", "A", "--method-b", "B",
            "--method", "bland_altman",
        )
        assert p["fit_status"] == "fitted"
        assert "mean_difference" in p
        assert "lower_limit_of_agreement" in p and "upper_limit_of_agreement" in p
