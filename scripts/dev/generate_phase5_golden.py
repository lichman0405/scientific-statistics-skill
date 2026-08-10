"""Development-only oracle generator for Phase 5 golden fixtures.

NOT part of the production API. NOT imported by production code or by
the production test suite. This module is the ONLY place in the
repository permitted to import pingouin.

Purpose
-------
Freeze the two datasets used for Phase 5 golden validation, together
with the independently-computed oracle values, into a plain-Python
fixture module that the production tests import. After this script has
been run once, `pytest` must pass in an environment where pingouin is
NOT installed.

Oracle environment
------------------
Run from the separate oracle virtualenv, never from the project .venv:

    .\\.oracle-venv\\Scripts\\python.exe scripts\\dev\\generate_phase5_golden.py

Requires: pingouin==0.6.1

Output
------
tests/fixtures/phase5_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "tests" / "fixtures" / "phase5_golden.py"

# Absolute tolerance the production tests assert with. Reported honestly
# in the generated header and in the documentation; do not inflate it.
GOLDEN_TOLERANCE = 1e-6


def _require_pingouin():
    try:
        import pingouin as pg
    except ImportError:  # pragma: no cover - dev-only path
        sys.stderr.write(
            "ERROR: pingouin is not importable.\n"
            "This helper must run in the oracle environment, e.g.\n"
            "  .\\.oracle-venv\\Scripts\\python.exe scripts\\dev\\generate_phase5_golden.py\n"
        )
        raise SystemExit(2)
    return pg


def _fmt(value) -> str:
    """Format a float/None for embedding as a Python literal."""
    if value is None:
        return "None"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return repr(value)
    if f != f:  # NaN
        return "None"
    return repr(round(f, 10))


EXPECTED_ICC_TYPES = [
    "ICC(1,1)",
    "ICC(A,1)",
    "ICC(C,1)",
    "ICC(1,k)",
    "ICC(A,k)",
    "ICC(C,k)",
]


def collect_icc(pg) -> dict:
    """Collect the Wine ICC dataset and all six oracle ICC variants.

    pingouin 0.6.1 labels its result rows directly in McGraw & Wong
    notation ("ICC(1,1)", "ICC(A,1)", ...), so no label mapping is needed.

    The CI95 column is rounded to 2 decimals by default
    (``pingouin.options["round.column.CI95"] = 2``). That rounding is
    temporarily disabled so the frozen oracle CI has full precision; the
    default-rounded values are frozen separately as
    ``ci95_reported`` — the numbers pingouin actually reports in its
    public output.
    """
    df = pg.read_dataset("icc")
    # Canonical pingouin column names for this dataset.
    wine_col, judge_col, score_col = "Wine", "Judge", "Scores"

    rows = [
        (str(r[wine_col]), str(r[judge_col]), float(r[score_col]))
        for _, r in df.iterrows()
    ]

    old_ci_round = pg.options.get("round.column.CI95")
    pg.options["round.column.CI95"] = None  # full precision
    try:
        icc = pg.intraclass_corr(
            data=df, targets=wine_col, raters=judge_col, ratings=score_col
        )
    finally:
        pg.options["round.column.CI95"] = old_ci_round

    icc_reported = pg.intraclass_corr(
        data=df, targets=wine_col, raters=judge_col, ratings=score_col
    )

    variants = {}
    for _, row in icc.iterrows():
        key = str(row["Type"])
        if key not in EXPECTED_ICC_TYPES:
            continue
        ci = row["CI95"]
        ci_lower = float(ci[0]) if ci is not None and len(ci) == 2 else None
        ci_upper = float(ci[1]) if ci is not None and len(ci) == 2 else None

        reported = icc_reported.loc[icc_reported["Type"] == key].iloc[0]["CI95"]
        variants[key] = {
            "icc": float(row["ICC"]),
            "F": float(row["F"]),
            "df1": int(row["df1"]),
            "df2": int(row["df2"]),
            "p_value": float(row["pval"]),
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "ci95_reported_lower": float(reported[0]),
            "ci95_reported_upper": float(reported[1]),
        }

    missing = set(EXPECTED_ICC_TYPES) - set(variants)
    if missing:
        raise SystemExit(f"ERROR: pingouin did not return variants: {sorted(missing)}")

    return {"rows": rows, "variants": variants, "pingouin_version": pg.__version__}


def collect_bland_altman(pg) -> dict:
    """Collect the Bland-Altman dataset and oracle agreement statistics."""
    import numpy as np
    from scipy import stats as scipy_stats

    ba = pg.read_dataset("blandaltman")
    a_vals = [float(v) for v in ba["A"].tolist()]
    b_vals = [float(v) for v in ba["B"].tolist()]

    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    diffs = a - b
    n = len(diffs)

    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    dof = n - 1
    confidence_level = 0.95
    agreement = 1.96

    t_crit = float(scipy_stats.t.ppf(1 - (1 - confidence_level) / 2, dof))
    se_mean = sd / np.sqrt(n)
    se_loa = np.sqrt(3 * sd**2 / n)

    loa_lower = bias - agreement * sd
    loa_upper = bias + agreement * sd

    return {
        "a": a_vals,
        "b": b_vals,
        "n_pairs": n,
        "confidence_level": confidence_level,
        "agreement_multiplier": agreement,
        "bias": bias,
        "sd_difference": sd,
        "loa_lower": loa_lower,
        "loa_upper": loa_upper,
        "ci_bias_lower": bias - t_crit * se_mean,
        "ci_bias_upper": bias + t_crit * se_mean,
        "ci_loa_lower_lower": loa_lower - t_crit * se_loa,
        "ci_loa_lower_upper": loa_lower + t_crit * se_loa,
        "ci_loa_upper_lower": loa_upper - t_crit * se_loa,
        "ci_loa_upper_upper": loa_upper + t_crit * se_loa,
        "pingouin_version": pg.__version__,
    }


def render(icc: dict, ba: dict) -> str:
    """Render the frozen fixture module."""
    out: list[str] = []
    w = out.append

    w('"""FROZEN Phase 5 golden fixtures — GENERATED FILE, DO NOT EDIT BY HAND.')
    w("")
    w("Regenerate with the development oracle environment:")
    w("    .\\\\.oracle-venv\\\\Scripts\\\\python.exe scripts\\\\dev\\\\generate_phase5_golden.py")
    w("")
    w("Provenance")
    w("----------")
    w(f"  oracle           : pingouin")
    w(f"  oracle version   : {icc['pingouin_version']}")
    w("  ICC source       : pingouin read_dataset('icc') — Wine dataset")
    w("  Bland-Altman src : pingouin read_dataset('blandaltman')")
    w(f"  asserted tolerance : {GOLDEN_TOLERANCE} absolute")
    w("")
    w("ICC CI95: pingouin 0.6.1 rounds its CI95 column to 2 decimals by")
    w("default. The generator disables that rounding, so `ci_lower` and")
    w("`ci_upper` below are the full-precision values pingouin computes")
    w("internally; `ci95_reported_*` are the numbers pingouin reports in")
    w("its public output (rounded to 2 decimals).")
    w("")
    w("Bland-Altman: pingouin 0.6.1 has no standalone statistics function")
    w("(plot_blandaltman is plotting-only), so bias, SD of differences,")
    w("limits of agreement and their CIs are computed here with the exact")
    w("formulas pingouin's plot_blandaltman uses internally: diff = A - B,")
    w("bias = mean(diff), SD = std(diff, ddof=1), LoA = bias +/- 1.96 * SD,")
    w("CI(bias) = bias +/- t(0.975, n-1) * SD/sqrt(n),")
    w("CI(LoA) = LoA +/- t(0.975, n-1) * sqrt(3 * SD**2 / n).")
    w("")
    w("The datasets and oracle values below are frozen literals. The")
    w("production test suite imports this module and MUST pass in an")
    w("environment where pingouin is not installed. Nothing in this file")
    w("imports pingouin.")
    w('"""')
    w("")
    w("# Absolute tolerance used by the Phase 5 golden assertions.")
    w(f"GOLDEN_TOLERANCE = {GOLDEN_TOLERANCE!r}")
    w("")
    w('ORACLE = "pingouin"')
    w(f'ORACLE_VERSION = "{icc["pingouin_version"]}"')
    w("")
    w("# ------------------------------------------------------------------")
    w("# ICC — Wine dataset (targets x raters x rating)")
    w("# ------------------------------------------------------------------")
    w("")
    w("ICC_WINE_ROWS = [")
    for target, rater, score in icc["rows"]:
        w(f"    ({target!r}, {rater!r}, {_fmt(score)}),")
    w("]")
    w("")
    w("ICC_WINE_GOLDEN = {")
    for name in EXPECTED_ICC_TYPES:
        v = icc["variants"][name]
        w(f"    {name!r}: {{")
        w(f'        "icc": {_fmt(v["icc"])},')
        w(f'        "F": {_fmt(v["F"])},')
        w(f'        "df1": {v["df1"]},')
        w(f'        "df2": {v["df2"]},')
        w(f'        "p_value": {_fmt(v["p_value"])},')
        w(f'        "ci_lower": {_fmt(v["ci_lower"])},')
        w(f'        "ci_upper": {_fmt(v["ci_upper"])},')
        w(f'        "ci95_reported_lower": {_fmt(v["ci95_reported_lower"])},')
        w(f'        "ci95_reported_upper": {_fmt(v["ci95_reported_upper"])},')
        w("    },")
    w("}")
    w("")
    w("# ------------------------------------------------------------------")
    w("# Bland-Altman — paired two-method dataset")
    w("# ------------------------------------------------------------------")
    w("")
    w("BLAND_ALTMAN_A = [")
    for v in ba["a"]:
        w(f"    {_fmt(v)},")
    w("]")
    w("")
    w("BLAND_ALTMAN_B = [")
    for v in ba["b"]:
        w(f"    {_fmt(v)},")
    w("]")
    w("")
    w("BLAND_ALTMAN_GOLDEN = {")
    for key in [
        "n_pairs",
        "confidence_level",
        "agreement_multiplier",
        "bias",
        "sd_difference",
        "loa_lower",
        "loa_upper",
        "ci_bias_lower",
        "ci_bias_upper",
        "ci_loa_lower_lower",
        "ci_loa_lower_upper",
        "ci_loa_upper_lower",
        "ci_loa_upper_upper",
    ]:
        val = ba[key]
        if isinstance(val, int) and not isinstance(val, bool):
            w(f'    "{key}": {val},')
        else:
            w(f'    "{key}": {_fmt(val)},')
    w("}")
    w("")
    return "\n".join(out)


def main() -> int:
    pg = _require_pingouin()
    print(f"pingouin version detected: {pg.__version__}")
    if not pg.__version__.startswith("0.6.1"):
        sys.stderr.write(
            f"WARNING: expected pingouin 0.6.1, found {pg.__version__}. "
            "Regenerated constants will not match the documented oracle version.\n"
        )

    icc = collect_icc(pg)
    ba = collect_bland_altman(pg)

    print(f"ICC rows collected          : {len(icc['rows'])}")
    print(f"ICC variants collected      : {len(icc['variants'])}")
    print(f"Bland-Altman pairs collected: {ba['n_pairs']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    init_path = OUTPUT_PATH.parent / "__init__.py"
    if not init_path.exists():
        init_path.write_text(
            '"""Frozen test fixtures. Generated; contains no live oracle imports."""\n',
            encoding="utf-8",
        )
    OUTPUT_PATH.write_text(render(icc, ba), encoding="utf-8")
    print(f"\nWrote {OUTPUT_PATH}")

    print("\nICC golden values:")
    for name, v in icc["variants"].items():
        print(
            f"  {name:9s} icc={v['icc']:.8f} F={v['F']:.8f} "
            f"df1={v['df1']} df2={v['df2']} "
            f"CI=[{v['ci_lower']}, {v['ci_upper']}]"
        )
    print("\nBland-Altman golden values:")
    for k in ["bias", "sd_difference", "loa_lower", "loa_upper"]:
        print(f"  {k:16s} {ba[k]:.8f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
