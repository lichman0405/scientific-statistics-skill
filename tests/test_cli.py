import json
from pathlib import Path

from scistat_skill.cli import main


def test_cli_inspect_writes_json(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("synthesis_id,BET\nS1,900\nS2,1000\n", encoding="utf-8")
    out = tmp_path / "result.json"
    rc = main(["inspect", str(data), "--output", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["n_rows"] == 2


# ===================================================================
# Reproducibility CLI smoke tests — all seven methods
# ===================================================================


def _write_repro_csv(tmp_path) -> Path:
    """Complete balanced 6 targets x 2 methods, 3 batches x 4 measurements.

    Serves every reproducibility method: each target is one experimental
    unit measured by two methods, with distinct measurement ids.
    """
    lines = [
        "experimental_unit_id,measurement_id,target,method,status,BET",
    ]
    for t in range(6):
        base = 1000.0 + t * 40
        lines.append(
            f"B{t},B{t}-m0,T{t},old_BET,success,{base:.2f}"
        )
        lines.append(
            f"B{t},B{t}-m1,T{t},new_BET,success,{base + 12.0:.2f}"
        )
    path = tmp_path / "repro.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run_repro(tmp_path, extra_args, name):
    data = _write_repro_csv(tmp_path)
    out = tmp_path / f"{name}.json"
    rc = main([
        "reproducibility", str(data),
        "--response", "BET",
        "--experimental-unit", "experimental_unit_id",
        "--output", str(out),
    ] + extra_args)
    assert rc == 0, f"CLI returned {rc} for {name}"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    # Strict JSON: the written file must already be NaN-free.
    json.dumps(payload, allow_nan=False)
    return payload


def test_cli_reproducibility_inspect(tmp_path):
    payload = _run_repro(
        tmp_path,
        [
            "--method", "inspect",
            "--target", "target",
            "--method-column", "method",
            "--measurement", "measurement_id",
            "--repro-status-column", "status",
        ],
        "inspect",
    )
    assert payload["n_experimental_units"] == 6
    assert isinstance(payload["measurements_per_unit"], dict)
    assert "exclusion_provenance" in payload


def test_cli_reproducibility_recommend(tmp_path):
    payload = _run_repro(
        tmp_path,
        [
            "--method", "recommend",
            "--target", "target",
            "--method-column", "method",
            "--measurement", "measurement_id",
        ],
        "recommend",
    )
    assert "candidate_methods" in payload
    assert "reasoning_codes" in payload


def test_cli_reproducibility_variance_decomposition(tmp_path):
    payload = _run_repro(
        tmp_path, ["--method", "variance_decomposition"], "variance"
    )
    assert "fit_status" in payload


def test_cli_reproducibility_vc_icc(tmp_path):
    payload = _run_repro(tmp_path, ["--method", "vc_icc"], "vc_icc")
    assert "fit_status" in payload


def test_cli_reproducibility_classical_icc(tmp_path):
    payload = _run_repro(
        tmp_path,
        [
            "--method", "classical_icc",
            "--target", "target",
            "--rater", "method",
        ],
        "classical_icc",
    )
    assert payload["fit_status"] == "fitted"
    assert len(payload["icc_variants"]) == 6


def test_cli_reproducibility_cv(tmp_path):
    payload = _run_repro(
        tmp_path, ["--method", "cv", "--scale-type", "ratio"], "cv"
    )
    assert payload["fit_status"] == "fitted"
    assert "overall_cv_percent" in payload


def test_cli_reproducibility_bland_altman(tmp_path):
    payload = _run_repro(
        tmp_path,
        [
            "--method", "bland_altman",
            "--target", "target",
            "--method-column", "method",
            "--method-a", "old_BET",
            "--method-b", "new_BET",
            "--acceptable-lower", "-20",
            "--acceptable-upper", "20",
        ],
        "bland_altman",
    )
    assert payload["fit_status"] == "fitted"
    assert payload["n_pairs"] == 6
    assert payload["difference_definition"] == "old_BET - new_BET"
