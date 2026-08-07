from pathlib import Path
from scistat_skill.io import load_table
from scistat_skill.qc import inspect_dataframe

ROOT = Path(__file__).resolve().parents[1]


def test_pseudoreplication_example_is_flagged():
    df = load_table(ROOT / "examples" / "pseudoreplication_demo.csv")
    out = inspect_dataframe(df)
    assert any(r["code"] == "PSEUDOREPLICATION_RISK" for r in out["risks"])
