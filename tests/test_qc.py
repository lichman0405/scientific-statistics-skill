import pandas as pd
from scistat_skill.qc import inspect_dataframe


def test_repeated_synthesis_id_flags_pseudoreplication():
    df = pd.DataFrame({
        "synthesis_id": ["S1", "S1", "S2", "S2"],
        "measurement_id": [1, 2, 1, 2],
        "BET": [900, 905, 1000, 1005],
    })
    out = inspect_dataframe(df)
    codes = {r["code"] for r in out["risks"]}
    assert "PSEUDOREPLICATION_RISK" in codes


def test_duplicate_rows_flagged():
    df = pd.DataFrame({"a": [1, 1], "b": [2, 2]})
    out = inspect_dataframe(df)
    assert out["duplicated_rows"] == 1
