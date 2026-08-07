import json
import pandas as pd
from scistat_skill.io import load_table


def test_load_csv(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    df = load_table(p)
    assert df.shape == (2, 2)
    assert list(df.columns) == ["a", "b"]


def test_load_json_records(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps([{"a": 1}, {"a": 2}]), encoding="utf-8")
    df = load_table(p)
    assert df["a"].tolist() == [1, 2]


def test_load_xlsx(tmp_path):
    p = tmp_path / "x.xlsx"
    pd.DataFrame({"a": [1, 2]}).to_excel(p, index=False)
    df = load_table(p)
    assert df["a"].tolist() == [1, 2]
