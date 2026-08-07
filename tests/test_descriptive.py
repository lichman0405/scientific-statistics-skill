import pytest
import pandas as pd
from scistat_skill.descriptive import summarize


def test_descriptive_mean_median():
    df = pd.DataFrame({"x": [1, 2, 3, 4]})
    out = summarize(df, ["x"])["overall"]["x"]
    assert out["mean"] == pytest.approx(2.5)
    assert out["median"] == pytest.approx(2.5)
    assert out["n"] == 4
