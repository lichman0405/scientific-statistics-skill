import pandas as pd
import pytest
from scistat_skill.regression import ols_regression


def test_ols_recovers_line():
    df = pd.DataFrame({"x": [0,1,2,3,4,5], "y": [1.0,3.1,5.0,7.2,9.0,11.1]})
    out = ols_regression(df, "y ~ x")
    coefs = {c["term"]: c["estimate"] for c in out["coefficients"]}
    assert coefs["Intercept"] == pytest.approx(1.0, abs=0.15)
    assert coefs["x"] == pytest.approx(2.02, abs=0.08)
    assert out["r_squared"] > 0.99
