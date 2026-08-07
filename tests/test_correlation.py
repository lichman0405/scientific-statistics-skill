import pandas as pd
import pytest
from scipy import stats
from scistat_skill.correlation import correlate


def test_pearson_matches_scipy():
    df = pd.DataFrame({"x": [1,2,3,4,5], "y": [2,4,5,8,10]})
    out = correlate(df, "x", "y", "pearson")
    ref = stats.pearsonr(df.x, df.y)
    assert out["coefficient"] == pytest.approx(ref.statistic)
    assert out["p_value"] == pytest.approx(ref.pvalue)


def test_spearman_bootstrap_is_reproducible():
    df = pd.DataFrame({"x": [1,2,3,4,5,6], "y": [2,1,4,3,6,5]})
    a = correlate(df, "x", "y", "spearman", bootstrap=200, seed=123)
    b = correlate(df, "x", "y", "spearman", bootstrap=200, seed=123)
    assert a["confidence_interval_bootstrap"] == b["confidence_interval_bootstrap"]
