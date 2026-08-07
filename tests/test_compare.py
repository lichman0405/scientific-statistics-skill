import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scistat_skill.compare import compare_two_independent, compare_two_paired, compare_multiple


def test_welch_matches_scipy():
    a = [1.0, 2.0, 3.0, 4.0]
    b = [3.0, 5.0, 6.0, 9.0]
    df = pd.DataFrame({"g": ["A"] * 4 + ["B"] * 4, "y": a + b})
    out = compare_two_independent(df, "y", "g", "welch", ["A", "B"])
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert out["statistic"] == pytest.approx(ref.statistic)
    assert out["p_value"] == pytest.approx(ref.pvalue)
    assert out["mean_difference"] == pytest.approx(np.mean(a) - np.mean(b))


def test_group_swap_flips_effect_not_pvalue():
    df = pd.DataFrame({"g": ["A"] * 4 + ["B"] * 4, "y": [1, 2, 3, 4, 5, 6, 7, 8]})
    ab = compare_two_independent(df, "y", "g", "welch", ["A", "B"])
    ba = compare_two_independent(df, "y", "g", "welch", ["B", "A"])
    assert ab["p_value"] == pytest.approx(ba["p_value"])
    assert ab["mean_difference"] == pytest.approx(-ba["mean_difference"])
    assert ab["effect"]["value"] == pytest.approx(-ba["effect"]["value"])


def test_paired_requires_complete_pairs():
    df = pd.DataFrame({
        "id": [1, 1, 2, 2, 3, 3],
        "g": ["pre", "post"] * 3,
        "y": [1, 2, 2, 4, 3, 6],
    })
    out = compare_two_paired(df, "y", "g", "id", "paired_t", ["pre", "post"])
    assert out["complete_pairs"] == 3
    assert out["mean_difference"] == pytest.approx(-2.0)


def test_welch_anova_three_groups():
    df = pd.DataFrame({"g": ["A"] * 3 + ["B"] * 3 + ["C"] * 3, "y": [1,2,3, 5,6,7, 10,11,14]})
    out = compare_multiple(df, "y", "g", "welch_anova")
    assert out["p_value"] < 0.05
    assert len(out["posthoc"]["comparisons"]) == 3


def test_multi_rejects_two_groups():
    df = pd.DataFrame({"g": ["A", "A", "B", "B"], "y": [1,2,3,4]})
    with pytest.raises(ValueError):
        compare_multiple(df, "y", "g", "welch_anova")
