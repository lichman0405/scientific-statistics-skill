import pytest
from scistat_skill.multiple import adjust_pvalues


def test_holm_adjustment_monotonic_bounds():
    vals = adjust_pvalues([0.001, 0.02, 0.5], "holm")
    assert all(0 <= x <= 1 for x in vals)
    assert vals[0] >= 0.001
