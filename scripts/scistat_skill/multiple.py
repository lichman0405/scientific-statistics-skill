from __future__ import annotations

from typing import Iterable
from statsmodels.stats.multitest import multipletests


def adjust_pvalues(pvalues: Iterable[float], method: str = "holm") -> list[float]:
    pvalues = list(float(p) for p in pvalues)
    if not pvalues:
        return []
    _, adjusted, _, _ = multipletests(pvalues, method=method)
    return [float(v) for v in adjusted]
