from __future__ import annotations

import math
import numpy as np
from scipy import stats


def hedges_g(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return None
    s1, s2 = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled_var = ((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2)
    if pooled_var <= 0:
        return None
    d = (np.mean(x) - np.mean(y)) / math.sqrt(pooled_var)
    df = n1 + n2 - 2
    correction = 1 - 3 / (4 * df - 1) if df > 1 else 1.0
    return float(correction * d)


def cohen_dz(diff: np.ndarray) -> float | None:
    diff = np.asarray(diff, dtype=float)
    if len(diff) < 2:
        return None
    sd = np.std(diff, ddof=1)
    if sd == 0:
        return None
    return float(np.mean(diff) / sd)


def rank_biserial_from_u(u: float, n1: int, n2: int) -> float | None:
    if n1 == 0 or n2 == 0:
        return None
    return float(2 * u / (n1 * n2) - 1)


def signed_rank_biserial(diff: np.ndarray) -> float | None:
    diff = np.asarray(diff, dtype=float)
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diff))
    pos = float(ranks[diff > 0].sum())
    neg = float(ranks[diff < 0].sum())
    denom = pos + neg
    return None if denom == 0 else float((pos - neg) / denom)
