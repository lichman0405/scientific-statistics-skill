from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


def _bootstrap_spearman(x: np.ndarray, y: np.ndarray, confidence: float, n_boot: int, seed: int) -> list[float | None]:
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        if np.unique(xb).size < 2 or np.unique(yb).size < 2:
            continue
        vals.append(stats.spearmanr(xb, yb).statistic)
    if not vals:
        return [None, None]
    alpha = 1 - confidence
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def correlate(df: pd.DataFrame, x_col: str, y_col: str, method: str = "pearson", confidence: float = 0.95, bootstrap: int = 2000, seed: int = 20260807) -> dict[str, Any]:
    work = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    x, y = work[x_col].to_numpy(float), work[y_col].to_numpy(float)
    if len(x) < 3:
        raise ValueError("Correlation requires at least three complete pairs")
    if method == "pearson":
        res = stats.pearsonr(x, y)
        ci = res.confidence_interval(confidence_level=confidence)
        return {"analysis": "correlation", "method": "pearson", "x": x_col, "y": y_col, "n": len(x), "coefficient": float(res.statistic), "p_value": float(res.pvalue), "confidence_interval": [float(ci.low), float(ci.high)], "warning": "Correlation does not establish causality."}
    if method == "spearman":
        res = stats.spearmanr(x, y)
        ci = _bootstrap_spearman(x, y, confidence, bootstrap, seed)
        return {"analysis": "correlation", "method": "spearman", "x": x_col, "y": y_col, "n": len(x), "coefficient": float(res.statistic), "p_value": float(res.pvalue), "confidence_interval_bootstrap": ci, "bootstrap_resamples": bootstrap, "seed": seed, "warning": "Correlation does not establish causality."}
    raise ValueError("method must be pearson or spearman")
