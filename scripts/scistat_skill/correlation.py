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


def _finite_or_none(value: float | None) -> float | None:
    """Return the float when finite, None otherwise (strict-JSON policy)."""
    if value is None:
        return None
    f = float(value)
    return f if np.isfinite(f) else None


def correlate(df: pd.DataFrame, x_col: str, y_col: str, method: str = "pearson", confidence: float = 0.95, bootstrap: int = 2000, seed: int = 20260807) -> dict[str, Any]:
    work = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    x, y = work[x_col].to_numpy(float), work[y_col].to_numpy(float)
    if len(x) < 3:
        raise ValueError("Correlation requires at least three complete pairs")

    # Constant or near-constant input makes Pearson/Spearman undefined
    # (NaN coefficient/p-value). Strict-JSON policy: report None plus an
    # explicit note, never JSON NaN.
    degenerate = np.unique(x).size < 2 or np.unique(y).size < 2
    note = "Correlation does not establish causality."
    if degenerate:
        note = (
            "One or both variables are constant: the correlation "
            "coefficient is undefined (reported as null). "
            "Correlation does not establish causality."
        )

    if method == "pearson":
        if degenerate:
            return {"analysis": "correlation", "method": "pearson", "x": x_col, "y": y_col,
                    "n": len(x), "coefficient": None, "p_value": None,
                    "confidence_interval": [None, None], "warning": note}
        res = stats.pearsonr(x, y)
        ci = res.confidence_interval(confidence_level=confidence)
        return {"analysis": "correlation", "method": "pearson", "x": x_col, "y": y_col, "n": len(x), "coefficient": float(res.statistic), "p_value": float(res.pvalue), "confidence_interval": [_finite_or_none(ci.low), _finite_or_none(ci.high)], "warning": "Correlation does not establish causality."}
    if method == "spearman":
        if degenerate:
            return {"analysis": "correlation", "method": "spearman", "x": x_col, "y": y_col,
                    "n": len(x), "coefficient": None, "p_value": None,
                    "confidence_interval_bootstrap": [None, None],
                    "bootstrap_resamples": bootstrap, "seed": seed, "warning": note}
        res = stats.spearmanr(x, y)
        ci = _bootstrap_spearman(x, y, confidence, bootstrap, seed)
        return {"analysis": "correlation", "method": "spearman", "x": x_col, "y": y_col, "n": len(x), "coefficient": float(res.statistic), "p_value": float(res.pvalue), "confidence_interval_bootstrap": ci, "bootstrap_resamples": bootstrap, "seed": seed, "warning": "Correlation does not establish causality."}
    raise ValueError("method must be pearson or spearman")
