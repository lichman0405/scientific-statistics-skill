from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _summary_series(s: pd.Series, confidence: float = 0.95) -> dict[str, Any]:
    x = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    n = len(x)
    if n == 0:
        return {"n": 0, "missing": int(s.isna().sum())}
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else None
    sem = sd / np.sqrt(n) if sd is not None else None
    alpha = 1 - confidence
    if n > 1 and sem is not None:
        tcrit = stats.t.ppf(1 - alpha / 2, df=n - 1)
        ci = [float(mean - tcrit * sem), float(mean + tcrit * sem)]
    else:
        ci = [None, None]
    q1, median, q3 = [float(v) for v in x.quantile([0.25, 0.5, 0.75])]
    cv = None if mean == 0 or sd is None else float(sd / abs(mean))
    return {
        "n": int(n),
        "missing": int(s.isna().sum()),
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "mean_ci": ci,
        "median": median,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": float(x.min()),
        "max": float(x.max()),
        "cv": cv,
    }


def summarize(df: pd.DataFrame, columns: list[str], group: str | None = None, confidence: float = 0.95) -> dict[str, Any]:
    missing = [c for c in columns + ([group] if group else []) if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")

    if group is None:
        return {"overall": {c: _summary_series(df[c], confidence) for c in columns}}

    groups: dict[str, Any] = {}
    for level, sub in df.groupby(group, dropna=False, observed=False):
        label = "<NA>" if pd.isna(level) else str(level)
        groups[label] = {c: _summary_series(sub[c], confidence) for c in columns}
    return {"group_column": group, "groups": groups}
