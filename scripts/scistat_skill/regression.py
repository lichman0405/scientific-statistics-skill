from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera


def ols_regression(df: pd.DataFrame, formula: str, confidence: float = 0.95) -> dict[str, Any]:
    model = smf.ols(formula=formula, data=df).fit()
    alpha = 1 - confidence
    ci = model.conf_int(alpha=alpha)
    params = []
    for name in model.params.index:
        params.append({
            "term": str(name),
            "estimate": float(model.params[name]),
            "std_error": float(model.bse[name]),
            "t": float(model.tvalues[name]),
            "p_value": float(model.pvalues[name]),
            "ci_low": float(ci.loc[name, 0]),
            "ci_high": float(ci.loc[name, 1]),
        })
    jb_stat, jb_p, skew, kurt = jarque_bera(model.resid)
    bp_stat, bp_p, _, _ = het_breuschpagan(model.resid, model.model.exog)
    influence = model.get_influence()
    cooks = influence.cooks_distance[0]
    max_idx = int(np.nanargmax(cooks)) if len(cooks) else None
    threshold = 4 / model.nobs if model.nobs else None
    return {
        "analysis": "ols_regression",
        "formula": formula,
        "n": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(model.rsquared_adj),
        "f_statistic": float(model.fvalue) if model.fvalue is not None else None,
        "f_p_value": float(model.f_pvalue) if model.f_pvalue is not None else None,
        "coefficients": params,
        "diagnostics": {
            "jarque_bera": {"statistic": float(jb_stat), "p_value": float(jb_p), "skew": float(skew), "kurtosis": float(kurt)},
            "breusch_pagan": {"statistic": float(bp_stat), "p_value": float(bp_p)},
            "cooks_distance": {"max": float(cooks[max_idx]) if max_idx is not None else None, "max_observation_position": max_idx, "review_threshold_4_over_n": float(threshold) if threshold is not None else None, "n_above_threshold": int((cooks > threshold).sum()) if threshold is not None else None},
        },
        "guardrail": "Do not use automated variable selection or interpret association as causation without an experimental/causal design.",
    }
