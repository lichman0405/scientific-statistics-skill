from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

from .effects import cohen_dz, hedges_g, rank_biserial_from_u, signed_rank_biserial
from .multiple import adjust_pvalues


def _welch_df(x: np.ndarray, y: np.ndarray) -> float:
    v1, v2 = np.var(x, ddof=1) / len(x), np.var(y, ddof=1) / len(y)
    return float((v1 + v2) ** 2 / ((v1 ** 2) / (len(x) - 1) + (v2 ** 2) / (len(y) - 1)))


def _mean_diff_ci(x: np.ndarray, y: np.ndarray, equal_var: bool, confidence: float = 0.95) -> list[float]:
    n1, n2 = len(x), len(y)
    diff = float(np.mean(x) - np.mean(y))
    alpha = 1 - confidence
    if equal_var:
        df = n1 + n2 - 2
        pooled = (((n1 - 1) * np.var(x, ddof=1) + (n2 - 1) * np.var(y, ddof=1)) / df) ** 0.5
        se = pooled * np.sqrt(1 / n1 + 1 / n2)
    else:
        df = _welch_df(x, y)
        se = np.sqrt(np.var(x, ddof=1) / n1 + np.var(y, ddof=1) / n2)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    return [float(diff - tcrit * se), float(diff + tcrit * se)]


def _two_levels(df: pd.DataFrame, response: str, group: str, levels: list[str] | None = None) -> tuple[str, str, np.ndarray, np.ndarray]:
    work = df[[response, group]].dropna()
    present = [str(v) for v in pd.unique(work[group])]
    if levels is None:
        if len(present) != 2:
            raise ValueError(f"Expected exactly two groups, found {present}. Supply --levels for explicit selection.")
        a, b = present
    else:
        if len(levels) != 2:
            raise ValueError("Exactly two levels are required")
        a, b = [str(v) for v in levels]
    x = pd.to_numeric(work.loc[work[group].astype(str) == a, response], errors="coerce").dropna().to_numpy(float)
    y = pd.to_numeric(work.loc[work[group].astype(str) == b, response], errors="coerce").dropna().to_numpy(float)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("Each independent group requires at least two numeric observations")
    return a, b, x, y


def compare_two_independent(df: pd.DataFrame, response: str, group: str, method: str = "welch", levels: list[str] | None = None, confidence: float = 0.95) -> dict[str, Any]:
    a, b, x, y = _two_levels(df, response, group, levels)
    base = {
        "analysis": "two_independent_groups",
        "method": method,
        "response": response,
        "group": group,
        "levels": [a, b],
        "n": {a: len(x), b: len(y)},
        "means": {a: float(np.mean(x)), b: float(np.mean(y))},
        "medians": {a: float(np.median(x)), b: float(np.median(y))},
    }
    if method == "welch":
        res = stats.ttest_ind(x, y, equal_var=False)
        base.update({
            "statistic": float(res.statistic), "p_value": float(res.pvalue), "df": _welch_df(x, y),
            "mean_difference": float(np.mean(x) - np.mean(y)),
            "mean_difference_ci": _mean_diff_ci(x, y, False, confidence),
            "effect": {"name": "Hedges g", "value": hedges_g(x, y)},
        })
    elif method == "student":
        res = stats.ttest_ind(x, y, equal_var=True)
        base.update({
            "statistic": float(res.statistic), "p_value": float(res.pvalue), "df": len(x) + len(y) - 2,
            "mean_difference": float(np.mean(x) - np.mean(y)),
            "mean_difference_ci": _mean_diff_ci(x, y, True, confidence),
            "effect": {"name": "Hedges g", "value": hedges_g(x, y)},
        })
    elif method == "mannwhitney":
        res = stats.mannwhitneyu(x, y, alternative="two-sided")
        base.update({
            "statistic": float(res.statistic), "p_value": float(res.pvalue),
            "effect": {"name": "rank-biserial correlation", "value": rank_biserial_from_u(float(res.statistic), len(x), len(y))},
            "note": "This test targets stochastic ordering/distributional difference; it is not a generic test of medians.",
        })
    else:
        raise ValueError("method must be one of: welch, student, mannwhitney")
    return base


def compare_two_paired(df: pd.DataFrame, response: str, group: str, pair_id: str, method: str = "paired_t", levels: list[str] | None = None, confidence: float = 0.95) -> dict[str, Any]:
    work = df[[pair_id, group, response]].dropna()
    levels_present = [str(v) for v in pd.unique(work[group])]
    if levels is None:
        if len(levels_present) != 2:
            raise ValueError(f"Expected exactly two group levels, found {levels_present}")
        a, b = levels_present
    else:
        a, b = levels
    work = work[work[group].astype(str).isin([a, b])]
    pivot = work.assign(_g=work[group].astype(str)).pivot_table(index=pair_id, columns="_g", values=response, aggfunc="mean")
    pivot = pivot.dropna(subset=[a, b])
    x = pd.to_numeric(pivot[a], errors="coerce").to_numpy(float)
    y = pd.to_numeric(pivot[b], errors="coerce").to_numpy(float)
    diff = x - y
    if len(diff) < 2:
        raise ValueError("At least two complete pairs are required")
    base = {
        "analysis": "two_paired_groups", "method": method, "response": response, "group": group,
        "pair_id": pair_id, "levels": [a, b], "complete_pairs": len(diff),
        "mean_difference": float(np.mean(diff)), "median_difference": float(np.median(diff)),
    }
    if method == "paired_t":
        res = stats.ttest_rel(x, y)
        sd = np.std(diff, ddof=1)
        se = sd / np.sqrt(len(diff))
        tcrit = stats.t.ppf(1 - (1 - confidence) / 2, len(diff) - 1)
        base.update({
            "statistic": float(res.statistic), "p_value": float(res.pvalue), "df": len(diff) - 1,
            "mean_difference_ci": [float(np.mean(diff) - tcrit * se), float(np.mean(diff) + tcrit * se)],
            "effect": {"name": "Cohen dz", "value": cohen_dz(diff)},
        })
    elif method == "wilcoxon":
        res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        base.update({
            "statistic": float(res.statistic), "p_value": float(res.pvalue),
            "effect": {"name": "matched-pairs rank-biserial correlation", "value": signed_rank_biserial(diff)},
        })
    else:
        raise ValueError("method must be one of: paired_t, wilcoxon")
    return base


def compare_multiple(df: pd.DataFrame, response: str, group: str, method: str = "welch_anova", posthoc: bool = True, correction: str = "holm") -> dict[str, Any]:
    work = df[[response, group]].dropna().copy()
    work[response] = pd.to_numeric(work[response], errors="coerce")
    work = work.dropna(subset=[response])
    levels = list(pd.unique(work[group]))
    arrays = [work.loc[work[group] == level, response].to_numpy(float) for level in levels]
    if len(levels) < 3:
        raise ValueError("Multiple-group comparison requires at least three groups")
    if any(len(a) < 2 for a in arrays):
        raise ValueError("Each group requires at least two observations")

    result: dict[str, Any] = {
        "analysis": "multiple_independent_groups", "method": method, "response": response, "group": group,
        "levels": [str(v) for v in levels], "n": {str(l): int(len(a)) for l, a in zip(levels, arrays)},
    }
    if method == "anova":
        # Classical one-way ANOVA is equal-variance ANOVA: scipy's
        # f_oneway is equal-variance by default, so no keyword is needed.
        # Passing equal_var=True would require SciPy >= 1.16, but the
        # declared contract is scipy>=1.15 (Python 3.10 resolves 1.15.x).
        res = stats.f_oneway(*arrays)
        grand = work[response].mean()
        ss_between = sum(len(a) * (np.mean(a) - grand) ** 2 for a in arrays)
        ss_total = float(((work[response] - grand) ** 2).sum())
        eta2 = float(ss_between / ss_total) if ss_total > 0 else None
        result.update({"statistic": float(res.statistic), "p_value": float(res.pvalue), "effect": {"name": "eta_squared", "value": eta2}})
        if posthoc:
            tk = pairwise_tukeyhsd(work[response], work[group])
            rows = []
            for row in tk._results_table.data[1:]:
                rows.append({"group1": str(row[0]), "group2": str(row[1]), "mean_diff": float(row[2]), "p_adjusted": float(row[3]), "ci_low": float(row[4]), "ci_high": float(row[5]), "reject": bool(row[6])})
            result["posthoc"] = {"method": "Tukey HSD", "comparisons": rows}
    elif method == "welch_anova":
        res = anova_oneway(arrays, use_var="unequal")
        result.update({"statistic": float(res.statistic), "p_value": float(res.pvalue), "df": [float(res.df_num), float(res.df_denom)]})
        if posthoc:
            comps = []
            raw = []
            for (i, a), (j, b) in combinations(enumerate(arrays), 2):
                t = stats.ttest_ind(a, b, equal_var=False)
                comps.append({"group1": str(levels[i]), "group2": str(levels[j]), "statistic": float(t.statistic), "p_raw": float(t.pvalue), "effect_hedges_g": hedges_g(a, b)})
                raw.append(float(t.pvalue))
            adj = adjust_pvalues(raw, correction)
            for c, p in zip(comps, adj):
                c["p_adjusted"] = p
            result["posthoc"] = {"method": f"pairwise Welch t-tests + {correction}", "comparisons": comps}
    elif method == "kruskal":
        res = stats.kruskal(*arrays)
        n, k = len(work), len(levels)
        eps2 = max(0.0, float((res.statistic - k + 1) / (n - k))) if n > k else None
        result.update({"statistic": float(res.statistic), "p_value": float(res.pvalue), "effect": {"name": "epsilon_squared", "value": eps2}})
        if posthoc:
            comps, raw = [], []
            for (i, a), (j, b) in combinations(enumerate(arrays), 2):
                u = stats.mannwhitneyu(a, b, alternative="two-sided")
                comps.append({"group1": str(levels[i]), "group2": str(levels[j]), "statistic": float(u.statistic), "p_raw": float(u.pvalue), "effect_rank_biserial": rank_biserial_from_u(float(u.statistic), len(a), len(b))})
                raw.append(float(u.pvalue))
            adj = adjust_pvalues(raw, correction)
            for c, p in zip(comps, adj):
                c["p_adjusted"] = p
            result["posthoc"] = {"method": f"pairwise Mann-Whitney U + {correction}", "comparisons": comps}
    else:
        raise ValueError("method must be one of: anova, welch_anova, kruskal")
    return result
