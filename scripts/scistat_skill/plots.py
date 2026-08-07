from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def group_plot(df: pd.DataFrame, response: str, group: str, output: str, seed: int = 20260807) -> str:
    work = df[[group, response]].dropna().copy()
    levels = list(pd.unique(work[group]))
    arrays = [pd.to_numeric(work.loc[work[group] == level, response], errors="coerce").dropna().to_numpy(float) for level in levels]
    fig, ax = plt.subplots(figsize=(max(6, len(levels) * 1.2), 5))
    ax.boxplot(arrays, tick_labels=[str(v) for v in levels], showfliers=False)
    rng = np.random.default_rng(seed)
    for i, values in enumerate(arrays, start=1):
        jitter = rng.normal(i, 0.04, len(values))
        ax.scatter(jitter, values, alpha=0.75)
    ax.set_xlabel(group)
    ax.set_ylabel(response)
    ax.set_title(f"{response} by {group}")
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def scatter_plot(df: pd.DataFrame, x_col: str, y_col: str, output: str) -> str:
    work = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    x, y = work[x_col].to_numpy(float), work[y_col].to_numpy(float)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x, y, alpha=0.8)
    if len(x) >= 2 and np.unique(x).size >= 2:
        coef = np.polyfit(x, y, 1)
        xx = np.linspace(x.min(), x.max(), 100)
        ax.plot(xx, coef[0] * xx + coef[1])
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"{y_col} vs {x_col}")
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output
