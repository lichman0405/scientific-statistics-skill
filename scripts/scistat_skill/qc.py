from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd


ID_HINTS = ("id", "sample", "specimen", "batch", "synthesis", "run", "replicate", "measurement")
BATCH_HINTS = ("batch", "lot", "date", "operator", "instrument", "reactor", "oven")
TECH_HINTS = ("technical", "measurement", "repeat", "replicate")


def _numeric_profile(s: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if x.empty:
        return {}
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "median": float(x.median()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else None,
        "iqr": float(iqr),
        "iqr_outlier_count": int(((x < low) | (x > high)).sum()),
    }


def inspect_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    columns: list[dict[str, Any]] = []
    risks: list[dict[str, str]] = []
    candidates: dict[str, list[str]] = defaultdict(list)

    for col in df.columns:
        s = df[col]
        name = str(col)
        lname = name.lower()
        missing = int(s.isna().sum())
        unique = int(s.nunique(dropna=True))
        entry: dict[str, Any] = {
            "name": name,
            "dtype": str(s.dtype),
            "missing": missing,
            "missing_fraction": float(missing / len(df)) if len(df) else None,
            "unique": unique,
        }
        if pd.api.types.is_numeric_dtype(s):
            entry["numeric"] = _numeric_profile(s)
            candidates["numeric"].append(name)
        else:
            candidates["categorical"].append(name)

        if any(h in lname for h in ID_HINTS):
            candidates["identifier_like"].append(name)
        if any(h in lname for h in BATCH_HINTS):
            candidates["batch_like"].append(name)
        if any(h in lname for h in TECH_HINTS):
            candidates["replicate_like"].append(name)

        if len(df) and missing / len(df) >= 0.2:
            risks.append({"severity": "warning", "code": "HIGH_MISSINGNESS", "message": f"Column '{name}' has >=20% missing values."})
        if unique <= 1 and len(df) > 0:
            risks.append({"severity": "warning", "code": "CONSTANT_COLUMN", "message": f"Column '{name}' is constant or all-missing."})
        columns.append(entry)

    duplicated_rows = int(df.duplicated().sum())
    if duplicated_rows:
        risks.append({"severity": "warning", "code": "DUPLICATED_ROWS", "message": f"Found {duplicated_rows} fully duplicated rows."})

    # Conservative pseudo-replication warning: repeated sample-like identifiers indicate nested observations may exist.
    for col in candidates.get("identifier_like", []):
        lname = col.lower()
        if "sample" in lname or "synthesis" in lname or "batch" in lname:
            counts = df[col].value_counts(dropna=True)
            repeated = int((counts > 1).sum())
            if repeated:
                risks.append({
                    "severity": "critical-review",
                    "code": "PSEUDOREPLICATION_RISK",
                    "message": f"'{col}' repeats for {repeated} identifier values. Confirm whether rows are independent synthesis units or nested/technical measurements before inferential testing.",
                })

    if not candidates.get("batch_like"):
        risks.append({
            "severity": "review",
            "code": "NO_BATCH_FIELD_DETECTED",
            "message": "No obvious batch/operator/instrument field detected. For materials experiments, verify whether batch metadata exist outside this table.",
        })

    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "duplicated_rows": duplicated_rows,
        "columns": columns,
        "candidates": dict(candidates),
        "risks": risks,
        "hard_guardrail": "Do not infer statistical independence from row count alone.",
    }
