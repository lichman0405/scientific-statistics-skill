from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}


def load_table(path: str | Path, sheet: str | int | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported input format: {ext}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".csv":
        return pd.read_csv(p)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(p, sheet_name=0 if sheet is None else sheet)

    with p.open("r", encoding="utf-8") as f:
        payload: Any = json.load(f)
    if isinstance(payload, list):
        return pd.DataFrame(payload)
    if isinstance(payload, dict):
        if "data" in payload and isinstance(payload["data"], list):
            return pd.DataFrame(payload["data"])
        try:
            return pd.DataFrame(payload)
        except ValueError as exc:
            raise ValueError("JSON must be a list of records, a column-oriented object, or contain a top-level 'data' record list.") from exc
    raise ValueError("Unsupported JSON structure")
