from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def emit_json(payload: dict[str, Any], output: str | None = None) -> str:
    text = json.dumps(clean_json(payload), ensure_ascii=False, indent=2)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    return text
