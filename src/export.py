"""Save the result tables of a run as JSON at full precision, for the report (``report/numbers.json``)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def plain(x: Any) -> Any:
    """``x`` as a JSON value: numpy scalars converted, NaN as None, tuples and other objects as text."""
    if isinstance(x, (np.generic,)):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x if isinstance(x, (bool, int, float, str)) or x is None else str(x)


def records(df: pd.DataFrame | pd.Series) -> list[dict[str, Any]]:
    """Rows as dictionaries; the index becomes the column "row" (unless it is the default 0..n index)."""
    df = df.to_frame() if isinstance(df, pd.Series) else df
    if not isinstance(df.index, pd.RangeIndex):
        df = df.rename_axis("row").reset_index()
    return [{str(k): plain(v) for k, v in r.items()} for r in df.to_dict("records")]


def save(path: str | Path, tables: Mapping[str, pd.DataFrame | pd.Series], scalars: Mapping[str, Any]) -> None:
    """Write ``{"scalar": {...}, "tables": {name: rows}}``; refuses a table with a user ID column."""
    for name, t in tables.items():
        if "msno" in [*getattr(t, "columns", []), t.index.name]:
            raise ValueError(f"table {name!r} holds user IDs")
    out = {"scalar": {k: plain(v) for k, v in scalars.items()}, "tables": {k: records(t) for k, t in tables.items()}}
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
