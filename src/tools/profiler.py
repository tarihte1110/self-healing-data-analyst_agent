"""Deterministic CSV profiler: columns, dtypes, missing values, numeric summary, sample rows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _py(value: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-safe Python values (NaN/NaT -> None)."""
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def profile_dataframe(df: pd.DataFrame, sample_rows: int = 5) -> dict[str, Any]:
    """Profile a DataFrame. Same input always gives the same output."""
    n_rows = len(df)
    columns: list[dict[str, Any]] = []
    for name in df.columns:
        s = df[name]
        missing = int(s.isna().sum())
        info: dict[str, Any] = {
            "name": str(name),
            "dtype": str(s.dtype),
            "missing": missing,
            "missing_pct": round(100 * missing / n_rows, 2) if n_rows else 0.0,
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            d = s.describe()
            info["numeric"] = {
                k: _py(d.get(k)) for k in ("mean", "std", "min", "25%", "50%", "75%", "max")
            }
        columns.append(info)
    sample = df.head(sample_rows).astype(object).map(_py).to_dict(orient="records")
    return {"n_rows": n_rows, "n_cols": df.shape[1], "columns": columns, "sample_rows": sample}


def profile_csv(path: str | Path, sample_rows: int = 5, **read_kwargs: Any) -> dict[str, Any]:
    """Read a local CSV and profile it. Raises FileNotFoundError if missing."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CSV not found: {p}")
    result = profile_dataframe(pd.read_csv(p, **read_kwargs), sample_rows)
    return {"file": p.name, **result}


def profile_to_json(profile: dict[str, Any]) -> str:
    """Stable JSON string (sorted keys) for prompts/logs."""
    return json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True)
