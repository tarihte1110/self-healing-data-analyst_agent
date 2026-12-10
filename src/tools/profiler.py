"""Deterministic CSV profiler: columns, dtypes, missing values, numeric summary, sample rows."""
from __future__ import annotations

import json
import re
import warnings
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


_SENTINELS = {"n/a", "na", "null", "none", "nan", "-", "?", "unknown", ""}
_NUM_TEXT = re.compile(r"^-?[\d.,]+\s*[kmb]?$", re.IGNORECASE)


_DATE_RE = re.compile(
    r"^\s*(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})")
_DMY_RE = re.compile(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}")


def _date_info(v: pd.Series) -> tuple[list[str], list[str] | None]:
    """(issues, [min, max] ISO dates or None) for a text column; ([], None) if not date-like."""
    if not len(v) or v.str.match(_DATE_RE).mean() < 0.5:
        return [], None
    issues: list[str] = []
    shapes = v.str.replace(r"\d", "9", regex=True).str.replace(r"[A-Za-z]+", "a", regex=True).nunique()
    if shapes > 1:
        issues.append("mixed_date_formats")
    tz = v.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})\s*$", regex=True)
    if tz.any() and not tz.all():
        issues.append("mixed_timezones")
    parts = v.str.extract(_DMY_RE).dropna().astype(int)
    day_first = False
    if len(parts):
        ambiguous = int(((parts[0] <= 12) & (parts[1] <= 12)).sum())
        day_first = bool((parts[0] > 12).any() and not (parts[1] > 12).any())
        if ambiguous:
            issues.append(f"ambiguous_day_month:{ambiguous}(day_first_confirmed)" if day_first
                          else f"ambiguous_day_month:{ambiguous}(order_unknown)")
            if not day_first:
                return issues, None  # cannot trust any range
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.to_datetime(v, format="mixed", dayfirst=True, errors="coerce", utc=True).dropna()
    invalid = len(v) - len(d)
    if invalid:
        issues.append(f"unparseable_dates:{invalid}")
    rng = [d.min().date().isoformat(), d.max().date().isoformat()] if len(d) else None
    return issues, rng


def _text_issues(s: pd.Series) -> list[str]:
    """Data-quality flags for a text column."""
    v = s.dropna().astype(str)
    issues: list[str] = []
    norm = v.str.strip().str.lower()
    sent = int(norm.isin(_SENTINELS).sum())
    if sent:
        issues.append(f"sentinel_strings:{sent}")
    real = v[~norm.isin(_SENTINELS)]
    date_issues, _ = _date_info(real)
    issues += date_issues
    if len(real) and real.str.strip().str.match(_NUM_TEXT).mean() >= 0.5:
        issues.append("numbers_stored_as_text")
        neg = int(real.str.strip().str.startswith("-").sum())
        if neg:
            issues.append(f"negative_values:{neg}")
    groups = real.groupby(real.str.strip().str.lower()).agg(lambda x: sorted(set(x)))
    variants = [g for g in groups if len(g) > 1]
    if variants:
        issues.append("case_or_space_variants:" + "|".join("/".join(g) for g in variants[:5]))
    return issues


def _quality(df: pd.DataFrame) -> dict[str, Any]:
    """Only non-empty findings, to keep the LLM prompt small."""
    q: dict[str, Any] = {}
    dup = int(df.duplicated().sum())
    if dup:
        q["duplicate_rows"] = dup
    ids = [c for c in df.columns if str(c).lower().endswith("id") and df[c].is_unique]
    if ids:
        dup_ids = int(df.drop(columns=ids).duplicated().sum())
        if dup_ids:
            q["duplicate_rows_ignoring_id_columns"] = {"count": dup_ids, "id_columns": [str(c) for c in ids]}
    issues: dict[str, list[str]] = {}
    ranges: dict[str, list[str]] = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            neg = int((s < 0).sum())
            if neg:
                issues[str(c)] = [f"negative_values:{neg}"]
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            found = _text_issues(s)
            if found:
                issues[str(c)] = found
            real = s.dropna().astype(str)
            _, rng = _date_info(real[~real.str.strip().str.lower().isin(_SENTINELS)])
            if rng:
                ranges[str(c)] = rng
    if issues:
        q["column_issues"] = issues
    if ranges:
        q["date_ranges"] = ranges
    return q


def profile_dataframe(df: pd.DataFrame, sample_rows: int = 3) -> dict[str, Any]:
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
    return {"n_rows": n_rows, "n_cols": df.shape[1], "columns": columns, "quality": _quality(df),
            "sample_rows": sample}


def profile_csv(path: str | Path, sample_rows: int = 3, **read_kwargs: Any) -> dict[str, Any]:
    """Read a local CSV and profile it. Raises FileNotFoundError if missing."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CSV not found: {p}")
    result = profile_dataframe(pd.read_csv(p, **read_kwargs), sample_rows)
    return {"file": p.name, **result}


def profile_to_json(profile: dict[str, Any], compact: bool = False) -> str:
    """Stable JSON string (sorted keys). compact=True drops whitespace to save prompt tokens."""
    if compact:
        return json.dumps(profile, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True)
