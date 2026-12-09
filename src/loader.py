"""Local data sources: CSV, SQLite, DuckDB -> DataFrame + a snippet telling the LLM how to load it."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

CSV_EXT, SQLITE_EXT, DUCKDB_EXT = {".csv"}, {".sqlite", ".sqlite3", ".db"}, {".duckdb"}


def _kind(path: Path) -> str:
    ext = path.suffix.lower()
    for kind, exts in (("csv", CSV_EXT), ("sqlite", SQLITE_EXT), ("duckdb", DUCKDB_EXT)):
        if ext in exts:
            return kind
    raise ValueError(f"Unsupported data file: {path.name} (use .csv, .sqlite/.db, .duckdb)")


def _tables(path: Path, kind: str) -> list[str]:
    if kind == "sqlite":
        con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        finally:
            con.close()
    import duckdb
    con = duckdb.connect(str(path), read_only=True)
    try:
        return sorted(r[0] for r in con.execute("SHOW TABLES").fetchall())
    finally:
        con.close()


def _resolve_table(path: Path, kind: str, table: str | None) -> str:
    tables = _tables(path, kind)
    if table is None:
        if len(tables) != 1:
            raise ValueError(f"Pass --table; available tables: {tables}")
        return tables[0]
    if table not in tables:
        raise ValueError(f"Table '{table}' not found; available: {tables}")
    return table  # validated against the real table list, so safe to quote below


def load_dataframe(path: str | Path, table: str | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Data file not found: {p}")
    kind = _kind(p)
    if kind == "csv":
        return pd.read_csv(p)
    t = _resolve_table(p, kind, table)
    if kind == "sqlite":
        con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    else:
        import duckdb
        con = duckdb.connect(str(p), read_only=True)
    try:
        return pd.read_sql_query(f'SELECT * FROM "{t}"', con) if kind == "sqlite" \
            else con.execute(f'SELECT * FROM "{t}"').df()
    finally:
        con.close()


def load_hint(path: str | Path, table: str | None = None) -> str:
    """Python snippet (as text) that loads the data into `df`; shown to the LLM."""
    p = Path(path).resolve()  # generated code runs with cwd=output_dir, so path must be absolute
    kind = _kind(p)
    if kind == "csv":
        return f"import pandas as pd\ndf = pd.read_csv(r'{p}')"
    t = _resolve_table(p, kind, table)
    if kind == "sqlite":
        return (f"import sqlite3, pandas as pd\ncon = sqlite3.connect(r'file:{p.as_posix()}?mode=ro', uri=True)\n"
                f"df = pd.read_sql_query('SELECT * FROM \"{t}\"', con)")
    return (f"import duckdb\ncon = duckdb.connect(r'{p}', read_only=True)\n"
            f"df = con.execute('SELECT * FROM \"{t}\"').df()")
# shortcut: read-only is a hint to the LLM, not enforced for generated code; upgrade by copying the DB before running.
