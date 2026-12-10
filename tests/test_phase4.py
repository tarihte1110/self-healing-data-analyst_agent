import sqlite3

import duckdb
import pandas as pd
import pytest

from src.cli import main
from src.loader import load_dataframe, load_hint

DF = pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 6]})


def _fence(c):
    return f"```python\n{c}\n```"


@pytest.fixture
def sources(tmp_path):
    csv = tmp_path / "d.csv"; DF.to_csv(csv, index=False)
    sq = tmp_path / "d.db"
    con = sqlite3.connect(sq); DF.to_sql("t", con, index=False); DF.to_sql("u", con, index=False); con.close()
    dk = tmp_path / "d.duckdb"
    con = duckdb.connect(str(dk)); con.register("df", DF); con.execute("CREATE TABLE t AS SELECT * FROM df"); con.close()
    return csv, sq, dk


def test_loaders(sources):
    csv, sq, dk = sources
    assert load_dataframe(csv).equals(DF)
    assert load_dataframe(sq, "t").equals(DF)
    assert load_dataframe(dk).equals(DF)  # single table, no --table needed
    with pytest.raises(ValueError):
        load_dataframe(sq)  # two tables
    with pytest.raises(ValueError):
        load_dataframe(sq, 'nope"; DROP')
    txt = csv.with_suffix(".txt"); txt.write_text("a")
    with pytest.raises(ValueError):
        load_dataframe(txt)


def test_hint_runs(sources, tmp_path):
    from src.tools.executor import execute_code
    for path, tbl in ((sources[0], None), (sources[1], "t"), (sources[2], None)):
        r = execute_code(load_hint(path, tbl) + "\nprint(len(df))", tmp_path)
        assert r.success and r.stdout.strip() == "3", r.stderr


def test_cli_end_to_end(sources, tmp_path, capsys):
    replies = iter([_fence("print('mean x = 2')"), "Mean of x is 2."])
    rc = main([str(sources[0]), "mean of x?", "--output-dir", str(tmp_path / "o")],
              llm_factory=lambda: (lambda p, **k: next(replies)))
    out = capsys.readouterr().out
    assert rc == 0 and "Mean of x is 2." in out and (tmp_path / "o" / "report.md").is_file()


def test_cli_failure_exit_code(sources, tmp_path):
    rc = main([str(sources[0]), "q", "--output-dir", str(tmp_path / "o"), "--max-attempts", "1"],
              llm_factory=lambda: (lambda p, **k: _fence("1/0")))
    assert rc == 1 and "Başarısız" in (tmp_path / "o" / "report.md").read_text(encoding="utf-8")


def test_cli_missing_key_and_file(tmp_path, capsys):
    assert main([str(tmp_path / "x.csv"), "q"], llm_factory=lambda: (lambda p, **k: "")) == 2
    def boom(): raise RuntimeError("no key")
    csv = tmp_path / "a.csv"; DF.to_csv(csv, index=False)
    assert main([str(csv), "q"], llm_factory=boom) == 2
