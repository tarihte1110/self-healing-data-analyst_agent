import pandas as pd

from src.cli import main
from src.nodes import _cheap_check
from src.tools.profiler import profile_dataframe

DATES = ["06/01/2025 10:40", "14/01/2025", "2025-01-07", "09.01.2025", "2025-13-20", "7 Jan 2025"]


def _q(values):
    return profile_dataframe(pd.DataFrame({"d": values}))["quality"]


def test_date_flags_and_range():
    q = _q(DATES)
    issues = q["column_issues"]["d"]
    assert "mixed_date_formats" in issues
    assert any("ambiguous_day_month:2(day_first_confirmed)" == i for i in issues)
    assert "unparseable_dates:1" in issues
    assert q["date_ranges"]["d"] == ["2025-01-06", "2025-01-14"]


def test_unknown_order_gives_no_range():
    q = _q(["06/01/2025", "03/02/2025", "01/05/2025"])
    assert any("order_unknown" in i for i in q["column_issues"]["d"])
    assert "date_ranges" not in q


def test_non_date_text_ignored():
    q = _q(["apple", "pear", "124,500"])
    assert "date_ranges" not in q


def test_cheap_check_date_range():
    q = _q(DATES)
    assert "outside" in _cheap_check("2025-06-01 2 articles", q)       # the real bug
    assert _cheap_check("2025-01-07 2 articles\n2025-01-15 1", q) == ""   # +-1 day slack
    assert _cheap_check("2025-01-07 ok", None) == ""


def test_cli_verbose_and_retries(tmp_path, capsys):
    csv = tmp_path / "a.csv"; pd.DataFrame({"x": [1]}).to_csv(csv, index=False)
    replies = iter(["```python\n1/0\n```", "```python\nprint('ok')\n```", "OK\nfine"])
    rc = main([str(csv), "q", "--output-dir", str(tmp_path / "o"), "--verbose"],
              llm_factory=lambda: (lambda p, **k: next(replies)))
    out = capsys.readouterr().out
    assert rc == 0 and "retries: 1" in out and "attempt 1 rejected" in out and "ZeroDivisionError" in out


def test_mixed_timezones_flag():
    q = _q(["2025-01-07T14:05:00Z", "2025-01-08 10:00", "2025-01-09 10:00"])
    assert "mixed_timezones" in q["column_issues"]["d"]
    assert "mixed_timezones" not in _q(["2025-01-07 10:00", "2025-01-08 10:00"]).get("column_issues", {}).get("d", [])
