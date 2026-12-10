import csv

import pandas as pd

from src.cli import USAGE_FIELDS, main
from src.graph import run_analysis
from src.nodes import FINAL_PROMPT, VALIDATE_PROMPT, report_format


def _fence(c):
    return f"```python\n{c}\n```"


class Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, prompt, **kw):
        self.calls.append(prompt)
        return self.replies[min(len(self.calls), len(self.replies)) - 1]


def _csv(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({"x": [1, 2]}).to_csv(p, index=False)
    return str(p)


def test_criteria_objective_only():
    assert "NOT reasons for FIX" in VALIDATE_PROMPT and "synonyms" in VALIDATE_PROMPT
    assert "You can NOT request a fix" in FINAL_PROMPT


def test_report_format_sections_per_lang():
    assert "## Varsayımlar" in report_format("tr") and "Turkish" in report_format("tr")
    assert "## Assumptions" in report_format("en") and "English" in report_format("en")


def test_rejection_cap_accepts_with_concern(tmp_path):
    # gen, FIX (1st rejection), gen, final review must not be able to reject
    llm = Scripted(_fence("print('a')"), "FIX: merge wrong", _fence("print('b')"),
                   "OK\n## Özet\nb\n## Uyarılar\n- Doğrulayıcı endişesi: merge belirsiz")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"), max_attempts=5, max_rejections=1)
    assert s["success"] and s["rejections"] == 1 and s["attempts"] == 2 and s["concerns"]
    assert "You can NOT request a fix" in llm.calls[3] and "Doğrulayıcı endişesi" in s["report"]


def test_last_attempt_uses_final_prompt(tmp_path):
    llm = Scripted(_fence("print('a')"), "OK\n## Özet\na")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"), max_attempts=1, max_rejections=5)
    assert s["success"] and "You can NOT request a fix" in llm.calls[1]


def test_final_mode_fix_reply_becomes_warning(tmp_path):
    llm = Scripted(_fence("print('a')"), "FIX: still wrong")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"), max_attempts=1)
    assert s["success"] and "still wrong" in s["report"] and s["concerns"]


def test_english_report(tmp_path):
    llm = Scripted(_fence("print('a')"), "OK\n## Summary\na")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"), lang="en")
    assert "# Analysis Report" in s["report"] and "2 rows × 1 columns" in s["report"]
    assert "Data quality findings" in s["report"] and "English" in llm.calls[1]


def test_usage_log(tmp_path):
    log = tmp_path / "u.csv"
    for _ in range(2):
        it = iter([_fence("print('a')"), "OK\n## Özet\na"])
        assert main([_csv(tmp_path), "q", "--output-dir", str(tmp_path / "o"), "--usage-log", str(log)],
                    llm_factory=lambda: (lambda p, **k: next(it))) == 0
    rows = list(csv.DictReader(log.open(encoding="utf-8")))
    assert len(rows) == 2 and list(rows[0]) == USAGE_FIELDS and rows[0]["success"] == "True"


def test_fix_reason_is_first_line_only(tmp_path):
    llm = Scripted(_fence("print('a')"), "FIX: dates not parsed\n## Özet\nlong report", _fence("print('b')"), "OK\n## Özet\nb")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"), max_attempts=3, max_rejections=1)
    assert s["history"][0]["error"] == "dates not parsed"


def test_default_never_rejects(tmp_path):
    llm = Scripted(_fence("print('a')"), "FIX: something")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"))
    assert s["success"] and s["rejections"] == 0 and len(llm.calls) == 2 and s["concerns"]
