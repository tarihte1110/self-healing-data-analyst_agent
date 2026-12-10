import io
import json

import pandas as pd

from src import llm as llm_mod
from src.graph import run_analysis
from src.nodes import PROMPT, _cheap_check
from src.tools.profiler import profile_dataframe


def _fence(c):
    return f"```python\n{c}\n```"


class Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, prompt, **kw):
        self.calls.append((prompt, kw))
        return self.replies[min(len(self.calls), len(self.replies)) - 1]


def _csv(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({"id": ["a", "b", "c"], "v": [1, 2, 2], "views": ["1,200", "-1", "N/A"],
                  "cat": ["Eco", "eco ", "Sport"]}).to_csv(p, index=False)
    return str(p)


def test_quality_flags():
    df = pd.DataFrame({"id": ["a", "b", "c"], "x": [1, 5, 5], "views": ["1,200", "-1", "N/A"],
                       "cat": ["Eco", "eco ", "Sport"], "n": [3, -2, 4]})
    q = profile_dataframe(df)["quality"]
    assert "duplicate_rows_ignoring_id_columns" not in q
    ci = q["column_issues"]
    assert "numbers_stored_as_text" in ci["views"] and "negative_values:1" in ci["views"]
    assert any(i.startswith("sentinel_strings") for i in ci["views"])
    assert ci["cat"][0].startswith("case_or_space_variants") and ci["n"] == ["negative_values:1"]
    assert "quality" in profile_dataframe(pd.DataFrame({"a": [1, 2]})) and \
        profile_dataframe(pd.DataFrame({"a": [1, 2]}))["quality"] == {}


def test_dup_ignoring_id():
    df = pd.DataFrame({"id": ["a", "b"], "x": [1, 1]})
    assert profile_dataframe(df)["quality"]["duplicate_rows_ignoring_id_columns"]["count"] == 1


def test_cheap_check():
    assert _cheap_check("") and not _cheap_check("mean nan") and not _cheap_check("mean 2.5")


def test_prompt_has_cleaning_rules_and_static_prefix():
    assert "sentinels" in PROMPT and PROMPT.index("Loading snippet") < PROMPT.index("Question:")


def test_validator_fix_then_heal(tmp_path):
    llm = Scripted(_fence("print('avg -1')"), "FIX: negative view counts kept", _fence("print('avg 5')"), "OK\nAvg is 5.")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"), max_rejections=1)
    assert s["success"] and s["attempts"] == 2 and "Avg is 5." in s["report"]
    assert "negative view counts kept" in llm.calls[2][0]          # fed back to generator
    assert llm.calls[1][1].get("max_tokens") and "Known data-quality" in llm.calls[1][0]


def test_validator_never_approves_gives_unverified(tmp_path):
    llm = Scripted(_fence("print('x')"), "FIX: wrong")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"), max_attempts=2, max_rejections=1)
    assert not s["success"] and "DOĞRULANAMADI" in s["report"] and s["attempts"] == 2


def test_cheap_check_skips_llm(tmp_path):
    # first script prints nothing: rejected without an LLM call
    llm = Scripted(_fence("x = 1"), _fence("print('ok')"), "OK\nfine")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"))
    assert s["success"] and len(llm.calls) == 3  # gen, gen, validate (first validate skipped)


def test_no_validate_uses_short_prompt(tmp_path):
    llm = Scripted(_fence("print('ok')"), "Answer.")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"), validate=False)
    assert s["success"] and "Code:" not in llm.calls[1][0] and "Answer." in s["report"]


def test_usage_tracking(monkeypatch):
    monkeypatch.setattr(llm_mod, "load_env", lambda *a: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    body = {}

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake(req, timeout):
        body.clear(); body.update(json.loads(req.data))
        return Resp(json.dumps({"choices": [{"message": {"content": "hi"}}],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 5,
                                          "prompt_cache_hit_tokens": 80}}).encode())

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake)
    llm = llm_mod.make_deepseek_llm()
    llm("a", max_tokens=50); llm("b")
    assert body.get("max_tokens") is None and llm.usage == {
        "calls": 2, "prompt_tokens": 200, "completion_tokens": 10, "cache_hit_tokens": 160}


def test_thinking_disabled_by_default(monkeypatch):
    monkeypatch.setattr(llm_mod, "load_env", lambda *a: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.delenv("DEEPSEEK_THINKING", raising=False)
    sent = {}

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake(req, timeout):
        sent.update(json.loads(req.data))
        return Resp(b'{"choices":[{"message":{"content":"x"}}]}')

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake)
    llm_mod.make_deepseek_llm()("a")
    assert sent["thinking"] == {"type": "disabled"}
    sent.clear(); monkeypatch.setenv("DEEPSEEK_THINKING", "1")
    llm_mod.make_deepseek_llm()("a")
    assert "thinking" not in sent


def test_empty_report_body_falls_back_to_stdout(tmp_path):
    llm = Scripted(_fence("print('result 42')"), "OK")
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "o"))
    assert s["success"] and "result 42" in s["report"]
