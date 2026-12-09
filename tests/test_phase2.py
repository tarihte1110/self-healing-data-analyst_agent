import pandas as pd

from src.graph import run_analysis
from src.nodes import extract_code


class FakeLLM:
    """Returns scripted replies in order; records prompts."""
    def __init__(self, *replies: str):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt: str, **_: object) -> str:
        self.prompts.append(prompt)
        return self.replies[min(len(self.prompts), len(self.replies)) - 1]


def _csv(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 6]}).to_csv(p, index=False)
    return str(p)


def _fence(code: str) -> str:
    return f"text\n```python\n{code}\n```"


def test_extract_code():
    assert extract_code(_fence("print(1)")) == "print(1)"
    assert extract_code("print(2)") == "print(2)"


def test_first_try_success(tmp_path):
    llm = FakeLLM(_fence("print('ok')"))
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "out"))
    assert s["success"] and s["attempts"] == 1 and len(llm.prompts) == 2  # code + report


def test_heals_after_runtime_error(tmp_path):
    csv = _csv(tmp_path)
    bad = _fence("import pandas as pd\nprint(pd.read_csv(r'%s')['nope'])" % csv)
    good = _fence("import matplotlib.pyplot as plt\nplt.plot([1,2])\nplt.savefig('c.png')\nprint('done')")
    llm = FakeLLM(bad, good)
    s = run_analysis(llm, "q", csv, str(tmp_path / "out"))
    assert s["success"] and s["attempts"] == 2
    assert "KeyError" in llm.prompts[1] and "FAILED" in llm.prompts[1]
    assert len(s["history"]) == 1 and s["images"][0].endswith("c.png")


def test_heals_after_ast_violation(tmp_path):
    llm = FakeLLM(_fence("import os"), _fence("print(1)"))
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "out"))
    assert s["success"] and "not allowed" in llm.prompts[1]


def test_gives_up_at_max_attempts(tmp_path):
    llm = FakeLLM(_fence("1/0"))
    s = run_analysis(llm, "q", _csv(tmp_path), str(tmp_path / "out"), max_attempts=2)
    assert not s["success"] and s["attempts"] == 2 and len(llm.prompts) == 2
