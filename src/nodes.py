"""Graph nodes. LLM is injected as a plain callable so any provider (or a fake) works."""
from __future__ import annotations

import re
from typing import Callable

from src.state import AgentState
from src.tools.executor import execute_code
from pathlib import Path

from src.loader import load_dataframe, load_hint
from src.tools.profiler import profile_dataframe, profile_to_json

LLM = Callable[[str], str]
_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ERR_TAIL = 2000

PROMPT = """You are a data analyst. Write ONE self-contained Python script answering the question.
Rules: use pandas/matplotlib only; load the data EXACTLY as in the loading snippet below; save any chart
with plt.savefig('<name>.png') in the current directory; print findings. No os/sys/subprocess/open/eval.
Reply with a single ```python code block.

Question: {question}
Loading snippet:
{load_hint}
Data profile:
{profile}
{feedback}"""

FEEDBACK = """
Your previous code FAILED. Fix it.
Previous code:
```python
{code}
```
Error:
{error}
"""


def extract_code(text: str) -> str:
    """Take the first fenced block; fall back to the raw text."""
    m = _FENCE.search(text)
    return (m.group(1) if m else text).strip()


def profile_node(state: AgentState) -> AgentState:
    path, table = state["csv_path"], state.get("table")
    profile = {"file": Path(path).name, **profile_dataframe(load_dataframe(path, table))}
    return {"profile": profile, "load_hint": load_hint(path, table), "attempts": 0, "history": []}


def make_generate_node(llm: LLM):
    def generate(state: AgentState) -> AgentState:
        feedback = ""
        if state.get("error"):
            feedback = FEEDBACK.format(code=state["code"], error=state["error"])
        prompt = PROMPT.format(
            question=state["question"],
            load_hint=state["load_hint"],
            profile=profile_to_json(state["profile"]),
            feedback=feedback,
        )
        return {"code": extract_code(llm(prompt))}

    return generate


def execute_node(state: AgentState) -> AgentState:
    res = execute_code(state["code"], state["output_dir"])
    attempts = state.get("attempts", 0) + 1
    if res.success:
        return {"success": True, "stdout": res.stdout, "images": res.new_images,
                "attempts": attempts, "error": ""}
    error = "; ".join(res.violations) if res.violations else (
        "Timed out" if res.timed_out else res.stderr[-_ERR_TAIL:])
    history = [*state.get("history", []), {"code": state["code"], "error": error}]
    return {"success": False, "error": error, "attempts": attempts, "history": history}


REPORT_PROMPT = """Write a short Markdown answer (max 12 lines) to the question using ONLY the script output.

Question: {question}
Script output:
{stdout}
"""


def make_report_node(llm: LLM):
    """Write <output_dir>/report.md. Failure path needs no LLM."""
    def report(state: AgentState) -> AgentState:
        if state.get("success"):
            body = llm(REPORT_PROMPT.format(question=state["question"], stdout=state["stdout"][-4000:])).strip()
            charts = "".join(f"\n![{Path(i).name}]({Path(i).name})" for i in state.get("images", []))
            text = f"# {state['question']}\n\n{body}\n{charts}\n"
        else:
            text = (f"# {state['question']}\n\nFAILED after {state['attempts']} attempts.\n\n"
                    f"Last error:\n\n```\n{state.get('error', '')}\n```\n")
        path = Path(state["output_dir"]) / "report.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return {"report": text, "report_path": str(path)}

    return report
