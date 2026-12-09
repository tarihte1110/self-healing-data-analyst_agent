"""Graph nodes. LLM is injected as a callable `llm(prompt, max_tokens=None) -> str`."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from src.loader import load_dataframe, load_hint
from src.state import AgentState
from src.tools.executor import execute_code
from src.tools.profiler import profile_dataframe, profile_to_json

LLM = Callable[..., str]
_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ERR_TAIL = 2000
_BAD_OUTPUT = re.compile(r"\b(nan|inf)\b", re.IGNORECASE)

# Static content first, variable content (question, feedback) last: providers cache the shared prefix.
PROMPT = """You are a data analyst. Write ONE self-contained Python script answering the question.
Rules: use pandas/matplotlib only; load the data EXACTLY as in the loading snippet below; save any chart
with plt.savefig('<name>.png') in the current directory; print findings. No os/sys/subprocess/open/eval.
Data cleaning (always, before analysis; fix everything listed under 'quality' in the profile):
- treat sentinels (N/A, null, '-', -1 or 0 in count/size columns) as missing, not as values;
- convert numbers stored as text ('124,500', '1.2M') to numbers;
- parse mixed date formats with pd.to_datetime(..., format='mixed', errors='coerce');
- normalise case/whitespace; merge obvious synonyms and translations in category columns;
- drop duplicate records, also ones that differ only in id/timestamp columns.
Print what you cleaned (rows dropped and why). Reply with a single ```python code block.

Loading snippet:
{load_hint}
Data profile (compact JSON):
{profile}

Question: {question}
{feedback}"""

FEEDBACK = """
Your previous code FAILED or its result was rejected. Fix it.
Previous code:
```python
{code}
```
Problem:
{error}
"""

# One call both validates and writes the report, so validation adds no extra call on the happy path.
VALIDATE_PROMPT = """Review a data analysis. Reply with exactly one of:
FIX: <one sentence: what is wrong>
OK
<the answer itself with the key numbers from the output (a short table or list), max 8 lines; REQUIRED after OK; do not describe your review>
Reply FIX only if: quality problems listed below were not handled in the code, the numbers are
implausible (negative counts, wrong totals), or the output does not answer the question.
Known data-quality problems: {quality}

Question: {question}
Code:
{code}
Output:
{stdout}"""

REPORT_PROMPT = """Write a short Markdown answer (max 8 lines) to the question using ONLY the script output.

Question: {question}
Script output:
{stdout}"""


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
            profile=profile_to_json(state["profile"], compact=True),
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


def _cheap_check(stdout: str) -> str:
    """Zero-cost sanity check; returns a problem description or ''."""
    if not stdout.strip():
        return "script printed nothing"
    if _BAD_OUTPUT.search(stdout):
        return "output contains NaN/inf"
    return ""


def make_validate_node(llm: LLM, validate: bool = True, max_tokens: int = 400):
    """After a successful run: reject bad results (back to generate) or accept and keep the report body."""
    def validate_node(state: AgentState) -> AgentState:
        stdout = state["stdout"][-3000:]
        problem = _cheap_check(stdout)
        body = ""
        if not problem:
            if validate:
                prompt = VALIDATE_PROMPT.format(
                    quality=profile_to_json(state["profile"].get("quality", {}), compact=True) or "none",
                    question=state["question"], code=state["code"][-3000:], stdout=stdout)
            else:
                prompt = REPORT_PROMPT.format(question=state["question"], stdout=stdout)
            reply = llm(prompt, max_tokens=max_tokens).strip()
            if reply.upper().startswith("FIX"):
                problem = reply[3:].lstrip(": ").strip() or "validator rejected the result"
            else:
                body = reply[2:].strip() if reply[:2].upper() == "OK" else reply
        if problem:
            history = [*state.get("history", []), {"code": state["code"], "error": problem}]
            return {"success": False, "validated": False, "error": f"Result rejected: {problem}",
                    "history": history}
        fallback = "```\n" + stdout[-1500:] + "\n```"
        return {"validated": True, "report_body": body or fallback}

    return validate_node


def report_node(state: AgentState) -> AgentState:
    """Write <output_dir>/report.md from state. No LLM call."""
    q = state["question"]
    charts = "".join(f"\n![{Path(i).name}]({Path(i).name})" for i in state.get("images", []))
    if state.get("success"):
        text = f"# {q}\n\n{state['report_body']}\n{charts}\n"
    elif state.get("stdout"):  # ran, but validator never approved
        text = (f"# {q}\n\n> ⚠️ UNVERIFIED after {state['attempts']} attempts: {state['error']}\n\n"
                f"Script output:\n\n```\n{state['stdout'][-3000:]}\n```\n{charts}\n")
    else:
        text = (f"# {q}\n\nFAILED after {state['attempts']} attempts.\n\n"
                f"Last error:\n\n```\n{state.get('error', '')}\n```\n")
    path = Path(state["output_dir"]) / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {"report": text, "report_path": str(path)}
