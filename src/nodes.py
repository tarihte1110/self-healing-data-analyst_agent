"""Graph nodes. LLM is injected as a callable `llm(prompt, max_tokens=None) -> str`."""
from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

from src.loader import load_dataframe, load_hint
from src.state import AgentState
from src.tools.executor import execute_code
from src.tools.profiler import profile_dataframe, profile_to_json

LLM = Callable[..., str]
_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ERR_TAIL = 2000

# Fixed report wording per language; the LLM only writes section bodies.
LABELS: dict[str, dict[str, str]] = {
    "tr": {"language": "Turkish", "title": "Analiz Raporu", "question": "Soru", "data": "Veri",
           "rows": "satır", "cols": "sütun", "attempts": "deneme", "summary": "Özet", "findings": "Bulgular",
           "cleaning": "Temizlik", "assumptions": "Varsayımlar", "warnings": "Uyarılar", "none": "Yok",
           "concern": "Doğrulayıcı endişesi", "quality": "Veri kalitesi bulguları", "charts": "Grafikler",
           "unverified": "DOĞRULANAMADI", "raw": "Ham çıktı", "failed": "Başarısız", "last_error": "Son hata",
           "no_issues": "Sorun bulunmadı.", "dup_exact": "Birebir tekrar eden satır",
           "dup_ids": "Id sütunları ({cols}) hariç tekrar eden satır", "date_range": "tarih aralığı"},
    "en": {"language": "English", "title": "Analysis Report", "question": "Question", "data": "Data",
           "rows": "rows", "cols": "columns", "attempts": "attempts", "summary": "Summary", "findings": "Findings",
           "cleaning": "Cleaning", "assumptions": "Assumptions", "warnings": "Warnings", "none": "None",
           "concern": "Validator concern", "quality": "Data quality findings", "charts": "Charts",
           "unverified": "UNVERIFIED", "raw": "Raw output", "failed": "Failed", "last_error": "Last error",
           "no_issues": "No issues found.", "dup_exact": "Exact duplicate rows",
           "dup_ids": "Duplicate rows ignoring id columns ({cols})", "date_range": "date range"},
}

# Static content first, variable content (question, feedback) last: providers cache the shared prefix.
PROMPT = """You are a data analyst. Write ONE self-contained Python script answering the question.
Rules: use pandas/matplotlib only; load the data EXACTLY as in the loading snippet below; save any chart
with plt.savefig('<name>.png') in the current directory; print findings. No os/sys/subprocess/open/eval.
Data cleaning (always, before analysis; fix everything listed under 'quality' in the profile):
- treat sentinels (N/A, null, '-', -1 or 0 in count/size columns) as missing, not as values;
  negative values are invalid only in count/size/price/duration columns (views, word_count); scores,
  sentiment and changes may be negative legitimately, keep them;
- convert numbers stored as text ('124,500', '1.2M') to numbers;
- parse mixed date formats with pd.to_datetime(..., format='mixed', errors='coerce'); if the profile shows
  'day_first_confirmed' use dayfirst=True; print min and max of every parsed date column;
  if the profile shows 'mixed_timezones' use utc=True and then .dt.tz_localize(None) (naive/aware values cannot be compared);
- normalise case/whitespace; merge obvious synonyms and translations in category columns and print
  every mapping you apply as 'old -> new' (these are assumptions the reader must see);
- drop duplicate records, also ones that differ only in id/timestamp columns.
Print what you cleaned (rows dropped and why) and the FULL result table the question asks for (not just summary stats). Reply with a single ```python code block.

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


def report_format(lang: str = "tr") -> str:
    """Instructions for the LLM-written report body, with the fixed section headings."""
    L = LABELS[lang]
    return f"""Write the report using ONLY the script output, in {L['language']}, max 16 lines.
Use exactly these Markdown sections, in this order, with these headings:
## {L['summary']}        (1-2 sentences: the direct answer)
## {L['findings']}    (the key numbers, as a short table or list)
## {L['cleaning']}    (what was cleaned or dropped, as printed by the script)
## {L['assumptions']}    (every category mapping 'old -> new' and other judgement calls; '{L['none']}' if none)
## {L['warnings']}    (limits of the result; '{L['none']}' if none)
Do not describe your review."""


REPORT_FORMAT = report_format("tr")

_CRITERIA = """Reply FIX only for OBJECTIVE defects:
- a listed data-quality problem of these kinds left unhandled in the code: sentinels or negatives in
  count/size/price columns, numbers stored as text, duplicate records, unparsed or day/month-swapped dates;
- impossible numbers (negative counts, totals that do not add up);
- the output lacks the values the question asks for (e.g. only a range instead of the table) or does not answer it.
NOT reasons for FIX (mention them under the assumptions section instead): which synonyms or translations
were merged, counts that differ from the profile's (profile counts are lower bounds), NaN that reflects
genuinely missing data, style. Negative values are fine in score/sentiment/change columns."""

# One call both validates and writes the report, so validation adds no extra call on the happy path.
VALIDATE_PROMPT = """Review a data analysis. Reply with exactly one of:
FIX: <one sentence: the objective defect>
OK, then on the next lines the report:
{report_format}
""" + _CRITERIA + """
Known data-quality problems: {quality}

Question: {question}
Code:
{code}
Output:
{stdout}"""

# Used when no more rejections are allowed: always produce the report, concerns become warnings.
FINAL_PROMPT = """Review a data analysis. You can NOT request a fix. Reply OK, then on the next lines the report:
{report_format}
""" + _CRITERIA.replace("Reply FIX only for", "List under the warnings section, each starting with '{concern}:', only") + """
Known data-quality problems: {quality}

Question: {question}
Code:
{code}
Output:
{stdout}"""

REPORT_PROMPT = """Write a short Markdown report for the question.
{report_format}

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
    return {"profile": profile, "load_hint": load_hint(path, table), "attempts": 0, "history": [],
            "rejections": 0}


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


_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def _date_problem(stdout: str, quality: dict) -> str:
    """ISO dates printed outside the known data range (+-1 day) mean a wrong parse (e.g. day/month swap)."""
    ranges = quality.get("date_ranges")
    if not ranges:
        return ""
    lo = min(date.fromisoformat(r[0]) for r in ranges.values()) - timedelta(days=1)
    hi = max(date.fromisoformat(r[1]) for r in ranges.values()) + timedelta(days=1)
    for y, m, d in _ISO_DATE.findall(stdout):
        try:
            if not lo <= date(int(y), int(m), int(d)) <= hi:
                return f"date {y}-{m}-{d} is outside the data's date range {lo + timedelta(days=1)}..{hi - timedelta(days=1)} (day/month swapped?)"
        except ValueError:
            continue
    return ""


def _cheap_check(stdout: str, quality: dict | None = None) -> str:
    """Zero-cost objective check; returns a problem description or ''.
    NaN is not checked: missing-value reports legitimately print NaN (it caused false rejections)."""
    if not stdout.strip():
        return "script printed nothing"
    return _date_problem(stdout, quality or {})


def make_validate_node(llm: LLM, validate: bool = True, max_tokens: int = 900, max_rejections: int = 0):
    """After a successful run: reject objective defects (back to generate) or accept and keep the report body.
    After `max_rejections` LLM rejections, or on the last attempt, the result is accepted and concerns
    become warnings in the report: cost stays bounded and the user still gets an answer."""
    def validate_node(state: AgentState) -> AgentState:
        lang = state.get("lang", "tr")
        stdout = state["stdout"][-3000:]
        problem = _cheap_check(stdout, state["profile"].get("quality"))
        body, rejections = "", state.get("rejections", 0)
        if not problem:
            final = rejections >= max_rejections or state["attempts"] >= state["max_attempts"]
            args = {"report_format": report_format(lang), "question": state["question"], "stdout": stdout}
            if not validate:
                prompt = REPORT_PROMPT.format(**args)
            else:
                args |= {"quality": profile_to_json(state["profile"].get("quality", {}), compact=True) or "none",
                         "code": state["code"][:4000]}
                prompt = (FINAL_PROMPT.format(concern=LABELS[lang]["concern"], **args) if final
                          else VALIDATE_PROMPT.format(**args))
            reply = llm(prompt, max_tokens=max_tokens).strip()
            if reply.upper().startswith("FIX") and validate and not final:
                # models sometimes add a report after the FIX line: the reason is the first line only
                problem = reply[3:].lstrip(": ").split("\n", 1)[0].strip()[:300] or "validator rejected the result"
                rejections += 1
            elif reply.upper().startswith("FIX"):  # model ignored "no fix" mode: keep the concern visible
                body = f"## {LABELS[lang]['warnings']}\n- {LABELS[lang]['concern']}: {reply[3:].lstrip(': ').strip()}"
            else:
                body = reply[2:].lstrip(",").strip() if reply[:2].upper() == "OK" else reply
        if problem:
            history = [*state.get("history", []), {"code": state["code"], "error": problem}]
            return {"success": False, "validated": False, "error": f"Result rejected: {problem}",
                    "history": history, "rejections": rejections}
        fallback = "```\n" + stdout[-1500:] + "\n```"
        return {"validated": True, "report_body": body or fallback,
                "concerns": LABELS[lang]["concern"] in body}

    return validate_node


def quality_section(profile: dict, lang: str = "tr") -> str:
    """Deterministic 'data quality' report section built from the profile (no LLM)."""
    L, q = LABELS[lang], profile.get("quality", {})
    if not q:
        return L["no_issues"]
    lines = []
    if "duplicate_rows" in q:
        lines.append(f"- {L['dup_exact']}: {q['duplicate_rows']}")
    if "duplicate_rows_ignoring_id_columns" in q:
        d = q["duplicate_rows_ignoring_id_columns"]
        lines.append(f"- {L['dup_ids'].format(cols=', '.join(d['id_columns']))}: {d['count']}")
    for col, found in q.get("column_issues", {}).items():
        lines.append(f"- `{col}`: " + "; ".join(found))
    for col, (lo, hi) in q.get("date_ranges", {}).items():
        lines.append(f"- `{col}` {L['date_range']}: {lo} .. {hi}")
    return "\n".join(lines)


def report_node(state: AgentState) -> AgentState:
    """Write <output_dir>/report.md with a fixed skeleton; the LLM only fills the body. No LLM call here."""
    lang = state.get("lang", "tr")
    L, q, prof = LABELS[lang], state["question"], state["profile"]
    title = state.get("template_title") or L["title"]
    meta = (f"> **{L['question']}:** {q}  \n> **{L['data']}:** {prof['file']} · {prof['n_rows']} {L['rows']}"
            f" × {prof['n_cols']} {L['cols']} · {state['attempts']} {L['attempts']}")
    charts = "".join(f"![{Path(i).name}]({Path(i).name})\n" for i in state.get("images", []))
    charts_sec = f"\n## {L['charts']}\n\n{charts}" if charts else ""
    head = f"# {title}\n\n{meta}\n\n"
    if state.get("success"):
        text = (f"{head}{state['report_body']}\n\n## {L['quality']}\n\n"
                f"{quality_section(prof, lang)}\n{charts_sec}")
    elif state.get("stdout"):  # ran, but failed an objective check on the last attempt
        text = (f"{head}> ⚠️ {L['unverified']} ({state['attempts']} {L['attempts']}): {state['error']}\n\n"
                f"## {L['raw']}\n\n```\n{state['stdout'][-3000:]}\n```\n{charts_sec}")
    else:
        text = f"{head}## {L['failed']}\n\n{L['last_error']}:\n\n```\n{state.get('error', '')}\n```\n"
    path = Path(state["output_dir"]) / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {"report": text, "report_path": str(path)}
