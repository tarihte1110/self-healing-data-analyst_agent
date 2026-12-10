"""Shared LangGraph state."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    csv_path: str              # any supported data file (csv/sqlite/duckdb)
    table: str | None
    template_title: str | None
    load_hint: str
    validated: bool
    report_body: str
    report: str
    report_path: str
    output_dir: str
    profile: dict[str, Any]
    code: str                  # latest generated code
    success: bool              # latest execution outcome
    stdout: str
    error: str                 # latest failure text fed back to the LLM
    images: list[str]          # new .png paths from the latest successful run
    attempts: int
    rejections: int            # LLM validator rejections so far
    concerns: bool             # report carries validator concerns
    lang: str                  # report language: tr | en
    max_attempts: int
    history: list[dict[str, str]]  # [{"code":..., "error":...}] of failed attempts
