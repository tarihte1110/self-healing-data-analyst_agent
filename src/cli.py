"""CLI: python -m src.cli <data-file> "<question>" [--table T] [--output-dir D] [--max-attempts N]"""
from __future__ import annotations

import argparse
import sys
from typing import Callable, Sequence

from src.graph import run_analysis
from src.nodes import LLM


def main(argv: Sequence[str] | None = None, llm_factory: Callable[[], LLM] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="self-healing-analyst")
    ap.add_argument("data", help="local .csv / .sqlite / .db / .duckdb file")
    ap.add_argument("question")
    ap.add_argument("--table", help="table name (sqlite/duckdb with several tables)")
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--no-validate", action="store_true", help="skip result validation (cheaper)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1254

    if llm_factory is None:
        from src.llm import make_deepseek_llm as llm_factory
    try:
        llm = llm_factory()
        state = run_analysis(llm, args.question, args.data, args.output_dir,
                             args.max_attempts, args.table, validate=not args.no_validate)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(state["report"])
    for img in state.get("images", []):
        print(f"chart: {img}")
    usage = getattr(llm, "usage", None)
    if usage:
        print(f"tokens: {usage}")
    print(f"report: {state['report_path']}  (attempts: {state['attempts']})")
    return 0 if state["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
