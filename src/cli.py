"""CLI: python -m src.cli <data-file> "<question>" [--table T] [--output-dir D] [--max-attempts N]"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from src.graph import run_analysis
from src.nodes import LLM
from src.templates import list_templates, resolve_question


USAGE_FIELDS = ["time", "data", "template", "question", "lang", "success", "concerns", "attempts",
                "rejections", "calls", "prompt_tokens", "completion_tokens", "cache_hit_tokens"]


def log_usage(path: str, args: argparse.Namespace, state: dict, usage: dict) -> None:
    """Append one row per run so cost can be compared across versions, not from single runs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, USAGE_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"time": datetime.now().isoformat(timespec="seconds"), "data": Path(args.data).name,
                    "template": args.template or "", "question": (args.question or "")[:80],
                    "lang": args.lang, "success": bool(state.get("success")),
                    "concerns": bool(state.get("concerns")), "attempts": state.get("attempts", 0),
                    "rejections": state.get("rejections", 0),
                    **{k: usage.get(k, 0) for k in USAGE_FIELDS[-4:]}})


def main(argv: Sequence[str] | None = None, llm_factory: Callable[[], LLM] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="self-healing-analyst")
    ap.add_argument("data", nargs="?", help="local .csv / .sqlite / .db / .duckdb file")
    ap.add_argument("question", nargs="?", help="what to analyse (optional with --template)")
    ap.add_argument("--template", help="ready-made analysis, see --list-templates")
    ap.add_argument("--list-templates", action="store_true")
    ap.add_argument("--table", help="table name (sqlite/duckdb with several tables)")
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--verbose", action="store_true", help="show why attempts were rejected")
    ap.add_argument("--lang", choices=["tr", "en"], default="tr", help="report language")
    ap.add_argument("--max-rejections", type=int, default=0,
                    help="validator rejections before the result is accepted with warnings")
    ap.add_argument("--usage-log", default="outputs/usage.csv", help="CSV that collects cost per run")
    ap.add_argument("--no-validate", action="store_true", help="skip result validation (cheaper)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1254

    if args.list_templates:
        print(list_templates())
        return 0
    if not args.data:
        ap.error("data file is required")
    try:
        question, title = resolve_question(args.template, args.question, args.lang)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if llm_factory is None:
        from src.llm import make_deepseek_llm as llm_factory
    try:
        llm = llm_factory()
        state = run_analysis(llm, question, args.data, args.output_dir, args.max_attempts, args.table,
                             validate=not args.no_validate, template_title=title,
                             lang=args.lang, max_rejections=args.max_rejections)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(state["report"])
    for img in state.get("images", []):
        print(f"chart: {img}")
    history = state.get("history", [])
    if history:
        print(f"retries: {len(history)}")
        if args.verbose:
            for n, h in enumerate(history, 1):
                print(f"  attempt {n} rejected: {h['error'][-300:].strip()}")
    usage = getattr(llm, "usage", None)
    if usage:
        print(f"tokens: {usage}")
    log_usage(args.usage_log, args, state, usage or {})
    print(f"report: {state['report_path']}  (attempts: {state['attempts']})")
    return 0 if state["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
