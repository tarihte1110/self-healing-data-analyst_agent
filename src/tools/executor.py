"""Safe code executor: AST check, subprocess isolation, timeout, new-.png detection."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

BLOCKED_MODULES = frozenset({
    "os", "sys", "subprocess", "shutil", "socket", "ctypes", "multiprocessing",
    "threading", "importlib", "pathlib", "requests", "urllib", "http", "ftplib",
    "smtplib", "pickle", "marshal", "signal", "builtins", "pty", "asyncio",
})
BLOCKED_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
})
# shortcut: denylist, not a true sandbox (no OS limits); upgrade to container/job-object for untrusted code.


@dataclass
class ExecutionResult:
    success: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    timed_out: bool = False
    violations: list[str] = field(default_factory=list)
    new_images: list[str] = field(default_factory=list)


def check_code_safety(code: str) -> list[str]:
    """Return list of violations (empty = safe). Syntax errors are reported as violations."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    found: list[str] = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""] if node.level == 0 else ["<relative>"]
        else:
            mods = []
        for m in mods:
            if m.split(".")[0] in BLOCKED_MODULES or m == "<relative>":
                found.append(f"line {line}: import of '{m}' not allowed")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            found.append(f"line {line}: call to '{node.func.id}' not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            found.append(f"line {line}: dunder attribute '{node.attr}' not allowed")
    return found


def _snapshot_pngs(directory: Path) -> dict[Path, int]:
    return {p: p.stat().st_mtime_ns for p in directory.glob("*.png")}


def execute_code(code: str, output_dir: str | Path, timeout: float = 30.0) -> ExecutionResult:
    """Run code in an isolated Python subprocess with cwd=output_dir; report new/updated PNGs."""
    violations = check_code_safety(code)
    if violations:
        return ExecutionResult(success=False, violations=violations)

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    before = _snapshot_pngs(out)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}

    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-E", "-X", "utf8", str(script)],
                cwd=out, env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout,
            )
            stdout, stderr, rc, timed_out = proc.stdout, proc.stderr, proc.returncode, False
        except subprocess.TimeoutExpired as e:
            stdout = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            rc, timed_out = None, True

    after = _snapshot_pngs(out)
    new = sorted(str(p) for p, m in after.items() if before.get(p) != m)
    return ExecutionResult(
        success=(rc == 0 and not timed_out),
        stdout=stdout, stderr=stderr, returncode=rc, timed_out=timed_out, new_images=new,
    )
