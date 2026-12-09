import json
import time
from pathlib import Path

import pandas as pd

from src.tools.executor import check_code_safety, execute_code
from src.tools.profiler import profile_csv, profile_to_json


def _csv(tmp_path: Path) -> Path:
    p = tmp_path / "d.csv"
    pd.DataFrame({"a": [1, 2, None, 4], "b": ["x", "y", "y", None], "c": [True, False, True, True]}).to_csv(p, index=False)
    return p


def test_profile_basic(tmp_path):
    r = profile_csv(_csv(tmp_path), sample_rows=2)
    assert (r["n_rows"], r["n_cols"]) == (4, 3)
    a, b, c = r["columns"]
    assert a["missing"] == 1 and a["missing_pct"] == 25.0 and a["numeric"]["max"] == 4.0
    assert b["unique"] == 2 and "numeric" not in b
    assert "numeric" not in c
    assert len(r["sample_rows"]) == 2


def test_profile_deterministic_and_json(tmp_path):
    p = _csv(tmp_path)
    assert profile_to_json(profile_csv(p)) == profile_to_json(profile_csv(p))
    json.loads(profile_to_json(profile_csv(p)))


def test_profile_missing_file(tmp_path):
    try:
        profile_csv(tmp_path / "nope.csv")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


def test_safety_blocks():
    assert check_code_safety("import os")
    assert check_code_safety("from subprocess import run")
    assert check_code_safety("eval('1')")
    assert check_code_safety("open('x','w')")
    assert check_code_safety("().__class__")
    assert check_code_safety("def (")
    assert not check_code_safety("import pandas as pd\nprint(1)")


def test_execute_ok(tmp_path):
    r = execute_code("print('hi')", tmp_path)
    assert r.success and r.stdout.strip() == "hi" and not r.new_images


def test_execute_blocked_never_runs(tmp_path):
    r = execute_code("import os", tmp_path)
    assert not r.success and r.violations and r.returncode is None


def test_execute_runtime_error(tmp_path):
    r = execute_code("1/0", tmp_path)
    assert not r.success and "ZeroDivisionError" in r.stderr


def test_execute_timeout(tmp_path):
    t = time.time()
    r = execute_code("while True: pass", tmp_path, timeout=1)
    assert r.timed_out and not r.success and time.time() - t < 10


def test_execute_detects_new_png_only(tmp_path):
    old = tmp_path / "old.png"
    old.write_bytes(b"x")
    code = "import matplotlib.pyplot as plt\nplt.plot([1,2])\nplt.savefig('new.png')"
    r = execute_code(code, tmp_path)
    assert r.success, r.stderr
    assert [Path(p).name for p in r.new_images] == ["new.png"]


def test_execute_utf8_stdout(tmp_path):
    r = execute_code("print('Gündem')", tmp_path)
    assert r.stdout.strip() == "Gündem"
