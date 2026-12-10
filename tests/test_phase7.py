import pandas as pd
import pytest

from src.cli import main
from src.nodes import REPORT_FORMAT, VALIDATE_PROMPT, quality_section
from src.templates import TEMPLATES, list_templates, resolve_question
from src.tools.profiler import profile_dataframe


def test_resolve_question():
    assert resolve_question(None, "q") == ("q", None)
    q, title = resolve_question("kategori", None)
    assert q == TEMPLATES["kategori"].question and title == "Kategori Analizi"
    q, _ = resolve_question("kategori", "sadece 2025")
    assert q.endswith("Ek odak: sadece 2025")
    with pytest.raises(ValueError):
        resolve_question(None, None)
    with pytest.raises(ValueError):
        resolve_question("yok", None)


def test_list_templates_has_all():
    out = list_templates()
    assert all(name in out for name in TEMPLATES)


def test_validate_prompt_carries_format():
    p = VALIDATE_PROMPT.format(report_format=REPORT_FORMAT, quality="{}", question="q", code="c", stdout="o")
    for h in ("## Özet", "## Bulgular", "## Temizlik", "## Uyarılar"):
        assert h in p


def test_quality_section():
    assert quality_section({"quality": {}}) == "Sorun bulunmadı."
    df = pd.DataFrame({"id": ["a", "b"], "x": [1, 1], "v": ["N/A", "N/A"]})
    out = quality_section(profile_dataframe(df))
    assert "tekrar eden" in out and "`v`" in out


def _run(tmp_path, args, replies):
    csv = tmp_path / "a.csv"; pd.DataFrame({"x": [1, 2]}).to_csv(csv, index=False)
    it = iter(replies)
    rc = main([str(csv), *args, "--output-dir", str(tmp_path / "o")],
              llm_factory=lambda: (lambda p, **k: next(it)))
    return rc, (tmp_path / "o" / "report.md").read_text(encoding="utf-8")


def test_report_skeleton_with_template(tmp_path):
    body = "## Özet\nOrtalama 1.5\n## Bulgular\n- x: 1.5\n## Temizlik\nYok\n## Uyarılar\nYok"
    rc, text = _run(tmp_path, ["--template", "genel-bakis"],
                    ["```python\nprint('mean 1.5')\n```", "OK\n" + body])
    assert rc == 0
    assert text.startswith("# Genel Bakış")
    assert "a.csv · 2 satır × 1 sütun · 1 deneme" in text
    assert text.index("## Özet") < text.index("## Bulgular") < text.index("## Veri kalitesi bulguları")


def test_cli_list_templates(capsys):
    assert main(["--list-templates"]) == 0
    assert "zaman-serisi" in capsys.readouterr().out


def test_cli_needs_question_or_template(tmp_path, capsys):
    csv = tmp_path / "a.csv"; pd.DataFrame({"x": [1]}).to_csv(csv, index=False)
    assert main([str(csv)], llm_factory=lambda: (lambda p, **k: "")) == 2
    assert main([str(csv), "--template", "yok"], llm_factory=lambda: (lambda p, **k: "")) == 2


def test_network_error_retries_then_clean_error(monkeypatch):
    import urllib.error
    from src import llm as llm_mod
    monkeypatch.setattr(llm_mod, "load_env", lambda *a: None)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    calls = []

    def boom(req, timeout):
        calls.append(1)
        raise urllib.error.URLError("dns")

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="unreachable"):
        llm_mod.make_deepseek_llm()("x")
    assert len(calls) == 2


def test_validator_sees_code_head(tmp_path):
    long_code = "print('CLEANING_AT_TOP')\n" + "x = 1\n" * 2000
    seen = []

    def llm(prompt, **k):
        seen.append(prompt)
        return f"```python\n{long_code}\n```" if len(seen) == 1 else "OK\n## Özet\nx"

    csv = tmp_path / "a.csv"; pd.DataFrame({"x": [1]}).to_csv(csv, index=False)
    assert main([str(csv), "q", "--output-dir", str(tmp_path / "o")], llm_factory=lambda: llm) == 0
    assert "CLEANING_AT_TOP" in seen[1].split("Code:")[1]
