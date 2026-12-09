import io
import json

import pytest

from src import llm as llm_mod


def test_load_env_no_override(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# c\nA_KEY="v1"\nB_KEY=v2\n')
    monkeypatch.setenv("B_KEY", "keep")
    monkeypatch.delenv("A_KEY", raising=False)
    llm_mod.load_env(f)
    import os
    assert os.environ["A_KEY"] == "v1" and os.environ["B_KEY"] == "keep"


def test_missing_key(monkeypatch):
    monkeypatch.setattr(llm_mod, "load_env", lambda *a: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        llm_mod.make_deepseek_llm()


def test_call_shape(monkeypatch):
    monkeypatch.setattr(llm_mod, "load_env", lambda *a: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    seen = {}

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake_urlopen(req, timeout):
        seen["url"], seen["auth"] = req.full_url, req.get_header("Authorization")
        seen["body"] = json.loads(req.data)
        return Resp(json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode())

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake_urlopen)
    assert llm_mod.make_deepseek_llm()("yo") == "hi"
    assert seen["url"].endswith("/chat/completions") and seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "deepseek-flash"
