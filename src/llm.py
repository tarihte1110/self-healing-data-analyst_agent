"""DeepSeek (OpenAI-compatible chat API) client exposed as a plain `str -> str` callable."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from src.nodes import LLM

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env(path: Path = ENV_PATH) -> None:
    """Load KEY=VALUE lines into os.environ without overriding existing variables."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def make_deepseek_llm(timeout: float = 120.0, temperature: float = 0.0) -> LLM:
    """Build the LLM callable from .env / environment. Raises RuntimeError if no key."""
    load_env()
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is empty. Put it in .env")
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
    url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"

    def llm(prompt: str) -> str:
        body = json.dumps({
            "model": model, "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(url, body, {
            "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"DeepSeek HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from e

    return llm
