"""DeepSeek (OpenAI-compatible chat API) client exposed as a plain `str -> str` callable."""
from __future__ import annotations

import json
import os
import time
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


class DeepSeekLLM:
    """Callable `llm(prompt, max_tokens=None) -> str` that also counts token usage."""

    def __init__(self, key: str, model: str, url: str, timeout: float, temperature: float,
                 thinking: bool = False) -> None:
        self.thinking = thinking
        self.key, self.model, self.url = key, model, url
        self.timeout, self.temperature = timeout, temperature
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cache_hit_tokens": 0}

    def _send(self, req: urllib.request.Request, retries: int = 1) -> dict:
        """POST with one retry on network errors; HTTP errors are not retried."""
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"DeepSeek HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == retries:
                    raise RuntimeError(f"DeepSeek unreachable: {e}") from e
                time.sleep(2)
        raise AssertionError("unreachable")

    def __call__(self, prompt: str, max_tokens: int | None = None) -> str:
        payload: dict = {"model": self.model, "temperature": self.temperature,
                         "messages": [{"role": "user", "content": prompt}]}
        if not self.thinking:  # reasoning tokens are billed as output and count toward max_tokens
            payload["thinking"] = {"type": "disabled"}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        req = urllib.request.Request(self.url, json.dumps(payload).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        data = self._send(req)
        u = data.get("usage") or {}
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += u.get("prompt_tokens", 0)
        self.usage["completion_tokens"] += u.get("completion_tokens", 0)
        self.usage["cache_hit_tokens"] += u.get("prompt_cache_hit_tokens", 0)
        return data["choices"][0]["message"]["content"]


def make_deepseek_llm(timeout: float = 120.0, temperature: float = 0.0) -> DeepSeekLLM:
    """Build the LLM from .env / environment. Raises RuntimeError if no key."""
    load_env()
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is empty. Put it in .env")
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
    url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
    thinking = os.environ.get("DEEPSEEK_THINKING", "0").strip().lower() in {"1", "true", "yes"}
    return DeepSeekLLM(key, model, url, timeout, temperature, thinking)
