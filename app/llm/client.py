"""LLM access through any OpenAI-compatible chat endpoint (Groq, Google Gemini, Ollama, ...).

Every response is cached on disk, keyed by the full request, so re-running an evaluation
costs no quota and gives identical answers even if a free model changes later.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from app.core.env import load_dotenv

load_dotenv()  # API keys may live in the project's .env file

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-20b",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GOOGLE_API_KEY",
        "model": "gemini-2.5-flash",
    },
}


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    cached: bool = False
    latency_s: float = 0.0


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str, *, max_tokens: int = 600,
                 temperature: float = 0.0) -> LLMResponse: ...


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str, model: str, cache_dir: str | Path | None = None,
                 max_retries: int = 6, timeout: float = 90.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_retries = max_retries
        self.timeout = timeout
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, payload: dict) -> Path | None:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]
        return self.cache_dir / f"{digest}.json"

    def complete(self, system: str, user: str, *, max_tokens: int = 600,
                 temperature: float = 0.0) -> LLMResponse:
        payload = {
            "model": self.model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        path = self._cache_path(payload)
        if path and path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(**{**cached, "cached": True, "latency_s": 0.0})

        start = time.perf_counter()
        data = self._post(payload)
        text = data["choices"][0]["message"].get("content") or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        usage = data.get("usage") or {}
        response = LLMResponse(
            text=text, input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)), model=self.model,
            latency_s=round(time.perf_counter() - start, 3),
        )
        if path:
            stored = {k: v for k, v in response.__dict__.items() if k not in ("cached", "latency_s")}
            path.write_text(json.dumps(stored), encoding="utf-8")
        return response

    def _post(self, payload: dict) -> dict:
        """POST with retries: free tiers answer 429 when the per-minute token cap is reached."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries + 1):
            response = httpx.post(f"{self.base_url}/chat/completions", json=payload,
                                  headers=headers, timeout=self.timeout)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.max_retries:
                    response.raise_for_status()
                wait = response.headers.get("retry-after")
                time.sleep(min(float(wait) if wait and wait.replace(".", "").isdigit()
                               else 2 ** attempt * 2, 60))
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("unreachable")


def client_from_env(provider: str | None = None, cache_dir: str | Path = "data/llm_cache") -> OpenAICompatClient:
    """Build a client from environment variables.

    LLM_PROVIDER  groq (default) | gemini      LLM_MODEL  overrides the default model name
    GROQ_API_KEY / GOOGLE_API_KEY              LLM_BASE_URL + LLM_API_KEY for any other endpoint
    """
    provider = provider or os.environ.get("LLM_PROVIDER", "groq")
    if os.environ.get("LLM_BASE_URL"):
        base_url, key, model = os.environ["LLM_BASE_URL"], os.environ.get("LLM_API_KEY", "none"), \
            os.environ.get("LLM_MODEL", "")
    else:
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'. Use one of {list(PROVIDERS)}.")
        spec = PROVIDERS[provider]
        key = os.environ.get(spec["key_env"], "")
        if not key:
            raise RuntimeError(f"Set the {spec['key_env']} environment variable first.")
        base_url, model = spec["base_url"], os.environ.get("LLM_MODEL", spec["model"])
    return OpenAICompatClient(base_url, key, model, cache_dir=cache_dir)