"""LLM access through OpenAI-compatible chat endpoints (Groq, Google Gemini, Ollama, ...).

- every response is cached on disk, keyed by the full request, so re-running an evaluation
  costs no quota and gives identical answers even if a free model changes later
- 429 and 5xx responses are retried; 401/403/4xx become short readable errors
- reasoning models (GPT-OSS) spend part of the token budget on hidden thinking, so they get
  max_completion_tokens and a low reasoning effort, and an empty answer is an error, not a result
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
        "model": "gemini-3.5-flash-lite",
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


class LLMError(RuntimeError):
    """The LLM service refused or failed a request (message is safe to show to the user)."""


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

    # ------------------------------------------------------------------ cache

    def _cache_path(self, payload: dict) -> Path | None:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / f"{digest}.json"

    @staticmethod
    def _extract_text(content) -> str:
        """Text from a plain string or from a list of content parts."""
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [item.get("text", "") for item in content
                     if isinstance(item, dict) and item.get("type") == "text"]
            return "\n".join(parts).strip()
        return ""

    # ------------------------------------------------------------------ completion

    def complete(self, system: str, user: str, *, max_tokens: int = 600,
                 temperature: float = 0.0) -> LLMResponse:
        payload = {
            "model": self.model, "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.model.startswith("openai/gpt-oss"):
            # a reasoning model: the budget covers hidden thinking AND the visible answer
            payload["max_completion_tokens"] = max_tokens
            payload["reasoning_effort"] = os.environ.get("LLM_REASONING_EFFORT", "low")
        else:
            payload["max_tokens"] = max_tokens

        path = self._cache_path(payload)
        if path and path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("text", "").strip():
                return LLMResponse(**{**cached, "cached": True, "latency_s": 0.0})
            path.unlink(missing_ok=True)  # a blank entry from an earlier run must not be reused

        start = time.perf_counter()
        data = self._post(payload)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"The LLM returned no choices (response keys: {list(data.keys())}).")
        choice = choices[0]
        message = choice.get("message") or {}
        text = self._extract_text(message.get("content"))
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        if os.environ.get("LLM_DEBUG", "").lower() in ("1", "true", "yes"):
            print(f"[LLM debug] model={self.model} finish_reason={choice.get('finish_reason')} "
                  f"message_keys={list(message.keys())} answer_chars={len(text)} preview={text[:300]!r}")

        if not text:
            raise LLMError(
                f"The LLM returned an empty answer (model={self.model}, "
                f"finish_reason={choice.get('finish_reason')}). A reasoning model may have used the whole "
                "token budget on thinking; raise the token limits or set LLM_REASONING_EFFORT=low.")

        usage = data.get("usage") or {}
        response = LLMResponse(
            text=text, input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)), model=self.model,
            latency_s=round(time.perf_counter() - start, 3),
        )
        if path:  # only valid, non-empty answers are cached
            path.write_text(json.dumps({"text": response.text, "input_tokens": response.input_tokens,
                                        "output_tokens": response.output_tokens, "model": response.model}),
                            encoding="utf-8")
        return response

    # ------------------------------------------------------------------ HTTP

    def _post(self, payload: dict) -> dict:
        """POST with retries: free tiers answer 429 when the per-minute token cap is reached."""
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        for attempt in range(self.max_retries + 1):
            response = httpx.post(f"{self.base_url}/chat/completions", json=payload,
                                  headers=headers, timeout=self.timeout)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.max_retries:
                    response.raise_for_status()
                retry_after = response.headers.get("retry-after")
                try:
                    wait = float(retry_after) if retry_after else 2 ** attempt * 2
                except ValueError:
                    wait = 2 ** attempt * 2
                time.sleep(min(wait, 60))
                continue
            if response.status_code in (401, 403):
                raise LLMError(
                    f"The API rejected the key (HTTP {response.status_code}) at {self.base_url}. Check the key "
                    "in .env. A key set in the terminal overrides the file; clear it with: "
                    "Remove-Item Env:GROQ_API_KEY  (or Env:GOOGLE_API_KEY). Run: python check_key.py")
            if response.status_code >= 400:
                raise LLMError(f"HTTP {response.status_code} from {self.base_url}: {response.text[:300]} "
                               f"(model used: {self.model}; set LLM_MODEL in .env to a name from python check_key.py)")
            try:
                return response.json()
            except ValueError as exc:
                raise LLMError("The LLM provider returned an invalid JSON response.") from exc
        raise LLMError("The LLM request failed after retries.")


def client_from_env(provider: str | None = None, cache_dir: str | Path = "data/llm_cache") -> OpenAICompatClient:
    """Build a client from environment variables.

    LLM_PROVIDER  groq (default) | gemini      LLM_MODEL  overrides the default model name
    GROQ_API_KEY / GOOGLE_API_KEY              LLM_BASE_URL + LLM_API_KEY + LLM_MODEL for any other endpoint
    """
    provider = provider or os.environ.get("LLM_PROVIDER", "groq")
    if os.environ.get("LLM_BASE_URL"):
        base_url = os.environ["LLM_BASE_URL"]
        key = os.environ.get("LLM_API_KEY", "")
        model = os.environ.get("LLM_MODEL", "")
        if not key:
            raise RuntimeError("LLM_BASE_URL is set but LLM_API_KEY is missing.")
        if not model:
            raise RuntimeError("LLM_BASE_URL is set but LLM_MODEL is missing.")
    else:
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'. Use one of {list(PROVIDERS)}.")
        spec = PROVIDERS[provider]
        key = os.environ.get(spec["key_env"], "")
        if not key:
            raise RuntimeError(f"Set the {spec['key_env']} environment variable first.")
        base_url, model = spec["base_url"], os.environ.get("LLM_MODEL", spec["model"])
    return OpenAICompatClient(base_url, key, model, cache_dir=cache_dir)