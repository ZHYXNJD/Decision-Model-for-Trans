"""Minimal OpenRouter chat client for the LLM control baseline."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import requests


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def resolve_reasoning(mode: str | None, model: str) -> dict | None:
    """Map a generic reasoning mode to an OpenRouter payload.

    OpenRouter's Gemini endpoints reject ``{"enabled": false}``; use
    ``effort=minimal`` there.  Other models accept enabled=false.
    Official-provider adapters should implement the native equivalent.
    """
    if mode in (None, "auto"):
        return None
    if mode == "off":
        if model.lower().startswith("google/") or "gemini" in model.lower():
            return {"effort": "minimal"}
        return {"enabled": False}
    if mode == "minimal":
        return {"effort": "minimal"}
    if mode == "low":
        return {"effort": "low"}
    if mode == "medium":
        return {"effort": "medium"}
    if mode == "high":
        return {"effort": "high"}
    raise ValueError(f"unknown reasoning mode: {mode}")


class OpenRouterClient:
    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        timeout: int = 60,
        max_retries: int = 5,
        reasoning: dict | None = None,
    ):
        load_dotenv()
        self.model = model
        self.base_url = (
            base_url
            or os.environ.get("OPENROUTER_BASE_URL")
            or "https://openrouter.ai/api/v1"
        ).rstrip("/")
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.timeout = timeout
        self.max_retries = max_retries
        self.reasoning = reasoning

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 64) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if self.reasoning is not None:
            payload["reasoning"] = self.reasoning
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            started = time.time()
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://localhost/jev-decision-research",
                        "X-Title": "JEV transport benchmark",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(min(30, 2 ** attempt))
                continue
            if response.status_code >= 400:
                last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
                if response.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(30, 2 ** attempt))
                    continue
                raise last_error
            data = response.json()
            elapsed_ms = int((time.time() - started) * 1000)
            choice = data.get("choices", [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            usage = data.get("usage") or {}
            return {
                "text": text.strip(),
                "raw": data,
                "elapsed_ms": elapsed_ms,
                "input_tokens": int(usage.get("prompt_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or 0),
                "cost_usd": float(usage.get("cost") or 0.0),
                "provider": data.get("provider"),
            }
        raise RuntimeError(f"OpenRouter request failed after {self.max_retries} tries: {last_error}")
