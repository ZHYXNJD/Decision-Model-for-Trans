"""Minimal TypeSafe / OpenRouter client for JEV choice tasks.

The client is deliberately strict:
- non-2xx responses are errors, never answers;
- every Choice must return exactly the requested options, with probabilities
  in [0, 1] summing to 1;
- the raw response and usage are preserved for audit.

The official TypeSafe endpoint is the default.  OpenRouter's Decisions endpoint
(``/api/alpha/decisions``) and the Jev AI reseller are supported by changing
``base_url`` and the model id.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import requests

DEFAULT_BASE_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-1.14.0"
DEFAULT_TIMEOUT = 30
RETRYABLE_STATUS = {429, 500, 502, 503, 504, 529}


class JevError(Exception):
    """Base class for JEV client errors."""


class JevConfigError(JevError):
    """Missing API key or invalid configuration."""


class JevAPIError(JevError):
    """Non-2xx response from the API."""

    def __init__(self, status_code: int, body: str, url: str):
        self.status_code = status_code
        self.body = body
        self.url = url
        super().__init__(f"HTTP {status_code} from {url}: {body[:300]}")


class JevValidationError(JevError):
    """Response does not match the requested Choice schema."""


@dataclass
class JevResponse:
    answers: dict[str, dict[str, Any]]
    usage: dict[str, Any]
    model: str | None
    elapsed_ms: int
    raw: dict[str, Any]


def _extract_answers(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Support OpenRouter, official TypeSafe, and Jev AI envelopes."""
    if isinstance(data.get("answers"), dict):
        return data["answers"], data.get("usage", {}) or {}

    result = data.get("data", {}).get("result", {})
    if isinstance(result.get("answers"), dict):
        usage = result.get("usage", {}) or {}
        if "creditsUsed" in data.get("data", {}):
            usage = {**usage, "creditsUsed": data["data"]["creditsUsed"]}
        return result["answers"], usage

    raise JevValidationError(
        "Could not find an 'answers' object in the response: "
        + json.dumps(data)[:500]
    )


class JevClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: int = DEFAULT_TIMEOUT,
        max_retries: int = 5,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("TYPESAFE_API_KEY")
            or os.environ.get("JEV_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
        )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ask(self, payload: dict[str, Any]) -> JevResponse:
        if not self.api_key:
            raise JevConfigError(
                "No API key. Set TYPESAFE_API_KEY (or JEV_API_KEY / "
                "OPENROUTER_API_KEY) in the environment; never paste a key "
                "into source code."
            )
        started = time.time()
        data = self._post(payload)
        elapsed_ms = int((time.time() - started) * 1000)

        answers, usage = _extract_answers(data)
        expected = payload["questions"]
        if set(answers) != set(expected):
            raise JevValidationError(
                f"Answer ids {sorted(answers)} != question ids {sorted(expected)}"
            )

        normalized: dict[str, dict[str, Any]] = {}
        for qid, question in expected.items():
            normalized[qid] = self._validate_choice(
                qid, answers[qid], question["criteria"]
            )

        return JevResponse(
            answers=normalized,
            usage=usage,
            model=data.get("model") or data.get("data", {}).get("model"),
            elapsed_ms=elapsed_ms,
            raw=data,
        )

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost/jev-decision-research",
            "X-Title": "JEV transport choice evaluation",
        }
        body = json.dumps(payload, ensure_ascii=False)
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.post(
                    self.base_url,
                    headers=headers,
                    data=body.encode("utf-8"),
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise JevAPIError(0, f"network error: {exc}", self.base_url) from exc
                self._sleep(attempt)
                continue

            if response.status_code in RETRYABLE_STATUS:
                last_error = JevAPIError(
                    response.status_code, response.text, self.base_url
                )
                if attempt >= self.max_retries:
                    raise last_error
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        time.sleep(min(float(retry_after), 60.0))
                    except ValueError:
                        self._sleep(attempt)
                else:
                    self._sleep(attempt)
                continue

            if not response.ok:
                raise JevAPIError(
                    response.status_code, response.text, self.base_url
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise JevValidationError(
                    f"Non-JSON response (HTTP {response.status_code}): "
                    f"{response.text[:300]}"
                ) from exc
            if not isinstance(data, dict):
                raise JevValidationError("Response JSON is not an object")
            return data

        raise JevAPIError(0, f"exhausted retries: {last_error}", self.base_url)

    @staticmethod
    def _sleep(attempt: int) -> None:
        # Exponential backoff with jitter, capped at 30 s.
        delay = min(30.0, (2**attempt) + random.uniform(0.0, 0.5))
        time.sleep(delay)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_choice(
        qid: str, answer: dict[str, Any], criteria: dict[str, Any]
    ) -> dict[str, Any]:
        if not isinstance(answer, dict):
            raise JevValidationError(f"{qid}: answer is not an object")
        if answer.get("type") != "choice":
            raise JevValidationError(f"{qid}: expected type='choice'")

        options = set(criteria)
        probs = answer.get("probabilities")
        if not isinstance(probs, dict):
            raise JevValidationError(f"{qid}: missing probabilities")
        if set(probs) != options:
            raise JevValidationError(
                f"{qid}: probability keys {sorted(probs)} != criteria {sorted(options)}"
            )

        clean: dict[str, float] = {}
        for key, value in probs.items():
            if not isinstance(value, (int, float)):
                raise JevValidationError(f"{qid}: non-numeric probability for {key}")
            value = float(value)
            if value < -1e-9 or value > 1 + 1e-9:
                raise JevValidationError(f"{qid}: probability out of range: {value}")
            clean[key] = max(0.0, min(1.0, value))

        total = sum(clean.values())
        # The API sometimes returns probabilities rounded to two decimals
        # (e.g. 0.58 + 0.41 = 0.99).  Accept a small quantisation band and
        # renormalise; reject anything materially off.
        if not (0.90 <= total <= 1.10):
            raise JevValidationError(f"{qid}: probabilities sum to {total}")
        clean = {key: value / total for key, value in clean.items()}

        provider_choice = answer.get("choice")
        if provider_choice not in options:
            raise JevValidationError(
                f"{qid}: choice {provider_choice!r} not in criteria"
            )
        argmax = max(clean, key=clean.get)
        # Use the probability-consistent argmax for evaluation.  Record the
        # provider's field separately; rounding can make it differ by a hair.
        return {
            "type": "choice",
            "choice": argmax,
            "provider_choice": provider_choice,
            "choice_mismatch": provider_choice != argmax,
            "probabilities": clean,
            "confidence": answer.get("confidence"),
            "prob_sum_raw": round(total, 6),
        }
