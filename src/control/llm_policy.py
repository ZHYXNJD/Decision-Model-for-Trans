"""LLM zero-shot control policy over the same state adapter as JEV."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

# Allow running as a script from src/control.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_client import OpenRouterClient
from state_adapter import TrafficSignalAdapter


class _ServiceTracker:
    def __init__(self):
        self.last: dict[str, dict[int, float]] = {}

    def ages(self, ts) -> dict[int, float]:
        now = float(ts.sumo.simulation.getTime())
        if ts.id not in self.last:
            self.last[ts.id] = {i: now for i in range(len(ts.green_phases))}
        self.last[ts.id][int(ts.green_phase)] = now
        return {i: now - t for i, t in self.last[ts.id].items()}


def _parse_choice(text: str, valid: set[str]) -> str:
    text = text.strip()
    try:
        obj = json.loads(text)
        choice = obj.get("choice") if isinstance(obj, dict) else None
        if choice in valid:
            return choice
    except json.JSONDecodeError:
        pass
    match = re.search(r"phase_[0-9]+", text)
    if match and match.group(0) in valid:
        return match.group(0)
    raise ValueError(f"invalid LLM choice: {text[:200]!r}")


class LlmControlPolicy:
    def __init__(
        self,
        scenario: str,
        *,
        model: str,
        state_variant: str = "phase_centric_neutral",
        question_variant: str = "waiting",
        timeout: int = 60,
        client: OpenRouterClient | None = None,
        reasoning: dict | None = None,
    ):
        self.scenario = scenario
        self.model = model
        self.state_variant = state_variant
        self.question_variant = question_variant
        self.reasoning = reasoning
        self.client = client or OpenRouterClient(
            model=model, timeout=timeout, reasoning=reasoning
        )
        self.adapters: dict[str, TrafficSignalAdapter] = {}
        self.tracker = _ServiceTracker()
        self.history: list[dict[str, Any]] = []

    def adapter(self, ts) -> TrafficSignalAdapter:
        if ts.id not in self.adapters:
            self.adapters[ts.id] = TrafficSignalAdapter(
                ts,
                self.scenario,
                state_variant=self.state_variant,
                question_variant=self.question_variant,
            )
        return self.adapters[ts.id]

    def task(
        self, ts, *, last_action: str | None = None, phase_age: dict[int, float] | None = None
    ) -> dict[str, Any]:
        """Build the task exactly from the same adapter fields JEV receives."""
        adapter = self.adapter(ts)
        phase_age = phase_age if phase_age is not None else self.tracker.ages(ts)
        force_switch = ts.time_since_last_phase_change >= ts.max_green
        state = adapter.state(last_action=last_action, phase_age=phase_age)
        criteria = adapter.action_criteria(force_switch=force_switch, phase_age=phase_age)
        question = adapter.question()
        user = (
            "State:\n"
            + json.dumps(state, ensure_ascii=False)
            + "\n\nQuestion:\n"
            + question
            + "\n\nOptions:\n"
            + json.dumps(criteria, ensure_ascii=False)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    'Return only a JSON object with exactly one key "choice" and one '
                    "of the option IDs as value. Do not explain."
                ),
            },
            {"role": "user", "content": user},
        ]
        return {
            "state": state,
            "question": question,
            "criteria": criteria,
            "messages": messages,
            "valid": set(criteria),
        }

    def act(self, ts, *, last_action: str | None = None) -> tuple[int, dict[str, Any]]:
        task = self.task(ts, last_action=last_action)
        state = task["state"]
        messages = task["messages"]
        valid = task["valid"]
        last_error: Exception | None = None
        last_response = None
        for attempt in range(2):
            started = time.time()
            response = self.client.chat(messages, max_tokens=4096 if attempt == 0 else 8192)
            last_response = response
            try:
                choice = _parse_choice(response["text"], valid)
                break
            except ValueError as exc:
                last_error = exc
                messages.append({"role": "assistant", "content": response["text"]})
                messages.append(
                    {"role": "user", "content": 'Return only JSON, e.g. {"choice":"phase_0"}.'}
                )
        else:
            detail = ""
            if last_response:
                detail = f" finish={last_response.get('finish_reason')} msg={str(last_response.get('message'))[:300]}"
            raise RuntimeError(f"LLM did not return a valid choice: {last_error}{detail}")
        action = int(choice.split("_")[1])
        record = {
            "intersection_id": ts.id,
            "sim_time_s": round(float(ts.sumo.simulation.getTime()), 1),
            "current_phase": int(ts.green_phase),
            "choice": choice,
            "action": action,
            "probabilities": None,
            "confidence": None,
            "elapsed_ms": int((time.time() - started) * 1000),
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "cost_usd": response["cost_usd"],
            "provider": response.get("provider"),
            "model": self.model,
            "state_variant": self.state_variant,
            "question_variant": self.question_variant,
            "raw_response": response["text"][:500],
            "reasoning": self.reasoning,
        }
        self.history.append(record)
        return action, record
