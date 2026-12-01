"""JEV zero-shot policy for SUMO-RL traffic signals."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

# Make src/jev_client.py importable when running from src/control/.
SRC = Path(__file__).resolve().parents[1]
CONTROL = Path(__file__).resolve().parent
for path in (SRC, CONTROL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from jev_client import DEFAULT_BASE_URL, JevClient  # noqa: E402

from state_adapter import TrafficSignalAdapter  # noqa: E402


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader (does not override existing env vars)."""
    if not path.exists():
        return
    import os

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


class _ServiceTracker:
    """Track time since each phase was last served (observable state, not a rule)."""

    def __init__(self):
        self.last: dict[str, dict[int, float]] = {}

    def ages(self, ts) -> dict[int, float]:
        now = float(ts.sumo.simulation.getTime())
        if ts.id not in self.last:
            self.last[ts.id] = {i: now for i in range(len(ts.green_phases))}
        self.last[ts.id][int(ts.green_phase)] = now
        return {i: now - t for i, t in self.last[ts.id].items()}


class JevControlPolicy:
    def __init__(
        self,
        scenario: str,
        *,
        model: str = "jev-1.14.0",
        client: JevClient | None = None,
        timeout: int = 60,
        base_url: str | None = None,
        state_variant: str = "phase_centric",
        question_variant: str = "waiting",
    ):
        load_dotenv()
        self.scenario = scenario
        self.client = client or JevClient(
            model=model,
            timeout=timeout,
            max_retries=8,
            base_url=base_url or DEFAULT_BASE_URL,
        )
        self.model = model
        self.state_variant = state_variant
        self.question_variant = question_variant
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

    def act(self, ts, *, last_action: str | None = None) -> tuple[int, dict[str, Any]]:
        adapter = self.adapter(ts)
        phase_age = self.tracker.ages(ts)
        payload = adapter.payload(last_action=last_action, phase_age=phase_age)
        payload["model"] = self.model
        started = time.time()
        response = self.client.ask(payload)
        elapsed_ms = response.elapsed_ms
        answer = response.answers["next_phase"]
        choice = answer["choice"]
        action = int(choice.split("_")[-1])
        record = {
            "intersection_id": ts.id,
            "sim_time_s": payload["state"]["sim_time_s"],
            "current_phase": payload["state"]["current_phase"],
            "choice": choice,
            "action": action,
            "probabilities": answer["probabilities"],
            "confidence": answer.get("confidence"),
            "input_tokens": (response.usage or {}).get("input_tokens"),
            "output_tokens": (response.usage or {}).get("output_tokens"),
            "elapsed_ms": elapsed_ms,
            "wall_ms": int((time.time() - started) * 1000),
            "state_variant": self.state_variant,
            "question_variant": self.question_variant,
        }
        self.history.append(record)
        return action, record
