"""Check that JEV and LLM receive the same state/question/criteria."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sumo  # noqa: F401
from sumo_rl import SumoEnvironment

from llm_policy import LlmControlPolicy
from scenarios import SCENARIOS
from state_adapter import TrafficSignalAdapter


def main() -> None:
    spec = SCENARIOS["2way"]
    env = SumoEnvironment(
        net_file=spec["net"],
        route_file=spec["route"],
        num_seconds=60,
        single_agent=True,
        sumo_seed=42,
        use_gui=False,
        sumo_warnings=False,
        additional_sumo_cmd="--no-step-log",
    )
    env.reset()
    ts = env.traffic_signals[env.ts_ids[0]]
    adapter = TrafficSignalAdapter(ts, "2way", state_variant="phase_centric_neutral")
    jev = adapter.payload(last_action=None, phase_age={0: 0, 1: 120, 2: 20, 3: 130})

    llm = LlmControlPolicy("2way", model="dummy", client=object())
    task = llm.task(ts, last_action=None, phase_age={0: 0, 1: 120, 2: 20, 3: 130})

    state_eq = jev["state"] == task["state"]
    question_eq = jev["questions"]["next_phase"]["instructions"] == task["question"]
    criteria_eq = jev["questions"]["next_phase"]["criteria"] == task["criteria"]
    print(json.dumps({"state_equal": state_eq, "question_equal": question_eq,
                      "criteria_equal": criteria_eq}, indent=2))
    if not (state_eq and question_eq and criteria_eq):
        raise SystemExit(1)
    env.close()


if __name__ == "__main__":
    main()
