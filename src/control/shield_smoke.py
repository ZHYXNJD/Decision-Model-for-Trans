"""Offline smoke: a fake phase-2-only policy starves 2way; shield should fix it."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np
import sumo  # noqa: F401
from sumo_rl import SumoEnvironment

from scenarios import SCENARIOS
from shield import StarvationShield


def run(max_red: float, steps: int) -> dict:
    spec = SCENARIOS["2way"]
    env = SumoEnvironment(
        net_file=spec["net"],
        route_file=spec["route"],
        num_seconds=steps * 5,
        begin_time=spec["begin"],
        single_agent=True,
        sumo_seed=42,
        use_gui=False,
        sumo_warnings=False,
        additional_sumo_cmd="--no-step-log",
    )
    env.reset()
    ts = env.traffic_signals[env.ts_ids[0]]
    shield = StarvationShield(max_red_s=max_red)
    actions, forced_count = [], 0
    waiting, stopped = [], []
    for _ in range(steps):
        proposed = 2  # deliberately starve phases 0/1/3
        action, forced = shield.act(ts, proposed)
        actions.append(action)
        forced_count += int(forced)
        _, _, terminated, truncated, info = env.step(action)
        waiting.append(float(info["system_mean_waiting_time"]))
        stopped.append(float(info["system_total_stopped"]))
        if terminated or truncated:
            break
    env.close()
    return {
        "max_red_s": max_red,
        "steps": len(actions),
        "forced_count": forced_count,
        "action_counts": dict(Counter(actions)),
        "avg_waiting_time_s": round(float(np.mean(waiting)), 3),
        "avg_stopped_veh": round(float(np.mean(stopped)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--max-red", type=float, default=120.0)
    args = parser.parse_args()
    raw = run(0.0, args.steps)
    shielded = run(args.max_red, args.steps)
    print(json.dumps({"raw": raw, "shielded": shielded}, indent=2))


if __name__ == "__main__":
    main()
