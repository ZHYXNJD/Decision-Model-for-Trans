"""Smoke test: JEV as a zero-shot traffic-signal policy on one scenario.

Usage:
    python src/control/jev_smoke.py --scenario 2way --steps 5
"""

from __future__ import annotations

import argparse
import json
import os
import time

import sumo  # noqa: F401
from sumo_rl import SumoEnvironment

from jev_policy import JevControlPolicy
from scenarios import SCENARIOS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="2way")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seconds", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--base-url", default=None)
    args = parser.parse_args()

    spec = SCENARIOS[args.scenario]
    if spec["multi"]:
        raise SystemExit("This smoke test uses one intersection; use 2way or cologne1.")

    env = SumoEnvironment(
        net_file=spec["net"],
        route_file=spec["route"],
        num_seconds=args.seconds or args.steps * 5,
        begin_time=spec["begin"],
        single_agent=True,
        sumo_seed=42,
        use_gui=False,
        sumo_warnings=False,
        additional_sumo_cmd="--no-step-log",
    )
    env.reset()
    policy = JevControlPolicy(
        args.scenario, timeout=args.timeout, base_url=args.base_url
    )
    ts = env.traffic_signals[env.ts_ids[0]]
    started = time.time()
    last_action = None

    try:
        for i in range(args.steps):
            action, record = policy.act(ts, last_action=last_action)
            last_action = f"phase_{action}"
            print(
                json.dumps(
                    {
                        "step": i,
                        "sim_time_s": record["sim_time_s"],
                        "current_phase": record["current_phase"],
                        "jev_choice": record["choice"],
                        "action": action,
                        "probabilities": record["probabilities"],
                        "confidence": record["confidence"],
                        "elapsed_ms": record["elapsed_ms"],
                    },
                    ensure_ascii=False,
                )
            )
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                f"  -> waiting={info['system_mean_waiting_time']:.2f}s "
                f"stopped={info['system_total_stopped']}"
            )
            if terminated or truncated:
                break
    finally:
        env.close()
        print(f"total wall={time.time() - started:.1f}s")

    out = "results/control/jev_smoke.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for row in policy.history:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
