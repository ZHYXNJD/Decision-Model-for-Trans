"""Run fixed-time / MaxPressure baselines on SUMO-RL scenarios.

Usage:
    python src/control/run_baselines.py \
        --scenario 2way --policy fixed --seeds 42 43 44 --out results/control/2way_fixed.csv

Metrics are step-averaged system metrics from SUMO-RL's info dict, plus
throughput from SUMO's arrived-vehicle counter.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sumo  # noqa: F401
from sumo_rl import SumoEnvironment

from constraints import enforce_max_green
from policies import greedy_queue_action, max_pressure_action
from scenarios import SCENARIOS
from tripinfo import install_arrival_counter, summarise, tripinfo_options


def run_episode(
    scenario: str,
    policy: str,
    seed: int,
    seconds: int | None = None,
    tripinfo_dir: Path | None = None,
) -> dict:
    spec = SCENARIOS[scenario]
    duration = seconds or spec["seconds"]
    fixed = policy == "fixed"
    additional = "--no-step-log"
    tripinfo_path = None
    if tripinfo_dir is not None:
        tripinfo_path = Path(tripinfo_dir) / f"{scenario}_{policy}_seed{seed}.xml"
        additional = f"{additional} {tripinfo_options(tripinfo_path)}"

    env = SumoEnvironment(
        net_file=spec["net"],
        route_file=spec["route"],
        num_seconds=duration,
        begin_time=spec["begin"],
        single_agent=not spec["multi"],
        sumo_seed=seed,
        use_gui=False,
        fixed_ts=fixed,
        sumo_warnings=False,
        additional_sumo_cmd=additional,
    )

    started = time.time()
    arrival_counter = install_arrival_counter(env)
    try:
        reset = env.reset()
        obs = reset[0] if isinstance(reset, tuple) else reset

        waiting, stopped, speed, rewards = [], [], [], []
        agent_waiting: dict[str, list[float]] = {}
        n_steps = 0
        while True:
            if fixed:
                action = None if not spec["multi"] else {}
            elif spec["multi"]:
                action = {
                    ts: enforce_max_green(
                        env.traffic_signals[ts],
                        greedy_queue_action(env.traffic_signals[ts])
                        if policy == "greedy"
                        else max_pressure_action(env.traffic_signals[ts]),
                    )
                    for ts in env.ts_ids
                }
            else:
                ts = env.traffic_signals[env.ts_ids[0]]
                raw = greedy_queue_action(ts) if policy == "greedy" else max_pressure_action(ts)
                action = enforce_max_green(ts, raw)

            out = env.step(action)
            if spec["multi"]:
                obs, rews, dones, info = out
                reward = float(np.mean(list(rews.values())))
                done = dones["__all__"]
            else:
                obs, reward, terminated, truncated, info = out
                reward = float(reward)
                done = terminated or truncated

            waiting.append(float(info["system_mean_waiting_time"]))
            stopped.append(float(info["system_total_stopped"]))
            speed.append(float(info["system_mean_speed"]))
            rewards.append(reward)
            if spec["multi"]:
                for ts in env.ts_ids:
                    key = f"{ts}_accumulated_waiting_time"
                    if key in info:
                        agent_waiting.setdefault(ts, []).append(float(info[key]))
            n_steps += 1
            if done:
                break

        duration_actual = max(1.0, env.sim_step - spec["begin"])
        row = {
            "scenario": scenario,
            "policy": policy,
            "seed": seed,
            "steps": n_steps,
            "duration_s": round(duration_actual, 1),
            "avg_waiting_time_s": round(float(np.mean(waiting)), 4),
            "avg_stopped_veh": round(float(np.mean(stopped)), 3),
            "avg_speed_mps": round(float(np.mean(speed)), 4),
            "arrived_veh": int(arrival_counter["arrivals"]),
            "throughput_veh_h": round(arrival_counter["arrivals"] / duration_actual * 3600, 2),
            "mean_reward": round(float(np.mean(rewards)), 5),
            "total_reward": round(float(np.sum(rewards)), 3),
            "wall_time_s": round(time.time() - started, 2),
        }

        # Per-agent metrics for multi-intersection scenarios.
        if spec["multi"]:
            for ts in env.ts_ids:
                values = agent_waiting.get(ts, [])
                row[f"{ts}_avg_waiting_s"] = (
                    round(float(np.mean(values)), 4) if values else np.nan
                )
            row["n_agents"] = len(env.ts_ids)
        else:
            row["n_agents"] = 1
        result = row
    finally:
        env.close()
    # Parsed only after env.close(): SUMO flushes tripinfo.xml on shutdown.
    if tripinfo_path is not None:
        result.update(summarise(tripinfo_path))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    parser.add_argument("--policy", choices=["fixed", "maxpressure", "greedy"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--seconds", type=int, default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--tripinfo-dir",
        default=None,
        help="also write one tripinfo XML per episode and add completion-aware metrics",
    )
    args = parser.parse_args()

    rows = [
        run_episode(
            args.scenario,
            args.policy,
            seed,
            seconds=args.seconds,
            tripinfo_dir=Path(args.tripinfo_dir) if args.tripinfo_dir else None,
        )
        for seed in args.seeds
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
