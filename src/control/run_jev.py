"""Run JEV as a zero-shot traffic-signal policy on SUMO-RL scenarios.

Usage:
    python src/control/run_jev.py \
        --scenario 2way --seconds 300 --seeds 42 \
        --out results/control/2way_jev.csv

For a quick smoke, pass --steps 5.  Multi-intersection scenarios call JEV once
per intersection per decision step (sequential in this first version).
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

from jev_policy import JevControlPolicy
from scenarios import SCENARIOS
from shield import StarvationShield
from tripinfo import install_arrival_counter, summarise, tripinfo_options


def load_cache(path: Path) -> dict[tuple, dict]:
    cache: dict[tuple, dict] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (
                row.get("scenario"),
                row.get("seed"),
                row.get("step"),
                row.get("intersection_id"),
                row.get("model"),
            )
            cache[key] = row
    return cache


def run_episode(
    scenario: str,
    seed: int,
    *,
    seconds: int | None = None,
    steps: int | None = None,
    model: str = "jev-1.14.0",
    timeout: int = 60,
    cache: dict[tuple, dict] | None = None,
    cache_path: Path | None = None,
    max_red: float = 0.0,
    base_url: str | None = None,
    state_variant: str = "phase_centric",
    question_variant: str = "waiting",
    tripinfo_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    spec = SCENARIOS[scenario]
    if steps is not None:
        seconds = steps * 5
    duration = seconds or spec["seconds"]
    max_steps = max(1, duration // 5)

    additional = "--no-step-log"
    tripinfo_path = None
    if tripinfo_dir is not None:
        tripinfo_path = Path(tripinfo_dir) / f"{scenario}_jev_seed{seed}.xml"
        additional = f"{additional} {tripinfo_options(tripinfo_path)}"

    env = SumoEnvironment(
        net_file=spec["net"],
        route_file=spec["route"],
        num_seconds=duration,
        begin_time=spec["begin"],
        single_agent=not spec["multi"],
        sumo_seed=seed,
        use_gui=False,
        fixed_ts=False,
        sumo_warnings=False,
        additional_sumo_cmd=additional,
    )
    policy = JevControlPolicy(
        scenario,
        model=model,
        timeout=timeout,
        base_url=base_url,
        state_variant=state_variant,
        question_variant=question_variant,
    )
    started = time.time()
    arrival_counter = install_arrival_counter(env)

    try:
        reset = env.reset()
        obs = reset[0] if isinstance(reset, tuple) else reset
        waiting, stopped, speed, rewards = [], [], [], []
        last_action = {ts: None for ts in env.ts_ids}
        n_steps = 0
        cache = cache or {}
        shield = StarvationShield(max_red_s=max_red) if max_red > 0 else None

        def choose(ts_id: str, ts) -> int:
            """Use a cached decision when available; otherwise call JEV."""
            key = (scenario, seed, n_steps, ts_id, model)

            if shield is not None:
                shield.update(ts)
                forced = shield.forced_phase(ts)
                if forced is not None:
                    record = {
                        "intersection_id": ts_id,
                        "sim_time_s": round(float(ts.sumo.simulation.getTime()), 1),
                        "choice": f"phase_{forced}",
                        "action": forced,
                        "shielded": True,
                        "reason": f"max_red>{max_red}s",
                        "elapsed_ms": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                    }
                    cache[key] = record
                    if cache_path is not None:
                        with cache_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({**record, "scenario": scenario, "seed": seed, "step": n_steps, "model": model}, ensure_ascii=False) + "\n")
                            fh.flush()
                    return forced

            if key in cache:
                return int(cache[key]["action"])
            action, record = policy.act(ts, last_action=last_action[ts_id])
            record = dict(record)
            record.update(
                scenario=scenario,
                seed=seed,
                step=n_steps,
                model=model,
            )
            cache[key] = record
            if cache_path is not None:
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()
            return action

        while n_steps < max_steps:
            if spec["multi"]:
                actions = {}
                for ts in env.ts_ids:
                    action = choose(ts, env.traffic_signals[ts])
                    actions[ts] = action
                    last_action[ts] = f"phase_{action}"
                obs, rews, dones, info = env.step(actions)
                reward = float(np.mean(list(rews.values())))
                done = dones["__all__"]
            else:
                ts = env.traffic_signals[env.ts_ids[0]]
                action = choose(ts.id, ts)
                last_action[ts.id] = f"phase_{action}"
                obs, reward, terminated, truncated, info = env.step(action)
                reward = float(reward)
                done = terminated or truncated

            waiting.append(float(info["system_mean_waiting_time"]))
            stopped.append(float(info["system_total_stopped"]))
            speed.append(float(info["system_mean_speed"]))
            rewards.append(reward)
            n_steps += 1
            if done:
                break
    finally:
        env.close()

    duration_actual = max(1.0, n_steps * 5)
    latencies = [r["elapsed_ms"] for r in policy.history if r.get("elapsed_ms")]
    input_tokens = sum(int(r.get("input_tokens") or 0) for r in policy.history)
    output_tokens = sum(int(r.get("output_tokens") or 0) for r in policy.history)
    # JEV is input-only at $0.042/M; Decisions API is input-only at $0.10/M.
    price_per_m = 0.10 if "decisions" in model.lower() else 0.042
    cost = input_tokens / 1_000_000 * price_per_m
    row = {
        "scenario": scenario,
        "policy": "jev",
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
        "n_calls": len(policy.history),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": round(cost, 6),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 1) if latencies else None,
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        "n_agents": len(env.ts_ids) if "env" in locals() else None,
        "max_red_s": max_red,
        "state_variant": state_variant,
        "question_variant": question_variant,
    }
    # Parsed only after env.close() above: SUMO flushes tripinfo.xml on shutdown.
    if tripinfo_path is not None:
        row.update(summarise(tripinfo_path))
    return row, policy.history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--seconds", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--model", default="jev-1.14.0")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--base-url", default=None,
                        help="override endpoint, e.g. https://thejevai.com/v1/systemone")
    parser.add_argument("--state-variant", default="phase_centric",
                        choices=["raw", "phase_centric", "phase_centric_neutral", "semantic"])
    parser.add_argument("--question-variant", default="waiting",
                        choices=["delay", "waiting", "fair", "max_wait"])
    parser.add_argument("--max-red", type=float, default=0.0,
                        help="anti-starvation max red time (seconds); 0 disables")
    parser.add_argument("--tripinfo-dir", default=None,
                        help="write per-episode tripinfo XML and add completion-aware metrics")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache_path = out.with_name(out.stem + "_cache.jsonl")
    cache = load_cache(cache_path)
    print(f"Loaded {len(cache)} cached JEV decisions from {cache_path}")
    rows, all_history = [], []
    for seed in args.seeds:
        row, history = run_episode(
            args.scenario,
            seed,
            seconds=args.seconds,
            steps=args.steps,
            model=args.model,
            timeout=args.timeout,
            cache=cache,
            cache_path=cache_path,
            max_red=args.max_red,
            base_url=args.base_url,
            state_variant=args.state_variant,
            question_variant=args.question_variant,
            tripinfo_dir=Path(args.tripinfo_dir) if args.tripinfo_dir else None,
        )
        rows.append(row)
        for item in history:
            item = dict(item)
            item["scenario"] = args.scenario
            item["seed"] = seed
            all_history.append(item)

    pd.DataFrame(rows).to_csv(out, index=False)
    hist_path = out.with_name(out.stem + "_history.jsonl")
    with hist_path.open("w", encoding="utf-8") as fh:
        for item in all_history:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"Wrote {out} and {hist_path}")


if __name__ == "__main__":
    main()
