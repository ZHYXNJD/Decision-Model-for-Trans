"""Closed-loop selective fallback between a typed controller and MaxPressure.

Implements the experiment spec §4 C2: four policies, evaluated in independent
SUMO rollouts (never by post-processing pure-policy logs):

1. ``mp``     - pure MaxPressure (zero typed calls; c=0 endpoint);
2. ``typed``  - pure typed controller (c=1 endpoint, identical to the benchmark);
3. ``gate``   - entropy gate: keep the typed phase when ``u <= tau``, else use the
                MaxPressure phase **restricted to the phases the API was offered**;
4. ``random`` - matched random fallback at a fixed fallback rate.

Every controllable intersection gets one decision per epoch.  The action that is
actually applied is read back at the next epoch (SUMO-RL enforces min-green and
inserts a yellow phase), so ``selected_action`` and ``applied_action`` are logged
separately together with a ``constraint_override`` flag.

Usage (smoke, no API cost for pure MP):
    python src/control/run_fallback.py \
        --scenario 2way --policy mp --seeds 47 --seconds 300 \
        --out /tmp/mp_smoke.csv --tripinfo-dir /tmp/mp_smoke_ti
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sumo  # noqa: F401  (sets SUMO_HOME)
from sumo_rl import SumoEnvironment

SRC = Path(__file__).resolve().parents[1]
CONTROL = Path(__file__).resolve().parent
for path in (SRC, CONTROL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from constraints import enforce_max_green  # noqa: E402
from jev_client import JevClient  # noqa: E402
from jev_policy import JevControlPolicy, load_dotenv  # noqa: E402
from policies import phase_pressure, phase_queue  # noqa: E402
from probability_gate import (  # noqa: E402
    argmax_within,
    keeps_typed,
    normalized_entropy,
    one_minus_pmax,
    validate_probabilities,
)
from scenarios import SCENARIOS  # noqa: E402
from tripinfo import install_arrival_counter, summarise, tripinfo_options  # noqa: E402

DEADLINE_MS = 5000.0


def _keep_typed(gate_score: str, uncertainty: float, confidence, threshold: float | None) -> bool:
    """Gate rule: entropy keeps low-uncertainty decisions, confidence keeps high-confidence ones."""
    if threshold is None:
        return True
    if gate_score == "confidence":
        return confidence is not None and float(confidence) >= float(threshold)
    return keeps_typed(uncertainty, threshold)


def pressure_scores(ts) -> dict[str, float]:
    """Pressure per green phase, keyed the same way as the API's phase options."""
    return {
        f"phase_{i}": float(phase_pressure(ts, i))
        for i in range(len(ts.green_phases))
    }


def load_thresholds(path: str | Path, scenario: str, coverage: float, k_group: str = "all") -> float:
    df = pd.read_csv(path)
    rows = df[
        (df["scenario"] == scenario)
        & (df["k_group"] == k_group)
        & (np.isclose(df["coverage"], coverage))
    ]
    if rows.empty:
        raise SystemExit(f"no threshold for scenario={scenario} coverage={coverage} k_group={k_group}")
    return float(rows.iloc[0]["threshold"])


def load_cache(path: Path, policy: str, coverage: float) -> dict[tuple, dict]:
    """Load a decision cache, refusing a cache produced by a different policy.

    The gate must not silently replay decisions produced by a different policy
    or threshold: the cache key has no policy component, so this check is the
    only thing that prevents a mixed experiment.
    """
    cache: dict[tuple, dict] = {}
    if not path.exists():
        return cache
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("policy_name") not in (None, policy):
                raise SystemExit(
                    f"cache {path} was written by policy {row.get('policy_name')!r}, "
                    f"but this run is {policy!r}; use a different --out"
                )
            cache[
                (row.get("scenario"), row.get("seed"), row.get("step"), row.get("intersection_id"), row.get("model"))
            ] = row
    return cache


def run_episode(
    scenario: str,
    seed: int,
    *,
    policy: str,
    seconds: int | None = None,
    threshold: float | None = None,
    gate_score: str = "entropy",
    requested_coverage: float | None = None,
    fallback_rate: float | None = None,
    random_seed: int | None = None,
    model: str = "jev-1.14.0",
    state_variant: str = "phase_centric_neutral",
    question_variant: str = "waiting",
    tripinfo_dir: Path | None = None,
    apply_max_green: bool = True,
    base_url: str | None = None,
    api_key: str | None = None,
    cache: dict[tuple, dict] | None = None,
    cache_path: Path | None = None,
) -> tuple[dict, list[dict]]:
    spec = SCENARIOS[scenario]
    duration = seconds or spec["seconds"]
    max_steps = max(1, duration // 5)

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
        fixed_ts=False,
        sumo_warnings=False,
        additional_sumo_cmd=additional,
    )
    typed = None
    if policy != "mp":
        client = None
        if base_url:
            client = JevClient(model=model, timeout=60, max_retries=3,
                               base_url=base_url, api_key=api_key)
        typed = JevControlPolicy(
            scenario,
            model=model,
            client=client,
            base_url=base_url,
            state_variant=state_variant,
            question_variant=question_variant,
        )
    rng = np.random.default_rng(random_seed if random_seed is not None else seed)
    cache = cache if cache is not None else {}
    arrival_counter = install_arrival_counter(env)

    waiting, stopped, speed, rewards = [], [], [], []
    decisions: list[dict] = []
    api_error_count = 0
    max_api_error_share = 0.05
    prev_by_ts: dict[str, dict] = {}
    prev_info: dict = {}
    last_action: dict[str, str | None] = {ts_id: None for ts_id in env.ts_ids}
    started = time.time()
    n_steps = 0
    try:
        reset = env.reset()
        _ = reset
        while n_steps < max_steps:
            epoch_started = time.time()
            epoch_wall_ms = 0.0
            actions: dict[str, int] = {}
            for ts_id in env.ts_ids:
                ts = env.traffic_signals[ts_id]
                # Backfill the applied phase of the previous epoch for this agent.
                previous = prev_by_ts.get(ts_id)
                if previous is not None:
                    applied = int(ts.green_phase)
                    previous["applied_action"] = applied
                    previous["constraint_override"] = int(previous["selected_action"]) != applied

                u = math.nan
                probs: dict[str, float] = {}
                record: dict[str, Any] = {}
                typed_action = None
                api_error = False
                if typed is not None:
                    key = (scenario, seed, n_steps, ts_id, model)
                    if key in cache:
                        cached = cache[key]
                        record = dict(cached)
                        typed_action = int(cached["action"])
                    else:
                        try:
                            typed_action, record = typed.act(ts, last_action=last_action[ts_id])
                        except Exception as exc:  # network/API failure must not abort the episode
                            api_error = True
                            api_error_count += 1
                            typed_action = None
                            record = {
                                "error": str(exc)[:200],
                                "probabilities": {},
                                "elapsed_ms": None,
                                "input_tokens": 0,
                                "output_tokens": 0,
                                "scenario": scenario,
                                "seed": seed,
                                "step": n_steps,
                                "model": model,
                                "policy_name": policy,
                                "requested_coverage": requested_coverage,
                                "threshold": threshold,
                            }
                            print(f"  [api-error] step={n_steps} ts={ts_id}: {str(exc)[:90]}")
                        epoch_wall_ms += float(record.get("wall_ms") or record.get("elapsed_ms") or 0.0)
                        record = {
                            **record,
                            "scenario": scenario,
                            "seed": seed,
                            "step": n_steps,
                            "model": model,
                            "policy_name": policy,
                            "requested_coverage": requested_coverage,
                            "threshold": threshold,
                        }
                        if not api_error:
                            cache[key] = record
                        if not api_error and cache_path is not None:
                            with cache_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                                fh.flush()
                    probs = {k: float(v) for k, v in (record.get("probabilities") or {}).items()}
                    parse_ok = not api_error
                    try:
                        validate_probabilities(probs, list(probs), tolerance=1e-3, name=f"{scenario}/{ts_id}")
                        u = normalized_entropy(probs)
                        u_max = one_minus_pmax(probs)
                    except Exception:
                        parse_ok = False
                        u_max = math.nan

                mp_all = pressure_scores(ts)
                # Restrict MaxPressure to the phases the API was offered.
                offered = list(probs) if probs else list(mp_all)
                mp_action = int(argmax_within(mp_all, offered).split("_")[-1])
                current_phase = int(ts.green_phase)
                eligible = f"phase_{current_phase}" in probs if probs else False
                queue_before = int(phase_queue(ts, current_phase)) if current_phase < len(ts.green_phases) else None
                try:
                    waits = dict(zip(ts.lanes, ts.get_accumulated_waiting_time_per_lane()))
                    served = [l for l in ts.lanes]
                    waiting_before = round(float(max(waits.values())), 1) if waits else None
                except Exception:
                    waiting_before = None

                fallback_uncertainty = False
                fallback_invalid = False
                if policy == "mp":
                    selected = mp_action
                    gate_choice = "mp"
                elif policy == "typed":
                    if api_error:
                        selected = mp_action
                        gate_choice = "mp"
                        fallback_invalid = True
                    else:
                        selected = int(typed_action)
                        gate_choice = "typed"
                elif policy == "gate":
                    if api_error or not parse_ok:
                        selected = mp_action
                        gate_choice = "mp"
                        fallback_invalid = True
                    elif not eligible:
                        selected = int(typed_action) if typed_action is not None else mp_action
                        gate_choice = "typed" if typed_action is not None else "mp"
                    elif _keep_typed(gate_score, u, record.get("confidence"), threshold):
                        selected = int(typed_action)
                        gate_choice = "typed"
                    else:
                        selected = mp_action
                        gate_choice = "mp"
                        fallback_uncertainty = True
                elif policy == "random":
                    if api_error:
                        selected = mp_action
                        gate_choice = "mp"
                        fallback_invalid = True
                    elif not eligible:
                        selected = int(typed_action)
                        gate_choice = "typed"
                    elif rng.random() < float(fallback_rate):
                        selected = mp_action
                        gate_choice = "mp"
                        fallback_uncertainty = True
                    else:
                        selected = int(typed_action)
                        gate_choice = "typed"
                else:  # pragma: no cover - argparse restricts choices
                    raise SystemExit(f"unknown policy {policy}")

                # The controller's issued action becomes the next state's
                # ``last_action`` (run_jev behaves the same way).
                last_action[ts_id] = f"phase_{selected}"

                # The allowance is a share of the whole episode, not of the steps
                # taken so far: an early transient storm should not abort a run that
                # would otherwise have 5% headroom.
                if api_error_count > max(5, max_api_error_share * max_steps * len(env.ts_ids)):
                    raise RuntimeError(
                        f"{api_error_count} API failures already in this episode; refusing to "
                        "continue with a controller that is mostly MaxPressure"
                    )

                if apply_max_green:
                    wrapped = enforce_max_green(ts, selected)
                    override_wrapper = wrapped != selected
                else:
                    wrapped = selected
                    override_wrapper = False
                actions[ts_id] = wrapped

                if typed is not None:
                    decisions.append(
                        {
                            "scenario": scenario,
                            "seed": seed,
                            "episode_id": f"{scenario}-{seed}",
                            "step": n_steps,
                            "sim_time_s": float(ts.sumo.simulation.getTime()),
                            "tl_id": ts_id,
                            "model": model,
                            "policy_name": policy,
                            "requested_coverage": requested_coverage,
                            "threshold": threshold,
                            "phase_count": len(probs),
                            "valid_phase_ids": ",".join(sorted(probs)),
                            "probabilities_json": json.dumps(probs, sort_keys=True),
                            "api_confidence": record.get("confidence"),
                            "uncertainty_entropy": u,
                            "uncertainty_one_minus_pmax": u_max,
                            "typed_action_issued": typed_action,
                            "typed_action_argmax": int(max(probs, key=probs.get).split("_")[-1]) if probs else None,
                            "mp_action": mp_action,
                            "gate_choice": gate_choice,
                            "selected_action": int(selected),
                            "applied_action": None,
                            "constraint_override": None,
                            "wrapper_override": bool(override_wrapper),
                            "eligible_for_gate": bool(eligible),
                            "fallback_due_to_uncertainty": bool(fallback_uncertainty),
                            "fallback_due_to_invalid_output": bool(fallback_invalid),
                            "phase_agrees_with_mp": bool(int(selected) == mp_action),
                            "queue_before": queue_before,
                            "waiting_before": waiting_before,
                            "system_mean_waiting_time": float(prev_info["system_mean_waiting_time"]) if prev_info else None,
                            "system_total_stopped": float(prev_info["system_total_stopped"]) if prev_info else None,
                            "api_latency_ms": record.get("elapsed_ms"),
                            "control_epoch_wall_ms": epoch_wall_ms,
                            "parse_status": "ok" if parse_ok else "invalid_probabilities",
                        }
                    )
                    prev_by_ts[ts_id] = decisions[-1]
                elif policy == "mp":
                    decisions.append(
                        {
                            "scenario": scenario,
                            "seed": seed,
                            "episode_id": f"{scenario}-{seed}",
                            "step": n_steps,
                            "sim_time_s": float(ts.sumo.simulation.getTime()),
                            "tl_id": ts_id,
                            "model": None,
                            "policy_name": policy,
                            "requested_coverage": 0.0,
                            "threshold": None,
                            "phase_count": len(mp_all),
                            "valid_phase_ids": ",".join(sorted(mp_all)),
                            "probabilities_json": None,
                            "api_confidence": None,
                            "uncertainty_entropy": None,
                            "uncertainty_one_minus_pmax": None,
                            "typed_action_issued": None,
                            "typed_action_argmax": None,
                            "mp_action": mp_action,
                            "gate_choice": "mp",
                            "selected_action": int(selected),
                            "applied_action": None,
                            "constraint_override": None,
                            "wrapper_override": bool(override_wrapper),
                            "eligible_for_gate": False,
                            "fallback_due_to_uncertainty": False,
                            "fallback_due_to_invalid_output": False,
                            "phase_agrees_with_mp": True,
                            "queue_before": queue_before,
                            "waiting_before": waiting_before,
                            "system_mean_waiting_time": float(prev_info["system_mean_waiting_time"]) if prev_info else None,
                            "system_total_stopped": float(prev_info["system_total_stopped"]) if prev_info else None,
                            "api_latency_ms": None,
                            "control_epoch_wall_ms": 0.0,
                            "parse_status": "no_api",
                        }
                    )
                    prev_by_ts[ts_id] = decisions[-1]

            if spec["multi"]:
                out = env.step(actions)
                obs, rews, dones, info = out
                reward = float(np.mean(list(rews.values())))
                done = dones["__all__"]
            else:
                out = env.step(actions[env.ts_ids[0]])
                obs, reward, terminated, truncated, info = out
                reward = float(reward)
                done = terminated or truncated

            prev_info = info
            waiting.append(float(info["system_mean_waiting_time"]))
            stopped.append(float(info["system_total_stopped"]))
            speed.append(float(info["system_mean_speed"]))
            rewards.append(reward)
            n_steps += 1
            if done:
                break

        # Close the loop: the last epoch's applied phase is the final green phase.
        for ts_id in env.ts_ids:
            previous = prev_by_ts.get(ts_id)
            if previous is not None:
                applied = int(env.traffic_signals[ts_id].green_phase)
                previous["applied_action"] = applied
                previous["constraint_override"] = int(previous["selected_action"]) != applied
    finally:
        env.close()

    duration_actual = max(1.0, n_steps * 5)
    latencies = [d["api_latency_ms"] for d in decisions if d["api_latency_ms"]]
    epoch_walls = [d["control_epoch_wall_ms"] for d in decisions if d["control_epoch_wall_ms"]]
    eligible_decisions = [d for d in decisions if d["eligible_for_gate"]]
    kept = [d for d in eligible_decisions if d["gate_choice"] == "typed"]
    agrees = [d for d in eligible_decisions if d["phase_agrees_with_mp"]]
    input_tokens = sum(int(r.get("input_tokens") or 0) for r in (typed.history if typed else []))
    price_per_m = 0.10 if "decisions" in model.lower() else 0.042
    cost = input_tokens / 1_000_000 * price_per_m

    row = {
        "scenario": scenario,
        "policy_name": policy,
        "seed": seed,
        "requested_coverage": requested_coverage,
        "threshold": threshold,
        "fallback_rate": fallback_rate,
        "steps": n_steps,
        "duration_s": round(duration_actual, 1),
        "system_mean_waiting_time": round(float(np.mean(waiting)), 4),
        "system_total_stopped": round(float(np.mean(stopped)), 3),
        "system_mean_speed": round(float(np.mean(speed)), 4),
        "arrived_vehicles": int(arrival_counter["arrivals"]),
        "throughput_veh_h": round(arrival_counter["arrivals"] / duration_actual * 3600, 2),
        "wall_time_s": round(time.time() - started, 2),
        "n_decisions": len(decisions),
        "n_eligible": len(eligible_decisions),
        "realized_coverage": (len(kept) / len(eligible_decisions)) if eligible_decisions else None,
        "fallback_uncertainty_count": sum(d["fallback_due_to_uncertainty"] for d in decisions),
        "fallback_invalid_count": sum(d["fallback_due_to_invalid_output"] for d in decisions),
        "constraint_override_count": sum(bool(d["constraint_override"]) for d in decisions),
        "wrapper_override_count": sum(bool(d["wrapper_override"]) for d in decisions),
        "action_agreement_rate": (len(agrees) / len(eligible_decisions)) if eligible_decisions else None,
        "effective_switches": sum(d["fallback_due_to_uncertainty"] for d in decisions),
        "api_calls": len(typed.history) if typed else 0,
        "mean_api_latency_ms": round(float(np.mean(latencies)), 1) if latencies else None,
        "p95_api_latency_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        "mean_control_epoch_wall_ms": round(float(np.mean(epoch_walls)), 1) if epoch_walls else None,
        "control_epoch_deadline_exceed_rate": (
            float(np.mean([w > DEADLINE_MS for w in epoch_walls])) if epoch_walls else None
        ),
        "total_api_cost_usd": round(cost, 6),
        "state_variant": state_variant,
        "question_variant": question_variant,
        "n_agents": len(env.ts_ids),
    }
    if tripinfo_path is not None:
        row.update(summarise(tripinfo_path))
    return row, decisions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    parser.add_argument("--policy", choices=["mp", "typed", "gate", "random"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--seconds", type=int, default=None)
    parser.add_argument("--coverage", type=float, default=None,
                        help="target typed-retention coverage; required for --policy gate")
    parser.add_argument("--thresholds", default="results/probability_fallback/control/control_validation_thresholds.csv")
    parser.add_argument("--gate-score", choices=["entropy", "confidence"], default="entropy")
    parser.add_argument("--k-group", default="all")
    parser.add_argument("--fallback-rate", type=float, default=None,
                        help="required for --policy random")
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--model", default="jev-1.14.0")
    parser.add_argument("--base-url", default=None,
                        help="typed-model endpoint; omit for TypeSafe. Use "
                             "https://openrouter.ai/api/alpha/decisions for GPT Decisions.")
    parser.add_argument("--state-variant", default="phase_centric_neutral",
                        choices=["raw", "phase_centric", "phase_centric_neutral", "semantic"])
    parser.add_argument("--question-variant", default="waiting",
                        choices=["delay", "waiting", "fair", "max_wait"])
    parser.add_argument("--tripinfo-dir", default=None)
    parser.add_argument("--no-max-green-wrapper", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    threshold = None
    if args.policy == "gate":
        if args.coverage is None:
            raise SystemExit("--coverage is required for --policy gate")
        threshold = load_thresholds(args.thresholds, args.scenario, args.coverage, args.k_group)
        print(f"threshold for {args.scenario} c={args.coverage}: {threshold:.6f}")
    if args.policy == "random" and args.fallback_rate is None:
        raise SystemExit("--fallback-rate is required for --policy random")

    load_dotenv()
    api_key = None
    if args.base_url:
        env_name = "OPENROUTER_API_KEY" if "openrouter" in args.base_url.lower() else "TYPESAFE_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise SystemExit(f"{env_name} is not set but is required for {args.base_url}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache_path = out.with_name(out.stem + "_cache.jsonl")
    cache = load_cache(cache_path, args.policy, args.coverage if args.coverage is not None else -1.0)
    if cache:
        print(f"loaded {len(cache)} cached typed decisions from {cache_path}")

    rows, all_decisions = [], []
    for seed in args.seeds:
        row, decisions = run_episode(
            args.scenario,
            seed,
            policy=args.policy,
            seconds=args.seconds,
            threshold=threshold,
            gate_score=args.gate_score,
            requested_coverage=args.coverage,
            fallback_rate=args.fallback_rate,
            random_seed=(args.random_seed + seed) if args.random_seed is not None else None,
            model=args.model,
            state_variant=args.state_variant,
            question_variant=args.question_variant,
            tripinfo_dir=Path(args.tripinfo_dir) if args.tripinfo_dir else None,
            apply_max_green=not args.no_max_green_wrapper,
            base_url=args.base_url,
            api_key=api_key,
            cache=cache,
            cache_path=cache_path,
        )
        row["episode_id"] = f"{args.scenario}-{seed}"
        rows.append(row)
        all_decisions.extend(decisions)
        print(json.dumps(row, indent=2, ensure_ascii=False))

    pd.DataFrame(rows).to_csv(out, index=False)
    decision_path = out.with_name(out.stem + "_decisions.parquet")
    pd.DataFrame(all_decisions).to_parquet(decision_path, index=False)
    print(f"wrote {out} and {decision_path}")


if __name__ == "__main__":
    main()
