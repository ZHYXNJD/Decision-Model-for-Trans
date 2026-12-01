"""Minimal SUMO-RL smoke test for the W1 bake-off.

Run with the control venv:
    python src/control/sumo_smoke.py
    python src/control/sumo_smoke.py --scenario 2x2 --steps 100

Scenarios:
    2way      : synthetic single intersection, 1 agent, 4 phases
    cologne1  : real-world single intersection, 1 agent, 4 phases
    2x2       : synthetic 2x2 grid, 4 agents, 4 phases each
    cologne3  : real-world 3-signal network, 3 agents, 3/4/4 phases
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import sumo  # noqa: F401  (sets SUMO_HOME)
import sumo_rl
from sumo_rl import SumoEnvironment, parallel_env

NET = os.path.join(os.path.dirname(sumo_rl.__file__), "nets")

SCENARIOS = {
    "2way": {
        "net": f"{NET}/2way-single-intersection/single-intersection.net.xml",
        "route": f"{NET}/2way-single-intersection/single-intersection-vhvh.rou.xml",
        "multi": False,
        "begin": 0,
    },
    "cologne1": {
        "net": f"{NET}/RESCO/cologne1/cologne1.net.xml",
        "route": f"{NET}/RESCO/cologne1/cologne1.rou.xml",
        "multi": False,
        "begin": 25200,
    },
    "2x2": {
        "net": f"{NET}/2x2grid/2x2.net.xml",
        "route": f"{NET}/2x2grid/2x2.rou.xml",
        "multi": True,
        "begin": 0,
    },
    "cologne3": {
        "net": f"{NET}/RESCO/cologne3/cologne3.net.xml",
        "route": f"{NET}/RESCO/cologne3/cologne3.rou.xml",
        "multi": True,
        "begin": 25200,
    },
}


def run_single(spec: dict, steps: int, fixed: bool) -> None:
    env = SumoEnvironment(
        net_file=spec["net"],
        route_file=spec["route"],
        num_seconds=steps * 5,
        begin_time=spec["begin"],
        single_agent=True,
        sumo_seed=42,
        use_gui=False,
        fixed_ts=fixed,
        sumo_warnings=False,
        additional_sumo_cmd="--no-step-log",
    )
    obs, info = env.reset()
    print(
        f"single: obs={np.shape(obs)} action_space={env.action_space} "
        f"agents={env.ts_ids} fixed={fixed}"
    )
    rewards = []
    for _ in range(steps):
        action = 0 if fixed else env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        if terminated or truncated:
            break
    print(f"  steps={len(rewards)} mean_reward={np.mean(rewards):.3f}")
    env.close()


def run_parallel(spec: dict, steps: int) -> None:
    env = parallel_env(
        net_file=spec["net"],
        route_file=spec["route"],
        num_seconds=steps * 5,
        begin_time=spec["begin"],
        sumo_seed=42,
        use_gui=False,
        sumo_warnings=False,
        additional_sumo_cmd="--no-step-log",
    )
    reset = env.reset()
    obs = reset[0] if isinstance(reset, tuple) else reset
    agents = list(env.agents)
    print(
        "parallel: agents="
        + str(agents)
        + " obs="
        + str([(a, np.shape(obs[a])) for a in agents])
        + " acts="
        + str([(a, env.action_space(a)) for a in agents])
    )
    for i in range(steps):
        actions = {a: env.action_space(a).sample() for a in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        if all(terms.values()) or all(truncs.values()):
            break
    print(f"  steps={i + 1}")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="2way")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()

    spec = SCENARIOS[args.scenario]
    started = time.time()
    if spec["multi"]:
        run_parallel(spec, args.steps)
    else:
        run_single(spec, args.steps, fixed=args.fixed)
    print(f"wall={time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
