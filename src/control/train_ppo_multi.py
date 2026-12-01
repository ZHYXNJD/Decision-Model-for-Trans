"""Centralized PPO baseline for multi-intersection SUMO-RL scenarios."""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import sumo  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from multi_env import CentralizedSumoEnv


def make_env(scenario: str, seed: int, seconds: int):
    return CentralizedSumoEnv(scenario, seed, seconds)


def evaluate(model, scenario: str, seed: int, seconds: int) -> dict:
    env = make_env(scenario, seed, seconds)
    try:
        obs, _ = env.reset()
        waiting, stopped, speed, rewards = [], [], [], []
        arrived_total = 0
        n_steps = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            waiting.append(float(info["system_mean_waiting_time"]))
            stopped.append(float(info["system_total_stopped"]))
            speed.append(float(info["system_mean_speed"]))
            rewards.append(float(reward))
            arrived_total += env.env.sumo.simulation.getArrivedNumber()
            n_steps += 1
            done = terminated or truncated
    finally:
        env.close()
    duration = max(1.0, n_steps * 5)
    return {
        "scenario": scenario,
        "policy": "ppo_multi",
        "seed": seed,
        "steps": n_steps,
        "duration_s": round(duration, 1),
        "avg_waiting_time_s": round(float(np.mean(waiting)), 4),
        "avg_stopped_veh": round(float(np.mean(stopped)), 3),
        "avg_speed_mps": round(float(np.mean(speed)), 4),
        "arrived_veh": int(arrived_total),
        "throughput_veh_h": round(arrived_total / duration * 3600, 2),
        "mean_reward": round(float(np.mean(rewards)), 5),
        "total_reward": round(float(np.sum(rewards)), 3),
        "n_agents": len(env.ts_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["2x2", "cologne3"], required=True)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-seconds", type=int, default=1800)
    parser.add_argument("--eval-seconds", type=int, default=1800)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-out", required=True)
    args = parser.parse_args()

    started = time.time()
    if args.n_envs > 1:
        fns = [partial(make_env, args.scenario, args.seed + i, args.train_seconds) for i in range(args.n_envs)]
        env = SubprocVecEnv([lambda fn=fn: Monitor(fn()) for fn in fns])
    else:
        env = DummyVecEnv([lambda: Monitor(make_env(args.scenario, args.seed, args.train_seconds))])
    env = VecMonitor(env)
    model = PPO(
        "MlpPolicy", env, verbose=1, seed=args.seed, device="cpu",
        n_steps=512, batch_size=256, learning_rate=3e-4,
        gamma=0.99, gae_lambda=0.95, ent_coef=0.01,
    )
    model.learn(total_timesteps=args.timesteps)
    model_path = Path(args.model_out); model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path); env.close()

    row = evaluate(model, args.scenario, args.seed, args.eval_seconds)
    row["train_timesteps"] = args.timesteps
    row["train_wall_s"] = round(time.time() - started, 1)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out, index=False)
    print(json.dumps(row, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
