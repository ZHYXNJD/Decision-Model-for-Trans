"""Train/evaluate a DQN baseline (1x1 scenarios). Appendix only."""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import pandas as pd
import sumo  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from train_ppo import evaluate, make_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["2way", "cologne1"], required=True)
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
    model = DQN(
        "MlpPolicy", env, verbose=1, seed=args.seed, device="cpu",
        learning_rate=1e-4, buffer_size=100_000, learning_starts=5_000,
        batch_size=64, gamma=0.99, train_freq=4, gradient_steps=1,
        target_update_interval=1_000, exploration_fraction=0.1,
        exploration_final_eps=0.02, policy_kwargs=dict(net_arch=[128, 128]),
    )
    model.learn(total_timesteps=args.timesteps)
    model_path = Path(args.model_out); model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path); env.close()

    row = evaluate(model, args.scenario, args.seed, args.eval_seconds)
    row["policy"] = "dqn"
    row["train_timesteps"] = args.timesteps
    row["train_wall_s"] = round(time.time() - started, 1)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out, index=False)
    print(json.dumps(row, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
