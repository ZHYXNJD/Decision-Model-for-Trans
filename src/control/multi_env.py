"""Centralized multi-intersection SUMO-RL environment for PPO.

One policy observes all intersections (flattened) and outputs one phase per
intersection (MultiDiscrete).  This is a centralized multi-agent PPO baseline,
not parameter sharing; it is the simplest reproducible multi-intersection RL
baseline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import sumo  # noqa: F401
import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sumo_rl import SumoEnvironment

from scenarios import SCENARIOS


class CentralizedSumoEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenario: str, seed: int, seconds: int):
        super().__init__()
        spec = SCENARIOS[scenario]
        self.scenario = scenario
        self.seconds = seconds
        self.begin_time = int(spec["begin"])
        self.env = SumoEnvironment(
            net_file=spec["net"],
            route_file=spec["route"],
            num_seconds=seconds,
            begin_time=spec["begin"],
            single_agent=False,
            sumo_seed=seed,
            use_gui=False,
            fixed_ts=False,
            sumo_warnings=False,
            additional_sumo_cmd="--no-step-log",
        )
        reset = self.env.reset()
        obs = reset[0] if isinstance(reset, tuple) else reset
        self.ts_ids = list(self.env.ts_ids)
        self._obs_dims = [int(np.prod(np.asarray(obs[ts]).shape)) for ts in self.ts_ids]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(sum(self._obs_dims),), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete(
            [int(self.env.traffic_signals[ts].action_space.n) for ts in self.ts_ids]
        )

    def _flatten(self, obs) -> np.ndarray:
        parts = [np.asarray(obs[ts], dtype=np.float32).reshape(-1) for ts in self.ts_ids]
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        reset = self.env.reset()
        obs, info = reset if isinstance(reset, tuple) else (reset, {})
        return self._flatten(obs), info

    def step(self, action):
        actions = {ts: int(a) for ts, a in zip(self.ts_ids, action)}
        obs, rewards, dones, info = self.env.step(actions)
        terminated = bool(dones.get("__all__", False))
        truncated = bool(self.env.sim_step - self.begin_time >= self.seconds)
        reward = float(np.mean(list(rewards.values())))
        return self._flatten(obs), reward, terminated, truncated, info

    def close(self):
        self.env.close()
