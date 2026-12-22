"""Shared helpers: environment creation, seeding, epsilon schedule and evaluation."""

from __future__ import annotations

import random
from typing import Callable

import gymnasium as gym
import numpy as np

ENV_ID = "LunarLander-v3"
SUCCESS_RETURN = 200.0  # an episode with return >= 200 counts as a successful landing
EVAL_SEED_OFFSET = 1_000_000  # evaluation episodes use seeds that training never sees

Policy = Callable[[np.ndarray], int]


def make_env(render_mode: str | None = None) -> gym.Env:
    """Discrete-action LunarLander with the original reward and the default 1000-step limit."""
    return gym.make(ENV_ID, render_mode=render_mode)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def linear_epsilon(step: int, total_steps: int, eps_start: float, eps_end: float, fraction: float) -> float:
    """epsilon_t = max(eps_end, eps_start - (eps_start - eps_end) * t / (fraction * T))."""
    decay_steps = max(1, int(fraction * total_steps))
    progress = min(1.0, step / decay_steps)
    return eps_start + progress * (eps_end - eps_start)


def ground_engine_penalty(obs: np.ndarray, action: int, penalty: float, min_legs: int) -> float:
    """Training-only reward term: -penalty if any engine fires while at least `min_legs` legs touch the ground."""
    legs_down = int(obs[6] > 0.5) + int(obs[7] > 0.5)
    return -penalty if action != 0 and legs_down >= min_legs else 0.0


def run_episode(env: gym.Env, policy: Policy, seed: int | None = None) -> tuple[float, int, bool]:
    """Play one episode. Returns (return, length, crashed)."""
    obs, _ = env.reset(seed=seed)
    total, length, done = 0.0, 0, False
    terminated = False
    while not done:
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        total += float(reward)
        length += 1
        done = terminated or truncated
    # The environment gives exactly -100 on the final step when the lander crashes or flies off screen.
    crashed = bool(terminated and reward == -100)
    return total, length, crashed


def evaluate(policy: Policy, n_episodes: int, seed_base: int = EVAL_SEED_OFFSET) -> dict:
    """Run `n_episodes` episodes with fixed seeds and summarise them."""
    env = make_env()
    returns, lengths, crashes = [], [], []
    for i in range(n_episodes):
        ret, length, crashed = run_episode(env, policy, seed=seed_base + i)
        returns.append(ret)
        lengths.append(length)
        crashes.append(crashed)
    env.close()
    returns_arr = np.asarray(returns)
    return {
        "mean_return": float(returns_arr.mean()),
        "std_return": float(returns_arr.std()),
        "success_rate": float((returns_arr >= SUCCESS_RETURN).mean()),
        "crash_rate": float(np.mean(crashes)),
        "mean_length": float(np.mean(lengths)),
        "returns": returns_arr.tolist(),
    }
