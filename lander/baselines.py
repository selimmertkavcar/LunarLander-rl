"""Reference policies: a uniformly random agent and Gymnasium's hand-written heuristic controller."""

from __future__ import annotations

import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic

from .common import Policy, make_env


def random_policy(seed: int) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(4))


def heuristic_policy() -> Policy:
    env = make_env()  # only used by `heuristic` to check whether the env is continuous
    return lambda obs: int(heuristic(env, obs))
