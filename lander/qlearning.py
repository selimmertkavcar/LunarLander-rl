"""Tabular Q-learning on a discretised LunarLander state."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DiscretizerConfig:
    # (low, high, number of bins) for x, y, vx, vy, angle, angular velocity.
    # Values outside [low, high] fall into the first or last bin.
    ranges: list[tuple[float, float, int]] = field(
        default_factory=lambda: [
            (-1.0, 1.0, 5),   # x
            (0.0, 1.4, 5),    # y
            (-1.0, 1.0, 5),   # vx
            (-1.5, 0.5, 5),   # vy
            (-0.6, 0.6, 5),   # angle
            (-0.8, 0.8, 5),   # angular velocity
        ]
    )


class Discretizer:
    """phi: R^8 -> {0, ..., K-1}. Six continuous variables are binned, the two leg contacts are kept as bits."""

    def __init__(self, cfg: DiscretizerConfig):
        self.edges = [np.linspace(lo, hi, n + 1)[1:-1] for lo, hi, n in cfg.ranges]
        self.bins = [n for _, _, n in cfg.ranges] + [2, 2]
        self.n_states = int(np.prod(self.bins))
        self._multipliers = np.cumprod([1] + self.bins[:-1])

    def __call__(self, obs: np.ndarray) -> int:
        idx = [int(np.digitize(obs[i], e)) for i, e in enumerate(self.edges)]
        idx += [int(obs[6] > 0.5), int(obs[7] > 0.5)]
        return int(np.dot(idx, self._multipliers))


@dataclass
class QLearningConfig:
    alpha: float = 0.1
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.5  # epsilon reaches eps_end after this fraction of the training steps
    # "egreedy": epsilon-greedy. "function": exploration function f(u, n) = u + k / (n + 1) (lecture 9),
    # used both to choose actions and inside the update target; epsilon is then ignored.
    exploration: str = "egreedy"
    explore_k: float = 50.0
    discretizer: DiscretizerConfig = field(default_factory=DiscretizerConfig)


class QLearningAgent:
    def __init__(self, cfg: QLearningConfig, n_actions: int, seed: int):
        self.cfg = cfg
        self.n_actions = n_actions
        self.phi = Discretizer(cfg.discretizer)
        self.q = np.zeros((self.phi.n_states, n_actions), dtype=np.float32)
        self.n = np.zeros((self.phi.n_states, n_actions), dtype=np.int64)  # visit counts N(s, a)
        self.rng = np.random.default_rng(seed)
        if cfg.exploration not in ("egreedy", "function"):
            raise ValueError(f"unknown exploration '{cfg.exploration}'")

    def optimistic(self, s: int) -> np.ndarray:
        """f(Q(s,a), N(s,a)) = Q(s,a) + k / (N(s,a) + 1): rarely tried actions look better than they are."""
        return self.q[s] + self.cfg.explore_k / (self.n[s] + 1)

    def act(self, obs: np.ndarray, epsilon: float) -> int:
        if self.cfg.exploration == "function":
            f = self.optimistic(self.phi(obs))
            return int(self.rng.choice(np.flatnonzero(f == f.max())))
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(obs)

    def greedy(self, obs: np.ndarray) -> int:
        q = self.q[self.phi(obs)]
        best = np.flatnonzero(q == q.max())  # break ties randomly so unvisited states are not biased
        return int(self.rng.choice(best))

    def update(self, obs, action, reward, next_obs, terminated: bool) -> None:
        """Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]; no bootstrap if s' is terminal.

        With the exploration function the target uses max_a' f(Q(s',a'), N(s',a')) instead of max_a' Q(s',a').
        """
        s, s_next = self.phi(obs), self.phi(next_obs)
        self.n[s, action] += 1
        if terminated:
            target = reward
        elif self.cfg.exploration == "function":
            target = reward + self.cfg.gamma * self.optimistic(s_next).max()
        else:
            target = reward + self.cfg.gamma * self.q[s_next].max()
        self.q[s, action] += self.cfg.alpha * (target - self.q[s, action])

    def save(self, path: str) -> None:
        np.save(path, self.q)

    def load(self, path: str) -> None:
        self.q = np.load(path)
