"""Approximate Q-learning with a linear function of hand-designed features (lecture 9).

Q_w(s, a) = w_a . f(s), where f(s) contains a bias, the 8 state variables and all their pairwise
products (degree-2 polynomial, 45 features). Each action has its own weight vector w_a.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_STATE = 8
_IU = np.triu_indices(N_STATE)  # pairs (i, j) with i <= j: squares and cross products


def features(obs: np.ndarray) -> np.ndarray:
    s = np.asarray(obs, dtype=np.float64)
    return np.concatenate(([1.0], s, np.outer(s, s)[_IU]))


N_FEATURES = 1 + N_STATE + len(_IU[0])  # 45


@dataclass
class LinearQConfig:
    alpha: float = 1e-3
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.5
    td_clip: float = 0.0  # 0 = no clipping of the TD error


class LinearQAgent:
    def __init__(self, cfg: LinearQConfig, n_actions: int, seed: int):
        self.cfg = cfg
        self.n_actions = n_actions
        self.w = np.zeros((n_actions, N_FEATURES))
        self.rng = np.random.default_rng(seed)

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.w @ features(obs)

    def act(self, obs: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(obs)

    def greedy(self, obs: np.ndarray) -> int:
        q = self.q_values(obs)
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def update(self, obs, action, reward, next_obs, terminated: bool) -> None:
        """w_a <- w_a + alpha * [r + gamma * max_a' Q_w(s',a') - Q_w(s,a)] * f(s)."""
        f = features(obs)
        target = reward if terminated else reward + self.cfg.gamma * self.q_values(next_obs).max()
        delta = target - self.w[action] @ f
        if self.cfg.td_clip > 0:
            delta = float(np.clip(delta, -self.cfg.td_clip, self.cfg.td_clip))
        self.w[action] += self.cfg.alpha * delta * f

    def save(self, path: str) -> None:
        np.save(path, self.w)

    def load(self, path: str) -> None:
        self.w = np.load(path)
