"""Deep Q-Network (Mnih et al., 2015) with experience replay and a target network, in plain PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DQNConfig:
    lr: float = 6.3e-4
    gamma: float = 0.99
    hidden: int = 256
    buffer_size: int = 100_000
    batch_size: int = 128
    learning_starts: int = 10_000  # random-ish steps collected before the first update
    train_freq: int = 4  # one gradient step every `train_freq` environment steps
    target_update: int = 1_000  # copy online weights to the target network every N steps
    max_grad_norm: float = 10.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.12


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-size ring buffer of transitions, sampled uniformly."""

    def __init__(self, size: int, obs_dim: int, rng: np.random.Generator):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.terminated = np.zeros(size, dtype=np.float32)
        self.size, self.pos, self.full, self.rng = size, 0, False, rng

    def add(self, obs, action, reward, next_obs, terminated: bool) -> None:
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, float(terminated)
        self.pos = (self.pos + 1) % self.size
        self.full = self.full or self.pos == 0

    def __len__(self) -> int:
        return self.size if self.full else self.pos

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, len(self), size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]),
            torch.from_numpy(self.rewards[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.terminated[idx]),
        )


class DQNAgent:
    def __init__(self, cfg: DQNConfig, obs_dim: int, n_actions: int, seed: int):
        self.cfg = cfg
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
        self.online = QNetwork(obs_dim, n_actions, cfg.hidden)
        self.target = QNetwork(obs_dim, n_actions, cfg.hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, obs_dim, self.rng)

    def act(self, obs: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(obs)

    @torch.no_grad()
    def greedy(self, obs: np.ndarray) -> int:
        return int(self.online(torch.as_tensor(obs, dtype=torch.float32)).argmax())

    def learn(self) -> float:
        """One gradient step on the Huber loss between Q(s,a) and y = r + gamma * (1 - done) * max_a' Q_target(s',a')."""
        obs, actions, rewards, next_obs, terminated = self.buffer.sample(self.cfg.batch_size)
        with torch.no_grad():
            next_q = self.target(next_obs).max(dim=1).values
            y = rewards + self.cfg.gamma * (1.0 - terminated) * next_q
        q = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        return float(loss.detach())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path: str) -> None:
        torch.save(self.online.state_dict(), path)

    def load(self, path: str) -> None:
        self.online.load_state_dict(torch.load(path, map_location="cpu"))
        self.sync_target()
