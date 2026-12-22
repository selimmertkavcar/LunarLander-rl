"""How the final DQN agents behave on the ground during the 100 evaluation episodes (original reward).

Counts the episodes that end at the time limit and the steps in which an engine fires while a leg touches the ground.

    python analyze_ground.py --groups dqn dqn_ground_any dqn_ground_both --out results/ground_engine.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lander.common import EVAL_SEED_OFFSET, make_env
from record_videos import load_policy


def play(env, policy, seed: int) -> tuple[int, int, int, int]:
    """Returns (length, steps with one leg down, steps with two legs down, steps with a leg down and an engine firing)."""
    obs, _ = env.reset(seed=seed)
    length = one = two = firing = 0
    done = False
    while not done:
        action = policy(obs)
        legs = int(obs[6] > 0.5) + int(obs[7] > 0.5)
        one += legs == 1
        two += legs == 2
        firing += legs > 0 and action != 0
        obs, _, terminated, truncated, _ = env.step(action)
        length += 1
        done = terminated or truncated
    return length, one, two, firing


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--groups", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    lines = ["| Group | Seed | Time-limit episodes | of these mostly on two legs | of these mostly on one leg "
             "| Engine steps on the ground per episode |", "|---|---|---|---|---|---|"]
    env = make_env()
    for group in args.groups:
        for run in sorted((args.runs / group).iterdir()):
            ckpt = max((run / "checkpoints").iterdir(), key=lambda f: int(f.stem.split("_")[1]))
            policy = load_policy("dqn", run, ckpt)
            eps = [play(env, policy, EVAL_SEED_OFFSET + i) for i in range(args.episodes)]
            late = [e for e in eps if e[0] >= 1000]
            two = sum(e[2] > e[1] for e in late)
            one = sum(e[1] >= e[2] for e in late)
            lines.append(f"| {group} | {run.name} | {len(late)} | {two} | {one} | {np.mean([e[3] for e in eps]):.1f} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
