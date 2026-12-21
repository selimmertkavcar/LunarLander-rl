"""Classify the unsuccessful final-evaluation episodes (return < 200) of every seed as crash or time-limit.

    python analyze_failures.py --group dqn --method dqn --out results/failures_dqn.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lander.common import EVAL_SEED_OFFSET, SUCCESS_RETURN, make_env, run_episode
from record_videos import load_policy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--group", required=True)
    p.add_argument("--method", choices=["dqn", "qlearning", "linear"], required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    lines = ["| Seed | Unsuccessful | Crash | Time limit (1000 steps) | Other |", "|---|---|---|---|---|"]
    env = make_env()
    for run in sorted((args.runs / args.group).iterdir()):
        ckpt = max((run / "checkpoints").iterdir(), key=lambda f: int(f.stem.split("_")[1]))
        policy = load_policy(args.method, run, ckpt)
        crash = timeout = other = 0
        for i in range(args.episodes):
            ret, length, crashed = run_episode(env, policy, seed=EVAL_SEED_OFFSET + i)
            if ret >= SUCCESS_RETURN:
                continue
            if crashed:
                crash += 1
            elif length >= 1000:
                timeout += 1
            else:
                other += 1
        lines.append(f"| {run.name} | {crash + timeout + other} | {crash} | {timeout} | {other} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
