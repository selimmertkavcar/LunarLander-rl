"""Evaluate the random agent and the heuristic controller on the same episodes used for the trained agents.

    python evaluate_baselines.py --seeds 0 1 2 3 4 --episodes 100 --out results/baselines.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lander.baselines import heuristic_policy, random_policy
from lander.common import evaluate


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", default="results/baselines.json")
    args = p.parse_args()

    results = {}
    for name in ("random", "heuristic"):
        per_seed = []
        for seed in args.seeds:
            policy = random_policy(seed) if name == "random" else heuristic_policy()
            res = evaluate(policy, args.episodes)
            res.pop("returns")
            per_seed.append(res)
        means = np.array([r["mean_return"] for r in per_seed])
        success = np.array([r["success_rate"] for r in per_seed])
        results[name] = {
            "per_seed": per_seed,
            "mean_return": float(means.mean()),
            "std_return_over_seeds": float(means.std()),
            "success_rate": float(success.mean()),
        }
        print(f"{name}: return {means.mean():.1f} +- {means.std():.1f} (over seeds), success {success.mean():.0%}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
