"""Test saved agents without training: play the greedy policy on the 100 evaluation episodes of the report.

    python evaluate_agent.py --run runs/dqn/seed0
    python evaluate_agent.py --run runs/dqn/seed* --episodes 100
    python evaluate_agent.py --run runs/dqn/seed0 --step 50000      # an earlier checkpoint
    python evaluate_agent.py --run runs/dqn/seed* --seed-base 2000000  # 100 other episodes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lander.common import EVAL_SEED_OFFSET, evaluate
from record_videos import load_policy


def find_checkpoint(run: Path, step: int | None) -> Path:
    """The checkpoint saved at `step`, or the last one if no step is given."""
    ckpts = {int(f.stem.split("_")[1]): f for f in (run / "checkpoints").glob("step_*")}
    if not ckpts:
        raise SystemExit(f"No checkpoints in {run}/checkpoints. Train this agent first with train.py.")
    if step is None:
        step = max(ckpts)
    if step not in ckpts:
        raise SystemExit(f"No checkpoint at step {step} in {run}. Available: {sorted(ckpts)}")
    return ckpts[step]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, nargs="+", required=True, help="one or more run folders from train.py")
    p.add_argument("--step", type=int, default=None, help="checkpoint to test (default: the final one)")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-base", type=int, default=EVAL_SEED_OFFSET, help="environment seed of the first episode")
    args = p.parse_args()

    means, methods = [], set()
    for run in args.run:
        method = json.loads((run / "config.json").read_text())["method"]
        ckpt = find_checkpoint(run, args.step)
        res = evaluate(load_policy(method, run, ckpt), args.episodes, seed_base=args.seed_base)
        methods.add(method)
        means.append(res["mean_return"])
        print(f"{run} ({method}, {ckpt.stem}): return {res['mean_return']:.1f}, "
              f"success {res['success_rate']:.0%}, crash {res['crash_rate']:.0%} "
              f"({args.episodes} episodes)", flush=True)
    if len(means) > 1 and len(methods) == 1:
        print(f"Mean over {len(means)} runs: return {np.mean(means):.1f} ± {np.std(means):.1f}")


if __name__ == "__main__":
    main()
