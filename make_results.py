"""Aggregate all runs into the results table and the learning-curve plots.

Expects runs/<name>/seed<k>/ folders written by train.py and results/baselines.json.

    python make_results.py --runs runs --groups dqn qlearning --out results
    python make_results.py --runs runs --groups qlearning qlearning_bins4 qlearning_bins8 --out results --tag bins
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABELS = {
    "dqn": "DQN",
    "qlearning": "Tabular Q-learning",
    "qlearning_bins4": "Q-learning, 4 bins",
    "qlearning_bins6": "Q-learning, 6 bins",
    "dqn_ground_any": "DQN, ground-engine penalty (any leg)",
    "dqn_ground_both": "DQN, ground-engine penalty (both legs)",
    "linear": "Linear Q-learning",
    "qlearning_explfunc": "Q-learning, exploration function",
    "qlearning_10M": "Q-learning, 10M steps",
}


def load_group(group_dir: Path) -> tuple[list[pd.DataFrame], list[dict]]:
    seeds = sorted(d for d in group_dir.iterdir() if (d / "final.json").exists())
    if not seeds:
        raise SystemExit(f"No finished runs in {group_dir}")
    curves = [pd.read_csv(d / "eval.csv") for d in seeds]
    finals = [json.loads((d / "final.json").read_text()) for d in seeds]
    return curves, finals


def steps_to_threshold(curve: pd.DataFrame, threshold: float = 200.0, window: int = 3) -> float:
    """First step at which the moving average (over `window` evaluations) of the greedy return reaches the threshold."""
    smoothed = curve["mean_return"].rolling(window, min_periods=window).mean()
    hit = curve["step"][smoothed >= threshold]
    return float(hit.iloc[0]) if len(hit) else float("nan")


def mean_std(values) -> str:
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.1f} ± {values.std():.1f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--groups", nargs="+", default=["dqn", "qlearning"])
    p.add_argument("--baselines", default="results/baselines.json")
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="main", help="suffix for the output files")
    p.add_argument("--smooth", type=int, default=3, help="moving-average window over evaluation points")
    p.add_argument("--labels", nargs="*", default=None, help="display names, one per group")
    p.add_argument("--zoom", type=int, default=None, help="add a second panel showing only the first N steps")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    if Path(args.baselines).exists():
        baselines = json.loads(Path(args.baselines).read_text())
        for name, label in (("random", "Random agent"), ("heuristic", "Heuristic controller")):
            b = baselines[name]
            succ = [s["success_rate"] * 100 for s in b["per_seed"]]
            rows.append({"Method": label, "Seeds": len(b["per_seed"]),
                         "Avg. return": mean_std([s["mean_return"] for s in b["per_seed"]]),
                         "Success rate (%)": mean_std(succ),
                         "Crash rate (%)": mean_std([s["crash_rate"] * 100 for s in b["per_seed"]]),
                         "Steps to reach 200": "–", "Train time (min)": "–"})

    n_panels = 2 if args.zoom else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 4), squeeze=False)
    axes = axes[0]
    for gi, group in enumerate(args.groups):
        curves, finals = load_group(Path(args.runs) / group)
        label = args.labels[gi] if args.labels else LABELS.get(group, group)
        n = min(len(c) for c in curves)
        steps = curves[0]["step"].to_numpy()[:n]
        matrix = np.stack([c["mean_return"].to_numpy()[:n] for c in curves])
        matrix = pd.DataFrame(matrix.T).rolling(args.smooth, min_periods=1).mean().to_numpy().T
        mean, std = matrix.mean(axis=0), matrix.std(axis=0)
        for ax in axes:
            ax.plot(steps, mean, label=f"{label} ({len(curves)} seeds)", color=f"C{gi}")
            ax.fill_between(steps, mean - std, mean + std, alpha=0.2, color=f"C{gi}")

        reach = [steps_to_threshold(c) for c in curves]
        reached = [r for r in reach if not np.isnan(r)]
        reached_k = [r / 1000 for r in reached]
        reach_text = f"{mean_std(reached_k)}k ({len(reached)}/{len(reach)} seeds)" if reached else "not reached"
        rows.append({"Method": label, "Seeds": len(finals),
                     "Avg. return": mean_std([f["mean_return"] for f in finals]),
                     "Success rate (%)": mean_std([f["success_rate"] * 100 for f in finals]),
                     "Crash rate (%)": mean_std([f["crash_rate"] * 100 for f in finals]),
                     "Steps to reach 200": reach_text,
                     "Train time (min)": mean_std([f["train_minutes"] for f in finals])})

    for i, ax in enumerate(axes):
        ax.axhline(200, color="grey", linestyle="--", linewidth=1, label="Solved (200)")
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Greedy evaluation return (10 episodes)")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        if i == 1:
            ax.set_xlim(0, args.zoom)
            ax.set_title(f"First {args.zoom // 1000}k steps")
        else:
            ax.set_title("Full training" if args.zoom else "Learning curves")
    fig.suptitle(f"Mean over seeds, ±1 std shaded, moving average over {args.smooth} evaluations", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"curves_{args.tag}.png", dpi=150)

    table = pd.DataFrame(rows)
    table.to_csv(out / f"table_{args.tag}.csv", index=False)
    (out / f"table_{args.tag}.md").write_text(table.to_markdown(index=False))
    print(table.to_markdown(index=False))


if __name__ == "__main__":
    main()
