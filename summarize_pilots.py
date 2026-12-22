"""Table of the pilot runs (development iterations) in runs/pilots/, in the order they were run.

    python summarize_pilots.py --out results/pilots.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilots", type=Path, default=Path("runs/pilots"))
    p.add_argument("--out", type=Path, default=Path("results/pilots.md"))
    args = p.parse_args()

    lines = ["| # | Run | Method | Seed | Steps | Settings | Return (100 ep.) | Success (%) | Crash (%) | Best curve point |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, run in enumerate(sorted(d for d in args.pilots.iterdir() if (d / "final.json").exists()), 1):
        cfg = json.loads((run / "config.json").read_text())
        fin = json.loads((run / "final.json").read_text())
        hp = cfg["hyperparameters"]
        settings = []
        if "discretizer" in hp:
            settings.append(f"{hp['discretizer']['ranges'][0][2]} bins")
            if hp.get("exploration") == "function":
                settings.append(f"exploration function c={hp['explore_k']:g}")
        if cfg["method"] == "linear":
            settings.append(f"alpha={hp['alpha']:g}")
        settings += [s for s in cfg["set"] if not s.startswith(("exploration", "explore_k", "alpha"))]
        if cfg.get("ground_penalty"):
            settings.append(f"ground-engine penalty {cfg['ground_penalty']:g}, legs down >= {cfg['ground_legs']}")
        best = max(float(line.split(",")[1]) for line in (run / "eval.csv").read_text().splitlines()[1:])
        lines.append(f"| {i} | `{run.name}` | {cfg['method']} | {cfg['seed']} | {cfg['steps']:,} | {', '.join(settings) or '–'} | "
                     f"{fin['mean_return']:.1f} | {fin['success_rate'] * 100:.0f} | {fin['crash_rate'] * 100:.0f} | {best:.0f} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
