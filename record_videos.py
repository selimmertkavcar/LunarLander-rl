"""Record short MP4 clips of an agent from its saved checkpoints (early, middle and final stage of training).

    python record_videos.py --run runs/dqn/seed0 --method dqn --out videos/dqn
    python record_videos.py --baseline random --out videos/random
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import imageio.v3 as iio

from lander.baselines import heuristic_policy, random_policy
from lander.common import EVAL_SEED_OFFSET, make_env, run_episode

STAGES = ("early", "middle", "final")


def load_policy(method: str, run: Path, ckpt: Path):
    hp = json.loads((run / "config.json").read_text())["hyperparameters"]
    if method == "dqn":
        from lander.dqn import DQNAgent, DQNConfig

        agent = DQNAgent(DQNConfig(**hp), 8, 4, seed=0)
    elif method == "linear":
        from lander.linear import LinearQAgent, LinearQConfig

        agent = LinearQAgent(LinearQConfig(**hp), 4, seed=0)
    else:
        from lander.qlearning import DiscretizerConfig, QLearningAgent, QLearningConfig

        disc = DiscretizerConfig(ranges=[tuple(r) for r in hp.pop("discretizer")["ranges"]])
        agent = QLearningAgent(QLearningConfig(**hp, discretizer=disc), 4, seed=0)
    agent.load(str(ckpt))
    return agent.greedy


def record(policy, path: Path, episodes: int, seed: int, fps: int = 50) -> list[float]:
    env = make_env(render_mode="rgb_array")
    frames, returns = [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        frames.append(env.render())
        while not done:
            obs, r, terminated, truncated, _ = env.step(policy(obs))
            total += float(r)
            done = terminated or truncated
            frames.append(env.render())
        returns.append(total)
    env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gif":
        # GIFs play inline in a GitHub README: half resolution, every second frame, real-time speed
        frames = [f[::2, ::2] for f in frames[::2]]
        iio.imwrite(path, frames, duration=2000 / fps, loop=0)  # duration in milliseconds
    else:
        imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    return returns


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, help="run folder from train.py")
    p.add_argument("--method", choices=["dqn", "qlearning", "linear"])
    p.add_argument("--baseline", choices=["random", "heuristic"])
    p.add_argument("--episodes", type=int, default=3, help="episodes per clip")
    p.add_argument("--seed", type=int, default=EVAL_SEED_OFFSET)
    p.add_argument("--failure", action="store_true",
                   help="also record the first evaluation episode in which the final agent crashes")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES), help="which checkpoints to record")
    p.add_argument("--gif", action="store_true", help="write GIFs instead of MP4s")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ext = "gif" if args.gif else "mp4"

    if args.baseline:
        policy = random_policy(0) if args.baseline == "random" else heuristic_policy()
        rets = record(policy, args.out / f"{args.baseline}.{ext}", args.episodes, args.seed)
        print(args.baseline, [round(r) for r in rets])
        return

    ckpts = sorted((args.run / "checkpoints").iterdir(), key=lambda f: int(f.stem.split("_")[1]))
    for stage, ckpt in zip(STAGES, ckpts):
        if stage not in args.stages:
            continue
        rets = record(load_policy(args.method, args.run, ckpt), args.out / f"{stage}_{ckpt.stem}.{ext}",
                      args.episodes, args.seed)
        print(stage, ckpt.name, [round(r) for r in rets])

    if args.failure:
        policy = load_policy(args.method, args.run, ckpts[-1])
        env = make_env()
        for i in range(100):
            ret, _, crashed = run_episode(env, policy, seed=args.seed + i)
            if crashed:
                rets = record(policy, args.out / f"failure_eval_episode_{i}.{ext}", 1, args.seed + i)
                print("failure", f"evaluation episode {i}", [round(r) for r in rets])
                break
        else:
            print("no crash in 100 evaluation episodes")


if __name__ == "__main__":
    main()
