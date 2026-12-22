"""Train one agent (Q-learning or DQN) with one seed on LunarLander-v3.

Example:
    python train.py --method dqn --seed 0 --steps 500000 --out runs/dqn/seed0
    python train.py --method qlearning --seed 0 --steps 5000000 --out runs/qlearning/seed0
    python train.py --method linear --seed 0 --steps 2000000 --out runs/linear/seed0

Outputs in --out:
    config.json          all settings of the run
    train_episodes.csv   return and length of every training episode
    eval.csv             greedy evaluation (no exploration) every --eval-every steps
    checkpoints/         weights or Q-table at 10%, 50% and 100% of training (for the videos)
    final.json           greedy evaluation of the final agent on 100 fixed-seed episodes
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, fields
from pathlib import Path

from lander.common import evaluate, ground_engine_penalty, linear_epsilon, make_env, set_global_seed
from lander.dqn import DQNAgent, DQNConfig
from lander.linear import LinearQAgent, LinearQConfig
from lander.qlearning import DiscretizerConfig, QLearningAgent, QLearningConfig

CHECKPOINT_FRACTIONS = (0.1, 0.5, 1.0)


def parse_overrides(pairs: list[str], cfg) -> None:
    """Apply `key=value` overrides to a dataclass config, casting to the field's type."""
    types = {f.name: type(getattr(cfg, f.name)) for f in fields(cfg)}
    for pair in pairs:
        key, value = pair.split("=", 1)
        if key not in types:
            raise SystemExit(f"Unknown setting '{key}'. Known: {sorted(types)}")
        setattr(cfg, key, types[key](value))


def build_agent(args, obs_dim: int, n_actions: int):
    if args.method == "dqn":
        cfg = DQNConfig()
        parse_overrides(args.set, cfg)
        return DQNAgent(cfg, obs_dim, n_actions, args.seed), cfg
    if args.method == "linear":
        cfg = LinearQConfig()
        parse_overrides(args.set, cfg)
        return LinearQAgent(cfg, n_actions, args.seed), cfg
    cfg = QLearningConfig()
    parse_overrides(args.set, cfg)
    if args.bins is not None:
        cfg.discretizer = DiscretizerConfig(ranges=[(lo, hi, args.bins) for lo, hi, _ in cfg.discretizer.ranges])
    return QLearningAgent(cfg, n_actions, args.seed), cfg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["dqn", "qlearning", "linear"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, required=True, help="total environment steps")
    p.add_argument("--out", required=True)
    p.add_argument("--eval-every", type=int, default=None, help="default: steps / 50")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--final-episodes", type=int, default=100)
    p.add_argument("--bins", type=int, default=None, help="qlearning only: bins per continuous variable")
    p.add_argument("--ground-penalty", type=float, default=0.0,
                   help="extra training penalty per step for firing an engine on the ground (evaluation is unchanged)")
    p.add_argument("--ground-legs", type=int, choices=[1, 2], default=1,
                   help="how many legs must touch the ground for --ground-penalty to apply")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override a hyperparameter")
    args = p.parse_args()

    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)
    if args.method == "dqn":
        import torch

        torch.set_num_threads(1)  # a small MLP trains faster on one thread; also lets seeds run in parallel

    env = make_env()
    env.action_space.seed(args.seed)
    agent, cfg = build_agent(args, env.observation_space.shape[0], env.action_space.n)
    eval_every = args.eval_every or max(1, args.steps // 50)
    ckpt_steps = {int(f * args.steps): f for f in CHECKPOINT_FRACTIONS}
    ext = "pt" if args.method == "dqn" else "npy"

    (out / "config.json").write_text(json.dumps({**vars(args), "hyperparameters": asdict(cfg)}, indent=2))
    ep_file = open(out / "train_episodes.csv", "w", newline="")
    ev_file = open(out / "eval.csv", "w", newline="")
    ep_log, ev_log = csv.writer(ep_file), csv.writer(ev_file)
    ep_log.writerow(["step", "episode", "return", "length", "epsilon"])
    ev_log.writerow(["step", "mean_return", "std_return", "success_rate"])

    def log_eval(step: int) -> None:
        res = evaluate(agent.greedy, args.eval_episodes)
        ev_log.writerow([step, f"{res['mean_return']:.2f}", f"{res['std_return']:.2f}", res["success_rate"]])
        ev_file.flush()

    start = time.time()
    obs, _ = env.reset(seed=args.seed)
    episode, ep_return, ep_len = 0, 0.0, 0
    log_eval(0)
    for step in range(1, args.steps + 1):
        eps = linear_epsilon(step, args.steps, cfg.eps_start, cfg.eps_end, cfg.eps_fraction)
        if args.method == "dqn" and step <= cfg.learning_starts:
            eps = 1.0  # fill the replay buffer with random actions first
        action = agent.act(obs, eps)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # The agent learns from r_train; the logged and evaluated returns always use the original reward.
        r_train = reward + ground_engine_penalty(obs, action, args.ground_penalty, args.ground_legs)
        # Only `terminated` ends bootstrapping; a time-limit truncation is not a true terminal state.
        if args.method == "dqn":
            agent.buffer.add(obs, action, r_train, next_obs, terminated)
            if step > cfg.learning_starts and step % cfg.train_freq == 0:
                agent.learn()
            if step % cfg.target_update == 0:
                agent.sync_target()
        else:
            agent.update(obs, action, r_train, next_obs, terminated)

        obs = next_obs
        ep_return += float(reward)
        ep_len += 1
        if terminated or truncated:
            ep_log.writerow([step, episode, f"{ep_return:.2f}", ep_len, f"{eps:.4f}"])
            episode += 1
            ep_return, ep_len = 0.0, 0
            obs, _ = env.reset()

        if step % eval_every == 0:
            log_eval(step)
            ep_file.flush()
            elapsed = time.time() - start
            print(f"[{args.method} seed {args.seed}] step {step}/{args.steps} "
                  f"episodes {episode} eps {eps:.3f} {elapsed / 60:.1f} min", flush=True)
        if step in ckpt_steps:
            agent.save(str(out / "checkpoints" / f"step_{step}.{ext}"))

    ep_file.close()
    ev_file.close()
    env.close()

    final = evaluate(agent.greedy, args.final_episodes)
    final.update(train_minutes=(time.time() - start) / 60, train_episodes=episode)
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(f"Final: mean return {final['mean_return']:.1f} +- {final['std_return']:.1f}, "
          f"success {final['success_rate']:.0%}, {final['train_minutes']:.1f} min")


if __name__ == "__main__":
    main()
