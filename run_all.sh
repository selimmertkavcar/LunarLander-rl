#!/usr/bin/env bash
# Reproduce every result in the README. Runs up to $JOBS trainings in parallel (default: number of CPU cores).
set -euo pipefail
JOBS=${JOBS:-$(nproc)}
SEEDS="0 1 2 3 4"
DQN_STEPS=500000
Q_STEPS=5000000
LIN_STEPS=2000000

python evaluate_baselines.py --seeds $SEEDS --episodes 100 --out results/baselines.json

{
  for s in $SEEDS; do
    echo "python train.py --method dqn --seed $s --steps $DQN_STEPS --out runs/dqn/seed$s"
    echo "python train.py --method qlearning --seed $s --steps $Q_STEPS --out runs/qlearning/seed$s"
    # Design-choice experiment: resolution of the discretisation (default is 5 bins per variable)
    echo "python train.py --method qlearning --seed $s --steps $Q_STEPS --bins 4 --out runs/qlearning_bins4/seed$s"
    echo "python train.py --method qlearning --seed $s --steps $Q_STEPS --bins 6 --out runs/qlearning_bins6/seed$s"
    # Third method: linear approximate Q-learning on degree-2 polynomial features
    echo "python train.py --method linear --seed $s --steps $LIN_STEPS --out runs/linear/seed$s"
    # Exploration function f(u, n) = u + k / (n + 1) instead of epsilon-greedy
    echo "python train.py --method qlearning --seed $s --steps $Q_STEPS --set exploration=function explore_k=10 --out runs/qlearning_explfunc/seed$s"
    # Twice the training budget, same epsilon schedule (epsilon reaches 0.05 after 2.5M steps in both)
    echo "python train.py --method qlearning --seed $s --steps $((2 * Q_STEPS)) --set eps_fraction=0.25 --out runs/qlearning_10M/seed$s"
    # Reward experiment: penalty of 1 per step for firing an engine on the ground (any leg / both legs down)
    echo "python train.py --method dqn --seed $s --steps $DQN_STEPS --ground-penalty 1.0 --ground-legs 1 --out runs/dqn_ground_any/seed$s"
    echo "python train.py --method dqn --seed $s --steps $DQN_STEPS --ground-penalty 1.0 --ground-legs 2 --out runs/dqn_ground_both/seed$s"
  done
} | xargs -P "$JOBS" -I{} sh -c "{} > /dev/null"

python make_results.py --groups dqn qlearning linear --out results --tag main --zoom 500000
python make_results.py --groups qlearning_bins4 qlearning qlearning_bins6 --out results --tag bins \
  --labels "Q-learning, 4 bins" "Q-learning, 5 bins (default)" "Q-learning, 6 bins"
python make_results.py --groups qlearning qlearning_explfunc --out results --tag exploration \
  --labels "Q-learning, ε-greedy (default)" "Q-learning, exploration function (c = 10)"
python make_results.py --groups qlearning qlearning_10M --out results --tag budget \
  --labels "Q-learning, 5M steps (default)" "Q-learning, 10M steps"
python make_results.py --groups dqn dqn_ground_any dqn_ground_both --out results --tag reward \
  --labels "DQN, original reward (default)" "DQN, penalty with any leg down" "DQN, penalty with both legs down"
# The pilot runs (development iterations) are not re-run here; they are kept in runs/pilots/
if [ -d runs/pilots ]; then python summarize_pilots.py --out results/pilots.md; fi

python analyze_failures.py --group dqn --method dqn --out results/failures_dqn.md
python analyze_failures.py --group dqn_ground_any --method dqn --out results/failures_dqn_ground_any.md
python analyze_failures.py --group dqn_ground_both --method dqn --out results/failures_dqn_ground_both.md
python analyze_ground.py --groups dqn dqn_ground_any dqn_ground_both --out results/ground_engine.md
python analyze_failures.py --group qlearning --method qlearning --out results/failures_qlearning.md
python analyze_failures.py --group linear --method linear --out results/failures_linear.md

python record_videos.py --run runs/dqn/seed0 --method dqn --failure --out videos/dqn
python record_videos.py --run runs/qlearning/seed0 --method qlearning --failure --out videos/qlearning
python record_videos.py --run runs/linear/seed0 --method linear --out videos/linear
python record_videos.py --baseline random --out videos/baselines
python record_videos.py --baseline heuristic --out videos/baselines

# One-episode GIFs that play inline in the README
python record_videos.py --run runs/dqn/seed0 --method dqn --failure --episodes 1 --gif --out videos/gif/dqn
python record_videos.py --run runs/qlearning/seed0 --method qlearning --failure --episodes 1 --gif --out videos/gif/qlearning
python record_videos.py --run runs/linear/seed0 --method linear --episodes 1 --gif --out videos/gif/linear
python record_videos.py --baseline random --episodes 1 --gif --out videos/gif/baselines
python record_videos.py --baseline heuristic --episodes 1 --gif --out videos/gif/baselines

# Reward experiment: the same evaluation episode (seed 1000001) with the original reward and with the penalty
python record_videos.py --run runs/dqn/seed0 --method dqn --stages final --seed 1000001 --episodes 1 --gif --out videos/gif/reward/original
python record_videos.py --run runs/dqn_ground_any/seed0 --method dqn --stages final --seed 1000001 --episodes 1 --gif --out videos/gif/reward/penalty
