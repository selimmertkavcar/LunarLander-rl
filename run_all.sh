#!/usr/bin/env bash
# Reproduce every result in the README. Runs up to $JOBS trainings in parallel (default: number of CPU cores).
set -euo pipefail
JOBS=${JOBS:-$(nproc)}
SEEDS="0 1 2 3 4"
DQN_STEPS=500000
Q_STEPS=5000000

python evaluate_baselines.py --seeds $SEEDS --episodes 100 --out results/baselines.json

{
  for s in $SEEDS; do
    echo "python train.py --method dqn --seed $s --steps $DQN_STEPS --out runs/dqn/seed$s"
    echo "python train.py --method qlearning --seed $s --steps $Q_STEPS --out runs/qlearning/seed$s"
    # Design-choice experiment: resolution of the discretisation (default is 5 bins per variable)
    echo "python train.py --method qlearning --seed $s --steps $Q_STEPS --bins 4 --out runs/qlearning_bins4/seed$s"
    echo "python train.py --method qlearning --seed $s --steps $Q_STEPS --bins 6 --out runs/qlearning_bins6/seed$s"
  done
} | xargs -P "$JOBS" -I{} sh -c "{} > /dev/null"

python make_results.py --groups dqn qlearning --out results --tag main --zoom 500000
python make_results.py --groups qlearning_bins4 qlearning qlearning_bins6 --out results --tag bins \
  --labels "Q-learning, 4 bins" "Q-learning, 5 bins (default)" "Q-learning, 6 bins"

python analyze_failures.py --group dqn --method dqn --out results/failures_dqn.md
python analyze_failures.py --group qlearning --method qlearning --out results/failures_qlearning.md

python record_videos.py --run runs/dqn/seed0 --method dqn --failure --out videos/dqn
python record_videos.py --run runs/qlearning/seed0 --method qlearning --failure --out videos/qlearning
python record_videos.py --baseline random --out videos/baselines
python record_videos.py --baseline heuristic --out videos/baselines

# One-episode GIFs that play inline in the README
python record_videos.py --run runs/dqn/seed0 --method dqn --failure --episodes 1 --gif --out videos/gif/dqn
python record_videos.py --run runs/qlearning/seed0 --method qlearning --failure --episodes 1 --gif --out videos/gif/qlearning
python record_videos.py --baseline random --episodes 1 --gif --out videos/gif/baselines
python record_videos.py --baseline heuristic --episodes 1 --gif --out videos/gif/baselines
