# Landing on the Moon with Reinforcement Learning: Tabular Q-learning vs DQN

**CMP4501 Introduction to Artificial Intelligence and Expert Systems · Fall 2026**
**Environment:** Gymnasium `LunarLander-v3` (discrete actions)

| Name Surname | Student No |
|---|---|
| Member 1 | 0000000 |
| Member 2 | 0000000 |

<p align="center">
  <img src="videos/gif/dqn/final_step_500000.gif" alt="Trained DQN agent landing between the flags" width="300">
  <br><sub>The trained DQN agent (seed 0, end of training) on an evaluation episode it has never seen.</sub>
</p>

**Summary.** We train two reinforcement learning agents covered in the course to land a spacecraft:
**tabular Q-learning** on a discretised state, and a **Deep Q-Network (DQN)** that approximates $Q(s,a)$ with a neural
network. Over 5 random seeds and 100 evaluation episodes each, DQN reaches an average return of **238.3 ± 19.2**
(success rate 80.6%) after 500k environment steps, while tabular Q-learning reaches **134.2 ± 29.6** (success rate 49.0%)
after 5M steps, 10 times more experience. A random agent scores −194.5. The resolution of the discretisation matters
a lot for Q-learning: with 4 or 6 bins per variable instead of 5, it stays below 20 average return.

## Contents

1. [Environment and problem](#1-environment-and-problem)
2. [Methods](#2-methods)
3. [Reward and penalty design](#3-reward-and-penalty-design)
4. [Exploration](#4-exploration)
5. [Experimental setup](#5-experimental-setup)
6. [Results](#6-results)
7. [Effect of the discretisation (design-choice experiment)](#7-effect-of-the-discretisation-design-choice-experiment)
8. [Videos](#8-videos)
9. [Discussion and failure cases](#9-discussion-and-failure-cases)
10. [How to run](#10-how-to-run)
11. [References](#references)
12. [Team contributions and AI use declaration](#team-contributions-and-ai-use-declaration)

---

## 1. Environment and problem

In `LunarLander-v3` the agent controls a lander that starts at the top of the screen with a random initial push. It must
land on the pad between the two flags, softly and upright, using as little fuel as possible. We use Gymnasium 1.4.0
with the discrete action space, the original reward and the default 1000-step time limit
([documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/)).

**What the agent observes.** An 8-dimensional vector

$$
s = (x,\ y,\ v_x,\ v_y,\ \theta,\ \omega,\ c_L,\ c_R)
$$

with the position $(x, y)$ relative to the centre of the pad, the linear velocities $(v_x, v_y)$, the angle $\theta$, the
angular velocity $\omega$, and two booleans $c_L, c_R \in \{0, 1\}$ that are 1 when the left or right leg touches the
ground. The first six variables are continuous.

**What the agent can do.** Four discrete actions: $\mathcal{A} = \{0: \text{do nothing},\ 1: \text{fire left engine},\ 2: \text{fire main engine},\ 3: \text{fire right engine}\}$.

**Goal.** An episode counts as **successful** when its return is at least 200, the threshold the Gymnasium
documentation uses for a solved episode.

### MDP formulation

| Component | Description |
|---|---|
| States $\mathcal{S}$ | $\mathbb{R}^6 \times \{0,1\}^2$ (continuous, so it cannot be enumerated in a table) |
| Actions $\mathcal{A}$ | 4 discrete actions (see above) |
| Transitions $P(s' \mid s, a)$ | Box2D physics. **Stochastic:** the initial push and the terrain are random at reset, and every engine firing gets a small random dispersion |
| Reward $R(s, a, s')$ | Original shaped reward of the environment (Section 3): approach the pad, slow down, stay upright, touch the ground; −100 crash, +100 rest; fuel cost |
| Discount $\gamma$ | 0.99 for both methods |
| Termination | Crash (body touches the ground), leaving the screen ($\lvert x \rvert \geq 1$), or coming to rest |
| Truncation | After 1000 steps (time limit, not a terminal state of the MDP) |
| Observability | Fully observable; single agent, no opponent |

The agent maximises the expected discounted return

$$
G_t = \sum_{k=0}^{\infty} \gamma^{k}\, r_{t+k+1}, \qquad \gamma = 0.99 .
$$

**Why it is hard.** The state is continuous, so tabular methods need a discretisation. Rewards for the actual landing
come only at the end of a long episode (often 200–1000 steps). A crash costs −100, so careless exploration is punished hard,
and the random initial push means the agent has to handle many different starting situations.

## 2. Methods

Both methods learn the optimal action-value function $Q^\*(s,a)$ with the Q-learning target from the course
(lectures 8–9) and act greedily with respect to it. They differ in **how $Q$ is represented**.

### 2.1 Tabular Q-learning on a discretised state

**State representation.** A table needs a finite state set, so we map each observation to a cell index with a
discretisation function $\phi: \mathbb{R}^8 \rightarrow \{0, \dots, K-1\}$. Each of the six continuous variables is clipped
to a range and split into $n$ equal-width bins. The two leg-contact flags are kept as they are:

| Variable | Range (values outside go to the first or last bin) | Bins |
|---|---|---|
| $x$ | $[-1.0, 1.0]$ | 5 |
| $y$ | $[0.0, 1.4]$ | 5 |
| $v_x$ | $[-1.0, 1.0]$ | 5 |
| $v_y$ | $[-1.5, 0.5]$ | 5 |
| $\theta$ | $[-0.6, 0.6]$ rad | 5 |
| $\omega$ | $[-0.8, 0.8]$ | 5 |
| $c_L, c_R$ | $\{0, 1\}$ | 2 each |

This gives $K = 5^6 \cdot 2^2 = 62{,}500$ discrete states and a table of $62{,}500 \times 4$ Q-values. The ranges cover the
values we observed during flights. The number of bins (5) was chosen with short pilot runs (2M steps) that compared 4,
5 and 6 bins; Section 7 repeats this comparison properly with 5 seeds.

**Update rule.** After every transition $(s, a, r, s')$ the agent applies the off-policy temporal-difference
update [1, 2]

$$
Q(\phi(s), a) \leftarrow Q(\phi(s), a) + \alpha \Big[\, y - Q(\phi(s), a) \Big],
\qquad
y =
\begin{cases}
r & \text{if } s' \text{ is terminal} \\
r + \gamma \max_{a'} Q(\phi(s'), a') & \text{otherwise}
\end{cases}
$$

with learning rate $\alpha = 0.1$. All Q-values start at 0 and ties in the greedy action are broken at random.

**Why we chose it.** It is the basic model-free method of the course, it needs no model of the physics, and it shows
directly what discretising a continuous state costs.

### 2.2 Deep Q-Network (DQN)

DQN [3] replaces the table by a neural network $Q_\theta(s, a)$ that takes the raw 8-dimensional observation (no
discretisation) and outputs one Q-value per action. This is the "nonlinear function approximator" version of
approximate Q-learning from lecture 9: similar states share parameters, so experience in one state generalises to its
neighbours. We implemented it from scratch in PyTorch ([`lander/dqn.py`](lander/dqn.py)).

- **Network:** fully connected, $8 \rightarrow 256 \rightarrow 256 \rightarrow 4$ with ReLU activations.
- **Experience replay:** every transition is stored in a buffer $\mathcal{D}$ of the last 100,000 transitions. Training
  uses random mini-batches of 128 from it, which breaks the correlation between consecutive steps.
- **Target network:** a copy $Q_{\bar\theta}$ of the network that is only updated every 1000 steps
  ($\bar\theta \leftarrow \theta$). It keeps the target $y$ from moving at every gradient step.

The loss on a mini-batch $B$ is the Huber loss $\ell_\delta$ ($\delta = 1$) between the prediction and the Q-learning target:

$$
y_j = r_j + \gamma\,(1 - d_j) \max_{a'} Q_{\bar\theta}(s'_j, a'),
\qquad
\mathcal{L}(\theta) = \frac{1}{|B|} \sum_{j \in B} \ell_\delta\big(Q_\theta(s_j, a_j) - y_j\big),
$$

where $d_j = 1$ if $s'_j$ is terminal. We minimise $\mathcal{L}$ with Adam (learning rate $6.3 \times 10^{-4}$),
one gradient step every 4 environment steps, with gradient norm clipped at 10. Learning starts after 10,000 steps of
purely random actions that fill the buffer.

**Why we chose it.** The table above needs a separate value for every cell and learns nothing about a cell until it is
visited. A network can use the exact continuous state and generalise, which should make it far more sample efficient.

### 2.3 How the two methods differ

| | Tabular Q-learning | DQN |
|---|---|---|
| Representation of $Q$ | Table over 62,500 discretised states | Neural network on the raw state |
| Generalisation | None: each cell is learned separately | Similar states share parameters |
| Data use | Each transition used once, immediately | Each transition reused many times from the replay buffer |
| Target | Current table | Separate target network, updated every 1000 steps |
| Both | Off-policy, model-free, same Q-learning target, ε-greedy exploration | |

**Truncation.** In both methods only a true terminal state (crash, leaving the screen, rest) stops bootstrapping. When an
episode is cut by the 1000-step time limit, the last transition still bootstraps from $s'$, because the time limit is
not part of the MDP.

### 2.4 Baselines

- **Random agent:** picks one of the 4 actions uniformly at random at every step.
- **Heuristic controller:** the hand-written PD-style controller that ships with Gymnasium
  (`gymnasium.envs.box2d.lunar_lander.heuristic`). It is a known, engineered solution, so it shows what a good score looks like.

## 3. Reward and penalty design

**We did not change the reward.** Both agents are trained on the original reward of `LunarLander-v3`, so the comparison
between methods is not influenced by our own reward choices. We describe it here as read from the Gymnasium source.

The environment already contains potential-based shaping [4]. With the potential

$$
\Phi(s) = -100\sqrt{x^2 + y^2} \;-\; 100\sqrt{v_x^2 + v_y^2} \;-\; 100\,\lvert\theta\rvert \;+\; 10\,c_L \;+\; 10\,c_R ,
$$

the reward of a non-terminal step is

$$
r_t = \Phi(s_{t+1}) - \Phi(s_t) \;-\; 0.3 \cdot \mathbb{1}[a_t = 2] \;-\; 0.03 \cdot \mathbb{1}[a_t \in \{1, 3\}] .
$$

| Term | Effect |
|---|---|
| Distance to pad, speed, tilt in $\Phi$ | Moving closer, slowing down and becoming upright give positive reward |
| Leg contact $+10$ per leg in $\Phi$ | Reward when a leg touches down, taken back if it lifts off again |
| Main engine $-0.3$ per frame | Fuel penalty, so the agent does not hover forever |
| Side engine $-0.03$ per frame | Smaller fuel penalty for orientation thrusters |
| Crash or leaving the screen: $r = -100$ | Replaces the step reward and ends the episode |
| Coming to rest: $r = +100$ | Replaces the step reward and ends the episode |

Because of the shaping, a good landing collects roughly +100 to +140 on the way down plus +100 at rest, which is why
200 is the usual "solved" threshold.

## 4. Exploration

Both agents use **ε-greedy** exploration (lecture 9): with probability $\varepsilon_t$ the action is random, otherwise
it is $\arg\max_a Q(s, a)$. The exploration rate decays **linearly with the environment step** $t$ from
$\varepsilon_{0}$ to $\varepsilon_{\min}$ over the first fraction $f$ of the $T$ training steps and then stays constant:

$$
\varepsilon_t = \max\!\Big(\varepsilon_{\min},\; \varepsilon_0 - (\varepsilon_0 - \varepsilon_{\min})\,\frac{t}{fT}\Big),
\qquad \varepsilon_0 = 1.0,\ \varepsilon_{\min} = 0.05 .
$$

| | $T$ (steps) | $f$ | ε reaches 0.05 after |
|---|---|---|---|
| Tabular Q-learning | 5,000,000 | 0.5 | 2,500,000 steps (≈ 10,000 episodes) |
| DQN | 500,000 | 0.12 | 60,000 steps (≈ 150 episodes) |

DQN additionally acts fully at random ($\varepsilon = 1$) for its first 10,000 steps to fill the replay buffer.
Q-learning gets a much longer exploration phase because every one of its 62,500 cells has to be visited to be learned,
while DQN generalises from fewer visits. At evaluation time exploration is switched off ($\varepsilon = 0$).

## 5. Experimental setup

| Hyperparameter | Tabular Q-learning | DQN |
|---|---|---|
| Training steps $T$ | 5,000,000 | 500,000 |
| Learning rate | $\alpha = 0.1$ | $6.3 \times 10^{-4}$ (Adam) |
| Discount $\gamma$ | 0.99 | 0.99 |
| Exploration $\varepsilon_0 \rightarrow \varepsilon_{\min}$, fraction $f$ | 1.0 → 0.05, 0.5 | 1.0 → 0.05, 0.12 |
| State representation | 5 bins per continuous variable (62,500 states) | Raw 8-dimensional observation |
| Network | – | 256-256 MLP, ReLU |
| Replay buffer, batch size | – | 100,000, 128 |
| Learning starts, train frequency | – | 10,000 steps, every 4 steps |
| Target network update | – | every 1000 steps |
| Loss, gradient clipping | – | Huber, norm 10 |

**How we chose them.** The DQN values follow widely used settings for this environment (the RL Baselines3 Zoo
configuration for `LunarLander` [5]: learning rate, batch size, 256-256 network, exploration fraction 0.12), adapted to our
own implementation, and one pilot run confirmed they learn. For Q-learning we used the standard $\alpha = 0.1$,
$\gamma = 0.99$, and chose the number of bins and the training length with the pilot runs described in Section 2.1.
We gave Q-learning 10 times more steps than DQN so that both trainings take about the same wall-clock time (7 vs 6 minutes).

**Seeds.** Every configuration is trained with **5 seeds** (0–4). The seed fixes the network initialisation, the
exploration and the environment's random starts.

**Evaluation protocol.**
- *During training:* every $T/50$ steps the greedy policy plays 10 episodes. These points form the learning curves.
- *Final evaluation:* the final greedy policy plays **100 episodes** with fixed environment seeds (1,000,000–1,000,099)
  that are never used in training. All methods, including the baselines, are evaluated on exactly these 100 episodes.

**Metrics.**
- *Average return:* mean undiscounted episode return over the 100 evaluation episodes.
- *Success rate:* fraction of the 100 episodes with return ≥ 200.
- *Crash rate:* fraction of the 100 episodes that end with the −100 crash or out-of-screen penalty.
- *Steps to reach 200:* first training step at which the greedy evaluation return, smoothed over 3 consecutive
  evaluations, reaches 200.

Every table reports **mean ± standard deviation over the 5 seeds** of these per-seed numbers.

**Compute.** One CPU core per run (Intel Xeon 2.3 GHz, 4 runs in parallel). One run takes about 6 minutes for
DQN and 7 minutes for Q-learning; all 20 runs of this report take about 40 minutes on 4 cores.

## 6. Results

### Main comparison

| Method | Seeds | Avg. return | Success rate (%) | Crash rate (%) | Steps to reach 200 | Train time (min) |
|:--|--:|:--|:--|:--|:--|:--|
| Random agent | 5 | −194.5 ± 5.8 | 0.0 ± 0.0 | 100.0 ± 0.0 | – | – |
| Heuristic controller | 5 | 247.5 ± 0.0 | 93.0 ± 0.0 | 5.0 ± 0.0 | – | – |
| **DQN** (500k steps) | 5 | **238.3 ± 19.2** | **80.6 ± 7.3** | **10.2 ± 8.5** | 168k ± 42k (5/5 seeds) | 5.9 ± 0.1 |
| Tabular Q-learning (5M steps) | 5 | 134.2 ± 29.6 | 49.0 ± 11.4 | 32.8 ± 8.6 | not reached | 7.2 ± 0.1 |

*Source: [`results/table_main.md`](results/table_main.md). The heuristic controller is deterministic, so it gives the same
result for every seed.*

Per seed (average return over 100 episodes):

| Seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| DQN | 264.7 | 246.2 | 226.7 | 245.7 | 208.3 |
| Tabular Q-learning | 138.4 | 110.9 | 95.1 | 180.4 | 146.1 |

The worst DQN seed (208.3) is better than the best Q-learning seed (180.4), so the gap between the methods is much
larger than the variation between seeds.

### Learning curves

![Learning curves of DQN and tabular Q-learning](results/curves_main.png)

*Greedy evaluation return (10 episodes per point) against environment steps, mean over 5 seeds with ±1 standard
deviation shaded, smoothed with a moving average over 3 evaluation points. Left: whole training. Right: the first
500k steps, the full DQN budget.*

- **DQN learns much faster.** It passes 0 after about 60k steps and the 200 line after 168k ± 42k steps on average.
  After that it stays between about 200 and 240, with dips of a few seeds (the shaded band).
- **Q-learning improves slowly but steadily.** After 500k steps, when DQN has already finished training, it is still at
  about −115. It needs about 2M steps to reach a return of 0 and ends at about 140 after 5M steps, without reaching
  200. The curve is still rising at the end, so more training would probably help (Section 9).
- **Starting points differ.** The untrained DQN starts at about −590 and the empty Q-table at about −190. A freshly
  initialised network tends to output the same action in every state (for example always firing the main engine and
  flying off screen), while the all-zero table breaks ties at random and behaves almost like the random agent.
- **Compared with the baselines,** both agents are far better than random. DQN comes close to the heuristic controller
  (238 vs 248 average return, 81% vs 93% success), Q-learning reaches about half of its success rate.

## 7. Effect of the discretisation (design-choice experiment)

The resolution of $\phi$ is the most important design choice for tabular Q-learning: coarse bins merge states that need
different actions, fine bins create many cells that are rarely visited. We trained Q-learning with **4, 5 and 6 bins per
continuous variable**, keeping everything else fixed (5M steps, same α, γ and exploration, 5 seeds).

| Bins per variable | Table size (states) | States visited (mean) | Avg. return | Success rate (%) | Crash rate (%) |
|---|--:|--:|:--|:--|:--|
| 4 | 16,384 | 5,043 (31%) | −30.8 ± 32.5 | 6.2 ± 2.0 | 76.2 ± 5.0 |
| **5 (default)** | 62,500 | 10,889 (17%) | **134.2 ± 29.6** | **49.0 ± 11.4** | **32.8 ± 8.6** |
| 6 | 186,624 | 24,592 (13%) | 17.3 ± 14.4 | 13.0 ± 6.0 | 46.6 ± 4.5 |

*"States visited" counts the table rows with at least one non-zero Q-value after training, averaged over the 5 seeds.
Source: [`results/table_bins.md`](results/table_bins.md).*

![Learning curves for 4, 5 and 6 bins](results/curves_bins.png)

- **4 bins is too coarse.** With 4 bins the angle cells are 0.3 rad (17°) wide, for example, so "slightly tilted" and
  "almost upright" fall into the same cell. The agent cannot tell apart situations that need opposite actions and crashes
  in 76% of the episodes. Its curve flattens out around 0 after 3M steps.
- **6 bins learns more slowly.** The table is 3 times larger than with 5 bins, and each visited cell receives fewer
  updates. In the first 1.5M steps 5 and 6 bins learn at a similar speed, but then 6 bins falls behind: after 5M steps
  it has visited 24,592 cells, more than twice as many as with 5 bins, with fewer updates each. Its curve is still rising at the end, so with a larger
  budget it might catch up.
- **5 bins is the best compromise** for a 5M-step budget. The difference to the other two settings (more than 100 points
  of average return) is far larger than the standard deviation over seeds.

A limitation: 5 bins was chosen with pilot runs (4, 5 and 6 bins on seed 0, and 5 bins on seed 1, 2M steps each), and
seeds 0 and 1 are also among the five final seeds. The gap to 4 and 6 bins is large on all five seeds (see the per-seed
results in `runs/`), so we do not think this changes the conclusion.

## 8. Videos

Each clip is one evaluation episode (an environment seed not seen in training), recorded from the seed-0 agent at 10%,
50% and 100% of its training. The number under each clip is the return of that episode. MP4 versions with three episodes
per stage are in [`videos/`](videos/).

**DQN** (500k steps in total)

| Early: 50k steps | Middle: 250k steps | Final: 500k steps |
|:--:|:--:|:--:|
| <img src="videos/gif/dqn/early_step_50000.gif" width="260"> | <img src="videos/gif/dqn/middle_step_250000.gif" width="260"> | <img src="videos/gif/dqn/final_step_500000.gif" width="260"> |
| return −78: drifts to the right and leaves the screen | return 158: lands on the pad quickly, but keeps firing its engines and never comes to rest, so the episode is cut at 1000 steps | return 302: fast, centred landing |

**Tabular Q-learning** (5M steps in total)

| Early: 500k steps | Middle: 2.5M steps | Final: 5M steps |
|:--:|:--:|:--:|
| <img src="videos/gif/qlearning/early_step_500000.gif" width="260"> | <img src="videos/gif/qlearning/middle_step_2500000.gif" width="260"> | <img src="videos/gif/qlearning/final_step_5000000.gif" width="260"> |
| return −86: tilts, drifts right and crashes beside the pad | return −34: descends more slowly, but still drifts right and crashes on the slope | return 280: lands between the flags |

**Baselines**

| Random agent | Heuristic controller |
|:--:|:--:|
| <img src="videos/gif/baselines/random.gif" width="260"> | <img src="videos/gif/baselines/heuristic.gif" width="260"> |
| return −374 | return 272 |

## 9. Discussion and failure cases

**Why DQN performs better.** Both methods use the same Q-learning target, so the difference comes from the
representation and the use of data:

1. *Generalisation.* The Q-table learns nothing about a cell until it is visited, and even after 5M steps the
   default agent has visited only 17% of its 62,500 cells. The network shares parameters between similar states, so
   one landing teaches it about all nearby situations.
2. *Resolution.* DQN sees the exact continuous state. Q-learning only sees which 5×5×5×5×5×5 box the state is in,
   which hides the fine differences in speed and angle that decide between a soft landing and a crash just before
   touchdown (Section 7).
3. *Reusing experience.* DQN replays each stored transition many times (on average 32 times: one gradient step of 128
   samples every 4 steps), while Q-learning uses each transition once. This explains much of the difference in sample
   efficiency: DQN reaches an average return of 100 after about 100k steps, Q-learning only after about 3.4M.

The price of DQN is complexity and less stable behaviour: its learning curve dips temporarily in some seeds, and its
result depends on more hyperparameters. Q-learning has only α, γ, the exploration schedule and the bins, and its curves
are smooth and close together across seeds.

**Failure cases.**

- *Q-learning crashes in 33% of the final evaluation episodes.* In the clip below the lander tilts strongly early in
  the descent, drifts sideways towards the right flag and touches down on its side. With 5 bins the angle cells are
  0.24 rad (14°) wide, so the agent reacts to a growing tilt only when it crosses into the next cell, which is often too
  late to correct.

  Replaying the 100 evaluation episodes of each final Q-learning agent ([`results/failures_qlearning.md`](results/failures_qlearning.md)),
  most unsuccessful episodes are crashes (20–43 per seed). The rest are mostly episodes where the lander comes to rest
  but with a return below 200 (11–24 per seed), which happens for example after a landing away from the pad or a long, fuel-heavy
  descent; only 0–4 per seed hit the time limit. (These counts can differ by one or two episodes from the crash rate in
  Section 6, because the greedy Q-learning policy breaks ties between equal Q-values at random, for example in
  never-visited cells.)

  <img src="videos/gif/qlearning/failure_eval_episode_1.gif" width="260"><br><sub>Tabular Q-learning, seed 0, final policy, evaluation episode 1: return −71 (crash).</sub>

- *DQN has two failure modes.* We replayed the 100 evaluation episodes of every final DQN agent and classified each
  episode with a return below 200 ([`results/failures_dqn.md`](results/failures_dqn.md)):

  | DQN seed | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | Crash | 0 | 14 | 19 | 0 | 18 |
  | Time limit (1000 steps) | 7 | 2 | 8 | 21 | 8 |

  Every unsuccessful episode that is not a crash ends at the time limit. In these episodes the lander reaches the pad
  but keeps firing its engines, so Box2D never puts it to rest and the +100 bonus never comes; the returns are still
  140–170 on average. The middle-stage DQN clip in Section 8 shows exactly this behaviour. Seeds 0 and 3 never crash
  but have this "hovering" problem, while seeds 1, 2 and 4 mostly fail by crashing. Because seed 0 never crashed, there
  is no crash clip for DQN.

**Limitations.**

- 5 seeds per configuration. The differences we report are much larger than the spread between seeds, but small
  differences (for example between DQN and the heuristic) should not be over-interpreted.
- Fixed training budgets. Q-learning (5 and 6 bins) was still improving at the end, so its final numbers are a
  result *for this budget*, not the best it can do.
- Hyperparameters were not tuned systematically: DQN uses a published configuration and Q-learning standard values,
  and only the discretisation was studied as a design choice.
- The learning-curve points use only 10 evaluation episodes, so they are noisy. The final numbers use 100 episodes.

**What we would try next.** Longer training or a decaying learning rate for Q-learning; non-uniform bins (finer near
the pad and near zero speed, where precision matters); and Double DQN to reduce the overestimation of Q-values caused by
the max in the target.

## 10. How to run

**Requirements:** Python 3.10–3.12 (Box2D has no wheels for 3.13 yet). Installing `gymnasium[box2d]` needs `swig`.

```bash
git clone https://github.com/selimmertkavcar/LunarLander-rl.git
cd LunarLander-rl
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install swig
pip install -r requirements.txt
```

**Reproduce everything** (baselines, 20 training runs, tables, plots, videos; about 40 minutes on 4 CPU cores):

```bash
bash run_all.sh                 # JOBS=2 bash run_all.sh to limit parallel runs
```

**Single steps:**

```bash
# Train one agent
python train.py --method dqn --seed 0 --steps 500000 --out runs/dqn/seed0
python train.py --method qlearning --seed 0 --steps 5000000 --out runs/qlearning/seed0
python train.py --method qlearning --seed 0 --steps 5000000 --bins 4 --out runs/qlearning_bins4/seed0
# Override any hyperparameter
python train.py --method dqn --seed 0 --steps 500000 --set lr=0.001 gamma=0.98 --out runs/test

# Evaluate the baselines on the same 100 evaluation episodes
python evaluate_baselines.py --seeds 0 1 2 3 4 --episodes 100 --out results/baselines.json

# Tables and learning curves from all finished runs
python make_results.py --groups dqn qlearning --out results --tag main --zoom 500000

# Videos from the saved checkpoints (early / middle / final)
python record_videos.py --run runs/dqn/seed0 --method dqn --out videos/dqn
```

**Google Colab:** open [`colab.ipynb`](colab.ipynb), which installs the dependencies and runs `run_all.sh`. No GPU is needed.

**Repository structure**

```
lander/common.py        environment, seeding, epsilon schedule, evaluation
lander/qlearning.py     discretiser and tabular Q-learning agent
lander/dqn.py           Q-network, replay buffer and DQN agent
lander/baselines.py     random agent and Gymnasium's heuristic controller
train.py                trains one agent, logs learning curves, saves checkpoints and the final evaluation
evaluate_baselines.py   evaluates the baselines
make_results.py         tables and plots in results/
analyze_failures.py     classifies unsuccessful evaluation episodes (crash / time limit / other)
record_videos.py        MP4/GIF clips in videos/
run_all.sh              runs the whole pipeline
runs/                   logs of every run (config, learning curves, final evaluation) and checkpoints
```

Every run folder contains `config.json` (all settings), `train_episodes.csv` (every training episode), `eval.csv`
(learning curve), `final.json` (100-episode evaluation) and `checkpoints/`. The DQN checkpoints of all seeds and the
Q-tables of seed 0 are included; the other Q-tables (1 MB each) are left out to keep the repository small.

## References

1. C. J. C. H. Watkins and P. Dayan. Q-learning. *Machine Learning*, 8(3–4):279–292, 1992.
2. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd edition. MIT Press, 2018.
3. V. Mnih et al. Human-level control through deep reinforcement learning. *Nature*, 518:529–533, 2015.
4. A. Y. Ng, D. Harada and S. Russell. Policy invariance under reward transformations: theory and application to
   reward shaping. *ICML*, 1999.
5. A. Raffin. RL Baselines3 Zoo, `hyperparams/dqn.yml`. https://github.com/DLR-RM/rl-baselines3-zoo
6. Farama Foundation. Gymnasium `LunarLander-v3`. https://gymnasium.farama.org/environments/box2d/lunar_lander/

## Team contributions and AI use declaration

**Team contributions**

| Member | Contribution |
|---|---|
| Member 1 | |
| Member 2 | |

**AI use declaration**

| | |
|---|---|
| **AI tool(s) used** | Claude (Anthropic) |
| **Purpose of use** | Planning the project, writing and debugging the code, running the experiments, producing the plots and videos, and drafting this README. |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work. |
| **Students' full names** | |
| **Date** | |
