# Landing on the Moon with Reinforcement Learning: From a Q-table to a Deep Q-Network

**CMP4501 Introduction to Artificial Intelligence and Expert Systems · Fall 2026**
**Environment:** Gymnasium `LunarLander-v3` (discrete actions)

**▶ Watch our video on YouTube: [AGENTS RACE](https://www.youtube.com/watch?v=gwxb-eBsDKg)** 

| Name Surname | Student No |
|---|---|
| Selim Mert Kavcar | 2202360 |
| Zeynep Cihanyurdu | 2202182 |

<p align="center">
  <img src="videos/gif/dqn/final_step_500000.gif" alt="Trained DQN agent landing between the flags" width="300">
  <br><sub>The trained DQN agent (seed 0, end of training) on an evaluation episode it has never seen.</sub>
</p>

**Summary.** We land a spacecraft with three value-based methods from the course that use the same Q-learning target
but represent $Q(s,a)$ in three different ways: **tabular Q-learning** on a discretised state, **linear approximate
Q-learning** on polynomial features, and a **Deep Q-Network (DQN)**. Over 5 random seeds and 100 evaluation episodes
each, DQN reaches an average return of **238.3 ± 19.2** (success rate 80.6%) after 500k environment steps, and tabular
Q-learning reaches **134.2 ± 29.6** (49.0%) after 5M steps, 10 times more experience. The linear agent learns for a while
but is unstable and ends at **−79.5 ± 33.7**, a known risk of Q-learning with linear features. A random agent
scores −194.5. For tabular Q-learning we also studied three design choices: the number of bins (5 per variable is clearly
best), an **exploration function** instead of ε-greedy (reaches a return of 100 about three times faster and ends at
148.5 ± 12.6), and **twice the training budget** (151.6 ± 11.9, so the table is close to its limit). For DQN we changed
the **reward**: a small training penalty for firing an engine while touching the ground, designed from the failures we
observed, raises the average return to **270.4 ± 12.5** and the success rate to **96.8%**.

## Contents

1. [Environment and problem](#1-environment-and-problem)
2. [Methods](#2-methods)
3. [Reward and penalty design](#3-reward-and-penalty-design)
4. [Exploration](#4-exploration)
5. [Experimental setup](#5-experimental-setup)
6. [Results](#6-results)
7. [Design-choice experiments](#7-design-choice-experiments)
8. [Videos](#8-videos)
9. [Discussion and failure cases](#9-discussion-and-failure-cases)
10. [How to run](#10-how-to-run)
11. [References](#references)
12. [Team contributions](#team-contributions) · [AI use declaration](#ai-use-declaration)

---

## 1. Environment and problem

In `LunarLander-v3` the agent controls a lander that starts at the top of the screen with a random initial push. It must
land on the pad between the two flags, softly and upright, using as little fuel as possible. We use Gymnasium 1.4.0
with the discrete action space, the original reward and the default 1000-step time limit
([documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/) [6]).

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
| Discount $\gamma$ | 0.99 for all three methods |
| Termination | Crash, leaving the screen, or coming to rest |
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

All three methods learn the optimal action-value function $Q^{\ast}(s,a)$ with the Q-learning target from the course
and act greedily with respect to it. They differ only in **how $Q$ is represented**, and they follow the
order of the course: a table, a linear function of features, and a neural network. The table and
the network are our two main methods; the linear agent is a third, smaller experiment that sits between them.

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
5 and 6 bins; Section 7.1 repeats this comparison with 5 seeds.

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

**Training loop** ([`train.py`](train.py), [`lander/qlearning.py`](lander/qlearning.py)):

```
Q(k, a) = 0 for every cell k and action a
observe s
for t = 1 … T:
    ε = ε_t (Section 4)
    a = random action with probability ε, otherwise argmax_a Q(φ(s), a)
    take a, observe r, s', terminated, truncated
    y = r                               if terminated
        r + γ · max_a' Q(φ(s'), a')     otherwise (also when truncated by the time limit)
    Q(φ(s), a) += α · (y − Q(φ(s), a))
    s = s'   (or reset the environment if the episode ended)
```

**Why we chose it.** It is the basic model-free method of the course, it needs no model of the physics, and it shows
directly what discretising a continuous state costs.

### 2.2 Linear approximate Q-learning

Approximate Q-learning replaces the table by a weighted sum of features, $Q_w(s,a) = \sum_i w_i f_i(s,a)$. We use
a degree-2 polynomial of the raw state as features: a constant, the 8 state variables and all their pairwise products
and squares,

$$
f(s) = \big(1,\ s_1, \dots, s_8,\ s_1 s_1,\ s_1 s_2,\ \dots,\ s_8 s_8\big) \in \mathbb{R}^{45},
\qquad Q_w(s, a) = w_a^{\top} f(s),
$$

with a separate weight vector $w_a$ for each action (180 weights in total, against 250,000 table entries). The products
let the agent combine variables, for example height and vertical speed. After each transition the weights of the chosen
action move along the TD error:

$$
w_a \leftarrow w_a + \alpha \Big[\, y - Q_w(s, a) \Big] f(s),
\qquad y = r + \gamma \max_{a'} Q_w(s', a') \ \ (y = r \text{ if } s' \text{ is terminal}),
$$

with $\alpha = 10^{-3}$, $\gamma = 0.99$, weights starting at 0, and the same ε-greedy schedule and training loop as the
tabular agent ([`lander/linear.py`](lander/linear.py)). There is no replay buffer and no target network: this is plain
online Q-learning with a linear function.

**Why we added it.** It shows whether generalisation alone, without a neural network, already removes the need for a
discretisation. Q-learning with a linear approximator is also known to diverge in some cases, which we wanted to see.

### 2.3 Deep Q-Network (DQN)

DQN, introduced by Mnih et al. [3], replaces the table by a neural network $Q_\theta(s, a)$ that takes the raw 8-dimensional observation (no
discretisation) and outputs one Q-value per action. This is the "nonlinear function approximator" version of
approximate Q-learning: similar states share parameters, so experience in one state generalises to its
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

**Training loop** ([`train.py`](train.py), [`lander/dqn.py`](lander/dqn.py)):

```
initialise θ randomly, θ̄ = θ, empty replay buffer D (capacity 100,000)
observe s
for t = 1 … T:
    ε = 1 if t ≤ 10,000 else ε_t (Section 4)
    a = random action with probability ε, otherwise argmax_a Q_θ(s, a)
    take a, observe r, s', terminated
    store (s, a, r, s', terminated) in D
    if t > 10,000 and t mod 4 = 0:
        sample a mini-batch B of 128 transitions from D
        one Adam step on L(θ)
    if t mod 1000 = 0:  θ̄ = θ
    s = s'   (or reset the environment if the episode ended)
```

**Why we chose it.** The table above needs a separate value for every cell and learns nothing about a cell until it is
visited. A network can use the exact continuous state and generalise, which should make it far more sample efficient.

### 2.4 How the methods differ

| | Tabular Q-learning | Linear Q-learning | DQN |
|---|---|---|---|
| Representation of $Q$ | Table over 62,500 discretised states | Linear in 45 polynomial features | Neural network on the raw state |
| Parameters | 250,000 | 180 | 69,124 |
| Generalisation | None: each cell is learned separately | Global: every update changes $Q$ everywhere | Local and global: similar states share parameters |
| Use of experience | Learns from each step once, then discards it | Learns from each step once, then discards it | Stores steps in the replay buffer and learns from each one many times |
| Target | Current table | Current weights | Separate target network, updated every 1000 steps |

**What they share.** All three methods are off-policy and model-free, use the same Q-learning target and explore with
ε-greedy.

**Truncation.** In all methods only a true terminal state (crash, leaving the screen, rest) stops bootstrapping. When an
episode is cut by the 1000-step time limit, the last transition still bootstraps from $s'$, because the time limit is
not part of the MDP.

### 2.5 Baselines

- **Random agent:** picks one of the 4 actions uniformly at random at every step.
- **Heuristic controller:** the hand-written PD-style controller that ships with Gymnasium
  (`gymnasium.envs.box2d.lunar_lander.heuristic`). It is a known, engineered solution, so it shows what a good score looks like.

## 3. Reward and penalty design

The main comparison of the three methods (Section 6) uses the original reward of `LunarLander-v3`, so it is not influenced
by our own reward choices. In a separate experiment we then **added a penalty** to the reward of DQN. We first describe the
original reward, as read from the Gymnasium source, and then our change.

### 3.1 The original reward

The environment already contains shaping based on a potential, similar to Ng et al. [4] but without the factor $\gamma$. With the potential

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

### 3.2 What we added: a penalty for firing engines on the ground

**Why.** We looked at how our DQN agents fail when trained on the original reward (Section 9). In 46 of the 97 unsuccessful
evaluation episodes the lander does not crash: it reaches the ground, but keeps firing its engines until the 1000-step
limit, so it never comes to rest and never gets the +100. The original reward hardly discourages this, because a side
engine costs only 0.03 per step. In 18 of these 46 episodes the lander stands mostly on two legs, in the other 28 mostly on
one leg ([`results/ground_engine.md`](results/ground_engine.md)).

**What.** During training we subtract a penalty $p$ whenever any engine fires while the lander touches the ground:

$$
r'_t = r_t - p \cdot \mathbb{1}\big[a_t \neq 0 \ \text{ and } \ c_L + c_R \geq m\big], \qquad p = 1,
$$

where $c_L, c_R$ are the leg contacts in $s_t$. We tested two versions: the penalty applies when **both legs** are down
($m = 2$), or as soon as **any leg** is down ($m = 1$). In flight the reward is unchanged. We chose $p = 1$ over $p = 0.3$
with pilot runs (Section 5.1).

**Fair evaluation.** The penalty is used only in the transitions the agent learns from. All returns we report, including the
learning curves, use the original reward. The penalty is not potential-based, so in theory it could change which policy is
optimal; measuring with the original reward shows whether it really helps. The results are in Section 7.4.

## 4. Exploration

All agents use **ε-greedy** exploration: with probability $\varepsilon_t$ the action is random, otherwise
it is $\arg\max_a Q(s, a)$. The exploration rate decays **linearly with the environment step** $t$ from
$\varepsilon_{0}$ to $\varepsilon_{\min}$ over the first fraction $f$ of the $T$ training steps and then stays constant:

$$
\varepsilon_t = \max\!\Big(\varepsilon_{\min},\; \varepsilon_0 - (\varepsilon_0 - \varepsilon_{\min})\,\frac{t}{fT}\Big),
\qquad \varepsilon_0 = 1.0,\ \varepsilon_{\min} = 0.05 .
$$

| | $T$ (steps) | $f$ | ε reaches 0.05 after |
|---|---|---|---|
| Tabular Q-learning | 5,000,000 | 0.5 | 2,500,000 steps (≈ 17,000 episodes) |
| Linear Q-learning | 2,000,000 | 0.5 | 1,000,000 steps |
| DQN | 500,000 | 0.12 | 60,000 steps (≈ 300 episodes) |

DQN additionally acts fully at random ($\varepsilon = 1$) for its first 10,000 steps to fill the replay buffer.
Q-learning gets a much longer exploration phase because every one of its 62,500 cells has to be visited to be learned,
while DQN generalises from fewer visits. At evaluation time exploration is switched off ($\varepsilon = 0$).

**Alternative: an exploration function.** We compare it with ε-greedy in Section 7.2. ε-greedy explores blindly: it tries random actions
even in states it already knows well. An alternative is to explore *optimistically* with an exploration
function that adds a bonus to rarely tried actions. With the visit count $N(k, a)$ of cell $k$ and action $a$ we use

$$
f(u, n) = u + \frac{c}{n + 1},
\qquad
a_t = \arg\max_a f\big(Q(k, a), N(k, a)\big),
\qquad
y = r + \gamma \max_{a'} f\big(Q(k', a'), N(k', a')\big),
$$

where $k = \phi(s)$, $k' = \phi(s')$ and $c = 10$. The $+1$ avoids division by zero for untried actions. The agent then acts greedily with respect to $f$, without
any random actions. Because $f$ also appears in the target, the bonus is propagated back to states that *lead to*
unexplored states. We chose $c = 10$ over $c = 50$ in two pilot runs (Section 5.1); the bonus
falls to 1 after 9 visits, so it mainly affects the first visits of each cell.

## 5. Experimental setup

| Hyperparameter | Tabular Q-learning | Linear Q-learning | DQN |
|---|---|---|---|
| Training steps $T$ | 5,000,000 | 2,000,000 | 500,000 |
| Learning rate | $\alpha = 0.1$ | $\alpha = 10^{-3}$ | $6.3 \times 10^{-4}$ (Adam) |
| Discount $\gamma$ | 0.99 | 0.99 | 0.99 |
| Exploration $\varepsilon_0 \rightarrow \varepsilon_{\min}$, fraction $f$ | 1.0 → 0.05, 0.5 | 1.0 → 0.05, 0.5 | 1.0 → 0.05, 0.12 |
| State representation | 5 bins per continuous variable (62,500 states) | 45 polynomial features | Raw 8-dimensional observation |
| Network | – | – | 256-256 MLP, ReLU |
| Replay buffer, batch size | – | – | 100,000, 128 |
| Learning starts, train frequency | – | – | 10,000 steps, every 4 steps |
| Target network update | – | – | every 1000 steps |
| Loss, gradient clipping | – | – | Huber, norm 10 |

**How we chose them.** The DQN values follow widely used settings for this environment (the RL Baselines3 Zoo
configuration for `LunarLander` [5]: learning rate, batch size, 256-256 network, exploration fraction 0.12), adapted to our
own implementation, and one pilot run confirmed they learn. For Q-learning we used the standard $\alpha = 0.1$,
$\gamma = 0.99$, and chose the number of bins and the training length with the pilot runs in Section 5.1.
We gave Q-learning 10 times more steps than DQN so that both trainings take about the same wall-clock time (7 vs 6 minutes).
For the linear agent, a pilot with $\alpha = 10^{-4}$ barely learned in 1M steps, so we used $\alpha = 10^{-3}$ and gave
it 2M steps.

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
DQN, 7 minutes for Q-learning (5M steps), 3 minutes for linear Q-learning, 12 minutes for Q-learning with the
exploration function and 22 minutes for Q-learning with 10M steps. All 45 runs of this report take about 2 hours on 4
cores.

### 5.1 Development iterations (pilot runs)

Before the final 5-seed experiments we ran short single-seed pilots to check the code and to choose settings. They are
listed here in the order we ran them, with their results (100 evaluation episodes each); the logs are in
[`runs/pilots/`](runs/pilots/) and the table is generated by `summarize_pilots.py` ([`results/pilots.md`](results/pilots.md)).
"Best curve point" is the highest 10-episode evaluation during training.

| # | What we tried | Seed | Steps | Return | Success (%) | Crash (%) | Best curve point | What we decided |
|---|---|---|---|---|---|---|---|---|
| 1 | Q-learning, 6 bins (short test run) | 0 | 100k | −193.6 | 1 | 98 | −96 | Code runs; far too short to learn |
| 2 | DQN, buffer filled for 2k steps (short test run) | 0 | 30k | −41.7 | 1 | 2 | −8 | Code runs; already better than random |
| 3 | Q-learning, 6 bins | 0 | 2M | −30.1 | 10 | 58 | 54 | Learns, but slowly: try other resolutions |
| 4 | DQN, final settings | 0 | 500k | 264.7 | 93 | 0 | 280 | Works well: keep these settings |
| 5 | Q-learning, 4 bins | 0 | 2M | 4.7 | 4 | 71 | 78 | Slightly better than 6 bins, but crashes a lot |
| 6 | Q-learning, 5 bins | 0 | 2M | 50.3 | 23 | 59 | 188 | Best of 4/5/6 bins |
| 7 | Q-learning, 5 bins | 1 | 2M | 114.0 | 43 | 42 | 176 | Second seed confirms 5 bins |
| 8 | Q-learning, 5 bins | 0 | 5M | 138.4 | 53 | 37 | 220 | Still improving after 2M: use 5M steps |
| 9 | Linear Q-learning, $\alpha = 10^{-4}$ | 0 | 1M | −195.2 | 1 | 99 | −106 | Learning rate too small |
| 10 | Linear Q-learning, $\alpha = 10^{-3}$ | 0 | 1M | −43.4 | 0 | 100 | 173 | Learns, then falls back: use $10^{-3}$, 2M steps |
| 11 | Q-learning + exploration function, $c = 10$ | 0 | 2M | 113.7 | 48 | 35 | 107 | Better than ε-greedy at 2M (#6) |
| 12 | Q-learning + exploration function, $c = 50$ | 0 | 2M | 68.4 | 38 | 57 | 101 | Too much optimism: use $c = 10$ |
| 13 | DQN + ground penalty $p = 0.3$, any leg | 10 | 500k | 265.0 | 97 | 2 | 289 | Works, still 19 engine steps on the ground per episode |
| 14 | DQN + ground penalty $p = 1$, any leg | 10 | 500k | 265.8 | 95 | 3 | 286 | Same return, only 5 engine steps on the ground: use $p = 1$ |
| 15 | DQN + ground penalty $p = 0.3$, both legs | 10 | 500k | 257.1 | 88 | 5 | 287 | 7 episodes still hit the time limit |
| 16 | DQN + ground penalty $p = 1$, both legs | 10 | 500k | 265.5 | 93 | 0 | 278 | Slightly better than #15: use $p = 1$ here too |

The final experiments in Sections 6 and 7 repeat every chosen setting with 5 seeds; pilots #4 and #8 used exactly the
final settings, so they coincide with seed 0 of the final DQN and Q-learning runs. Pilots #13–16 use seed 10, which is not one
of the final seeds.

## 6. Results

### Main comparison

| Method | Seeds | Avg. return | Success rate (%) | Crash rate (%) | Steps to reach 200 | Train time (min) |
|:--|--:|:--|:--|:--|:--|:--|
| Random agent | 5 | −194.5 ± 5.8 | 0.0 ± 0.0 | 100.0 ± 0.0 | – | – |
| Heuristic controller | 5 | 247.5 ± 0.0 | 93.0 ± 0.0 | 5.0 ± 0.0 | – | – |
| **DQN** (500k steps) | 5 | **238.3 ± 19.2** | **80.6 ± 7.3** | **10.2 ± 8.5** | 168k ± 42k (5/5 seeds) | 5.9 ± 0.1 |
| Tabular Q-learning (5M steps) | 5 | 134.2 ± 29.6 | 49.0 ± 11.4 | 32.8 ± 8.6 | not reached | 7.2 ± 0.1 |
| Linear Q-learning (2M steps) | 5 | −79.5 ± 33.7 | 1.0 ± 1.3 | 89.2 ± 10.1 | not reached | 3.0 ± 0.2 |

*Source: [`results/table_main.md`](results/table_main.md). The heuristic controller is deterministic, so it gives the same
result for every seed.*

Per seed (average return over 100 episodes):

| Seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| DQN | 264.7 | 246.2 | 226.7 | 245.7 | 208.3 |
| Tabular Q-learning | 138.4 | 110.9 | 95.1 | 180.4 | 146.1 |
| Linear Q-learning | −78.8 | −33.8 | −76.1 | −138.7 | −70.1 |

The worst DQN seed (208.3) is better than the best Q-learning seed (180.4), and the worst Q-learning seed (95.1) is
better than the best linear seed (−33.8), so the gaps between the methods are much larger than the variation between
seeds.

### Learning curves

![Learning curves of DQN and tabular Q-learning](results/curves_main.png)

*Greedy evaluation return (10 episodes per point) against environment steps, mean over 5 seeds with ±1 standard
deviation shaded, smoothed with a moving average over 3 evaluation points. Left: whole training (DQN 500k, linear 2M,
tabular 5M steps). Right: the first 500k steps, the full DQN budget.*

- **DQN learns much faster.** It passes 0 after about 70k steps and the 200 line after 168k ± 42k steps on average.
  After that it stays between about 200 and 240, with dips of a few seeds (the shaded band).
- **Q-learning improves slowly but steadily.** After 500k steps, when DQN has already finished training, it is still at
  about −115. It needs about 1.8M steps to reach a return of 0 and ends at about 140 after 5M steps, without reaching
  200. The curve is still rising at the end; Section 7.3 shows that twice the training gives only a small further gain.
- **Linear Q-learning is unstable.** It first gets worse than random (about −430 after 350k steps), then improves to
  about −20 around 1.4M steps, and falls back to −80 by the end. Each seed reached its best evaluation point (between
  14 and 85) somewhere between 0.76M and 1.8M steps, and every seed ended well below it (Section 9).
- **Starting points differ.** The untrained DQN starts at about −590 and the empty Q-table at about −190. A freshly
  initialised network tends to output the same action in every state (for example always firing the main engine and
  flying off screen), while the all-zero table breaks ties at random and behaves almost like the random agent.
- **Compared with the baselines,** the tabular agent and DQN are far better than random. DQN comes close to the heuristic controller
  (238 vs 248 average return, 81% vs 93% success), Q-learning reaches about half of its success rate.

## 7. Design-choice experiments

Each experiment changes **one thing** relative to a default agent and is run with the same 5 seeds and evaluated on the same
100 episodes. Sections 7.1–7.3 start from the default tabular agent (5 bins, ε-greedy, 5M steps), Section 7.4 from the
default DQN agent.

### 7.1 Resolution of the discretisation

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

### 7.2 Exploration function instead of ε-greedy

Here only the exploration rule changes: the agent acts greedily on $f(Q, N) = Q + c/(N+1)$ with $c = 10$ and uses $f$
in the target (Section 4), instead of ε-greedy.

| Exploration | Avg. return | Success rate (%) | Crash rate (%) | States visited (mean) | Train time (min) |
|---|:--|:--|:--|--:|:--|
| ε-greedy (default) | 134.2 ± 29.6 | 49.0 ± 11.4 | 32.8 ± 8.6 | 10,889 (17%) | 7.2 ± 0.1 |
| **Exploration function, $c = 10$** | **148.5 ± 12.6** | **55.2 ± 4.9** | **25.8 ± 4.1** | 8,030 (13%) | 12.2 ± 0.3 |

*Per seed: 134.6, 143.8, 171.0, 140.9, 152.2. Source: [`results/table_exploration.md`](results/table_exploration.md).*

![Learning curves with ε-greedy and with the exploration function](results/curves_exploration.png)

- **It learns much faster.** With the exploration function the agent passes an evaluation return of 100 after about
  1.2M steps; with ε-greedy this takes about 3.4M steps. After 2M steps it is at about 140, a level ε-greedy reaches only
  at the very end of training.
- **The final result is a little better and much more consistent.** The average return rises from 134.2 to 148.5, and
  the spread over seeds halves (±12.6 vs ±29.6). The gain in the mean is about half a standard deviation of the
  ε-greedy runs, so with 5 seeds we see it as a likely but small improvement; the faster learning is the clear effect.
- **Why.** ε-greedy keeps taking random actions in states it already knows, and with $\varepsilon = 0.05$ at the end
  it still makes a random move about every 20 steps, sometimes just before touchdown. The exploration function only
  explores actions that have been tried less than a few times, and because the bonus enters the target, the agent is
  drawn towards regions it has not seen. It ends up visiting fewer cells (8,030 vs 10,889) but learns those it visits
  better: it explores where it matters instead of everywhere.
- **Cost.** It needs a second table for the counts $N(k, a)$, and in our implementation training took 12 instead of 7
  minutes.

### 7.3 Twice the training budget

The default Q-learning curve was still rising at 5M steps, so we trained the same agent for **10M steps**. To change only
the length, the ε schedule is the same in both runs: ε reaches 0.05 after 2.5M steps ($f = 0.25$ instead of $0.5$).

| Training steps | Avg. return | Success rate (%) | Crash rate (%) | States visited (mean) | Train time (min) |
|---|:--|:--|:--|--:|:--|
| 5M (default) | 134.2 ± 29.6 | 49.0 ± 11.4 | 32.8 ± 8.6 | 10,889 (17%) | 7.2 ± 0.1 |
| 10M | 151.6 ± 11.9 | 49.6 ± 4.1 | 29.6 ± 4.1 | 11,657 (19%) | 22.0 ± 0.5 |

*Per seed: 151.7, 137.8, 168.8, 139.5, 160.1. Source: [`results/table_budget.md`](results/table_budget.md).*

![Learning curves for 5M and 10M steps](results/curves_budget.png)

- **Twice the experience gives only a small improvement.** The average return rises by about 17 points, but the success
  rate stays at about 50% and the crash rate barely changes. The curve flattens after about 4M steps and then only
  slowly climbs towards 150, with noisy evaluation points. In 3 of the 5 seeds the smoothed evaluation return
  touches 200 late in training (after 9.2M ± 0.3M steps on average), but it does not stay there: no seed ends above 170
  in the final 100-episode evaluation.
- **The limit is the representation, not the training time.** After 10M steps the agent has visited only 768 more cells
  than after 5M; its value estimates are as good as the 5-bin table allows. To get much further, the state representation
  has to change (Section 7.1), which is exactly what DQN does.
- **Cost.** Training took about three times longer (22 instead of 7 minutes).

### 7.4 A penalty for firing engines on the ground (DQN)

Here only the training reward of DQN changes (Section 3.2). All numbers are measured with the original reward.

| Training reward | Avg. return | Success rate (%) | Crash rate (%) | Time-limit episodes (of 500) | Engine steps on the ground per episode |
|---|:--|:--|:--|--:|--:|
| Original (default) | 238.3 ± 19.2 | 80.6 ± 7.3 | 10.2 ± 8.5 | 46 | 80.2 |
| Penalty, both legs down | 263.4 ± 12.2 | 91.8 ± 10.4 | **1.2 ± 1.6** | 35 | 57.4 |
| **Penalty, any leg down** | **270.4 ± 12.5** | **96.8 ± 5.0** | 2.8 ± 4.7 | **2** | **3.1** |

Per seed (average return over 100 episodes):

| Seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Original | 264.7 | 246.2 | 226.7 | 245.7 | 208.3 |
| Penalty, both legs down | 243.0 | 274.7 | 257.0 | 275.5 | 266.9 |
| Penalty, any leg down | 280.5 | 277.8 | 273.3 | 245.9 | 274.3 |

*Sources: [`results/table_reward.md`](results/table_reward.md), [`results/ground_engine.md`](results/ground_engine.md).*

![Learning curves of DQN with the original reward and with the two penalties](results/curves_reward.png)

The same evaluation episode, final agents of seed 0:

| Original reward | Penalty, any leg down |
|:--:|:--:|
| <img src="videos/gif/reward/original/final_step_500000.gif" width="260"> | <img src="videos/gif/reward/penalty/final_step_500000.gif" width="260"> |
| return 181: stands next to the left flag and keeps firing a side engine until the time limit | return 298: lands and switches the engines off |

- **The penalty fixes the failure it was designed for.** With the any-leg version only 2 of 500 evaluation episodes hit the
  time limit, instead of 46, and the engines are almost never used on the ground. The success rate rises from 81% to 97%,
  and the average return is now above the heuristic controller (270 vs 248).
- **The details of a penalty matter.** The both-legs version leaves a loophole: standing on one leg and firing is still free.
  Two of its five seeds do exactly that and time out in 23 and 10 episodes, 31 of these 33 mostly on one leg. Counting any leg
  closes the loophole.
- **Crashes also become rarer**, although the penalty does not target them (10% to 1–3%). We did not test why. One possible
  reason is that landing and resting quickly makes the value of a touchdown clearer to the network.
- **It does not help every seed.** With the any-leg version seed 3 stays at the same return (245.9 vs 245.7): it no longer
  times out, but crashes in 12% of the episodes. The learning curves also show that the penalised agents start more slowly: the default
  agent passes 100 after about 100k steps, the two others only after about 150k.
- **How sure are we?** The gain over the original reward (25–32 points) is larger than the spread over seeds. The
  difference between the two penalties (7 points) is not, so the average return alone does not show which one is better. We also designed the penalty after looking at failures
  in the same 100 evaluation episodes, so we tested the saved agents again on 100 new episodes (environment seeds
  2,000,000–2,000,099) that we had never used. The gain stays: 240.4 ± 29.4 with the original reward (80.2% success),
  266.8 ± 11.8 with the both-legs penalty (91.6%) and 274.7 ± 9.7 with the any-leg penalty (96.8%).

## 8. Videos

**Side-by-side race:** [AGENTS RACE on YouTube](https://www.youtube.com/watch?v=gwxb-eBsDKg). Six agents fly the first 10 evaluation episodes at the same
time: random, linear Q-learning, tabular Q-learning, the hand-written (heuristic) controller, DQN, and DQN with the
ground penalty of Section 3.2. The trained agents are from seed 0. A panel goes dark when its agent crashes, and the
video runs at 4x speed once only one agent is still flying.

**Training stages.** Each clip below is one evaluation episode (an environment seed not seen in training), recorded from the seed-0 agent at 10%,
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

**Linear Q-learning** (2M steps in total)

| Early: 200k steps | Middle: 1M steps | Final: 2M steps |
|:--:|:--:|:--:|
| <img src="videos/gif/linear/early_step_200000.gif" width="260"> | <img src="videos/gif/linear/middle_step_1000000.gif" width="260"> | <img src="videos/gif/linear/final_step_2000000.gif" width="260"> |
| return −177: tips over and crashes beside the pad | return −114: touches the ground, then drifts left until it leaves the screen | return −62: descends too far to the right and crashes beside the pad while spinning |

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
   touchdown (Section 7.1).
3. *Reusing experience.* DQN replays each stored transition many times (on average 32 times: one gradient step of 128
   samples every 4 steps), while Q-learning uses each transition once. This explains much of the difference in sample
   efficiency: DQN reaches an average return of 100 after about 100k steps, Q-learning only after about 3.4M.

**Why linear Q-learning fails here.** It has the generalisation that the table lacks, but with only 180 weights it
cannot represent the value function well: in a polynomial, every update changes $Q$ in *all* states, so improving the
values near the ground can disturb the values high in the air, and the other way round. Without a replay buffer or a
target network, the TD target also moves after every single update. The result is the unstable learning curve of
Section 6, which fits the known risk that Q-learning with a linear function approximator may diverge. Its final
policies crash in 72–100 of the 100 evaluation episodes, and almost all other episodes end at the time limit
([`results/failures_linear.md`](results/failures_linear.md)). DQN avoids these problems with a much richer function
(69,124 parameters), a replay buffer and a target network.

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
  but have this problem, while seeds 1, 2 and 4 mostly fail by crashing. The reward change of
  Section 7.4 removes almost all of the time-limit failures. Because seed 0 never crashed, there
  is no crash clip for DQN.

**Limitations.**

- 5 seeds per configuration. The differences we report are much larger than the spread between seeds, but small
  differences (for example between DQN and the heuristic) should not be over-interpreted.
- Fixed training budgets. Doubling the Q-learning budget (Section 7.3) gave only a small gain, so the 5-bin result is
  close to its limit; the 6-bin agent was still improving and might do better with more steps. The linear agent was not
  tried with other features or with a decaying learning rate.
- Hyperparameters were not tuned systematically: DQN uses a published configuration and Q-learning standard values,
  and we studied only a few design choices (Section 7).
- The learning-curve points use only 10 evaluation episodes, so they are noisy. The final numbers use 100 episodes.

**What we would try next.** Combining the exploration function with the 10M-step budget; a decaying learning rate for
the tabular and the linear agent; a replay buffer for the linear agent, to see how much of DQN's advantage comes from the
network and how much from replay; and the exploration function for DQN, using a count over a coarse grid of states.

## 10. How to run

**Requirements:** Python 3.10–3.13. Installing `gymnasium[box2d]` needs `swig`.

```bash
git clone https://github.com/selimmertkavcar/LunarLander-rl.git
cd LunarLander-rl
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install swig
pip install -r requirements.txt
```

**Reproduce everything** (baselines, 45 training runs, tables, plots, videos; about 2 hours on 4 CPU cores):

```bash
bash run_all.sh                 # JOBS=2 bash run_all.sh to limit parallel runs
```

**Single steps:**

```bash
# Train one agent
python train.py --method dqn --seed 0 --steps 500000 --out runs/dqn/seed0
python train.py --method qlearning --seed 0 --steps 5000000 --out runs/qlearning/seed0
python train.py --method qlearning --seed 0 --steps 5000000 --bins 4 --out runs/qlearning_bins4/seed0
python train.py --method linear --seed 0 --steps 2000000 --out runs/linear/seed0
python train.py --method qlearning --seed 0 --steps 5000000 --set exploration=function explore_k=10 --out runs/qlearning_explfunc/seed0
python train.py --method dqn --seed 0 --steps 500000 --ground-penalty 1.0 --ground-legs 1 --out runs/dqn_ground_any/seed0
# Override any hyperparameter
python train.py --method dqn --seed 0 --steps 500000 --set lr=0.001 gamma=0.98 --out runs/test

# Test a saved agent on the 100 evaluation episodes (no training needed; the checkpoints are in the repository)
python evaluate_agent.py --run runs/dqn/seed0
python evaluate_agent.py --run runs/qlearning/seed0
python evaluate_agent.py --run runs/linear/seed0
python evaluate_agent.py --run runs/dqn/seed0 runs/dqn/seed1 runs/dqn/seed2 runs/dqn/seed3 runs/dqn/seed4   # all DQN seeds
python evaluate_agent.py --run runs/dqn_ground_any/seed* --seed-base 2000000   # 100 new episodes (Section 7.4)

# Evaluate the baselines on the same 100 evaluation episodes
python evaluate_baselines.py --seeds 0 1 2 3 4 --episodes 100 --out results/baselines.json

# Tables and learning curves from all finished runs
python make_results.py --groups dqn qlearning --out results --tag main --zoom 500000

# Videos from the saved checkpoints (early / middle / final)
python record_videos.py --run runs/dqn/seed0 --method dqn --out videos/dqn
```

**Google Colab:** open [`colab.ipynb`](colab.ipynb), which installs the dependencies, tests the saved agents and runs `run_all.sh`. No GPU is needed.

**Repository structure**

```
lander/common.py        environment, seeding, epsilon schedule, evaluation
lander/qlearning.py     discretiser and tabular Q-learning agent (ε-greedy or exploration function)
lander/linear.py        linear approximate Q-learning on polynomial features
lander/dqn.py           Q-network, replay buffer and DQN agent
lander/baselines.py     random agent and Gymnasium's heuristic controller
train.py                trains one agent, logs learning curves, saves checkpoints and the final evaluation
evaluate_agent.py       tests a saved agent without training
evaluate_baselines.py   evaluates the baselines
make_results.py         tables and plots in results/
analyze_failures.py     classifies unsuccessful evaluation episodes (crash / time limit / other)
analyze_ground.py       counts engine use on the ground for the DQN agents (Section 7.4)
summarize_pilots.py     table of the pilot runs in runs/pilots/
record_videos.py        MP4/GIF clips in videos/
make_race_video.py      the side-by-side race video (Section 8)
run_all.sh              runs the whole pipeline
runs/                   logs of every run (config, learning curves, final evaluation) and checkpoints
```

Every run folder contains `config.json` (all settings), `train_episodes.csv` (every training episode), `eval.csv`
(learning curve), `final.json` (100-episode evaluation) and `checkpoints/`. The DQN and linear checkpoints of all
seeds and the Q-tables of the default tabular agent, seed 0, are included; the other Q-tables (1 MB each) are left out to
keep the repository small. `runs/pilots/` holds the pilot runs of Section 5.1.

## References

1. C. J. C. H. Watkins and P. Dayan. Q-learning. *Machine Learning*, 8(3–4):279–292, 1992.
2. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd edition. MIT Press, 2018.
3. V. Mnih et al. Human-level control through deep reinforcement learning. *Nature*, 518:529–533, 2015.
4. A. Y. Ng, D. Harada and S. Russell. Policy invariance under reward transformations: theory and application to
   reward shaping. *ICML*, 1999.
5. A. Raffin. RL Baselines3 Zoo, `hyperparams/dqn.yml`. https://github.com/DLR-RM/rl-baselines3-zoo
6. Farama Foundation. Gymnasium `LunarLander-v3`. https://gymnasium.farama.org/environments/box2d/lunar_lander/

## Team contributions

| Part of the project | Responsible member |
|---|---|
| Planning, environment and method choice | Selim Mert Kavcar, Zeynep Cihanyurdu |
| Tabular Q-learning | Zeynep Cihanyurdu |
| Linear Q-learning | Selim Mert Kavcar |
| DQN | Selim Mert Kavcar |
| Running the experiments | Selim Mert Kavcar, Zeynep Cihanyurdu |
| Plots, tables and videos | Claude |
| Results and failure analysis | Selim Mert Kavcar, Zeynep Cihanyurdu |
| Writing the README | Zeynep Cihanyurdu, Selim Mert Kavcar, Claude |
| GitHub repository and Colab | Selim Mert Kavcar, Zeynep Cihanyurdu |


## AI use declaration

| | |
|---|---|
| **AI tool(s) used** | Claude (Anthropic) |
| **Purpose of use** | Writing and debugging the code, producing the plots and videos, restructring README. |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work. |
| **Students' full names** | Selim Mert Kavcar, Zeynep Cihanyurdu |
| **Date** | December 2026 |
