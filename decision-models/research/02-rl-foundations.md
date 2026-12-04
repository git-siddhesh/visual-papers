# 02 — RL & Offline-RL foundations for decision models (research note)

**Legend.**
- [paper] = read in arXiv/ar5iv/PDF text.
- [book] = Sutton & Barto 2nd ed. PDF (RLbook2020.pdf).
- [docs] = official docs (Spinning Up and others).
- [code] = read from repository files. Line numbers were not captured, so I cite file paths.
- [inferred] = my deduction.
- [recall] = from memory and not re-verified.

The book is licensed CC BY-NC-ND 2.0 [book, copyright page].

## 0. Prerequisite ladder
1. Probability and expectation: conditional expectation, log-derivative trick.
2. Supervised learning: MSE and cross-entropy/NLL, SGD.
3. Bandits: sample-average updates, ε-greedy/UCB, then contextual bandits [book Ch. 2, §2.9 "Associative Search (Contextual Bandits)"].
4. MDP: return, policy, value functions [book Ch. 3].
5. Bellman equations, then dynamic programming.
6. TD learning: TD(0), SARSA, Q-learning [book Ch. 6].
7. Function approximation, then the **deadly triad** [book §11.3].
8. Deep value-based RL: DQN (replay and target network).
9. Policy gradient: REINFORCE, baselines/advantage, GAE, PPO.
10. Maximum-entropy actor-critic: DDPG/TD3, then SAC.
11. Behavior cloning, then compounding error (DAgger).
12. Offline RL problem: distribution shift, extrapolation error, OOD actions [paper: Levine et al. 2020].
13. Offline methods:
    - Policy-constraint: BCQ → BEAR → TD3+BC.
    - Conservative value: CQL.
    - In-sample expectile backups: IQL. Advantage-weighted actor with a current-policy backup: AWAC.
    - Model-based: MOPO, MOReL.
14. RL as supervised learning: RCP, GCSL, UDRL → RvS → Decision Transformer.
15. Critiques of return-conditioning: stitching, stochasticity.

## 1. Core formalism

### 1.1 MDP, POMDP
- **MDP** (book notation) [book §3.1].
  - Dynamics: $p(s',r\mid s,a)$.
  - Return, eq. 3.8: $G_t \doteq R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\dots=\sum_{k=0}^{\infty}\gamma^kR_{t+k+1}$, with $0\le\gamma\le1$ [book].
  - Recursion (cited in the book as 3.9): $G_t=R_{t+1}+\gamma G_{t+1}$ [book].
- **MDP tuple** (offline-RL papers): $M=(\mathcal S,\mathcal A,T,r,\mu_0,\gamma)$ [paper: MOPO §4.1].
- **POMDP** [paper: Kaelbling, Littman & Cassandra 1998, AIJ, §3.1]:
  - Tuple $\langle S,A,T,R,\Omega,O\rangle$.
  - $\Omega$ is a finite set of observations.
  - $O:S\times A\to\Pi(\Omega)$ is the observation function, $O(s',a,o)$.
  - "A POMDP is an MDP in which the agent is unable to observe the current state."
  - The agent keeps a belief state $b$, updated by a state estimator SE; the policy acts on $b$.
  - Levine et al. say the system is "a fully-observed or partially-observed MDP" [paper: 2005.01643 §2.1].
  - [inferred] A Decision Transformer's context window of past (return, state, action) tokens acts as a learned stand-in for memory/belief.
- **Return-to-go (RTG)**: $\hat R_t=\sum_{t'=t}^{T}r_{t'}$, **undiscounted**.
  - DT feeds RTG instead of rewards [paper: DT §3, eq. just before (2)].
  - DT trajectory: $\tau=(\hat R_1,s_1,a_1,\hat R_2,s_2,a_2,\dots,\hat R_T,s_T,a_T)$ (eq. 2) [paper].
  - At test time: "decrement the target return by the achieved reward" [paper].
  - RTG is the same quantity as $G_t$ with $\gamma=1$ [inferred].

### 1.2 Value functions and Bellman equations [book]
- $v_\pi(s)\doteq\mathbb E_\pi[G_t\mid S_t=s]=\mathbb E_\pi\!\big[\sum_k\gamma^kR_{t+k+1}\mid S_t=s\big]$ (3.12).
- $q_\pi(s,a)\doteq\mathbb E_\pi[G_t\mid S_t=s,A_t=a]$.
- Bellman expectation (3.14): $v_\pi(s)=\sum_a\pi(a|s)\sum_{s',r}p(s',r|s,a)\,[r+\gamma v_\pi(s')]$.
- Bellman optimality (3.19, 3.20): $v_*(s)=\max_a\sum_{s',r}p(s',r|s,a)[r+\gamma v_*(s')]$, and $q_*(s,a)=\mathbb E[R_{t+1}+\gamma\max_{a'}q_*(S_{t+1},a')\mid s,a]$.
- Spinning Up forms [docs, "Key Concepts" Part 1]:
  - $V^\pi(s)=\mathbb E_{a\sim\pi,s'\sim P}[r(s,a)+\gamma V^\pi(s')]$.
  - $Q^*(s,a)=\mathbb E_{s'\sim P}[r(s,a)+\gamma\max_{a'}Q^*(s',a')]$.
  - $V^\pi(s)=\mathbb E_{a\sim\pi}Q^\pi(s,a)$.
- **TD(0)** (6.2): $V(S_t)\leftarrow V(S_t)+\alpha[R_{t+1}+\gamma V(S_{t+1})-V(S_t)]$.
- **TD error** (6.5): $\delta_t\doteq R_{t+1}+\gamma V(S_{t+1})-V(S_t)$.
- **Q-learning** (6.8, §6.5): $Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha[R_{t+1}+\gamma\max_aQ(S_{t+1},a)-Q(S_t,A_t)]$. It is off-policy and approximates $q_*$ [book].

**Worked example A — RTG.**
- Rewards $r=[1,0,2,0,3]$.
- Undiscounted RTG $=[6,5,5,3,3]$.
- With $\gamma=0.9$, $G=[4.5883,\,3.987,\,4.43,\,2.7,\,3.0]$.
- DT-style target: start at 6. After $r_1=1$, the next target is 5. After $r_2=0$ it stays 5. After $r_3=2$ it is 3.

**Worked example B — Bellman backup, 3-state MDP.**
- $\gamma=0.9$.
- $s_2$ is terminal with $V=0$.
- $s_1$: single action, reward 2, goes to $s_2$.
- $s_0$: actions $a$ and $b$.
  - $a$: reward 1, goes to $s_1$.
  - $b$: with probability 0.5 reward 0 to $s_1$, with probability 0.5 reward 4 to $s_2$.
- Policy $\pi$ is uniform over $\{a,b\}$.
- Start from $V\equiv0$.
- Backup 1: $V_1(s_1)=2$ and $V_1(s_0)=0.5\cdot1+0.5\cdot(0.5\cdot0+0.5\cdot4)=1.5$.
- Backup 2: $V_2(s_0)=0.5(1+0.9\cdot2)+0.5(0.5\cdot0.9\cdot2+0.5\cdot4)=2.85$.
- Optimality backup with $V(s_1)=2$: $Q(s_0,a)=2.8$ and $Q(s_0,b)=2.9$, so $\max=2.9$ and the greedy action is $b$.
- Q-learning update: $Q=1$, $r=1$, $\gamma=0.9$, $\max Q'=2$, $\alpha=0.5$. Target $=2.8$, $\delta=1.8$, new $Q=1.9$.
- All numbers recomputed in Python.

### 1.3 Policy-gradient theorem
- Book, episodic case, eq. 13.5: $\nabla J(\theta)\propto\sum_s\mu(s)\sum_a q_\pi(s,a)\nabla\pi(a|s,\theta)$ [book].
  - The constant of proportionality is the average episode length; in the continuing case it is 1 [book].
- REINFORCE (13.8): $\theta_{t+1}=\theta_t+\alpha G_t\frac{\nabla\pi(A_t|S_t,\theta_t)}{\pi(A_t|S_t,\theta_t)}$ [book].
- Spinning Up derivation [docs Part 3]:
  - Log-derivative trick: $\nabla_\theta P(\tau|\theta)=P(\tau|\theta)\nabla_\theta\log P(\tau|\theta)$.
  - $\nabla_\theta J(\pi_\theta)=\mathbb E_{\tau\sim\pi_\theta}\Big[\sum_{t=0}^T\nabla_\theta\log\pi_\theta(a_t|s_t)\,\Phi_t\Big]$.
  - Reward-to-go: $\Phi_t=\sum_{t'=t}^T R(s_{t'},a_{t'},s_{t'+1})$.
  - Baseline: $\mathbb E_{a_t\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a_t|s_t)\,b(s_t)]=0$.
  - Advantage: $\Phi_t=A^{\pi_\theta}(s_t,a_t)$.
- Reference for the theorem: Sutton, McAllester, Singh & Mansour, NIPS 1999 [recall; not retrieved].
- **Worked example:** 2-action softmax with logits $[0,0]$, so $\pi=[.5,.5]$. Sample $a=1$ with $G=2$ and baseline $b=1$. Then $(G-b)(\mathbf e_a-\pi)=[-0.5,+0.5]$, so the logit of action 1 is pushed up.

### 1.4 Deadly triad
- [book §11.3] "the danger of instability and divergence arises whenever we combine all of the following three elements, making up what we call the deadly triad":
  - Function approximation.
  - Bootstrapping.
  - Off-policy training.
- Baird's counterexample is Exercise 11.3 [book].
- Deep-RL investigation: van Hasselt, Doron, Strub, Hessel, Sonnerat, Modayil, "Deep Reinforcement Learning and the Deadly Triad", arXiv 1812.02648v1 [paper].
  - Studies DQN with replay.
  - Notes that "several algorithms successfully combine these three properties."
- Offline RL always has the off-policy element, so TD methods with neural nets sit in the triad. DT's introduction says it avoids "bootstrapping… one of the 'deadly triad'" [paper: DT §1].

## 2. Method cards

Common code-license table (GitHub API, 2026-11-20). "None detected" means no license file was found by the API.

| Repo | License |
|---|---|
| sfujim/BCQ | MIT |
| sfujim/TD3_BC | MIT |
| sfujim/TD3 | MIT |
| ikostrikov/implicit_q_learning | MIT |
| rail-berkeley/rlkit | MIT |
| hari-sikchi/AWAC | MIT |
| scottemmons/rvs | MIT |
| tianheyu927/mopo | MIT |
| kzl/decision-transformer | MIT |
| JannerM/trajectory-transformer | MIT |
| openai/spinningup | MIT |
| openai/baselines | MIT |
| DLR-RM/stable-baselines3 | MIT |
| vwxyzjn/cleanrl | MIT (license text; API says NOASSERTION) |
| rail-berkeley/softlearning | MIT (text) |
| Farama-Foundation/Gymnasium | MIT |
| takuseno/d3rlpy | MIT |
| tinkoff-ai/CORL | Apache-2.0 (archived) |
| Farama-Foundation/D4RL | Apache-2.0 |
| rail-berkeley/d4rl | Apache-2.0 |
| aviralkumar2907/BEAR | none detected |
| aviralkumar2907/CQL | none detected |
| deepmind/dqn | none detected (archived, Lua/Torch) |
| haarnoja/sac | custom "COPYRIGHT" text (NOASSERTION) |
| Farama-Foundation/Minari | custom text (NOASSERTION) |

### 2.1 Behavior cloning (BC) and DAgger
- **Refs.**
  - Pomerleau, ALVINN, 1989 [recall].
  - Ross, Gordon, Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning" (DAgger), arXiv 1011.0686v3 [paper].
- **Equation.** [inferred, standard] $\min_\theta\ \mathbb E_{(s,a)\sim\mathcal D}[-\log\pi_\theta(a|s)]$, or MSE for deterministic continuous actions. DT's BC baseline is an MLP trained for $2.5\times10^4$ steps [paper: DT App. A.2.2].
- **Steps.**
  1. Sample a minibatch $(s,a)$.
  2. Compute the loss.
  3. Take a gradient step.
  4. Repeat.
- **BC data.** Fixed state-action demonstrations; no reward needed. **DAgger is not offline BC:** roll out a mixture of the current learner and expert, ask the expert to label every visited state, add those pairs to the aggregate dataset, and retrain on it. The expert whose action is recorded need not be the policy that took the action. See [Ross et al., §3, Algorithm 3.1](https://arxiv.org/html/1011.0686v3#S3).
- **Failure mode (compounding error).**
  - If expert-distribution classification error (or its upper bound) is $\epsilon$, [Ross et al., Theorem 2.1](https://arxiv.org/html/1011.0686v3#S2.SS1) bounds **excess cumulative task cost** by $J(\pi)-J(\pi^*)\le T^2\epsilon$ for per-step task costs in $[0,1]$. It is a worst-case bound, not a prediction of mistake count on any given task.
  - A realizable recovery example is in [the gap report](./08-gap-research-report.md#2-imitation-learning).
- **Defaults.** None canonical.
- **Code.** Spinning Up and SB3 do not include BC; CORL has a BC implementation (Apache-2.0) [code: repo description].

### 2.2 DQN
- **Refs.**
  - Mnih et al., "Playing Atari with Deep Reinforcement Learning", arXiv 1312.5602v1 (2013).
  - Mnih et al., "Human-level control through deep reinforcement learning", Nature 518:529–533 (2015). There is no arXiv version; the PDF header confirms the volume and page [paper].
- **Code.**
  - deepmind/dqn (Lua, archived, no license detected).
  - Reference-quality: SB3 (MIT), CleanRL (MIT), Dopamine [recall, not checked].
- **Equation** [paper: Nature Methods text]:
  - $L_i(\theta_i)=\mathbb E_{(s,a,r,s')\sim U(\mathcal D)}\big[(r+\gamma\max_{a'}Q(s',a';\theta_i^-)-Q(s,a;\theta_i))^2\big]$.
  - $\theta_i^-$ are the target-network parameters, "only updated with the Q-network parameters every C steps".
- **Algorithm 1 (arXiv 1312.5602)** [paper]:
  1. Initialize replay memory $\mathcal D$ of capacity $N$ and $Q$ with random weights.
  2. For each episode, initialize $s_1$ and $\phi_1=\phi(s_1)$.
  3. At each step, pick a random action with probability $\epsilon$, otherwise $a_t=\arg\max_aQ(\phi(s_t),a;\theta)$.
  4. Execute $a_t$, observe $r_t$ and $x_{t+1}$, form $\phi_{t+1}$.
  5. Store $(\phi_t,a_t,r_t,\phi_{t+1})$ in $\mathcal D$.
  6. Sample a random minibatch from $\mathcal D$.
  7. Set $y_j=r_j$ if terminal, else $r_j+\gamma\max_{a'}Q(\phi_{j+1},a';\theta)$.
  8. Take a gradient step on $(y_j-Q(\phi_j,a_j;\theta))^2$.
  - The Nature version adds the separate target network.
- **Data.** Online and off-policy: replay buffer plus ε-greedy. The 2013 paper says "it is necessary to learn off-policy" under replay [paper].
- **Defaults** [paper, Nature Methods]:
  - RMSProp with minibatch 32.
  - ε annealed linearly 1.0→0.1 over the first million frames, then fixed at 0.1.
  - 50M frames total.
  - Replay of the 1M most recent frames.
  - Frame-skip $k=4$.
  - Not retrieved (Extended Data Table 1) [recall]: learning rate 0.00025, target-update period 10,000, γ=0.99, replay start 50,000.
- **Failure modes.**
  - The 2013 paper argues that online Q-learning has correlated samples and feedback loops that can cause oscillation or divergence; replay addresses this [paper].
  - [inferred] DQN is still inside the deadly triad.
  - Overestimation is addressed by Double DQN (1509.06461) and Rainbow (1710.02298). Both IDs were metadata-checked only.
- **Worked example.**
  - $r=1$, $\gamma=0.99$, $\max_{a'}Q^-=3$, so $y=3.97$.
  - With $Q(s,a)=2.5$, loss $=(3.97-2.5)^2=2.1609$.

### 2.3 PPO
- **Ref.** Schulman, Wolski, Dhariwal, Radford, Klimov, "Proximal Policy Optimization Algorithms", arXiv 1707.06347v2 (2017).
- **Code.** openai/baselines (ppo2), MIT; Spinning Up PPO, MIT; SB3, MIT; CleanRL, MIT.
- **Equations** [paper]:
  - Ratio: $r_t(\theta)=\pi_\theta(a_t|s_t)/\pi_{\theta_{old}}(a_t|s_t)$.
  - Clipped objective (7): $L^{CLIP}(\theta)=\hat{\mathbb E}_t\big[\min\big(r_t(\theta)\hat A_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\big]$, with $\epsilon=0.2$.
  - Truncated advantage (10): $\hat A_t=-V(s_t)+r_t+\gamma r_{t+1}+\dots+\gamma^{T-t+1}r_{T-1}+\gamma^{T-t}V(s_T)$.
  - GAE form (11, 12): $\hat A_t=\delta_t+(\gamma\lambda)\delta_{t+1}+\dots$, with $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$.
  - The combined loss with value and entropy terms (eq. 9) is [recall; not extracted].
- **Algorithm 1 (actor-critic style)** [paper]:
  1. For each iteration, for each of $N$ actors, run $\pi_{\theta_{old}}$ for $T$ steps.
  2. Compute advantage estimates $\hat A_1..\hat A_T$.
  3. Optimize the surrogate $L$ w.r.t. $\theta$ with $K$ epochs and minibatch size $M\le NT$.
  4. Set $\theta_{old}\leftarrow\theta$.
- **Data.** Online and on-policy. It reuses each batch for $K$ epochs but then discards it.
- **Defaults, MuJoCo, paper Table 3:**
  - Horizon $T=2048$.
  - Adam step $3\times10^{-4}$.
  - 10 epochs.
  - Minibatch 64.
  - $\gamma=0.99$, $\lambda_{GAE}=0.95$.
  - MLP with two 64-unit tanh layers, no parameter sharing, no entropy bonus.
- **Defaults, Spinning Up** [docs]: `steps_per_epoch=4000, gamma=0.99, clip_ratio=0.2, pi_lr=3e-4, vf_lr=1e-3, train_pi_iters=80, train_v_iters=80, lam=0.97, target_kl=0.01`.
- **Failure modes.**
  - Sample-inefficient because it is on-policy.
  - Performance depends on code-level details: Engstrom et al., "Implementation Matters in Deep Policy Gradients", arXiv 2005.12729 (title only verified).
  - The clip removes the incentive to move $r$ outside $[1-\epsilon,1+\epsilon]$ but does not hard-constrain it [paper].
- **Worked example.**
  - $\epsilon=0.2$, ratio 1.5, $A=2$: $\min(3,\,1.2\cdot2)=2.4$.
  - Ratio 0.5, $A=-1$: $\min(-0.5,\,0.8\cdot(-1))=-0.8$.
- **Worked GAE example.**
  - Rewards $[1,0,2]$, $V=[1,1,1,0]$, $\gamma=0.9$, $\lambda=0.5$.
  - $\delta=[0.9,-0.1,1.0]$ and $\hat A=[1.0575,\,0.35,\,1.0]$.

### 2.4 SAC (with DDPG/TD3 context)
- **Refs.**
  - Haarnoja, Zhou, Abbeel, Levine, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor", arXiv 1801.01290v2.
  - Haarnoja et al., "Soft Actor-Critic Algorithms and Applications", arXiv 1812.05905v2.
  - Context: DDPG 1509.02971v6; TD3 (Fujimoto, van Hoof, Meger) 1802.09477v3.
- **Code.**
  - haarnoja/sac (custom license text).
  - rail-berkeley/softlearning (MIT text; "includes the official implementation of SAC").
  - Spinning Up SAC (MIT).
  - sfujim/TD3 (MIT).
- **Equations** [paper 1812.05905; docs].
  - Max-entropy objective [docs]: $\pi^*=\arg\max_\pi\mathbb E_\tau\sum_t\gamma^t\big(R+\alpha H(\pi(\cdot|s_t))\big)$.
  - Soft Bellman residual, eq. 5: $J_Q(\theta)=\mathbb E_{(s_t,a_t)\sim\mathcal D}\big[\tfrac12\big(Q_\theta(s_t,a_t)-(r+\gamma\,\mathbb E_{s_{t+1}}V_{\bar\theta}(s_{t+1}))\big)^2\big]$.
  - Temperature loss, eq. 18: $J(\alpha)=\mathbb E_{a_t\sim\pi_t}[-\alpha\log\pi_t(a_t|s_t)-\alpha\bar{\mathcal H}]$.
  - Spinning Up target [docs]: $y=r+\gamma(1-d)\big(\min_{i=1,2}Q_{\phi_{targ,i}}(s',\tilde a')-\alpha\log\pi_\theta(\tilde a'|s')\big)$, with $\tilde a'\sim\pi_\theta(\cdot|s')$.
  - Spinning Up policy update: maximize $\min_iQ_{\phi_i}(s,\tilde a_\theta(s))-\alpha\log\pi_\theta(\tilde a_\theta(s)|s)$, with the reparameterization trick.
- **Algorithm 1 (paper 1812.05905)** [paper]:
  1. Loop over iterations.
  2. For each environment step: sample $a_t\sim\pi_\phi$, step the environment, store the transition in $\mathcal D$.
  3. For each gradient step, update the $Q$ parameters (twice, for $i=1,2$), the policy, the temperature $\alpha$, then Polyak-update the targets.
- **Data.** Online and off-policy with a replay pool.
- **Defaults, paper Table 1:**
  - Adam, learning rate $3\times10^{-4}$, γ=0.99.
  - Replay $10^6$, 2×256 MLP, minibatch 256.
  - Entropy target $-\dim(\mathcal A)$ (−6 for HalfCheetah).
  - Target smoothing τ=0.005, update interval 1, gradient steps 1.
- **Defaults, Spinning Up** [code: `spinup/algos/pytorch/sac/sac.py`]: `replay_size=1e6, gamma=.99, polyak=.995, lr=1e-3, alpha=.2, batch_size=100, start_steps=10000, update_after=1000, update_every=50`.
- **Failure modes.**
  - Offline, naive SAC overestimates OOD actions. Q-estimates reach ~$10^{10}$ while returns are negative [BAIR blog Fig. 1].
  - CQL Table 1: SAC scores 0.8 on hopper-medium.
- **Worked example.**
  - $\min(Q_1',Q_2')=\min(5,4)=4$, $\alpha=0.2$, $\log\pi=-1$, $r=1$, $\gamma=0.99$, $d=0$.
  - $y=1+0.99(4+0.2)=5.158$.

### 2.5 The offline-RL problem
- **Ref.** Levine, Kumar, Tucker, Fu, "Offline RL: Tutorial, Review, and Perspectives on Open Problems", arXiv 2005.01643v3.
- **Setup** [paper].
  - Learn "near-optimal policies from previously collected data."
  - The dataset is $\mathcal D=\{(s,a,s',r)\}$, collected by an unknown behavior policy $\pi_\beta$.
  - The agent cannot interact with the environment.
- **Counterfactual queries.** "offline reinforcement learning is about making and answering counterfactual queries … 'what if' questions" [paper]. The data is not i.i.d. with respect to the learned policy.
- **Distributional shift.** Function approximation "leaves the algorithms vulnerable to distributional shift, one of the central challenges" [paper].
- **Extrapolation error** [paper: BCQ §3]:
  - "unseen state-action pairs are erroneously estimated to have unrealistic values."
  - Three causes: **absent data**, **model bias** (eq. 4: $\mathcal T^\pi Q\approx\mathbb E_{s'\sim\mathcal B}[r+\gamma Q(s',\pi(s'))]$), and **training mismatch**.
  - Fix idea: batch-constrained RL.
- **OOD-action mechanism** [paper: BAIR blog, CQL post].
  - Q-learning "queries the Q-function at out-of-distribution inputs for computing the bootstrapping target."
  - The max over the Q-function therefore selects overestimated unseen actions.
- **Worked example.**
  - State $s'$ has dataset action $a_1$ with accurate $Q=1.0$, and an unseen action $a_2$ with erroneous $Q=10$.
  - The target takes the max, so $y=r+\gamma\cdot10$ instead of $r+\gamma\cdot1$.
  - Without new data, the error feeds back into $Q(s,a)$ at the preceding step.
  - [inferred] illustrative numbers.
- **Benchmarks.**
  - D4RL, Fu et al., arXiv 2004.07219v4.
    - Normalized score $=100\cdot\frac{\text{score}-\text{random}}{\text{expert}-\text{random}}$ [paper].
    - The "random" and "medium" datasets are 1M samples from a random and a partially trained policy. "medium-replay" is the replay buffer up to medium level. "medium-expert" mixes equal amounts of expert and suboptimal data [paper].
    - Code: Apache-2.0; now maintained at Farama-Foundation/D4RL, with Minari as the successor dataset format.
  - RL Unplugged, arXiv 2006.13888v4.
  - CORL library, arXiv 2210.07105v4, Apache-2.0, archived. Includes AWAC, BC, CQL, DT, EDAC, IQL, SAC-N, TD3+BC and others [code: repo description].
  - d3rlpy, MIT.
- **Data requirement.** Offline only: no further interaction.

### 2.6 BCQ
- **Ref.** Fujimoto, Meger, Precup, "Off-Policy Deep RL without Exploration", arXiv 1812.02900v3 (ICML 2019 [recall]).
- **Code.** sfujim/BCQ (MIT), continuous and discrete actions.
- **Equations** [paper].
  - Perturbation model $\xi_\phi(s,a,\Phi)$ trained by DPG (eq. 12): $\phi\leftarrow\arg\max_\phi\sum Q_\theta(s,a+\xi_\phi(s,a,\Phi))$, with $a\sim G_\omega(s)$.
  - Target (eq. 13): $y=r+\gamma\max_{a_i}\big[\lambda\min_{j=1,2}Q_{\theta'_j}(s',a_i)+(1-\lambda)\max_{j=1,2}Q_{\theta'_j}(s',a_i)\big]$.
  - $a_i$ are perturbed actions sampled from the VAE generator $G_\omega$.
  - $\lambda=1$ gives clipped double-Q.
  - The VAE is trained with $\sum(a-\tilde a)^2+D_{KL}(\mathcal N(\mu,\sigma)\|\mathcal N(0,1))$.
- **Algorithm 1** [paper]:
  1. Sample a minibatch from the batch $\mathcal B$.
  2. Train the VAE (encode $(s,a)\to\mu,\sigma$; decode $\tilde a=D(s,z)$).
  3. Sample $n$ actions from $G_\omega(s')$.
  4. Perturb each with $\xi_\phi(s',a_i,\Phi)$.
  5. Compute the target $y$ and regress the $Q$ networks.
  6. Update $\phi$ by DPG.
  7. Soft-update the targets.
- **Data.** Offline.
- **Defaults** [code: `continuous_BCQ/main.py`, `BCQ.py`]:
  - λ=0.75, Φ=0.05, τ=0.005, γ=0.99, batch 100.
  - 100 candidate actions at inference.
  - 10 sampled actions per next-state in the target (`repeat_interleave(next_state,10,0)`).
- **Failure modes.**
  - Needs a generative model of the behavior distribution.
  - Constrains the policy to the batch, so improvement is limited.
  - Theory (Thm 3–4): BCQL converges to the optimal batch-constrained policy for deterministic MDPs with coherent batches [paper].
- **Worked example.** $Q_1'=4$, $Q_2'=6$, λ=0.75 gives $0.75\cdot4+0.25\cdot6=4.5$.

### 2.7 BEAR
- **Ref.** Kumar, Fu, Tucker, Levine, "Stabilizing Off-Policy Q-Learning via Bootstrapping Error Reduction", arXiv 1906.00949v2 (NeurIPS 2019 [recall]).
- **Code.** aviralkumar2907/BEAR (no license detected). The README says a cleaner implementation is at rail-berkeley/d4rl_evaluations (not license-checked).
- **Equations** [paper].
  - Support-constrained policy improvement (eq. 1): maximize $\mathbb E_{s\sim\mathcal D}\mathbb E_{a\sim\pi}[\min_{j=1..K}\hat Q_j(s,a)]$ subject to $\mathbb E_{s\sim\mathcal D}[\mathrm{MMD}(\mathcal D(s),\pi(\cdot|s))]\le\varepsilon$, with $\varepsilon=0.05$.
  - Sampled MMD$^2=\frac1{n^2}\sum k(x_i,x_{i'})-\frac2{nm}\sum k(x_i,y_j)+\frac1{m^2}\sum k(y_j,y_{j'})$.
  - Laplacian kernel $k(x,y)=\exp(-\|x-y\|/\sigma)$ [paper App. D].
- **Algorithm 1 (BEAR-QL)** [paper]:
  1. Initialize a Q-ensemble, actor, Lagrange multiplier $\alpha$ and targets.
  2. Sample a minibatch.
  3. Sample $p$ actions from the target actor at $s'$.
  4. Compute $y=\max_{a_i}[\lambda\min_jQ'_j+(1-\lambda)\max_jQ'_j]$ and regress every $Q_i$ to $r+\gamma y$.
  5. Sample $m$ actions from $\pi_\phi$ and $n\in[1,10]$ from the dataset.
  6. Update $\phi,\alpha$ by dual gradient descent on eq. 1.
  7. Soft-update the targets.
- **Data.** Offline.
- **Defaults.**
  - Paper: threshold ε=0.05; Laplacian σ=10 (Cheetah, Ant, Hopper) or 20 (Walker); σ=20 worked for all; Gaussian σ=20. Datasets of $10^6$ samples.
  - Code [code: `main.py`]: `--lagrange_thresh 10.0 --mmd_sigma 20.0 --kernel_type laplacian --num_samples_match 10 --mode hardcoded`. The README example uses `--mode=auto --num_samples_match=5 --lamda=0.0 --kernel_type=gaussian`.
  - In the [released implementation](https://github.com/aviralkumar2907/BEAR/blob/f2e31c1b5f81c4fb0e692a34949c7d8b48582d8f/algos.py#L406-L505), MMD matches conditional VAE samples to actor samples in pre-tanh coordinates. Auto mode targets MMD 0.05; `lagrange_thresh=10` caps the **log multiplier**, not MMD. The backup hardcodes a 0.75/0.25 min/max blend; CLI `--lamda` does not control that blend. When ensemble variance is enabled, it weights the actor's uncertainty penalty despite the CLI help labeling it unused.
- **Failure modes.**
  - Kernel choice is "an important design decision" [paper].
  - In CQL Table 1, BEAR scores 4.0 on hopper-medium-expert [paper: CQL].
  - Constrains support rather than density, so it can be too loose or too tight [paper].
- **Worked example.** MMD² with Laplacian kernel, σ=1, $x=\{0,0\}$ and $y=\{1,1\}$: $1+1-2e^{-1}=1.2642$.

### 2.8 CQL
- **Ref.** Kumar, Zhou, Tucker, Levine, "Conservative Q-Learning for Offline RL", arXiv 2006.04779v3 (NeurIPS 2020 [recall]).
- **Code.** aviralkumar2907/CQL (no license detected). Built on rlkit (MIT) and, for Atari, batch_rl (Apache-2.0) [code: README].
- **Equations** [paper].
  - CQL($\mathcal H$), eq. 4: $\min_Q\ \alpha\,\mathbb E_{s\sim\mathcal D}\Big[\log\sum_a\exp Q(s,a)-\mathbb E_{a\sim\hat\pi_\beta(a|s)}Q(s,a)\Big]+\tfrac12\mathbb E_{s,a,s'\sim\mathcal D}\big[(Q-\hat{\mathcal B}^{\pi_k}\hat Q^k)^2\big]$.
  - Use $\mathcal B^*$ for Q-learning and $\mathcal B^{\pi}$ for actor-critic.
  - CQL-Lagrange, eq. 30: $\min_Q\max_{\alpha\ge0}\ \alpha\big(\mathbb E_s[\log\sum_a\exp Q-\mathbb E_{a\sim\pi_\beta}Q]-\tau\big)+\tfrac12\mathbb E[(Q-\mathcal B^{\pi_k}\hat Q^k)^2]$.
  - Lower bounds: [§3.1, Theorems 3.1–3.2](https://arxiv.org/html/2006.04779v3#S3.SS1) distinguish the **pointwise** bound for the basic evaluation update (Eq. 1) from a bound on the **policy-averaged** value for the tighter evaluation update (Eq. 2), under their respective conditions. Do not claim that a trained CQL($\mathcal H$) network lower-bounds every $Q(s,a)$.
- **Algorithm 1** [paper]:
  1. Initialize $Q_\theta$ (and $\pi_\phi$).
  2. For each step, take $G_Q$ gradient steps on the CQL objective.
  3. For actor-critic, also take $G_\pi$ steps on the SAC-style objective $\mathbb E[Q_\theta(s,a)-\log\pi_\phi(a|s)]$.
- **Data.** Offline.
- **Defaults.**
  - Paper [App. F]: implemented on SAC (D4RL) or QR-DQN (Atari).
  - Fixed α=5.0, or the Lagrange version with τ=10.0 (Gym MuJoCo) and τ=5.0 (Franka Kitchen, Adroit).
  - Policy learning rate 3e-5, Q learning rate 3e-4 or 1e-4. Atari fixed α=1.0 (10% data), 4.0 (1% data), 0.5 (Fig. 1).
  - [Code variant dictionary](https://github.com/aviralkumar2907/CQL/blob/d67dbe9cf5d2b96e3b462b6146f249b3d6569796/d4rl/examples/cql_mujoco_new.py): `batch_size=256, discount=0.99, soft_target_tau=5e-3, policy_lr=1e-4, qf_lr=3e-4, min_q_weight=1.0, num_random=10, with_lagrange=True, lagrange_thresh=10.0`. The entry point overwrites the last threshold with argparse's `--lagrange_thresh` (default 5.0); neither value identifies the effective published run by itself.
  - Discrepancy: code `policy_lr` 1e-4 versus paper 3e-5.
- **Failure modes** [paper App. F].
  - τ=2.0 sent α up to "millions" and Q-values to about −1e6.
  - Weights too large give over-pessimism.
  - Too small leaves overestimation.
  - Needs sampling to estimate $\log\sum\exp$ in high-dimensional actions.
- **Worked example.**
  - $Q(s,\cdot)=[1,2,3]$ with dataset action $a_1$ ($Q=1$): $\mathrm{LSE}=\log(e+e^2+e^3)=3.4076$, penalty $=2.4076$.
  - After the regulariser pushes the unseen action's Q down to $[1,2,1]$: $\mathrm{LSE}=2.5514$, penalty $=1.5514$.

### 2.9 IQL
- **Ref.** Kostrikov, Nair, Levine, "Offline RL with Implicit Q-Learning", arXiv 2110.06169v1 (ICLR 2022 [recall]).
- **Code.** ikostrikov/implicit_q_learning (MIT, JAX/Flax); IQL also appears in rlkit examples.
- **Equations** [paper].
  - Expectile loss: $L_2^\tau(u)=|\tau-\mathbb 1(u<0)|\,u^2$.
  - Value (eq. 5): $L_V(\psi)=\mathbb E_{(s,a)\sim\mathcal D}[L_2^\tau(Q_{\hat\theta}(s,a)-V_\psi(s))]$.
  - Q (eq. 6): $L_Q(\theta)=\mathbb E_{(s,a,s')\sim\mathcal D}[(r+\gamma V_\psi(s')-Q_\theta(s,a))^2]$.
  - Policy extraction: **maximize** weighted log-likelihood $\mathbb E_{(s,a)\sim\mathcal D}[\exp(\beta(Q_{\hat\theta}(s,a)-V_\psi(s)))\log\pi_\phi(a|s)]$, or **minimize its negative** ([paper, Eq. 7](https://arxiv.org/html/2110.06169v1#S4.SS3); [released `actor.py`](https://github.com/ikostrikov/implicit_q_learning/blob/09d700248117881a75cb21f0adb95c6c8a694cb2/actor.py#L13-L24)). The implementation caps exponentiated weights at 100.
  - τ=0.5 gives a mean (an in-data policy-evaluation-style backup); τ approaching 1 emphasizes the upper tail and approaches the data-supported maximum when it exists, not the global maximum over arbitrary actions.
- **Algorithm 1** [paper]:
  1. For each gradient step, update $V$ by eq. 5.
  2. Update $Q$ by eq. 6.
  3. Soft-update the target $\hat\theta$.
  4. After that, run policy extraction by eq. 7.
- **Data.** Offline Q/value training does not query Q at policy-sampled out-of-dataset actions. The extracted policy can output actions not present verbatim in the dataset. The paper also evaluates online fine-tuning.
- **Defaults.**
  - Paper: τ=0.7, β=3.0 (MuJoCo); τ=0.9, β=10.0 (AntMaze); τ=0.7, β=0.5 with dropout 0.1 (Kitchen, Adroit). Adam 3e-4, 2×256 MLP, cosine actor-LR schedule, soft target α=0.005.
  - Code [code: `configs/mujoco_config.py`]: lr 3e-4 for actor, value and critic, hidden (256,256), discount 0.99, expectile 0.7, temperature 3.0, tau 0.005. `train_offline.py`: batch 256, `max_steps` 1e6.
- **Failure modes.**
  - Larger τ approximates the max better but "becomes a more challenging optimization problem" [paper].
  - Small β behaves like BC [paper].
  - Fig. 2: one-step policy evaluation fails when the dataset is heavily corrupted by suboptimal actions [paper].
- **Worked example (verified).**
  - Samples $Q(s,a_i)=[1,2,6]$: expectile τ=0.5 → 3.0; τ=0.7 → 3.923; τ=0.9 → 5.182; τ=0.99 → 5.911. As τ grows the expectile approaches the max (6).

### 2.10 AWAC
- **Ref.** Nair, Gupta, Dalal, Levine, "AWAC: Accelerating Online RL with Offline Datasets", arXiv 2006.09359v6.
- **Code.** Official in rail-berkeley/rlkit `examples/awac` (MIT); hari-sikchi/AWAC is a separate PyTorch reimplementation (MIT).
- **Equations / algorithm** [paper, Algorithm 1]:
  1. Dataset $\mathcal D$; initialize buffer $\beta=\mathcal D$; initialize $\pi_\theta,Q_\phi$.
  2. Sample a batch from $\beta$.
  3. For a logged transition, target $y=r+\gamma\,\mathbb E_{a'\sim\pi_k(\cdot|s')}[Q_{\phi_{k-1}}(s',a')]$ (no continuation after a terminal); regress $Q_\phi$ to $y$. Unlike IQL, this backup queries next actions from the **current policy**.
  4. Policy: $\theta\leftarrow\arg\max_\theta\ \mathbb E_{s,a\sim\beta}\big[\log\pi_\theta(a|s)\exp\big(\tfrac1\lambda A^{\pi_k}(s,a)\big)\big]$.
  5. After the offline phase, roll out $\pi_\theta$ and add the trajectories to $\beta$.
  - In [the AWAC paper](https://arxiv.org/html/2006.09359v6), $A^{\pi_k}(s,a)=Q^{\pi_k}(s,a)-V^{\pi_k}(s)$.
  - The paper drops the normalizer $Z(s)$ (eq. 26 has it): Table I shows success after fine-tuning of 98%/95%/54% without $Z(s)$ versus 84%/0%/0% with it, on pen/door/relocate.
- **Data.** Offline pre-training plus online fine-tuning.
- **Defaults.**
  - Paper: λ=0.3 (manipulation), λ=1.0 (MuJoCo benchmark). RL batch 1024, γ=0.99. Q clamped ≤0 for non-positive-reward manipulation tasks.
  - Code [rlkit `examples/awac/mujoco/awac1.py`]: policy and Q lr 3e-4, hidden [256,256], discount 0.99, soft_target_tau 5e-3, sweep `trainer_kwargs.beta=[2]`. In [the released trainer](https://github.com/rail-berkeley/rlkit/blob/ac45a9db24b89d97369bef302487273bcc3e3d84/rlkit/torch/sac/awac_trainer.py#L553-L639), `beta` divides advantage like paper λ. Its optional batch softmax is not the statewise normalization $Z(s)$.
- **Failure modes.**
  - Fixed λ.
  - Adaptive λ would need $\pi_\beta$.
  - Accurate $Z(s)$ estimates can hurt (Table I).

### 2.11 TD3+BC
- **Ref.** Fujimoto & Gu, "A Minimalist Approach to Offline RL", arXiv 2106.06860v2.
- **Code.** sfujim/TD3_BC (MIT).
- **Equations** [paper].
  - Policy (eq. 3): $\pi=\arg\max_\pi\mathbb E_{(s,a)\sim\mathcal D}\big[\lambda Q(s,\pi(s))-(\pi(s)-a)^2\big]$.
  - State normalization (eq. 4): $s_i=\frac{s_i-\mu_i}{\sigma_i+\epsilon}$, with $\epsilon=10^{-3}$.
  - Scale in paper Eq. 5: $\lambda=\dfrac{\alpha}{\frac1N\sum_{(s_i,a_i)}|Q(s_i,a_i)|}$ (logged actions). The [released `TD3_BC.py`](https://github.com/sfujim/TD3_BC/blob/8791ad7d7656cb8396f1b3ac8c37f170b2a2dd5f/TD3_BC.py#L136-L143) instead uses the detached minibatch mean of $|Q_1(s_i,\pi(s_i))|$ (actor actions).
- **Algorithm** [paper]: TD3 (clipped double-Q, target policy smoothing, delayed actor update) with the three changes above.
- **Data.** Offline.
- **Defaults.**
  - Paper Table 4: α=2.5. TD3 base: Adam, lr 3e-4 (critic and actor), batch 256, γ=0.99, target rate 5e-3, policy noise 0.2 clipped ±0.5, policy update frequency 2, 2×256 ReLU.
  - Code [code: `main.py`]: `--alpha 2.5 --normalize True --batch_size 256 --policy_noise 0.2 --noise_clip 0.5 --policy_freq 2`.
- **Failure modes.**
  - Sensitive to α in some tasks. α=1 favors imitation; α=4 favors RL; performance drops on a subset of tasks in both directions [paper, Fig. 6].
  - Both TD3 and BC terms are necessary (ablation, Fig. 5) [paper].
- **Worked example.** $\alpha=2.5$, mean $|Q|=50$ gives $\lambda=0.05$. For $Q=40$, $\pi(s)=0.5$, $a=0.2$: $0.05\cdot40-0.3^2=1.91$.

### 2.12 RL via supervised learning (RvS family)
- **Refs.**
  - Schmidhuber, "Reinforcement Learning Upside Down: Don't Predict Rewards — Just Map Them to Actions", arXiv 1912.02875v2.
  - Srivastava et al., "Training Agents using Upside-Down RL", arXiv 1912.02877v2.
  - Kumar, Peng, Levine, "Reward-Conditioned Policies", arXiv 1912.13465v1.
  - Ghosh et al., "Learning to Reach Goals via Iterated Supervised Learning" (GCSL), arXiv 1912.06088v4.
  - Emmons, Eysenbach, Kostrikov, Levine, "RvS: What is Essential for Offline RL via Supervised Learning?", arXiv 2112.10751v2.
- **Code.** scottemmons/rvs (MIT); no official UDRL code found (see open questions).
- **UDRL equation** [paper 1912.02877, eq. 4].
  - Behavior function: $B_{\mathcal T}=\arg\min_B\sum_{(\tau,t_1,t_2)}L\big(B(s_{t_1},d^r,d^h),a_{t_1}\big)$.
  - Command: $d^r=\sum_{t=t_1}^{t_2}r_t$, $d^h=t_2-t_1$, with $0\le t_1<t_2\le\mathrm{len}(\tau)$.
  - The paper writes $B(a_{t_1},s_{t_1},d^r,d^h)$ in the extracted text; the intended inputs are state plus command.
- **UDRL Algorithm 1** [paper]:
  1. Initialize the replay buffer with random-action warm-up episodes.
  2. Initialize the behavior function.
  3. While not stopped: train $B$ on the buffer.
  4. Sample exploratory commands.
  5. Explore with them and add episodes to the buffer.
  6. Evaluate as needed.
  - Buffer keeps the best $Z$ trajectories.
  - Training uses only trailing segments ($t_2=T-1$) [paper].
- **UDRL claim.** Works "without additional stabilization techniques such as target networks" [paper].
- **RvS Algorithm 1** [paper]:
  1. Initialize $\pi_\theta(a|s,\omega)$.
  2. Sample trajectories $\tau\sim\mathcal D$.
  3. Sample a time $t$ and an outcome $\omega\sim f(\omega|\tau_{t:H})$ (goals or rewards).
  4. Maximize $\sum\log\pi_\theta(a_t|s_t,\omega)$.
- **Data.** Offline. UDRL also collects online. All are hindsight-relabelled supervised learning with no bootstrapping.
- **RvS defaults** [paper, hyperparameter table]:
  - 2 hidden layers, width 1024, ReLU, lr 1e-3.
  - Batch 256 (GCSL, Kitchen) or 16384 (Gym, AntMaze).
  - Dropout 0.1 on GCSL and Kitchen, 0 on Gym and AntMaze.
  - Reward target 110 (medium-expert and others) down to 40 (random, halfcheetah-medium, halfcheetah-medium-replay).
  - Policy output: categorical (GCSL) or unimodal Gaussian.
- **RvS lesson.** Network capacity (width) and a bit of dropout (p=0.1) matter. Validation loss is "not a reliable approach for hyperparameter tuning" [paper].
- **Failure modes.**
  - RvS-R "fails to interpolate" (Fig. 6 title) [paper].
  - UDRL's agent "may not reliably obey commands desiring low returns" when only top-$Z$ trajectories are kept [paper].
  - See §2.17.
- **Worked example (UDRL command).**
  - Rewards $r_0..r_4=[1,0,2,0,3]$, $t_1=1$, $t_2=4$.
  - $d^r=r_1+r_2+r_3+r_4=5$, $d^h=3$. Training pair: $(s_1,(5,3))\to a_1$.

### 2.13 Model-based offline RL: MOPO and MOReL (brief)
- **MOPO.**
  - Ref: Yu, Thomas, Yu, Ermon, Zou, Levine, Finn, Ma, arXiv 2005.13239v6.
  - Code: tianheyu927/mopo (MIT).
  - Reward penalty: $\tilde r(s,a)=r(s,a)-\lambda\,u(s,a)$.
  - Theory: $\lambda=\gamma c$ and $\eta_M(\pi)\ge\eta_{\tilde M}(\pi)$ (return in the penalized model lower-bounds the true return) [paper].
  - Practical estimator: $u(s,a)=\max_{i=1..N}\|\Sigma^i_\phi(s,a)\|_F$, the maximum standard deviation across an ensemble. The paper notes it "lacks theoretical guarantees" [paper].
  - Algorithm 1: define $\tilde r$ and the MDP $\tilde M$ with learned dynamics; run any RL algorithm to convergence on $\tilde M$ [paper].
  - Defaults: 7-model ensemble, best 5 chosen on 1000 held-out transitions; 4-layer, 200-unit networks with spectral normalization; SAC batch 256. Search $(h,\lambda)\in\{1,5\}^2$; e.g. hopper-medium $(h,\lambda)=(5,5)$ [paper Table 6].
  - Failure modes: sensitive to $(h,\lambda)$ and to the uncertainty heuristic.
  - Worked: $r=1$, $\lambda=1$, $u=0.3$ gives $\tilde r=0.7$.
- **MOReL.**
  - Ref: Kidambi, Rajeswaran, Netrapalli, Joachims, arXiv 2005.05951v3.
  - Code: none found.
  - Algorithm 1 [paper]:
    1. Learn dynamics $\hat P$.
    2. Build an $\alpha$-USAD (unknown state-action detector).
    3. Build the pessimistic MDP $\hat M_p=\{S\cup\mathrm{HALT},A,r_p,\hat P_p,\hat\rho_0,\gamma\}$.
    4. Optionally estimate the behavior policy.
    5. Run a planner (NPG in the paper) in $\hat M_p$.
  - Unknown regions force a transition to a low-reward absorbing HALT state [paper Fig. 1c].
  - [recall, not extracted] The USAD flags a pair as unknown when ensemble disagreement exceeds a threshold, and the HALT reward is $-\kappa$. Definitions 1–2 and the threshold values need verification.
  - The paper notes naive model-based RL fails by exploiting model errors (Fig. 3, Fig. 6).
  - Data: offline.

### 2.14 Bandits and contextual bandits (brief)
- [book Ch. 2]: §2.7 UCB, §2.8 gradient bandits, §2.9 Associative Search (Contextual Bandits).
- **Bandit** = one-step decision: no state transition, so no bootstrapping.
- **Sample-average update** [book]: $Q_{n+1}=Q_n+\tfrac1n(R_n-Q_n)$.
- **Contextual bandit**: the reward depends on a context but actions do not change the next context.
- **LinUCB** (Li, Chu, Langford, Schapire, arXiv 1003.0146v2, "A Contextual-Bandit Approach to Personalized News Article Recommendation").
  - Only input parameter is $\alpha$; picks the arm with the highest upper confidence bound.
  - Regret $\tilde O(\sqrt{KdT})$ for fixed $K$ arms [paper].
  - The Algorithm 1 listing was not extracted, so [recall]: $A_a=I_d,\ b_a=0$; $\hat\theta_a=A_a^{-1}b_a$; pick $\arg\max_a\hat\theta_a^\top x+\alpha\sqrt{x^\top A_a^{-1}x}$; then $A_a\mathrel{+}=xx^\top$, $b_a\mathrel{+}=rx$.
- **Worked examples.**
  - Sample average: $Q=2$ after 3 pulls, new reward 5, so $Q_4=2+\tfrac14(5-2)=2.75$.
  - LinUCB, $d=2$, $x=[1,0]$, one reward of 1: $A=\mathrm{diag}(2,1)$, $b=[1,0]$, $\hat\theta=[.5,0]$, score $=0.5+\alpha\sqrt{.5}$. For $\alpha=1$ this is 1.2071.
- **Why it matters here** [inferred]: DT conditioning on return makes a decision model look like a contextual-bandit policy at each step, but the actions change future states, so bandit logic does not carry over.

### 2.15 Decision Transformer and how it differs
- **Ref.** Chen, Lu, Rajeswaran, Lee, Grover, Laskin, Abbeel, Srinivas, Mordatch, "Decision Transformer: RL via Sequence Modeling", arXiv 2106.01345v2.
- **Code.** kzl/decision-transformer (MIT).
- **Method** [paper].
  - Last $K$ timesteps give $3K$ tokens (return-to-go, state, action).
  - A linear embedding layer per modality plus a learned per-timestep positional embedding.
  - Causal GPT. Continuous actions use an L2 loss.
- **Algorithm** [paper, pseudocode figure]:
  1. Training: for $(R,s,a,t)$ in the dataloader, run `DecisionTransformer(R,s,a,t)` and take $\mathrm{mean}((a_{pred}-a)^2)$.
  2. Evaluation: set `target_return` (e.g. 1), reset the environment, and while not done call `DecisionTransformer(...)[-1]`.
  3. Step the environment and append the new tokens to the sequence.
  4. Decrement the target by the achieved reward.
- **Data.** Offline trajectories. No online interaction.
- **Defaults, Gym (paper Table 9; code defaults agree):**
  - 3 layers, 1 head, embed dim 128, ReLU, batch 64.
  - Context $K=20$ (5 for Reacher).
  - RTG conditioning 6000 (HalfCheetah), 3600 (Hopper), 5000 (Walker), 50 (Reacher).
  - Dropout 0.1, lr 1e-4, grad-clip 0.25, weight decay 1e-4, linear warmup for the first $10^5$ steps (code default `--warmup_steps 10000`).
- **Defaults, Atari (paper Table 8):**
  - 6 layers, 8 heads, embed 128.
  - Batch 512 (Pong) or 128 (Breakout, Qbert, Seaquest).
  - $K=50$ (Pong) or 30 (others, partly truncated in extraction).
  - Conditioning on 1× or 5× the dataset max return.
- **Code defaults** [code: `gym/experiment.py`]: `K=20, batch_size=64, embed_dim=128, n_layer=3, n_head=1, dropout=0.1, lr=1e-4, wd=1e-4, warmup_steps=10000, num_eval_episodes=100`.
- **How it differs from value-based RL.**
  - No bootstrapping: "bypass the need for bootstrapping for long term credit assignment – thereby avoiding one of the 'deadly triad'." No discounting needed [paper §1].
  - **No TD target, no Q-function to exploit.** The paper's conjecture (§5.7): TD methods "optimize a learned function" and so exploit its errors; DT "does not require explicit optimization using learned functions as objectives", hence no pessimism or regularization is needed [paper].
  - **Credit assignment** via attention over the context, not value backup [paper §1, §5.4].
  - **Trajectory stitching.** In the shortest-path example, 15.8% of generated paths are original, stitched from sub-optimal segments [paper App. A.3]. But later work shows DT lacks reliable stitching:
    - QDT (Yamagata, Khalil, Santos-Rodriguez, arXiv 2209.03993v4): "DT lacks stitching ability" [paper abstract].
    - RCSL analysis (Brandfonbrener et al., 2206.01079v3): "RCSL (but not DP) requires nearly deterministic dynamics … knowledge of the proper value to condition on, and … the conditioning value to be supported by the distribution of returns in the dataset" [paper].
    - Stochastic environments (Paster, McIlraith, Ba, 2205.15967v2): conditioning on a return can fail because "trajectories that result in a return may have only achieved that return due to luck" [paper]. Dichotomy of Control (Yang et al., 2210.13435v1) addresses the same issue [paper].
    - Bhargava et al., 2305.14550v3: DT is more robust in sparse-reward / low-quality data; CQL is better with high stochasticity and low data [paper abstract].
    - [inferred] Value-based methods (CQL, IQL) stitch by propagating values across trajectories; the IQL paper (Fig. 3) says τ=0.9 is "crucial for antmaze tasks that require dynamical programming ('stitching')" [paper].
- **Failure modes.**
  - Stitching and stochasticity (above).
  - Return-to-go target choice is hand-picked per environment (Table 9).
  - Evaluation needs a reachable target (Fig. 4 shows achieved return tracking target).
  - Related: Trajectory Transformer (Janner, Li, Levine, arXiv 2106.02039v4, MIT code) uses beam search; Generalized DT (2111.10364v3).
- **Worked example A — tokens and stitching.**
  - $K=2$ gives $3K=6$ tokens: $(\hat R_1,s_1,a_1,\hat R_2,s_2,a_2)$.
  - Stitching toy: $\tau_A: s_0\xrightarrow{a}s_1\xrightarrow{b}\text{end}$ with rewards $(0,0)$. $\tau_B: s_x\xrightarrow{c}s_1\xrightarrow{d}\text{goal}$ with rewards $(0,10)$.
  - Q-learning (γ=0.9): $Q(s_1,d)=10$, so $Q(s_0,a)=0.9\cdot10=9$. It stitches $s_0\to a\to s_1\to d$.
  - DT conditioned on $\hat R=10$ at $s_0$ has no data with that (state, RTG) pair, so it is out-of-support. [inferred, illustrative]
- **Worked example B — D4RL normalized score.** Score 60 with random 0 and expert 100 gives 60.0 (CQL's Table 1 reports hopper-medium at 58.0, BC 29.0).

## 3. Algorithm-family comparison (data regime)

| Method | Data regime | Bootstraps? | Needs Q? |
|---|---|---|---|
| BC / RvS / DT / UDRL | offline (UDRL also online) | no | no |
| DQN, SAC, TD3 | online off-policy (replay) | yes | yes |
| PPO | online on-policy | via critic baseline / GAE | V only |
| BCQ, BEAR, CQL, TD3+BC | offline | yes | yes |
| IQL | offline (+ online fine-tune) | yes, in-sample (SARSA-like) | yes |
| AWAC | offline + online | yes | yes |
| MOPO, MOReL | offline, model-based | via model rollouts | yes (inside RL step) |

## 4. Official figures / diagrams / GIFs per topic

URL notes: ar5iv assets are `https://ar5iv.labs.arxiv.org/html/<id>/assets/...`. Captions are quoted from the extracted text.

- **Agent–environment loop**
  - Spinning Up `https://spinningup.openai.com/en/latest/_images/rl_diagram_transparent_bg.png` (Part 1). Teaches the observe → act → reward loop.
  - Sutton & Barto Fig. 3.1 [recall, numbering not verified].
- **RL algorithm taxonomy** — Spinning Up `https://spinningup.openai.com/en/latest/_images/rl_algorithms_9_15.svg` (Part 2, "A Taxonomy of RL Algorithms").
- **Policy gradient, VPG, PPO, SAC** — Spinning Up pseudocode is embedded as rendered images whose alt text holds the full LaTeX (VPG, PPO-Clip and SAC pages).
- **PPO** — Paper Fig. 1 (arXiv PDF): $L^{CLIP}$ as a function of $r$ for $A>0$ and $A<0$. Teaches the one-sided clipping.
- **Offline RL concept**
  - Levine et al. Fig. 1: "Pictorial illustration of classic online reinforcement learning (a), classic off-policy RL (b), and offline RL (c)".
  - Levine Fig. 2: "Performance of SAC … in the offline setting". Teaches overestimation and collapse offline.
  - Levine Fig. 3: support versus distribution constraints on a 1D lineworld.
  - Levine Fig. 4: exploiting compositional structure in Maze2D (stitching).
  - BAIR blog `https://bair.berkeley.edu/blog/2020/12/07/offline/`: Fig. 1 "Overestimation of unseen, out-of-distribution outcomes when standard off-policy deep RL algorithms (e.g., SAC) are trained on offline datasets"; Fig. 2 shows the CQL lower-bound idea; Fig. 3 shows the one-line change to the Q objective. The blog also hosts GIFs of robot grasping from offline data (drawer-grasp GIFs on `paper-attachments.dropbox.com`).
- **BEAR** — Fig. 2 (gridworld.png): "Visualized error propagation in Q-learning for various choices of the constraint set". Teaches how constraints limit error spread.
- **CQL** — Fig. 1: CQL vs QR-DQN vs REM on Atari with the first 20% of samples. Fig. 2: $\Delta^k$ over training iterations on hopper-expert and hopper-medium (CQL mostly negative, BEAR mostly positive per the extracted caption).
- **BCQ** — Fig. 3: value estimates of BCQ, DDPG and DQN. Teaches that BCQ's values stay stable under off-policy data. Fig. 2: performance comparison.
- **IQL**
  - Fig. 1: asymmetric squared loss (left), expectiles of a normal distribution (center), conditional expectiles (right). Teaches how τ interpolates between mean and max.
  - Fig. 2 (umaze.png etc.): toy maze showing true $V^*$, one-step evaluation and IQL.
  - Fig. 3: larger τ is crucial for AntMaze.
- **AWAC** (`https://awacrl.github.io/`)
  - Site GIFs: `gifs/sim_pen.gif`, `sim_door.gif`, `sim_relocate.gif`, `real_claw.gif`, `real_drawer.gif`, `real_hand.gif`; `fig1.png` is the teaser.
  - Paper Fig. 1: filmstrip of a dexterous manipulation task. Fig. 2: offline pre-training then online fine-tuning.
- **TD3+BC** — Fig. 4 learning curves; Fig. 5 ablations ("TD3+λ+BC+Norm"); Fig. 6 sensitivity to α.
- **DT**
  - Fig. 1: architecture (modality-specific linear embeddings).
  - Fig. 2: graph shortest-path toy (random-walk data with per-node returns-to-go).
  - Fig. 3: DT vs CQL vs BC across Atari, Gym and Minigrid.
  - Fig. 4: achieved return vs target return.
  - Fig. 5: attention weights and predicted return probabilities.
  - Fig. 6: histogram of steps to the goal. Teaches stitching versus random walks versus optimal.
  - Project page: `https://sites.google.com/berkeley.edu/decision-transformer` (images only; no GIF found).
- **RvS** — Fig. 2: (a) the replay-buffer input and outcome ω, (b) hindsight relabelling. Fig. 3: capacity and regularization. Fig. 4: categorical vs Gaussian outputs; validation loss only loosely tracks performance. Fig. 6: "A failure to interpolate".
- **UDRL** — Fig. 2: toy environment with four states.
- **MOPO** — Fig. 1: MBPO and SAC offline comparison. Fig. 2: halfcheetah-jump and ant-angle OOD environments.
- **MOReL** — Fig. 1: (a) offline RL paradigm, (b) the MOReL framework, (c) the pessimistic MDP with known/unknown regions and HALT. Fig. 2: task suite. Figs. 3–4: learning curves.
- **D4RL** — project page `https://sites.google.com/view/d4rl/home`; paper Fig. 4: Maze2D trajectories (umaze, medium, large).
- **Environments (GIFs)** — Gymnasium HalfCheetah docs: `https://gymnasium.farama.org/_images/half_cheetah.gif` (also `.png`). Action space Box(-1,1,(6,)), observation Box(-inf,inf,(17,)). Same docs pattern is available for Hopper and Walker2d [inferred, not checked].
- **Lines of code** — Not individually line-cited; I cite file paths.

## 5. Glossary (plain English, meaning unchanged)
- **Agent / environment:** the decision-maker and everything it interacts with.
- **State $s$:** what is needed to decide; **observation:** what the agent actually sees (a POMDP hides the state).
- **Action $a$:** the choice made.
- **Reward $r$:** the immediate scalar feedback.
- **Policy $\pi(a|s)$:** the rule that picks actions. **Behavior policy $\pi_\beta$:** whoever made the data.
- **Return $G_t$ / reward-to-go:** the sum of (discounted) rewards from now until the end. DT's RTG is undiscounted.
- **Discount $\gamma$:** how much later rewards count.
- **Value $V$, action-value $Q$:** the expected return from a state (or from a state and action) under a policy.
- **Advantage $A=Q-V$:** how much better an action is than the policy's average.
- **Bellman equation:** a value equals reward plus discounted value of the next step.
- **TD error $\delta$:** the gap between the current estimate and reward plus next estimate.
- **Bootstrapping:** updating an estimate using another estimate.
- **On-policy / off-policy:** learning from data made by the current policy / by a different one.
- **Online / offline RL:** learning while interacting / from a fixed dataset only.
- **Distribution shift:** the learned policy visits situations the data rarely or never contains.
- **OOD action:** an action not supported by the data at that state.
- **Extrapolation error:** value estimates for unseen state–actions being wrongly high or low.
- **Conservative / pessimistic:** deliberately underestimate what is not supported by data.
- **Behavior cloning:** copy the data's actions with supervised learning.
- **Trajectory stitching:** combining pieces of different trajectories into a better one that never appears in the data.
- **Deadly triad:** function approximation + bootstrapping + off-policy training; together they can diverge.
- **Expectile:** a statistic between the mean and the max, set by τ.
- **Contextual bandit:** one-step decisions where reward depends on a context.
- **Hindsight relabelling:** treat what actually happened as the "command" that would have produced it.

## 6. Not verified / open questions
- **DQN:** Extended Data Table 1 values (learning rate, target-update period, γ, replay start) not retrieved. deepmind/dqn license not determined beyond "none detected".
- **PPO:** eq. 9 (combined loss) not re-extracted; ar5iv for 1707.06347 is a stub, so values come from the arXiv PDF.
- **MOReL:** Definitions 1–2, the threshold values, κ and Appendix hyperparameters not extracted; no official code found.
- **UDRL:** Appendix D hyperparameters not read; no official code found (Schmidhuber-group repos not located).
- **BEAR:** paper's default for the minimum-weighting λ not extracted; the code marks `--lamda` and `--threshold` unused.
- **AWAC:** whether rlkit's `beta` equals paper λ unverified; paper's per-task λ appears to be 0.3 / 1.0 while the example script sweeps 2.
- **CQL code vs paper:** policy lr 1e-4 (code default) vs 3e-5 (paper); lagrange_thresh default 5.0 in argparse vs paper's 10.0 (MuJoCo). Which was used for reported numbers is unknown.
- **LinUCB:** the pseudocode box was not extracted; the steps above are from memory.
- **Venues** (ICML/NeurIPS/ICLR) are from memory except where the PDF header confirmed them.
- **Pomerleau 1989, Sutton et al. 1999, Watkins 1989:** not retrieved.
- **Sutton & Barto figure numbers** (3.1, backup diagrams) are not individually verified; equation numbers 3.8, 3.12, 3.14, 3.19, 3.20, 6.2, 6.5, 6.8, 13.5, 13.8 were found in PDF text.
- **Licenses:** "none detected" repos may still carry a README or paper-level terms. Dataset licenses (D4RL, Minari) were not examined.
- **DT online/fine-tune variants, EDAC, ReBRAC, Cal-QL:** only seen as names in the CORL description.
- **Open question for the lesson:** how much to show of the CQL, BEAR and IQL theory versus the practical objectives. I recommend the objectives plus the worked numbers above.
