# 00 Plan review: Decision models lesson (plan only, no research done)

PLAN STATUS (plan created) | Alignment: aligned, with scope gaps below
Requirements: REQ-01 official sources, REQ-02 official figures, REQ-03 numbers from code, REQ-04 atomic todos, REQ-05 always-on agents, REQ-06 Re-check gate, REQ-07 DT family + RL/offline-RL scope, REQ-08 end-to-end (models, configs, training, arch, data, use cases, working).
Gap: the user's ads-relevance context has no home in notes 01-04. Add a note 05 (or extend 02) and a todo for it.

## (a) Missing from scope
**Essential**
- Policy gradient, REINFORCE, actor-critic, GAE (prerequisite for PPO/SAC; note 02 skips it).
- Contextual bandits (LinUCB, Thompson) and **off-policy evaluation** (IPS, SNIPS, doubly robust), counterfactual/slate logging. This is the ads-relevance bridge. Offline RL cannot be judged without OPE.
- Why return-conditioned models fail or work: Brandfonbrener et al. 2022 (RCSL), Paster et al. 2022 ("You can't count on luck"), stitching critiques, Q-learning DT (QDT). Note 01 lists "critiques" but names none.
- LLM-era decision models: RLHF (InstructGPT: reward model + PPO), DPO, GRPO/RLVR (DeepSeekMath/R1). Reuses PPO and BC, so it fits the lesson.
- Offline benchmarks successors: Minari/D4RL status, RL Unplugged; Levine et al. 2020 offline-RL tutorial as the anchor source.

**Optional**
- World models: Dreamer v1-v3, MuZero, MOPO/MOReL (offline model-based). One chapter at most, since note 02 covers model-based "briefly".
- Diffusion Policy, pi0/VLA (extends RT-1/2), Hierarchical/Elastic DT, "Can Wikipedia help offline RL" (LLM-pretrained DT).
- Agents (ReAct, tool use) as decision-making: mention only, label as non-RL.
- Ads-specific: SlateQ, YouTube top-K off-policy REINFORCE (Chen 2019), auto-bidding with DT/generative models (AuctionNet/GAS). **Verify each exists and its claims before use.**

## (b) Chapter structure (prerequisite order)
1. Decision problem and MDP. Goal: state, action, reward, return. Lab: gridworld rollout, tweak gamma. Figure: Sutton and Barto MDP diagram (check licence).
2. Value, Bellman, TD, DQN. Goal: backup intuition. Lab: step Bellman updates on toy grid (toy numbers, labelled). Figure: DQN paper architecture.
3. Policy gradient to PPO/SAC. Goal: why actor-critic. Lab: clip-ratio slider. Figures: PPO and SAC paper algorithm boxes.
4. Bandits and OPE. Goal: logged-data estimation. Lab: IPS vs DR on a synthetic ad-click log. Figure: none official, so label as original.
5. Offline RL problem. Goal: distribution shift, extrapolation error. Lab: BC vs Q-max on fixed dataset. Figures: BCQ, CQL, IQL schematic.
6. Offline algorithms: BCQ/BEAR/CQL/IQL/AWAC/TD3+BC/RvS. Goal: one-line penalty per method. Lab: regulariser slider on a toy dataset.
7. Decision Transformer. Goal: RL as sequence modelling. Lab: RTG token stream, change target return, step the CPU-verified forward pass. Figures: DT paper Fig 1 and architecture figure.
8. Data and eval: D4RL, Atari replay, normalised score, configs. Lab: dataset quality filter vs DT/BC. Figures: D4RL environment images.
9. DT family: TT, Online DT, Prompt-DT, Generalized DT, UDRL, EDT, Multi-Game DT, Gato. Goal: what each changes. Lab: compare-table with filters (config, tokens, training). Official figures per paper.
10. Generative/scalable decision models: Diffuser/Decision Diffuser, Decision Mamba, Q-Transformer, RT-1/2. Lab: diffusion denoise step on a 2D path. Figures: respective papers.
11. Critiques and when to use what. Goal: decision guide (DT vs CQL/IQL). Lab: interactive checklist. Figure: none.
12. LLM-era and ads: RLHF/DPO/GRPO, then bandit/offline RL for ads. Lab: DPO loss vs reward-model PPO toggle.

Verify figure numbers in the PDFs. Never cite from memory.

## (c) Hallucination risks and checks
- Mixing paper-reported scores across D4RL versions (v0/v2) and seeds. Check: tabulate per paper with version, never rank across sources.
- Hyperparameters and param counts (DT layers/heads/embedding, RT-1 35M, Gato 1.2B) quoted from memory. Check: take from configs/code at recorded commits; tag real/derived/toy.
- Name collisions: Diffuser vs Decision Diffuser, EDT (Elastic vs "Efficient"), Generalized vs Online DT. Check: canonical title, arXiv ID, year, first author in the claim ledger.
- Closed models (Gato, RT-2, Q-Transformer): no code numbers. Label paper-only.
- Algorithm-to-property attributions (e.g. "CQL = pessimism, IQL = no OOD queries"). Check: quote the paper's own equation.
- Toy-lab numbers mistaken for evidence. Check: toy badge on every lab output.
- Agent-note claims: Re-check must reopen the primary source, not the note.

## (d) Tier recommendation
**Tier 2, single-file build** (starter, opens from file://). Reason: 12 chapters with linked shared state (selected model, dataset quality, target return, step) exceed the Tier 0 limit of ~1,500 script lines. Layers: 01 shell, 02 controls, 03 state, 05 charts, 09 motion, 10 worker (only if the toy RL sim blocks the UI). Skip 04 (use official SVG figures), 06, 07, 08. Tier 3 not justified. The Critic must challenge the worker layer. State gzip size (target 300-600 KB) and the probe receipt.
