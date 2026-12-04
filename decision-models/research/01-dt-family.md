# Decision Transformer family — source-grounded research note

Scope: sequence-modeling approaches to decision making / RL. Written for a later interactive lesson.
Read date: 2026-11-20. Method: arXiv abs pages (version/date), ar5iv/arXiv-HTML full text, official GitHub repos (GitHub API for license; raw files for code), official project pages.

**Claim tags**: `[paper]` = stated in the paper (section/table/figure cited); `[code]` = read in the official repo; `[blog]` = official project page / blog; `[inferred]` = my deduction, NOT a source fact; `[not read]` = I did not retrieve it.

**Reading caveats (apply everywhere)**
- Papers were read through the ar5iv / arxiv.org/html text renders, not the PDFs. Numbering of tables/figures follows the render. Page numbers were not available; I cite section / table / figure / equation numbers instead.
- The abs page gives the latest version; ar5iv normally renders the latest version, so "version read" below = latest version listed on abs page `[inferred]`.
- Code citations are file + identifier. I did not capture line numbers (raw files were piped through filters), so there are no `:line-range` citations for code.
- Image/video licenses were not checked. Code licenses come from the GitHub API `license.spdx_id`.

---

## 0. Timeline (arXiv first-submission dates, from abs pages)

| Date | Work | Role in the story |
|---|---|---|
| 2019-12-05 | UDRL: Schmidhuber 1912.02875; Srivastava et al. 1912.02877 | Precursor: commands (return, horizon) -> action by supervised learning |
| 2019-12-31 | Reward-Conditioned Policies (Kumar, Peng, Levine) 1912.13465 | Precursor: policy conditioned on reward/advantage, weighted max-likelihood |
| 2021-06-02 | **Decision Transformer** 2106.01345 | GPT over (RTG, s, a); RL as conditional sequence modeling |
| 2021-06-03 | **Trajectory Transformer** 2106.02039 | GPT over discretized (s, a, r, RTG); plan with beam search |
| 2021-10-12 | StARformer 2110.06206 | Step + Sequence transformer for visual RL |
| 2021-11-19 | Generalized DT / HIM 2111.10364 | Unifying view: hindsight information matching |
| 2021-12-20 | RvS (Emmons et al.) 2112.10751 | A 2-layer MLP matches DT-style methods |
| 2022-02-11 | **Online DT** 2202.05607 | Offline pretrain + online finetune via entropy-constrained NLL |
| 2022-05-12 | **Gato** 2205.06175 | One 1.2B transformer, 604 tasks, flat token stream |
| 2022-05-20 | **Diffuser** 2205.09991 | Plan by denoising whole trajectory; guidance = reward gradient |
| 2022-05-30 | **Multi-Game DT** 2205.15241 | Atari generalist; sample "expert" RTG from the model |
| 2022-05-31 | ESPER 2205.15967 | Why RTG conditioning fails in stochastic envs |
| 2022-06-02 | Brandfonbrener et al. 2206.01079 | Theory of when RCSL works |
| 2022-06-27 | Prompt-DT 2206.13499 | Trajectory prompts for few-shot generalization |
| 2022-09-08 | QDT 2209.03993 | Relabel RTG with Q-learning to restore stitching |
| 2022-10-24/25 | Dichotomy of Control 2210.13435; Algorithm Distillation 2210.14215 | Stochasticity fix; in-context RL |
| 2022-11-28 | **Decision Diffuser** 2211.15657 | Diffuse states only + inverse dynamics + classifier-free guidance |
| 2022-12-13 | **RT-1** 2212.06817 | Transformer robot policy, 256-bin action tokens |
| 2023-03-07 | Diffusion Policy 2303.04137 | Action diffusion for visuomotor policies |
| 2023-04-17 | Hyper-DT 2304.08487 | Hyper-network adapter for fast adaptation |
| 2023-05-23 | Bhargava et al. 2305.14550 | When to prefer DT vs CQL vs BC |
| 2023-06-08 | Decision S4 2306.05167 | S4 state-space layers instead of attention |
| 2023-06-26 | DPT 2306.14892 | Supervised pretraining -> in-context RL |
| 2023-07-05 | **Elastic DT** 2307.02484 | Variable history length at inference for stitching |
| 2023-07-28 | **RT-2** 2307.15818 | VLM fine-tuned to emit action tokens |
| 2023-09-18 | **Q-Transformer** 2309.10150 | Autoregressive per-dimension Q-learning |
| 2023-10-04 | Decision ConvFormer 2310.03022 | Attention replaced by local convolution filters |
| 2024-03-29 | Decision Mamba (Ota) 2403.19925 | Mamba block as DT token mixer |
| 2024-05-20 | DeMa (Dai et al.) 2405.12094 | "Is Mamba compatible with trajectory optimization?" |

---

## 1. Comparison table

| Model | Conditioning signal | Planning vs policy | Actions | Context | Main strength | Main limit |
|---|---|---|---|---|---|---|
| UDRL / RCP | desired return (+ horizon) / reward or advantage Z | policy (no value fn in UDRL) | both | K=1 (state only) | simplest "RL as SL" | no sequence context; needs online data loop |
| **DT** | return-to-go (RTG) per step | policy | both (CE or MSE) | K=20 Gym, K=30/50 Atari (3K tokens) | simple, matches CQL on D4RL/Atari; sparse reward | no stitching; RTG meaningless in stochastic envs (see §16) |
| **TT** | none for IL; reward+RTG as search heuristic | **planning** (beam search) | discretized (V bins/dim) | few transitions (`max_context_transitions`=5 [code]) | strong long-horizon prediction; works with Q as heuristic (AntMaze) | slow planning; token count T(N+M+1) |
| **ODT** | initial RTG (fixed, scaled); relabeled in hindsight | policy | continuous (Gaussian NLL) | K=20, eval ctx 1-20 | online finetuning with SL only | needs RTG heuristics; NC license |
| **EDT** | RTG sampled with expert-prior; history length chosen by max-return head | policy (inference-time truncation) | both | up to 20 (D4RL) / 30 (Atari) | trajectory stitching without DP | extra search at inference (step delta) |
| **MGDT** | RTG sampled from model with kappa=10 (no human target) | policy | discrete (Atari) | 4 frames, 156 tokens | multi-game generalist, scaling, fast finetune | image patches only, discrete actions |
| **Gato** | prompt (demo) / task via context | policy | discrete + continuous (1024 bins) | 1024 tokens | 604 tasks, one set of weights | below expert on many tasks; no code released [not found] |
| **Diffuser** | reward-gradient guidance / inpainting for goals | **planning** (whole-trajectory denoising) | continuous (joint with state) | horizon 32 [code] | non-autoregressive; compositional (stitch, new rewards) | slow (iterative); needs separate value J_phi |
| **Decision Diffuser** | return/constraint/skill via classifier-free guidance | planning (states) + inverse dynamics | continuous (via f_phi) | horizon H + last C states | no Q needed; constraints composable | still iterative sampling |
| **Q-Transformer** | none; Q-values per action bin | value-based (policy = argmax Q) | discretized per-dimension | history window w | offline RL w/ mixed-quality real data | discretization; real-robot compute |
| **RT-1** | language instruction (FiLM) | policy (BC) | 256 bins x 11 dims | 6 images -> 48 tokens | real-time (3 Hz), 97% seen tasks | imitation only; needs demos |
| **RT-2** | language instruction (VLM prompt) | policy (BC, co-finetuned) | 256 bins as text tokens | VLM context | web-knowledge transfer, emergent skills | 1-3 Hz (55B) |
| Prompt-DT | RTG + trajectory prompt | policy | continuous | K=20 + prompt (K*=2..15) | few-shot, no finetuning | needs few-shot demos |
| QDT | RTG relabeled by Q/V | policy | both | DT's | restores stitching | needs CQL/Q training; benchmark-comparability caveats |
| GDT | any hindsight stat I^Phi(tau) | policy | continuous | DT's | unifies HER/DT/SMM/one-shot IL | variants evaluated on MuJoCo only |
| StARformer | RTG | policy | both | longer sequences OK | image-based RL | more complex architecture |
| Decision S4 / Mamba | RTG (DT format) | policy | both | long / recurrent | fewer params, recurrence | Ota: ~DT-level not better (Tables 1-2) |

---

## 2. Decision Transformer (DT)

- **Title**: Decision Transformer: Reinforcement Learning via Sequence Modeling. **Authors**: Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Michael Laskin, Pieter Abbeel, Aravind Srinivas, Igor Mordatch. **Year**: 2021 (NeurIPS). **arXiv**: 2106.01345, v2 (last revised 24 Jun 2021) `[paper abs page]`.
- **Code**: https://github.com/kzl/decision-transformer — MIT (GitHub API). Gym code uses HuggingFace Transformers GPT2; Atari code builds on minGPT `[paper App. A.1, A.2.1]`.
- **Project page** `[blog]`: https://sites.google.com/berkeley.edu/decision-transformer (abstract + embedded images; 4 hosted images found; captions not retrieved `[not read]`).
- **Problem**: offline RL without Bellman backups/policy gradients; cast it as conditional autoregressive sequence modeling, "output the optimal actions by leveraging a causally masked Transformer" `[paper abstract]`.
- **Token format** `[paper §3, Eq. 2]`: $\tau=(\widehat{R}_{1},s_{1},a_{1},\widehat{R}_{2},s_{2},a_{2},\dots,\widehat{R}_{T},s_{T},a_{T})$, with $\widehat{R}_{t}=\sum_{t^{\prime}=t}^{T}r_{t^{\prime}}$. Last $K$ timesteps -> $3K$ tokens (one per modality). Shapes `[code]` (`decision_transformer.py`, `forward`): states `(B,K,state_dim)`, actions `(B,K,act_dim)`, rtg `(B,K,1)`, timesteps `(B,K)`; stacked to `(B,3K,hidden)`.
- **Embeddings** `[paper §3]`: a linear layer per modality (+ layer norm); conv encoder for images; learned *per-timestep* embedding added to all three tokens of a timestep ("not per-token"). `[code]`: `embed_timestep = nn.Embedding(max_ep_len, hidden)`, `embed_return = Linear(1,hidden)`, `embed_state`, `embed_action`; a single `embed_ln = LayerNorm` is applied after stacking; the HF GPT2 positional embedding is removed.
- **Architecture**: GPT, causal mask. Gym `[paper Table 9]`: 3 layers, 1 head, embed 128, ReLU, dropout 0.1, K=20 (Reacher K=5), batch 64, lr 1e-4, weight decay 1e-4, grad-clip 0.25, AdamW, 1e5 gradient steps, "Linear warmup for first 10^5 training steps". Atari `[paper Table 8]`: 6 layers, 8 heads, embed 128, batch 512 (Pong)/128 (others), K=30 (Pong K=50), RTG conditioning 90 Breakout / 2500 Qbert / 20 Pong / 1450 Seaquest (≈1× or 5× dataset max), GeLU (ReLU in encoder), encoder channels 32,64,64 filters 8x8,4x4,3x3 strides 4,2,1, max epochs 5, dropout 0.1, lr 6e-4, Adam betas (0.9,0.95), grad clip 1.0, weight decay 0.1, warmup tokens 512*20, final tokens 2*500000*K. (Atari uses Tanh instead of LayerNorm after embedding `[paper A.1]`.)
- **Loss** `[paper §3 Training + Alg. 1]`: only the head on $s_t$ predicts $a_t$; cross-entropy (discrete) or MSE (continuous), averaged over timesteps. Alg. 1 pseudocode: `loss = mean((a_preds - a)**2)`. States/RTG are not predicted ("did not find predicting the states or returns-to-go to improve performance"); predicting RTG used in Key-to-Door critic study (§5.4). `[code]` (`seq_trainer.py`): `loss_fn = lambda ... torch.mean((a_hat - a)**2)` over masked (non-padding) positions; `experiment.py` passes `target_return=target_rew/scale`.
- **Inference** `[paper §3, Alg. 1]`: choose target return (e.g. 1 for success) + initial state; sample action; execute; "decrement the target return by the achieved reward": `R = R + [R[-1] - r]`, append `s, a, t`, keep last K. `[code]` (`evaluate_episodes.py`, `evaluate_episode_rtg`): `pred_return = target_return[0,-1] - (reward/scale)`; left-pads with zeros + attention mask when history < K (`get_action`). Gym envs use `scale=1000`, `max_ep_len=1000` (reacher `scale=10`, `max_ep_len=100`) `[code experiment.py]`.
- **Datasets/benchmarks and numbers**:
  - Atari (1% DQN-replay, 500k of 50M transitions; 3 seeds), gamer-normalized, `[paper Table 1]`: Breakout DT 267.5±97.5 vs CQL 211.1; Qbert DT 15.4±11.4 vs CQL 104.2; Pong DT 106.1±8.1 vs CQL 111.9; Seaquest DT 2.5±0.4 vs CQL 1.7. (Raw scores Table 12: e.g. Breakout 76.9, Qbert 2215.8, Pong 17.1, Seaquest 1129.3.) BC (same net, no RTG): 138.9 / 17.3 / 85.2 / 2.1.
  - D4RL Gym `[paper Table 2]`: Average (without Reacher) DT 74.7, CQL 63.9, BEAR 48.2, BRAC-v 36.9, AWR 34.3, BC 46.4 (as printed); Average (all settings) DT 69.2, CQL 54.2, BC 47.7 (as printed). `[computed]` from the BC column of the same table, BC is 47.7 without Reacher and 46.4 with Reacher, so the paper's two printed BC averages look swapped [critic-1 M1]; do not quote 46.4 as the 9-task BC average. Examples: medium-expert HalfCheetah 86.8±1.3, Hopper 107.6±1.8, Walker 108.1±0.2.
  - %BC vs DT `[Table 3 (Gym), Tables 4/13 (Atari)]`; Context length ablation `[Table 5]` (longer K better); Key-to-Door success `[Table 6]` (hindsight methods succeed, TD struggles); delayed-reward D4RL `[Table 7]`.
- **Strengths**: matches CQL without dynamic programming; works with sparse/delayed reward (Table 6/7); RTG tokens act as a prompt ("selecting the desired return tokens") `[paper Fig. 1 caption]`; can extrapolate beyond dataset max RTG on some Atari games (Seaquest) `[paper §5.2, Fig. 4]`.
- **Limits**: shortest-path illustration (Fig. 2/App.) reports that 15.8% of generated paths are original stitched paths and the rest copy segments seen in the data; the paper gives this as one reason for its favourable result, not as a stated limit `[paper App. A.3]` [corrected after critic-1 M8]; later critiques (§16-17).
- **Replaced/improved**: TD-learning offline RL (CQL, BEAR, BRAC) as a recipe, and "K=1 MLP" RCP (paper says K=1 is worse, §5.3) `[paper §6 related work]`.
- **Paper vs code disagreements** `[paper vs code]`: (1) Table 9 says LR warmup for 1e5 steps, `experiment.py` default `--warmup_steps 10000`. (2) Code applies `Tanh` to the action head by default (`action_tanh=True`); paper text doesn't mention it. (3) Paper says layer-norm after each modality embedding; code applies one `LayerNorm` after interleaving. (4) Code scales RTG by `scale` and left-pads; not in paper. (5) Paper Atari details (minGPT) live in `atari/` which I did not read `[not read]`.
- **Official figures** (arXiv): Fig. 1 architecture (teaches: interleaved RTG/state/action tokens, causal mask); Fig. 2 shortest-path graph example (teaches: return-conditioned generation / stitching intuition); Fig. 3 aggregate results Atari/Gym/Minigrid; Fig. 4 sampled return vs target return (teaches: RTG as a control knob, extrapolation); Fig. 5 Key-to-Door return/attention (teaches: credit assignment via attention). Third-party-but-official-ecosystem `[blog]`: Hugging Face blog https://huggingface.co/blog/decision-transformers has `offlinevsonlinerl.gif`, `dt-architecture.gif`, `results-dt.png` (asset paths found; captions not read). BAIR blog URL I tried (bair.berkeley.edu/blog/2021/06/25/decision-transformer/) returns 404.

---

## 3. Trajectory Transformer (TT)

- **Title**: Offline Reinforcement Learning as One Big Sequence Modeling Problem. **Authors**: Michael Janner, Qiyang Li, Sergey Levine. **Year**: 2021 (NeurIPS). **arXiv**: 2106.02039, v4 (29 Nov 2021).
- **Code**: https://github.com/jannerm/trajectory-transformer — MIT. **Page** `[blog]`: https://trajectory-transformer.github.io/ (media: `gif_transformer.mp4`, `gif_single_step.mp4`, `architecture.png`, `markov.png`, `striated.png`, rollout images; hosted at people.eecs.berkeley.edu/~janner/trajectory-transformer/).
- **Problem**: treat trajectories as unstructured token sequences; replace dynamics model + policy + critic with one sequence model decoded with beam search `[paper §1, §3]`.
- **Tokens** `[paper §3.1]`: $\tau=(\ldots,s_t^1,\ldots,s_t^N,a_t^1,\ldots,a_t^M,r_t,\ldots)$, each continuous dimension discretized independently -> sequence length $T(N+M+1)$. Uniform or quantile discretization (width $(\max s^i-\min s^i)/V$ for uniform). For offline RL a reward-to-go token is also added each transition ("augment each transition ... with reward-to-go") -> input vocab $V\times(N+M+2)$ with output logits over $V$ `[paper App. A]`.
- **Architecture** `[paper §3.1, App. A]`: GPT decoder, "four layers and four self-attention heads", token embed dim 128, dropout 0.1, batch 256, lr 2.5e-4 with linear warmup over 2000 updates, 80 epochs, V100 6-12 h. `[code config/offline.py]` differs: `n_embd: 32`, `learning_rate: 6e-4`, `n_epochs_ref: 50`, `N: 100` (vocab bins), `batch_size: 256`, `n_layer 4`, `n_head 4`, `discount 0.99`, `subsampled_sequence_length 10`, `action_weight 5`, `reward_weight 1`, `value_weight 1`, discretizer `QuantileDiscretizer`. **Disagreement paper vs code** is on lr (2.5e-4 vs 6e-4) and epochs (80 vs `n_epochs_ref` 50) only. **Embedding dim is NOT a disagreement**: `scripts/train.py:63` builds the model with `n_embd = args.n_embd * args.n_head` = 32 × 4 = 128, matching the paper `[code, verified on the cloned repo; corrected after critic-1 B1]`.
- **Loss** `[paper §3.1]` (teacher forcing):
  $\mathcal{L}(\tau)=\sum_{t=1}^{T}\Big(\sum_{i=1}^{N}\log P_{\theta}(s_{t}^{i}\mid\mathbf{s}_{t}^{<i},\tau_{<t})+\sum_{j=1}^{M}\log P_{\theta}(a_{t}^{j}\mid\mathbf{a}_{t}^{<j},\mathbf{s}_{t},\tau_{<t})+\log P_{\theta}(r_{t}\mid\mathbf{a}_{t},\mathbf{s}_{t},\tau_{<t})\Big)$. `[code]` adds per-token weights (`action_weight`=5 etc.).
- **Inference** `[paper §3.2, Alg. 1]`: beam search over tokens, $Y_t=\arg\max_{|Y|=B}\log P_\theta(Y|x)$. (i) Imitation: condition on current state; execute first action; replan (receding horizon). (ii) Goal-reaching: set goal state as the *first* token (anti-causal conditioning; Fig. 6). (iii) Offline RL: sample full transitions $(s,a,r,R)$ with likelihood beam search, keep sequences with highest cumulative reward + reward-to-go estimate; reward-to-go used "only as a heuristic". `[code plan]`: `horizon 15`, `beam_width 128`, `n_expand 2`, `plan_freq 1`, `max_context_transitions 5`, `cdf_act 0.6`.
- **No return conditioning**: there is no RTG input to condition on; RTG is *predicted* and used to rank beams `[paper §3.2]`.
- **Results** `[paper Table 1, D4RL locomotion v2]`: average over the table — BC 47.7, [col 2] 47.8, [col 3] 36.9, CQL 77.6, DT 74.7, TT(uniform) 72.6, TT(quantile) 78.9 (column headers for cols 2-3 not captured; ordering of TT columns `[inferred]`). Medium-Expert HalfCheetah TT(q) 95.0, Hopper 110.0, Walker 101.9. `[Table 2, AntMaze v0, sparse reward]`: BC 10.9, CQL 44.9, IQL 63.2, DT 11.8, **TT(+Q) 84.0** (Umaze 100.0, Medium-Play 93.3, Large-Diverse 60.0). 15 seeds (5 transformers x 3 trajectories).
- **Strengths**: long-horizon prediction with less compounding error than a feedforward ensemble (Fig. 2, Fig. 3); attention shows Markov-like and striated patterns (Fig. 4); can use a Q-function as search heuristic (Table 2).
- **Limits**: planning cost (beam 128 x horizon 15 per step `[code]`), discretization granularity (Appendix B discrete oracle), many tokens per step. [inferred] no RTG knob.
- **Improved/replaced**: single-step Gaussian dynamics models + shooting (PETS/MBOP), policy + critic separation `[paper §1, §2]`.
- **Official figures**: Fig. 1 architecture; Fig. 2 prediction visualization (humanoid rollouts, teaches compounding error); Fig. 3 error vs horizon (with discrete oracle); Fig. 4 attention patterns (Markov vs striated); Fig. 5 offline averages bar; Fig. 6 goal-reaching four-rooms (anti-causal conditioning). Page videos above.

---

## 4. Online Decision Transformer (ODT)

- **Title**: Online Decision Transformer. **Authors**: Qinqing Zheng, Amy Zhang, Aditya Grover. **Year**: 2022 (ICML). **arXiv**: 2202.05607, v2 (13 Jul 2022).
- **Code**: https://github.com/facebookresearch/online-dt — `LICENSE.md` is **CC BY-NC 4.0** ("Attribution-NonCommercial 4.0 International"; GitHub API reports NOASSERTION). No project page found `[not searched further]`.
- **Problem**: DT is offline only; ODT adds online finetuning (exploration) using only supervised/NLL training `[paper §1, §4]`.
- **Tokens**: same as DT: $(g_1,s_1,a_1,\ldots)$ with RTG $g_t=\sum_{t'=t}^{|\tau|}r_{t'}$ `[paper §3.1]`; rollouts decrement $g_{t+1}=g_t-r_t$.
- **Policy/loss** `[paper §4, Eq. 2-7]`: Gaussian with diagonal covariance,
  $\pi_\theta(a_t|\mathbf{s}_{-K,t},\mathbf{g}_{-K,t})=\mathcal{N}(\mu_\theta,\Sigma_\theta)$; NLL $J(\theta)=\tfrac1K\mathbb{E}[-\sum_{k=1}^K\log\pi_\theta(a_k|\mathbf{s}_{-K,k},\mathbf{g}_{-K,k})]$ (Eq. 3); entropy $H^{\mathcal{T}}_\theta[\mathbf a|\mathbf s,\mathbf g]$ (Eq. 4); constrained problem $\min_\theta J(\theta)\ \text{s.t.}\ H\ge\beta$ (Eq. 5); Lagrangian $L(\theta,\lambda)=J(\theta)+\lambda(\beta-H)$; $\theta$-step: $\min_\theta J(\theta)-\lambda H$ (Eq. 6); $\lambda$-step: $\min_{\lambda\ge0}\lambda(H-\beta)$ (Eq. 7). Target entropy $\beta$ = −(action dims) (SAC convention, App. C). DT's MSE objective is recovered when covariance is isotropic and fixed (§4, "special case").
- **Online loop** `[paper Alg. 1-2, §4.2]`: replay buffer of trajectories (FIFO) `[code replay_size 1000]`; roll out with *exploration RTG* $g_{online}$; **hindsight return relabeling** — replace RTG tokens by the actually achieved return-to-go before storing (Fig. 5.4 shows removing it saturates at suboptimal performance); then gradient updates. $g_{online}$ "a small, fixed scaling (set to 2 in our experiments) of the expert return" (§4.2); curriculum percentile heuristic worse (Fig. 5.3). `[code main.py]` defaults: `--online_rtg 7200`, `--eval_rtg 3600`, `--K 20`, `--embed_dim 512`, `--n_layer 4`, `--n_head 4`, `--dropout 0.1`, `--init_temperature 0.1`, `--batch_size 256`, `--learning_rate 1e-4`, `--weight_decay 5e-4`, `--warmup_steps 10000`, `--max_pretrain_iters 1` x `5000` updates, `--max_online_iters 1500`, `--num_online_rollouts 1`, `--num_updates_per_online_iter 300`. Domain-specific eval context length / positional embedding in paper Tables C.1/C.2 (captions appear swapped in render): e.g. hopper K_eval 20 with pos-emb, walker2d-medium K_eval 1 no pos-emb, antmaze 1 with pos-emb.
- **Results** `[paper Table 5.1]`: D4RL Gym + AntMaze, mean±std over 10 seeds, 10 eval trajectories (Gym) / 100 (AntMaze); online budget 200k samples. Text: IQL better after offline pretraining on most tasks; after finetuning ODT improves a lot; relative improvement of ODT is "~9x" IQL's on Gym; absolute performance similar; ODT matches IQL on Ant. (Cell values of Table 5.1 not extracted `[not read]`.)
- **Strengths**: end-to-end offline->online with one loss; stochastic policy + entropy constraint gives exploration; Fig. 4.1 shows NLL and entropy converge to β and λ→0; Fig. 4.2 return strongly correlated with $g_{eval}$ but saturates (~0.85 normalized for Hopper).
- **Limits**: sensitive to RTG heuristics (Figs. 5.2, 5.3); "embedding dimension 1024 performs much better than 512 for antmaze-umaze-diverse in finetuning" (App. C.2); NC license.
- **Improved**: DT (no exploration), AWAC/Lu et al. 2021 finetuning collapse `[paper §2]`.
- **Official figures**: Fig. 4.1 training dynamics (NLL/entropy/λ), Fig. 4.2 return vs g_eval, Fig. 5.1 stochastic vs deterministic stability, Fig. 5.2-5.4 RTG/relabeling ablations. No videos found.

---

## 5. Elastic Decision Transformer (EDT)

- **Title**: Elastic Decision Transformer. **Authors**: Yueh-Hua Wu, Xiaolong Wang, Masashi Hamaya. **Year**: 2023 (NeurIPS). **arXiv**: 2307.02484, v6 (20 Oct 2023).
- **Code**: https://github.com/kristery/Elastic-DT — MIT (found via GitHub search; linkage from the paper page `[not verified]`). **Page** `[blog]`: https://kristery.github.io/edt/ (videos `edt_teaser_long.mp4`, `vis_v4.mp4`, per-game clips; images `edt_motivation.png`, `edt_architecture_v2.png`; YouTube mraRMVB2rQE).
- **Problem**: DT "struggles with trajectory stitching"; EDT performs stitching *at inference* by choosing history length: long history if past was optimal, short if suboptimal `[paper abstract, §3.2]`.
- **Tokens** `[paper §3.1]`: $\tau=\langle\ldots,o^t,\hat R^t,a^t,\ldots\rangle$ — observation first, then return, then action (no reward token); plus a predicted *max return* $\tilde R$. Note: state-before-RTG ordering differs from DT (same as MGDT).
- **Objective** `[paper §3.3, Eq. 1-3]`: history-length rule $\arg\max_T \max_{\tau_T\in D}\hat R^t(\tau_T)$ (Eq. 1). Max approximated by expectile regression: $L_2^\alpha(u)=|\alpha-\mathbb 1(u<0)|u^2$, $\tilde R^t_T\approx\arg\min\mathbb E[L_2^\alpha(\tilde R^t(\tau_T)-\hat R^t)]$ (Eq. 2), $\alpha=0.99$. Total $\mathcal L_{EDT}=c_r\mathcal L_{return}+\mathcal L_{observation}+\mathcal L_{action}+\mathcal L_{max}$ (Eq. 3); observation & action MSE, return = cross-entropy over tokenized returns (bins), $c_r=0.001$ (Atari discrete actions: CE with weight $10c_r$).
- **Inference** `[paper §3.4, Alg. 1, Fig. 4]`: (1) for each candidate history length $i$ (stepping by $\delta$) estimate $\tilde R_i$; (2) truncate to the length with highest $\tilde R$; (3) predict action from truncated history. Expert-return sampling via Bayes: $P(R^t|\text{expert}^t,\ldots)\propto\exp(\kappa R^t)P(R^t)$ (Eq. 4), $\kappa=10$ (as in MGDT). $\delta=2$ in all experiments; best 4 in ablation (App. A.1, Fig. 6); example: T=20, δ=8 -> lengths 20,12,4.
- **Hyperparameters** `[paper App. hyperparameter table, two columns, presumably D4RL | Atari `[inferred]`]`: lr 1e-4, weight decay 1e-4, max history 20 | 30, κ 10, expectile 0.99, mixed precision, eval episodes 100 | 32, action-loss coeff 1 | 0.01, return-loss coeff 0.001, state-loss 1, max-loss 0.5, return bins 60 | 120, batch 256, top-85th-percentile logit sampling (return; action for Atari), δ=2.
- **Results** `[paper Table 1]` (D4RL, 5 seeds, 100 evals): columns DT, QDT, TS+BC, S4RL, IQL, EDT. Average over 6 locomotion sets: DT 52.5, QDT 45.5, TS+BC 56.3, S4RL 56.4, IQL 66.7, **EDT 63.4**. hopper-medium-replay EDT 89.0±8.3 vs DT 61.9; walker-medium-replay 74.8±4.9 vs DT 43.3; halfcheetah-medium-replay 37.8 vs DT 34.9. Ant: EDT medium 97.9±8.0, medium-replay 92.0±4.1, avg 94.9 (IQL 95.5). Multi-task (4 D4RL envs' medium-replay merged; 20 Atari games) shown in Fig. 1 / text; Atari raw scores Table 3 `[not read]`.
- **Strengths**: closes part of DT–Q-learning gap; no DP training. **Limits**: below IQL on D4RL average (63.4 vs 66.7); extra inference search; hyperparameter δ.
- **Official figures**: Fig. 1 medium-replay vs medium returns (stitching benefit); Fig. 2 architecture; Fig. 3 toy two-trajectory stitching (best intuitive teaching figure for stitching); Fig. 4 inference procedure; Figs. 5, 7, 8 history-length distributions; Fig. 6 step-size ablation.

---

## 6. Multi-Game Decision Transformer (MGDT)

- **Title**: Multi-Game Decision Transformers. **Authors**: Kuang-Huei Lee, Ofir Nachum, Mengjiao Yang, Lisa Lee, Daniel Freeman, Winnie Xu, Sergio Guadarrama, Ian Fischer, Eric Jang, Henryk Michalewski, Igor Mordatch (list truncated on abs page; remaining names `[not read]`). **Year**: 2022 (NeurIPS). **arXiv**: 2205.15241, v2 (15 Oct 2022).
- **Code/page**: https://sites.google.com/view/multi-game-transformers (paper states "Additional information, videos and code"). Repo: `google-research/google-research/multi_game_dt` contains only `README.md` and `Multi_game_decision_transformers_public_colab.ipynb` (inference demo; **no training code in the folder** `[code listing]`) — Apache-2.0 (repo license).
- **Problem**: single DT with one set of parameters for many Atari games from expert + non-expert data `[paper §1]`.
- **Tokens** `[paper §3.1, Eq. in §3.1, §3.2, App. B.1]`: $x=\langle\ldots,\mathbf o^t_1,\ldots,\mathbf o^t_M,\hat R^t,a^t,r^t,\ldots\rangle$, $M=36$ patches (6x6 patches of 14x14 px on 84x84 grayscale); returns quantized to 120 buckets in {−20,…,100}, bin size 1; rewards ternary {−1,0,+1}; actions discrete. Learned positional embedding per sequence position + per-patch position embedding. Sequence = 4 game frames -> 156 tokens ($4\times(36+3)$ `[inferred check]`). Observation tokens attend bidirectionally within a timestep (B.1; text truncated at "we do not want to prevent ... accessing subsequent ..." so detail `[partially read]`).
- **Architecture** `[paper §4, Table 1 (App. B.1)]`: GPT-2-style. DT-10M: 4 | 512 | 8; DT-40M: 6 | 768 | 12; DT-200M: 10 | 1280 | 20 (columns `[inferred]` = layers | hidden | heads; training time 1 / 2 / 8 days). Hyperparameter search done on 40M, reused for 200M.
- **Loss** `[paper Fig. 3 caption]`: "train the model to predict the next return, action, and reward discrete token ... via standard cross-entropy". Training `[paper §4]`: TPUv4, Jaxline, 10M steps, LAMB, lr 3e-4, 4000 linear warmup (rest of schedule cut off in my read).
- **Inference** `[paper §3.4, Fig. 4, App. B.3]`: no hand-set RTG. Treat "expert" via Bayes: $P(\text{expert}^t|R^t,\ldots)\propto\exp(\kappa(R^t-R_{low})/(R_{high}-R_{low}))$, $\kappa=10$; (1) sample return with logits $\log P_\theta(R^t|\ldots)+\kappa(R^t-R_{low})/(R_{high}-R_{low})$; (2) sample action $P_\theta(a^t|R^t,\ldots)$. Temperature 1; top-85th-percentile logits for actions and returns (B.3). Executes last predicted action. Return history regenerated each step in an alternative (B.3, partially read).
- **Data** `[paper §3.3]`: Agarwal et al. 2020 DQN replay; 46 games where DQN >> random, 41 train / 5 held out (Alien, MsPacman, Pong, SpaceInvaders, StarGunner); 2 runs x 50 checkpoints x 1M steps = 4.1B steps, ~160B tokens; no filtering. Fine-tune uses 1% (~500k transitions) (B.2).
- **Results**: single agent reaches "126% of human-level performance simultaneously across all games" (IQM human-normalized; dataset IQM 101%) `[paper §1, Fig. 1]`; DT-200M default; scaling with size and rapid fine-tuning (§4.4, §4.5, Fig. 5); Fig. 7: top-3 rollouts vs best dataset score; Fig. 8 per-game DT vs BC. Baselines: C51-style, CQL, BC, CPC/BERT/ACL representation variants (App.). Exact per-baseline IQMs `[not read]`.
- **Strengths**: scaling law-like behavior; no manual RTG. **Limits**: discrete actions/images only; they "do not attempt to predict future observations" (§3.1).
- **Official figures**: Fig. 1 IQM bars; Fig. 2 train/eval setup; Fig. 3 architecture (tokenization); Fig. 4 expert-return sampling illustration (teaches κ-tilted return distribution); Fig. 5 scaling; Figs. 7-8.

---

## 7. Gato

- **Title**: A Generalist Agent. **Authors**: Scott Reed, Konrad Zolna, Emilio Parisotto, Sergio Gomez Colmenarejo, Alexander Novikov, Gabriel Barth-Maron, Mai Gimenez, Yury Sulsky, Jackie Kay, Jost Tobias Springenberg, Tom Eccles, Jake Bruce et al. (full list `[not read]`). **Year**: 2022 (TMLR). **arXiv**: 2205.06175, v3 (11 Nov 2022).
- **Code**: no official repo found (GitHub search for Gato/DeepMind returned nothing; **not verified exhaustively**). **Blog**: https://deepmind.google/blog/a-generalist-agent/ (assets not enumerated).
- **Problem**: one network, one set of weights, for text, vision, games, real robot `[paper Fig. 1]`: 604 distinct tasks.
- **Tokens** `[paper §2.1]`: text SentencePiece 32000 subwords ∈ [0,32000); images 16x16 patches in raster order, pixels in [−1,1] divided by √16; discrete values as ints in [0,1024); continuous values mu-law encoded to [−1,1] then 1024 uniform bins shifted into [32000,33024). Ordering: observation tokens, separator, action tokens, per timestep; episodes in time order. Timestep = obs tokens + separator + actions (not RTG).
- **Embedding** `[§2.2, C.3]`: lookup table (+learned local position encodings) for text/discrete/continuous; single ResNet block per image patch + within-image position encoding. Image tokens/observations not predicted (masked).
- **Architecture** `[§2.3]`: "1.2B parameter decoder-only transformer with 24 layers, an embedding size of 2048, and a post-attention feedforward hidden size of 8196" (as printed; likely a typo for 8192 `[inferred]`). Heads not retrieved. Smaller 79M model also exists `[§ scaling]`.
- **Loss** `[§2.3, Eq. 1-2]`: $\log p_\theta(s_1,\ldots,s_L)=\sum_{l=1}^L\log p_\theta(s_l|s_1,\ldots,s_{l-1})$; masked loss $\mathcal L(\theta,\mathcal B)=-\sum_{b=1}^{|\mathcal B|}\sum_{l=1}^L m(b,l)\log p_\theta(s_l^{(b)}|s_1^{(b)},\ldots,s_{l-1}^{(b)})$, $m=1$ for text tokens and logged *actions* only.
- **Training** `[§2.3]`: 16x16 TPU v3, 1M steps, batch 512, L=1024 tokens, ~4 days; random L-token subsequences; for 25% of sequences a prompt from an episode of the same source agent/task is prepended (half from episode end ≈ goal conditioning, half uniformly sampled).
- **Deployment** `[§2.4, Fig. 3]`: tokenize a demonstration prompt (first 1024 tokens by default), append first observation, sample action tokens autoregressively one at a time, decode, step env, repeat; context 1024; Transformer-XL memory helpful at deployment though unused in training.
- **Results**: >450 of 604 tasks above 50% of expert score (50 rollouts per sim task) `[§5, Fig. 5]`; real robot RGB Stacking Skill Mastery `[Table 3]`: Gato 75.6% average vs BC-IMP 74.6% (Groups 1-5: 58, 57.6, 78.5, 89, 95.1 vs 75.6, 60.8, 70.8, 87.8, 78.3).
- **Limits**: no return conditioning—performance bounded by demonstration quality [inferred from design]; imitation of logged actions only (mask m).
- **Official figures**: Fig. 1 multi-task overview; Fig. 2 training serialization; Fig. 3 control-loop deployment (teaches: observation-separator-action token loop); Fig. 4 RGB Stacking; Fig. 5 tasks above threshold; Fig. 6 captions.

---

## 8. Diffuser

- **Title**: Planning with Diffusion for Flexible Behavior Synthesis. **Authors**: Michael Janner, Yilun Du, Joshua B. Tenenbaum, Sergey Levine. **Year**: 2022 (ICML). **arXiv**: 2205.09991, v2 (21 Dec 2022).
- **Code**: https://github.com/jannerm/diffuser — MIT. **Page** `[blog]`: https://diffusion-planning.github.io/ (`diffuser_schematic-01.png`, `hopper-merged.mp4`, `walker2d-merged.mp4`, `halfcheetah-speed.mp4`, `joined.mp4`).
- **Problem**: unify trajectory model and planner; "decision-making and control can be anti-causal", so predict all timesteps concurrently `[paper §3.1]`.
- **Representation** `[§3.1, Eq. 2]`: 2D array, one column per timestep, states and actions stacked: $\tau=\begin{bmatrix}s_0&\cdots&s_T\\a_0&\cdots&a_T\end{bmatrix}$. Architecture: temporal U-Net of 1-D convolutional residual blocks (Fig. A1); fully convolutional so horizon set by input size. No tokens, no attention in default config (`attention: False` `[code]`).
- **Loss** `[§3.1]`: $\mathcal L(\theta)=\mathbb E_{i,\epsilon,\tau^0}[\lVert\epsilon-\epsilon_\theta(\tau^i,i)\rVert^2]$, $i\sim\mathcal U\{1..N\}$, cosine schedule. **Disagreement paper vs code**: `[code config/locomotion.py]` has `predict_epsilon: False` (the model predicts the clean trajectory $x_0$, `loss_type l2`) — paper text describes an ε-model.
- **Guided planning** `[§3.2, Eq. 3, Alg. 1]`: optimality variable $p(\mathcal O_t=1)=\exp(r(s_t,a_t))$; $\tilde p_\theta(\tau)\propto p(\tau)p(\mathcal O_{1:T}|\tau)$; reverse step $\mathcal N(\mu+\Sigma g,\Sigma)$, $g=\nabla_\tau\log p(\mathcal O_{1:T}|\tau)|_{\tau=\mu}=\nabla\mathcal J(\mu)$; Alg. 1: sample $\tau^N\sim\mathcal N(0,I)$, for $i=N..1$: $\tau^{i-1}\sim\mathcal N(\mu+\alpha\Sigma\nabla\mathcal J(\mu),\Sigma^i)$, overwrite first state with the observed state (inpainting), execute first action, replan (receding horizon). $\mathcal J_\phi$ is a separate network predicting cumulative reward of noisy samples. Goal-conditioning = inpainting the goal state (§3.3).
- **Hyperparameters** `[code locomotion.py]`: horizon 32, `n_diffusion_steps` 20, `dim_mults (1,2,4,8)`, train 1e6 steps batch 32 lr 2e-4 (diffusion), value model 200e3 steps loss `value_l2`, `discount 0.99`; guide: `scale 0.1`, `n_guide_steps 2`, `t_stopgrad 2`, `scale_grad_by_std True`. Paper-side hyperparameter table `[not read]`.
- **Results**: Maze2D `[Table 1]` single-task avg 119.5 vs 16.2/7.7/47.0 for baselines (col labels `[inferred]` MPPI/CQL/IQL), multi-task avg 129.4; block stacking `[Table 3]` Unconditional/Conditional/Rearrangement: Diffuser 58.7±2.5 / 45.6±3.1 / 58.9±3.4 (avg 54.4) vs CQL avg 8.1, BCQ 0; D4RL locomotion `[Table 2]` Diffuser average **77.5** (150 planning seeds) vs BC 51.9, CQL 77.6, IQL 77.0, DT 74.7, TT 78.9, MOPO 42.1, MOReL 72.9, MBOP 47.8 (column order `[inferred]`). "Performs comparably ... worse than the best offline techniques designed for single-task" (§5.3). Medium-Expert HalfCheetah 88.9±0.3, Hopper 103.3±1.3, Walker 106.9±0.2.
- **Strengths**: long-horizon sparse-reward planning (Fig. 3a), temporal compositionality / stitching (3b), variable length plans (3c), new reward composition (3d). **Limits**: slow iterative planning; §5.4 warm-starting reduces cost.
- **Official figures**: Fig. 1 overview; Fig. 2 temporal-locality dependency graph; Fig. 3 four properties (a-d); Fig. 4 maze planning; Fig. 5 block stacking sequence; Fig. 6 guided sampling schematic (best for teaching denoising-as-planning); videos on page.

---

## 9. Decision Diffuser (DD)

- **Title**: Is Conditional Generative Modeling all you need for Decision-Making? **Authors**: Anurag Ajay, Yilun Du, Abhi Gupta, Joshua Tenenbaum, Tommi Jaakkola, Pulkit Agrawal. **Year**: 2022 -> ICLR 2023. **arXiv**: 2211.15657, v4 (10 Jul 2023).
- **Code**: https://github.com/anuragajay/decision-diffuser — no license detected by GitHub API. **Page** `[blog]`: https://anuragajay.github.io/decision-diffuser/ (`teaser-2.mp4`, `all_results.mp4`, `planning-animation.gif`, `framework.png`, `algo2.png`, `barchart.png`, `stack_1..3.gif`). (decision-diffuser.github.io is 404.)
- **Problem**: decision-making as conditional generative modeling, no Q-function / dynamic programming `[paper §1]`.
- **Representation** `[§3.1, Eq. 6-7]`: diffuse **states only**: $x_k(\tau)=(s_t,\ldots,s_{t+H-1})_k$ (array, one column per timestep); actions via inverse dynamics $a_t=f_\phi(s_t,s_{t+1})$. Rationale: actions are "high-frequency and less smooth" / often discrete. Table 2: inverse dynamics improves over joint state-action diffusion in all 3 environments.
- **Architecture** `[§3.4]`: temporal U-Net ε_θ (as Diffuser); condition y (scalar or one-hot) -> MLP -> latent $z\in\mathbb R^h$. Layers/dim `[not read]`.
- **Guidance** `[§3.2, Eq. 8]`: classifier-free: $\hat\epsilon=\epsilon_\theta(x_k,\varnothing,k)+\omega(\epsilon_\theta(x_k,y,k)-\epsilon_\theta(x_k,\varnothing,k))$ with low-temperature sampling. Conditioning y: normalized return $R(\tau)\in[0,1]$ (sample with $R=1$), one-hot constraint, or skill (§3.3).
- **Loss** `[§3.4]`: $\mathcal L(\theta,\phi)=\mathbb E_{k,\tau,\beta\sim\mathrm{Bern}(p)}[\lVert\epsilon-\epsilon_\theta(x_k(\tau),(1-\beta)y(\tau)+\beta\varnothing,k)\rVert^2]+\mathbb E_{(s,a,s')}[\lVert a-f_\phi(s,s')\rVert^2]$.
- **Inference** `[§3.2, Alg. 1, Fig. 3]`: observe $s_t$; sample a state sequence conditioned on y and last C observed states; take action from $f_\phi(s_t,\hat s_{t+1})$; replan every step.
- **Results** `[Table 1, 5 seeds]`: D4RL locomotion average — BC 51.9, CQL 77.6, IQL 77, DT 74.7, TT 78.9, MOReL 72.9, Diffuser **75.3**, **DD 81.8**. Kitchen: Mixed DD 65±2.8 (BC 51.5, CQL 52.4, IQL 51); Partial 57±2.5. Block stacking constraints `[Table 3]`, ablations `[Table 2]`. **Note**: DD's table lists Diffuser average 75.3 whereas the Diffuser paper reports 77.5 (Table 2 above) — cell-level cause not investigated `[not verified]`.
- **Strengths**: no Q; composes constraints/skills. **Limits**: iterative sampling; paper itself analyses when to use inverse dynamics vs diffusing actions (App. F) `[not read]`.
- **Official figures**: Fig. 1 framing (maximize reward / satisfy constraints / compose skills); Fig. 2 2-D navigation constraints; Fig. 3 planning with classifier-free guidance + inverse dynamics (best for teaching the loop); Fig. 4 results overview; Fig. 5 Kuka block stacking.

---

## 10. Q-Transformer

- **Title**: Q-Transformer: Scalable Offline Reinforcement Learning via Autoregressive Q-Functions. **Authors**: Yevgen Chebotar, Quan Vuong, Alex Irpan, Karol Hausman, Fei Xia, Yao Lu, Aviral Kumar, Tianhe Yu, Alexander Herzog, Karl Pertsch et al. (rest `[not read]`). **Year**: 2023 (CoRL). **arXiv**: 2309.10150, v2 (17 Oct 2023).
- **Code**: no official repo found `[not verified]`. **Page** `[blog]`: https://qtransformer.github.io (`qt_robot_videos.mp4`, `qt_saycan.mp4`, `Q-Transformer_Video.mov`, YouTube UuKAp9a6wMs).
- **Problem**: use high-capacity transformers as *value functions* for offline RL on mixed-quality real robot data, avoiding the curse of dimensionality of discretized actions `[paper §1, §4]`.
- **Token/sequence idea** `[§4.1]`: "treat each action dimension as essentially a separate time step"; per-dimension Bellman backup (Eq. 1):
  $Q(s_{t-w:t},a_t^{1:i-1},a_t^i)\leftarrow\max_{a_t^{i+1}}Q(s_{t-w:t},a_t^{1:i},a_t^{i+1})$ for $i<d_{\mathcal A}$; for $i=d_{\mathcal A}$: $R(s_t,a_t)+\gamma\max_{a^1_{t+1}}Q(s_{t-w+1:t+1},a^1_{t+1})$. Reward only on last dimension; discount 1.0 within a timestep.
- **Conservatism** `[§4.2, Eq. 2]`: regularize Q of out-of-data actions toward 0 (min attainable return $R_{min}T$, =0 for sparse 0/1 rewards): $J=\tfrac12\mathbb E_{a\sim\pi_\beta}[(Q-\mathcal B^*Q^k)^2]+\alpha\tfrac12\mathbb E_{a\sim\tilde\pi_\beta}[(Q-0)^2]$, $\tilde\pi_\beta\propto 1-\pi_\beta$. **MC returns** `[§4.3]`: $\mathrm{MC}_{t:T}=\sum_{j=t}^T\gamma^{j-t}R$ is a lower bound of $Q^*$, so the target uses $\max(\mathrm{MC},Q)$; also n-step returns.
- **Architecture** `[Fig. 3, App. D.1]`: derived from RT-1: Universal Sentence Encoder -> FiLM EfficientNet over images -> tokens; previous action-dimension embeddings concatenated; transformer; **sigmoid** on outputs gives Q ∈ [0,1] per bin (interpretable as success probability); argmax bin fed back to predict next dimension. 8-D robot action `[App. D.1, truncated]`. Layers/heads `[not read]`.
- **Data/results** `[§5.1, Fig. 4 right]`: ~38,000 demos (700+ tasks, ≤100 per task) + ~20,000 failed autonomous episodes (successful autonomous episodes removed for fairness) ≈ 58,000 episodes, avg 35 steps; 72 evaluation tasks. Average success: **Q-T 56%**, DT 33%, IQL 27%, RT-1 25%. By category (Q-T/DT/IQL/RT-1): drawer pick&place (18 tasks) 64/49/11/17; open-close drawer (7) 33/11/11/0; move object near target (47) 71/40/60/58. Scale-up `[§5.4]`: ~300,000 trials (115k success + 185k failed); RT-1-only imitation reaches 82%, Q-T improves on it (Fig. 6 bottom-right; value not extracted). Ablations `[Fig. 6]`: softmax conservatism worse; removing MC returns or conservatism collapses.
- **Strengths/limits**: improves beyond demos using failures; theory of per-dimension decomposition (App. A-B tabular convergence). Limits listed §6 `[not read]`; discretized actions.
- **Official figures**: Fig. 1 overview; Fig. 2 per-dimension Q update (teaches autoregressive Bellman); Fig. 3 architecture; Fig. 4 real-world comparison; Figs. 5-7 sim/ablation/seed variance.

---

## 11. RT-1 and RT-2 (transformer robot policies)

### RT-1
- **Title**: RT-1: Robotics Transformer for Real-World Control at Scale. **Authors**: Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu et al. **Year**: 2022 (RSS 2023). **arXiv**: 2212.06817, v2 (11 Aug 2023).
- **Code**: https://github.com/google-research/robotics_transformer — Apache-2.0. **Page** `[blog]`: https://robotics-transformer1.github.io/ (`RT1-video.mp4`, `rt_1_teaser_animation_new_comp.mp4`, `rt1_mosaic_comp.mp4`, `saycan_rt1_demo1-3_comp.mp4`, YouTube UuKAp9a6wMs).
- **Problem**: language-conditioned real-robot manipulation, imitation learning at scale with real-time inference `[§1, §4]`.
- **Input/tokens** `[§5.1]`: history of 6 images (300x300) + instruction (Universal Sentence Encoder). EfficientNet-B3 (ImageNet-pretrained) with identity-initialized FiLM layers conditioned on the instruction -> 9x9x512 map -> 81 visual tokens per image (16M params, 26 MBConv layers) -> **TokenLearner** to 8 tokens per image -> 48 tokens (+position encoding) -> decoder-only transformer, **8 self-attention layers, 19M params** -> action tokens. Actions: 7 arm dims (x,y,z,roll,pitch,yaw,gripper) + 3 base (x,y,yaw) + 1 mode discrete (arm/base/terminate); each variable → **256 uniform bins**. Control at 3 Hz; <100 ms budget. Heads/embedding dim in App. C.3 `[not read]`.
- **Loss** `[§5.1]`: "standard categorical cross-entropy objective and causal masking". No RTG/return conditioning.
- **Data/results** `[§4, §5.2, Table 2]`: >130k demos, 700+ instructions; success on seen / unseen tasks / distractors / backgrounds: **RT-1 97 / 76 / 83 / 59**; Gato (Reed et al.) 65 / 52 / 43 / 35; BC-Z 72 / 19 / 47 / 41; BC-Z XL 56 / 43 / 23 / 35. Abstract: generalizes 25%, 36%, 18% better than next best baseline; SayCan with up to 50 stages.
- **Official figures**: Fig. 1 (a) architecture; Fig. 2 environments/robot/objects; Fig. 3 architecture diagram (USE→FiLM-EfficientNet→TokenLearner→Transformer); Fig. 5 example trajectories; Table 1 skills; Table 2 results.

### RT-2
- **Title**: RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control. **Authors**: Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, Pete Florence et al. **Year**: 2023 (CoRL). **arXiv**: 2307.15818, v1 (28 Jul 2023 — only version listed).
- **Code**: no official repo found `[not verified]`. **Page** `[blog]`: https://robotics-transformer2.github.io (`fig1.png`, `fig2.png`, `fig3.png`, `main.png`, `rt2_emergent.png`, `generalization_eval.png`, `ablations.png`, `langtable.png`, `CoT5.png`, `rt2_teaser.mp4`, `rt2simple.mp4`, demo clips).
- **Problem**: fine-tune a web-scale VLM (PaLI-X, PaLM-E) so actions are text tokens `[§3]`.
- **Tokens** `[§3.2]`: action = 8 integers: `terminate Δpos_x Δpos_y Δpos_z Δrot_x Δrot_y Δrot_z gripper_extension`, continuous dims in 256 uniform bins; string example "1 128 91 241 5 101 127". PaLI-X: integers ≤1000 already unique tokens; PaLM-E: overwrite 256 least-frequent tokens. Prompt in VQA format "Q: what action should the robot take to [task instruction]? A:". **Co-fine-tuning** with web data (robot data upweighted); **output constraint**: sample only valid action tokens for robot prompts (§3.2).
- **Inference** `[§3.3]`: 55B PaLI-X model served from multi-TPU cloud, **1-3 Hz**; 5B variant ≈5 Hz.
- **Results** `[Appendix Table 6]` (columns: Seen | Unseen objects easy, hard | backgrounds easy, hard | environments easy, hard | Unseen average; the table was read flattened so per-column assignment of the middle cells is `[inferred]`): RT-1 row 92, 31, 43, 71, 9, 26, 14, **32 avg**; RT-2-PaLI-X-55B 91, 70, 62, 96, 48, 63, 35, **62 avg**; RT-2-PaLM-E-12B 93, 84, 76, ... (rest truncated); MOO 35 avg; R3M 12 avg; VC-1 10 avg. Main text: seen-task performance of RT-2 ≈ RT-1; gap is in generalization (§4.1, Fig. 4). Emergent skills `[Table 7]`: average RT-2-PaLI-X-55B 60 vs RT-1 17, VC-1 11, PaLM-E-12B 40 ("2x to 3x better than RT-1"). Language-Table `[Table 3]`; chain-of-thought rollouts `[Fig. 9]`.
- **Official figures**: Fig. 1 overview; Fig. 2 emergent reasoning scenarios; Fig. 3 generalization scenarios; Fig. 4 overall performance; Fig. 8 emergent/size ablations; Fig. 9 CoT.

---

## 12. Prompt-DT (and Hyper-DT)

- **Prompt-DT**: *Prompting Decision Transformer for Few-Shot Policy Generalization*. Mengdi Xu, Yikang Shen, Shun Zhang, Yuchen Lu, Ding Zhao, Joshua B. Tenenbaum, Chuang Gan. 2022 (ICML). arXiv 2206.13499 v1 (27 Jun 2022). Code: https://github.com/mxu34/prompt-dt (no license detected).
  - **Problem**: few-shot adaptation to unseen tasks with no gradient updates, via a **trajectory prompt** of a few segments of $(s^\star,a^\star,\hat r^\star)$ tuples prepended to the DT context `[§4.1, §4.2]`. Each task $\mathcal T_i$ has a few-shot demo set $\mathcal P_i$ (for train tasks a subset of $\mathcal D_i$). At test time total prompt length ≤ 15 steps.
  - **Hyperparameters** `[Table 2, Table 3]`: K=20, 3 layers, 1 head, embed 128, ReLU, lr 1e-4, per-task batch 8, 20 eval episodes/task; target return / prompt length K*: Cheetah-dir 1000/5, Cheetah-vel 0/5, Ant-dir 500/5, Dial 10/15, Meta-World reach-v2 1500/2.
  - **Results**: Fig. 2 compares Prompt-DT, Prompt-MT-BC, MT-ORL, MT-BC-Finetune, MACAW on 5 MuJoCo/Meta-World benchmarks ("beating strong meta offline RL baselines by a large margin"); Table 1 prompt quantity ablation; Fig. 3 prompt quality; Fig. 4 out-of-range goals in Ant-dir (OOD generalization). Numeric values `[not read]`. Loss function: DT-style action prediction (inherits DT, §3.2) `[inferred; not read in detail]`.
- **Hyper-DT**: *Hyper-Decision Transformer for Efficient Online Policy Adaptation*. Xu, Lu, Shen, Zhang, Zhao, Gan. arXiv 2304.08487 v1 (17 Apr 2023). Hyper-network initializes an adapter from a few demos; fine-tunes ~0.5% of DT parameters; also demo without actions. Code link `[not found]`. Details `[not read]`.

## 13. Q-learning DT (QDT)
- **Title**: Q-learning Decision Transformer: Leveraging Dynamic Programming for Conditional Sequence Modelling in Offline RL. Taku Yamagata, Ahmed Khalil, Raul Santos-Rodriguez. arXiv 2209.03993 v4 (25 May 2023) (ICML 2023).
- **Idea** `[paper §1]`: "relabel the RTG in the training data" with RTG values learned by Q-learning (CQL) so DT can stitch; train DT on relabeled data. Evaluated on toy, Maze2D, D4RL (Fig. 2) — QDT consistent across envs while DT fails to stitch and CQL fails with delayed reward. Paper notes some prior results "may not be directly comparable" (§6). Code: builds on kzl/decision-transformer and d3rlpy; own repo not identified `[not verified]`. QDT D4RL numbers appear in EDT Table 1 (avg 45.5, below DT 52.5 in that table's setup) — shows reproducibility caveat `[paper EDT Table 1; inference: protocol differences]`. Other details `[not read]`.

## 14. Generalized DT / Hindsight Information Matching (GDT)
- **Title**: Generalized Decision Transformer for Offline Hindsight Information Matching. Hiroki Furuta, Yutaka Matsuo, Shixiang Shane Gu. ICLR 2022. arXiv 2111.10364 v3 (4 Feb 2022). Code: https://github.com/frt03/generalized_dt (MIT), built on kzl/decision-transformer.
- **Idea** `[paper §4, Fig. 1, Table 1]`: HER, DT, RCP etc. are **hindsight information matching (HIM)**: policy conditioned on statistic $I^\Phi(\tau)$ of future. GDT = DT with a feature function $\Phi(s,a)$ and an **anti-causal aggregator**: DT = $\Phi=r$, summation; DT-X = learned Φ, summation; **CDT (Categorical DT)** = Φ any, *binning* aggregator (offline multi-task state-marginal matching); **BDT (Bi-directional DT)** = learned Φ with a second transformer aggregator (offline multi-task / one-shot imitation). Metric: Wasserstein distance between state-marginal and target (§5.1). Experiments on MuJoCo continuous control only. Precise loss/numbers `[not read]`.

## 15. StARformer
- **Title**: StARformer: Transformer with State-Action-Reward Representations for Visual Reinforcement Learning. Jinghuan Shang, Kumara Kahatapitiya, Xiang Li, Michael S. Ryoo. ECCV 2022. arXiv 2110.06206 v3 (4 Jan 2023). Code: https://github.com/elicassion/StARformer (license API: not found).
- **Idea** `[paper abstract, §4, Fig. 4]`: a **Step Transformer** self-attends image-state patches + action + reward tokens within one timestep ("Markovian-like inductive bias") producing StAR-representations; a **Sequence Transformer** fuses them with convolutional image features across the sequence; layers interleaved. Beats DT on image-based Atari and DeepMind Control in offline RL and imitation; "more compliant with longer sequences". Numbers `[not read]`.

---

## 16. Precursors: Upside-Down RL and Reward-Conditioned Policies

- **UDRL (idea)**: Jürgen Schmidhuber, *Reinforcement Learning Upside Down: Don't Predict Rewards — Just Map Them to Actions*, arXiv 1912.02875 v2 (23 Jun 2020). "Standard RL predicts rewards, while UDRL instead uses rewards as task-defining inputs, together with ... time horizons" `[abs]`.
- **UDRL (practical)**: Srivastava, Shyam, Mutz, Jaśkowski, Schmidhuber, *Training Agents using Upside-Down Reinforcement Learning*, arXiv 1912.02877 v2 (3 Sep 2021).
  - Behavior function (Eq. 1-2): $B_\pi(a,s,d^r,d^h)=P(A=a\mid R_{d^h}=d^r,S=s;\pi)$; command $c_t=(d^r_t,d^h_t)$ = "achieve return $d^r$ in the next $d^h$ steps". "An upside-down version of the action-value function".
  - Training: supervised (cross-entropy on actions) on hindsight-labelled segments sampled from a replay buffer of the **best Z trajectories** (§2.2.1, loss in §2.1); Alg. 1: warm-up random episodes → loop {train B on buffer; sample exploratory commands; roll out; add}. Exploratory command: horizon = mean length of top episodes; return $d^r_0\sim\mathcal U[M,M+S]$ (mean M, std S of top returns) (§2.2.4). Rollout (Alg. 2): $d^r_t\leftarrow d^r_{t-1}-r_{t-1}$, $d^h_t\leftarrow d^h_{t-1}-1$ — the same decrement-by-reward step later used in DT.
  - Benchmarks: LunarLander-v2, TakeCover-v0 (VizDoom), Swimmer-v2, InvertedDoublePendulum-v2 (§5). Numbers `[not read]`.
- **Reward-Conditioned Policies (RCP)**: Aviral Kumar, Xue Bin Peng, Sergey Levine, arXiv 1912.13465 v1 (31 Dec 2019). Policy $\pi_\theta(a|s,\hat Z)$; Alg. 1: sample target $\hat Z\sim\hat p_k(Z)$ per rollout, relabel each step with $Z_t$ = discounted reward-to-go (**RCP-R**, $Z_t=\sum_{t'=t}^T\gamma^{t'-t}r_{t'}$) or advantage (**RCP-A**, $Z_t=\text{MC return}-\hat V_\phi(s_t)$), FIFO buffer, supervised regression; $\hat p_k(Z)$ = Normal updated from soft-max of observed Z (§4.1); architecture: multiplicative interaction between embedding of Z and hidden layers (Fig. 1); weighted max-likelihood variant (§4.4). Fig. 2: "RCP-R performs at par with RWR, RCP-A learns successful policies for each task"; §5.2 fully offline setting.
- **DT's own positioning** `[paper §6 (related work)]`: UDRL "seek[s] to model behaviors with a supervised loss conditioned on the target return"; DT's shift is "sequence modeling rather than supervised learning"; Kumar et al. 2019c "most similar to our method with K=1, which we find sequence modeling/long contexts to outperform (see Section 5.3)".

## 17. Critiques and analyses

### Brandfonbrener et al. 2022
- **Title**: When does return-conditioned supervised learning work for offline reinforcement learning? **Authors**: David Brandfonbrener, Alberto Bietti, Jacob Buckman, Romain Laroche, Joan Bruna. NeurIPS 2022. **arXiv** 2206.01079 v3 (11 Jan 2023). **Code**: https://github.com/davidbrandfonbrener/rcsl-paper (MIT; JAX/flax/jaxrl; DT taken from original).
- **Claim** `[abs]`: RCSL returns the optimal policy under assumptions *stronger* than those for DP-based algorithms; counter-examples show necessity.
- **Theorem 1 (Alignment w.r.t. conditioning function)** `[§4]`: assume (1) *return coverage* $P_\beta(g=f(s_1)|s_1)\ge\alpha_f$; (2) *near determinism* $P(r\ne r(s,a)\text{ or }s'\ne T(s,a)|s,a)\le\epsilon$; (3) *consistency of f* $f(s)=f(s')+r$. Then $\mathbb E_{s_1}[f(s_1)]-J(\pi_f^{RCSL})\le\epsilon(\tfrac1{\alpha_f}+2)H^2$ (Eq. 4), tight up to constants. Corollary 1: some $f$ gives $J(\pi^*)-J(\pi_f^{RCSL})\le\epsilon(\tfrac1{\alpha_f}+3)H^2$ (Eq. 5). Corollary 2: with $\alpha_f>0$, $\epsilon=0$, $f=V^*$, RCSL is optimal.
- **Theorem 2 (Reduction to SL)** `[§5]`: with bounded occupancy mismatch $P_{\pi_f}(s)/P_\beta(s)\le C_f$ and return coverage $\ge\alpha_f$: $J(\pi_f^{RCSL})-J(\hat\pi_f)\le\frac{C_f}{\alpha_f}H^2\sqrt{2L(\hat\pi)}$ (Eq. 8), where $L(\hat\pi)=\mathbb E_{s,g}[D_{KL}(P_\beta(\cdot|s,g)\|\hat\pi(\cdot|s,g))]$. Corollaries 3-4: sample complexity; Fig. 2: exponential sample complexity example even in deterministic env.
- **Empirics**: Fig. 1 stochastic-env failure modes (infinite data); Fig. 3 sparse vs dense reward in point-mass; Figs. 4-7 D4RL (antmaze-umaze, antmaze-medium-play, halfcheetah-medium-replay, pen-human): "for most of the datasets DP-based algorithms TD3+BC and IQL outperform both the BC-based algorithms and RCSL-based algorithms", especially AntMaze; Fig. 8: RCSL cannot stitch because it "is using trajectory level information during training".

### Bhargava et al. 2023/2024
- **Title**: When should we prefer Decision Transformers for Offline Reinforcement Learning? **Authors**: Prajjwal Bhargava, Rohan Chitnis, Alborz Geramifard, Shagun Sodhani, Amy Zhang. ICLR 2024. **arXiv** 2305.14550 v3 (11 Mar 2024). **Code/data** `[paper §1]`: https://github.com/facebookresearch/rl_paradigm (GitHub API returned 404 for this path; license `[not verified]`).
- **Findings** `[abs]`: (1) DT requires more data than CQL but is more robust; (2) DT substantially better than CQL and BC in sparse-reward and low-quality data; (3) DT and BC preferable as task horizon increases or with human demonstrators; (4) CQL excels with high stochasticity + low data quality; scaling data 5x gives 2.5x average Atari score. Table 1 = robustness summary; Table 2 D4RL sparse/dense (DT best sparse, CQL best dense, averaged over halfcheetah/hopper/walker); Table 3 robomimic MG Lift/Can (DT best); Table 4 human-demo trajectory length; Fig. 1 best/worst-X% data; Fig. 2 added random data.

### Other analyses worth adding (why: they define the failure modes a lesson should teach)
- **ESPER** — *You Can't Count on Luck: Why Decision Transformers and RvS Fail in Stochastic Environments*. Paster, McIlraith, Ba. arXiv 2205.15967 v2 (28 Nov 2022). Return-conditioning can fail since a trajectory's return may be luck; ESPER clusters trajectories and conditions on average cluster return `[abs]`. **Why added**: the canonical "RTG ≠ controllable" failure.
- **Dichotomy of Control (DoC)** — Yang, Schuurmans, Abbeel, Nachum. arXiv 2210.13435 (24 Oct 2022). Same problem; conditions only on controllable parts `[abs, truncated]`.
- **RvS** — Emmons, Eysenbach, Kostrikov, Levine. arXiv 2112.10751 v2 (11 May 2022). A two-layer feedforward MLP trained by max-likelihood is competitive with TD or Transformer sequence modeling `[abs]`. **Why added**: tests whether the *Transformer* matters.
- **Decision ConvFormer** — Kim, Lee, Kim, Sung. arXiv 2310.03022 v3. "attention module of DT" is questioned; replaced by local convolution filters `[abs, truncated]`. Code: Beanie00 repo (license MIT) `[name from GitHub API call; repo identity inferred]`.
- **Algorithm Distillation** (2210.14215) and **DPT** (2306.14892): in-context RL by causal sequence modeling of learning histories / supervised pretraining. **Why added**: the "sequence model as RL algorithm" branch.
- **Diffusion Policy** (2303.04137): action diffusion for visuomotor policies, avg +46.9% over SOTA on 12 tasks / 4 benchmarks `[abs]`; code MIT (real-stanford/diffusion_policy).
- **Can Wikipedia Help Offline RL?** (2201.12122): language-pretrained transformers for DT.
- Hybrid/other Mamba paper I could not locate by id (my guess 2405.12992 was wrong — it is an unrelated paper) `[not found]`.

### Decision S4 / Decision Mamba (state-space variants)
- **Decision S4**: *Decision S4: Efficient Sequence-Based RL via State Spaces Layers*. Bar-David, Zimerman, Nachmani, Wolf. arXiv 2306.05167 (8 Jun 2023, v1). Two algorithms: (i) off-policy trajectory training keeping S4 efficiency; (ii) on-policy recurrent training with a "novel stable actor-critic mechanism" (Alg. 1-2). Claims outperforming DT variants on most tasks while cutting latency, parameters, training time "by several orders of magnitude" `[abs]`; Tables 1-3 (MuJoCo; AntMaze-v2 with baselines from Zheng 2022; small-model HalfCheetah). No code link found `[not verified]`. Numbers `[not read]` except DS4 values copied in the Ota table below.
- **Decision Mamba (DMamba)**: Toshihiro Ota, arXiv 2403.19925 v1 (29 Mar 2024). Code https://github.com/Toshihiro-Ota/decision-mamba (MIT). Replaces self-attention with a Mamba block inside DT: $3K$ tokens $(R,s,a)$ as in DT (Eq. 6), embeddings $I_i=\mathrm{Emb}(\tilde\tau_i)\in\mathbb R^{3K\times D}$ (Eq. 7), layer: $U^l=X^l+\mathrm{MambaBlock}(\mathrm{LN}(X^l))$, $X^{l+1}=U^l+\mathrm{ChannelMLP}(\mathrm{LN}(U^l))$ (Eq. 8-9). Setup follows Decision ConvFormer paper. **Results** `[Table 1, D4RL expert-normalized, 5 seeds]` (DT | DS4 | DC | DMamba): HalfCheetah-m 42.6|42.5|43.0|42.8; Hopper-m 68.4|54.2|92.5|83.5±12.5; Walker-m 75.5|78.0|79.2|78.2; Hopper-m-r 85.6|49.6|94.2|82.6; Hopper-m-e 109.6|110.8|110.4|111.1. `[Table 2 Atari 1%]` Breakout DT 242.4±31.8, DC 352.7±44.7, DMamba 239.2±26.4. **Reading**: roughly DT-level, below DC on several rows `[inferred from tables]`.
- **DeMa**: *Is Mamba Compatible with Trajectory Optimization in Offline RL?* Dai et al., arXiv 2405.12094 v2. Findings `[abs]`: long sequences add compute without gains (attention focus decays ~exponentially) → "Transformer-like DeMa" preferred over RNN-like; "hidden attention" is the critical component; DeMa beats DT with 30% fewer parameters (Atari) and with a quarter of the parameters (MuJoCo). Tables 1-3 are ablations. Code `[not found]`.

---

## 18. Cross-model concepts for the lesson (all grounded above)

1. **RTG bookkeeping loop** (DT Alg. 1, UDRL Alg. 2, ODT §3.1): $\widehat R_{t+1}=\widehat R_t-r_t$ [paper, three sources]. MGDT/EDT replace the hand-set initial RTG with a sampled "expert-tilted" RTG, $P\propto\exp(\kappa\cdot)P_\theta(R)$, κ=10 [paper].
2. **Policy vs planner**: DT/ODT/EDT/MGDT/RT-1 = one forward pass per action. TT = beam search; Diffuser/DD = iterative denoising; Q-Transformer = argmax over learned Q. [inferred grouping; each fact above is cited per model].
3. **Tokenization choices**: DT continuous embeddings; TT per-dimension bins (V=100 code); Gato 1024 bins+mu-law; RT-1 256 bins; RT-2 256 bins as text; MGDT 120 return bins; Q-T per-dimension autoregression. [paper/code as cited]
4. **Stitching**: DT/RCSL can't stitch in theory (Brandfonbrener Fig. 8); fixes: TT beam search, Diffuser (Fig. 3b), EDT (variable history), QDT (relabel RTG), Q-T (DP). [paper]
5. **Stochasticity**: RTG as luck (ESPER, DoC; Brandfonbrener Thm 1 near-determinism; Bhargava finding 4).

---

## 19. Open questions / not verified

- ar5iv/HTML renders were assumed to be the latest version (the abs page's latest). Not diffed against v1 PDFs. Several numbers (e.g. DT Table 2 averages) could differ across versions.
- No page numbers; PDF page refs not provided. Table/figure numbering from renders (e.g. DT D4RL table is referenced as Table 3 in running text but captioned Table 2 in the render).
- Code line numbers not captured. DT Atari code (`atari/`), TT model/beam-search code, Diffuser model/training code, DD code, EDT code were not read; only configs/args/DT gym model were.
- Not read: Gato architecture heads, mu-law constants (Fig. 14), Gato Table 1 data mixture; MGDT B.1 attention-mask details, bidirectional-patch masking, Fig. 6 fine-tune numbers; ODT Table 5.1 cell values; EDT Atari Table 3; Prompt-DT numbers; QDT numbers/method equations; GDT losses/numbers; StARformer numbers; Hyper-DT details; Q-Transformer §5.4 final number, layer/head counts; RT-1 heads/embedding dim; RT-2 PaLM-E-12B Table 6 row (truncated) and exact column mapping of RT-1 row in Table 6; Decision S4 tables.
- TT Table 1 column headers for columns 2-3 not captured; I give only the numerically verified ones (BC, CQL, DT, TT). Likewise Diffuser Tables 1-2 column order is `[inferred]` from matching known numbers (DT 74.7, TT 78.9, CQL 77.6, BC 51.9).
- Gato, Q-Transformer, RT-2, Decision S4, Hyper-DT, QDT, DeMa: no official code located. Prompt-DT/DD: repos exist but no license metadata. Bhargava `rl_paradigm`: GitHub API 404 (repo name from paper text). StARformer repo license API call returned 404 on the path I used — repo URL itself is from the paper.
- Project-page figure/video lists come from scraped media URLs; captions and licenses were not verified. BAIR DT blog URL returned 404; DT Google Site images' captions not read.
- DD's table lists Diffuser average 75.3 vs Diffuser paper 77.5 — unexplained.
- Whether "Decision Mamba: Reinforcement Learning via Hybrid Selective Sequence Modeling" (a different paper) exists with the arXiv id I guessed: my guess (2405.12992) was wrong; I did not locate it.
- The claim in EDT/QDT comparison that QDT underperforms DT (45.5 vs 52.5 average in EDT Table 1) comes from EDT's table (scores for QDT "adopted from their reported scores"); QDT's own paper may show different protocols (§6 "not directly comparable").
