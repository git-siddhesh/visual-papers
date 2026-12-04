# critic-1: review of research notes 00, 01, 03, 04 (+verification), 05, 06, 07

CRITIC REVIEW (checkpoint: research-notes-pass-1; 02-rl-foundations.md ignored, still being written)
Reviewer: critic-reviewer role. Date of checks: 2026-11-20. Notes were not modified.
Method: read all seven notes and the verification scripts; re-ran scripts/numbers; spot-checked 16 high-stakes claims against primary text (arXiv HTML/ar5iv, GitHub raw/API). Scratch copies of the sources were under `%TEMP%\critic\` (not part of the deliverable).

Severity key: **Blocker** = wrong/unsupported content that would reach the learner or breaks a requirement; **Major** = misleading, unreproducible or materially incomplete; **Minor** = fix when convenient.

---

## Findings (ordered by severity)

### B1 | Blocker | 01 §3 (Trajectory Transformer) "Disagreement paper vs code on embedding dim (128 vs 32)" is wrong
- Observed: 01 §3 says code `config/offline.py` has `n_embd: 32` versus the paper's 128 and calls it a paper/code disagreement.
- Evidence: 04 §5 already says `n_embd 32 (x n_head=128 in scripts\train.py:63)` and counts 1,225,472 params from a 128-wide model. I confirmed in the repo: `scripts/train.py` builds the model with `n_embd=args.n_embd*args.n_head` (32 x 4 = 128). TT paper App. A: "The dimension of each token embedding is 128". The two notes contradict each other and 04 is right.
- Consequence: lesson's paper-vs-code table would show a discrepancy that does not exist, and teach that TT is 4x narrower than published.
- Fix: delete "embedding dim" from the TT disagreement list in 01 §3. Keep only the real ones: lr 2.5e-4 (paper App. A) vs 6e-4 (code), epochs 80 vs `n_epochs_ref` 50 (offline config), warmup 2000 updates (paper). Add "effective width = n_embd x n_head = 128 [code train.py]".

### B2 | Blocker | 03 §5 "position_ids = zeros neutralises GPT-2 wpe ... mirroring positional embeddings removed" contradicts 04 §2.1
- Observed: 03 §5 asserts equivalence (tagged `[inferred]`) and 03 §10 item 8 proposes verifying it. 04 §2.1 / `verification\03_official_vs_hf_and_causality_output.txt` already measured it: official 727,695 params vs HF 858,767; difference = HF `wpe` 1024x128 = 131,072; HF adds the single vector `wpe[0]` to every token (a learned constant bias); outputs match only after `wpe` is zeroed (max|diff| = 0.0).
- Consequence: a reader of 03 alone concludes "HF DT == official DT architecture"; false for any trained checkpoint (wpe[0] is nonzero after training) and for param counts.
- Fix: replace 03 §5 equivalence sentence with the 04 §2.1 result; drop 03 §10 item 8 (done). In the lesson label three different "DT sizes": official Hopper 727,695; HF Hopper 858,767; HF default config (17/4, max_ep_len 4096) 1,256,854. I re-added these from the stated shapes and they sum correctly (e.g. 595,200+128,000+256+1,536+512+256+1,419+387+129 = 727,695).

### B3 | Blocker | 01 §8/§9/§19, 03 §8, 07: cross-paper baseline numbers are mixed and one "unexplained" discrepancy is explainable
- Observed (all verified in primary text):
  - Diffuser average is 77.5 in the Diffuser paper (Table 2) but 75.3 in the Decision Diffuser paper (Table 1). 01 §9/§19 says "cell-level cause not investigated". Cause: DD's "Diffuser" column uses different per-task cells than the Diffuser paper: hopper-medium 58.5 (DD) vs 74.3 (Diffuser); halfcheetah-medium-replay 42.2 vs 37.7; hopper-medium-replay 96.8 vs 93.6; walker2d-medium-replay 61.2 vs 70.6; walker2d-medium 79.7 vs 79.6. DD gives no explanation (no footnote). Other DD columns (BC 51.9, CQL 77.6, IQL 77.0, DT 74.7, TT 78.9, MOReL 72.9) match Diffuser Table 2.
  - "DT average" appears as 74.7 (DT paper, 9 tasks, v2 data, 3 seeds), 52.5 (EDT Table 1, 6 sets), 57.0 (Emmons Table 1 "gym-v2 average", set not stated), and DT hopper-medium-replay as 82.7 (DT) vs 61.9 (EDT). BC average appears as 46.4/47.7 (DT), 47.7 (TT), 51.9 (IQL/Diffuser/DD), 39.6 (Emmons).
  - DT on AntMaze: 11.8 average in TT Table 2 (01 §3) vs IQL paper 112.2 total / 6 = 18.7 (03 §8).
- Consequence: a lesson table that puts "Diffuser 77.5, Decision Diffuser 81.8" side by side silently compares two different Diffuser result sets; "DT = 74.7 vs 52.5" looks like a contradiction to learners.
- Fix: in the lesson ledger store every score as (model, task, value, source paper+table, dataset version, seeds, eval protocol). Show Diffuser 77.5 as "own paper" and 75.3 as "as listed by DD (different cells, e.g. hopper-medium 58.5 vs 74.3)". Rank only within one source table. Resolve the two "[inferred] column order" items now: TT Table 1 columns 2-3 are MBOP 47.8 and BRAC-v 36.9 (TT text: BRAC, CQL, MBOP, DT, BC baselines); upgrade those from `[inferred]` to `[paper]`.

### B4 | Blocker (process/legal) | figure reuse policy is inconsistent across 00/05/06/07 and licenses are incomplete
- Observed: 00 REQ-02 demands "official figures"; 07 §4 and 05 §1.7 say arXiv "nonexclusive-distrib" papers must be redrawn, not copied; 01 "Image/video licenses were not checked"; 06 §15.6 "Licence/reuse terms of figures not checked"; 05 notes Chen et al. shows CC BY-NC-SA 4.0. Only 4 papers are CC BY 4.0 (Yamagata, Bhargava, Emmons, Kumar per 07).
- Missing licence facts I verified: D4RL README "Licenses": datasets are **CC BY 4.0**, code Apache-2.0 (03 §1 and 04 §1 list only Apache-2.0 for D4RL). Decision Diffuser repo: GitHub license = none (consistent in 01/04). Online-DT: GitHub API NOASSERTION, LICENSE.md is CC BY-NC 4.0 per 01 (non-commercial).
- Consequence: embedding paper figures in a distributed single-file lesson without rights, or using NC code/data in a work context.
- Fix: one global rule in the plan: embed only CC BY figures (with attribution); everything else is original redraw + link to the figure's arXiv page; no third-party GIFs/videos. Add D4RL dataset licence (CC BY 4.0) and "Minari: Farama copyright with attributed MIT/Apache parts, dataset licence not checked" to 03/04.

---

### M1 | Major | 03 §8 / 01 §2: DT paper Table 2 BC averages are swapped in the paper and the notes copy them without noticing
- Evidence: I fetched ar5iv 2106.01345: it prints "Average (Without Reacher) ... BC 46.4" and "Average (All Settings) ... BC 47.7". Recomputing from the BC column of the same table (59.9, 79.6, 36.6, 43.1, 63.9, 77.3, 4.3, 27.6, 36.9) gives **47.7 without Reacher** and **46.4 with Reacher** (adding 73.3, 48.9, 5.4 over 12 settings). DT (74.7, 69.2), CQL (63.9, 54.2), BEAR 48.2, BRAC-v 36.9, AWR 34.3 recompute correctly. TT Table 1 lists BC 47.7, consistent with the recomputation.
- Consequence: learner quotes "BC 46.4" for the 9-task average; it is 47.7.
- Fix: in 03 §8 and 01 §2 keep the printed value but add `[computed] from rows: BC 47.7 (w/o Reacher), 46.4 (all)` and mark the paper's printed pair as swapped. This is a good teaching moment for "compute the average from the rows".

### M2 | Major | Coverage gaps for "cover all existing decision models" (priority order)
1. **Sequential off-policy evaluation** (trajectory IS/PDIS, doubly robust for RL, FQE, DICE/marginalised IS, offline model selection). 00 (a) lists "offline RL cannot be judged without OPE" as essential; 05 covers only bandit OPE and says offline RL "bridges" it; 03/04 evaluate by online rollouts. Add a short note (Jiang & Li 2016; Thomas & Brunskill 2016; Le et al. 2019 FQE; Paine et al. 2020 "Hyperparameter selection for offline RL", already cited in Emmons refs).
2. **Imitation-learning foundation**: BC, DAgger, GAIL/AIRL, IQ-Learn, inverse RL. DT is conditional BC (07); no note teaches BC/DAgger/covariate shift (Ross et al. 2011 is only cited in 05 §7).
3. **Offline-RL algorithm papers at equation level**: BCQ, BEAR, CQL, IQL, AWAC/AWR, TD3+BC, plus EDAC/SAC-N, Diffusion-QL/IDQL, ReBRAC, Cal-QL / offline-to-online. Only CORL code is read (04 §8). (02 may cover; confirm when it lands.)
4. **Ads-specific canonical sources**: Bottou et al. 2013 "Counterfactual Reasoning and Learning Systems" (the ads counterfactual paper), unbiased learning-to-rank / position-bias IPS (Joachims et al. 2017), neural/contextual bandits at scale (NeuralUCB/NeuralTS), cascading/slate bandits, and a primary source on budget pacing (05 §10 admits none). Without these the "ads-relevance" context is thin.
5. **LLM-era**: reward-model over-optimisation scaling (Gao et al. 2022; currently "reward hacking" is sourced only to a DeepSeek-R1 statement), RLAIF/Constitutional AI, rejection-sampling/best-of-N/ReST/RAFT (only referenced via RLOO), online/iterative DPO and the "is DPO better than PPO?" evidence, and the DT-style conditioning methods for LMs (Chain of Hindsight, Quark, SteerLM-style attribute conditioning, ILQL). The latter would give the DT-to-LLM bridge a real source; 06 §15.9 itself says "no source ... discusses DT and preference optimisation together". The **PPO paper was not read** (06 §0), but 07 §1.4 did read it, so 06 should cite 07 for Eq. 7.
6. **Generalist/robot data**: Open X-Embodiment/RT-X and Octo (OpenVLA's training data/baseline), RoboCat, GR-1; only OpenVLA/pi0/RT-2 appear (06 §12).
7. **DT-family gaps**: Critic-guided DT, Waypoint Transformer, Constrained/Safe DT, multi-agent DT (MADT), Hierarchical DT; Dichotomy of Control and AD/DPT are one-liners (01 §17) though they are the "in-context RL" branch.
- Fix: add them to the plan as one-paragraph "stub" cards tagged `[not read]` rather than silently omitting, and prioritise 1, 2, 4 for this audience.

### M3 | Major | 05 §3.6/§3.7: "DR with in-sample q̂ collapses to DM" is over-generalised; toy cannot show the realistic partial case
- Observed: 05 states that if q̂ is fit on the same rows the "correction term vanishes" and tags it `[computed; consistent with Dudík]`. In the toy, q̂ is a per-action mean on a context-free 3-armed bandit, so residuals sum to zero within every action and w is constant per action: an algebraic identity (I re-ran: DM = DR = 0.52 on the 10-row log; MC DM = DR = 0.5876, sd 0.2142, RMSE 0.2231).
- Missing counter-point visible in the same table: DM with the fixed biased q̂ has RMSE 0.200, lower than DR's 0.277 (I re-ran 200k x 10 logs, seed 0: IPS 0.5105, SNIPS 0.2745, clip3 0.3574, DM in-sample 0.2231, DR-fixed 0.2769). So "DR cuts sd 0.51 -> 0.28" is true but DR is not better than DM in RMSE here.
- Consequence: learner believes in-sample fitting always kills DR's correction, or that DR always beats DM.
- Fix: (a) state the identity only for saturated/tabular q̂ with unweighted means; (b) add a variant with context x and a regularised/ cross-fitted q̂ to show the correction shrinks but does not vanish; (c) show RMSE next to bias/sd and note DM-biased beats DR at n=10.

### M4 | Major | 05 §5.2 SlateQ worked example has a wrong denominator
- Observed: "gives P = (2,1,4)/9 and Q = 2.125". With null score 1 the total is 2+1+4+1 = 8, so P = (0.25, 0.125, 0.5) and Q = 0.25·5 + 0.125·3 + 0.5·1 = 2.125 (the value quoted, and P(click) = 7/8 as quoted). "/9" gives Q = 1.889. The first example (P = 0.4/0.2/0.2, Q = 3.4) is correct.
- Fix: change "/9" to "/8" (null item included).

### M5 | Major | 06 §0.1 vs §7.2/§13: contradictory statement about KL anchoring
- Observed: §0.1 says DPO/IPO/KTO/ORPO/SimPO "still implement KL-regularised reward maximisation (unlike DT)". §7.2 ("dropping π_ref removes the KL anchor") and the §13 table (ORPO, SimPO: reference model = no) say the opposite for ORPO/SimPO.
- Consequence: the opening framing of chapter 12 (the DT-vs-optimisation contrast) is wrong for two of five methods.
- Fix: rewrite §0.1 as: DPO/IPO/KTO implement KL-anchored objectives via π_ref; ORPO/SimPO are reference-free supervised contrasts with no explicit KL.

### M6 | Major | 03 §9 [local] D4RL statistics have no script or output in `verification\`
- Observed: the 15-row dataset table (N, trajectories, returns, dropped steps, state mean/std, file sizes) is tagged `[local]` but `verification\` contains only scripts 01-08, none of which loads D4RL files; 04 §11 says "Any D4RL/Minari data statistics ... Not available - no numbers fabricated" and that `~\.d4rl` does not exist.
- My consistency checks: the table is internally consistent (hopper-ME trajectories 3213 = 2186 + 1027; ME return mean 2089.9 recomputes to 2090.0; normalised means recompute, e.g. hopper-medium (1422.1+20.27)/3254.57 = 44.3; 3600→111.2, 12000→98.9, 5000→108.9 all recompute). They are plausible, not fabricated-looking, but unreproducible and contradict 04's statement.
- Fix: add `verification\09_d4rl_stats.py` + output (or move the table to an "unverified [local, no script]" appendix). Reconcile with 04 §11.

### M7 | Major | 04 §10 numpy examples cannot expose the behaviours they claim to teach
- Observed: (a) "check R_t = r_t + R_{t+1}" tests the recursion that defines `discount_cumsum`; (b) the inference update is run with target = the trajectory's own return (6), so `R_t - r_t` reproduces the RTG exactly (an identity); it never shows what happens when target ≠ achievable return; (c) "TD(0) converges to RTG, MC = TD" holds trivially for γ=1, a single deterministic trajectory. I re-ran the script: output is byte-identical to the saved output, so no bug, just low diagnostic value.
- Fix: add (1) target 8 vs achieved 6: conditioning goes negative, shows out-of-range target; (2) a two-trajectory stochastic example where MC return and TD value differ; (3) keep the 3-state chain (correct: Q(s1,adv)=1, Q(s0,adv)=0.9, Q(s0,stay)=0.81).

### M8 | Major | 01 §2/§1 framing of DT results
- "Limits: ... only 15.8% of generated paths are stitched novel paths [paper App. A]": App. A.3 presents 15.8% as one of two *reasons for the favourable result* (the other: segment copied from data). It is not a stated limit. Also it is App. A.3 (graph shortest path), not "App. A".
- Comparison table row "DT ... simple, matches CQL on D4RL/Atari": paper's own caption says "comparably to CQL on 3 of 4 games"; Qbert is 15.4 vs 104.2 (03 §7). State both.
- Fix: reword to "15.8% of paths are original stitched paths (rest are in-data segments)" and "DT 267.5/15.4/106.1/2.5 vs CQL 211.1/104.2/111.9/1.7".

---

### m1 | Minor | 01 and others: unresolved-but-cheap items now resolvable
- DT Table 9/10 warmup "10^5 steps" is literally printed in ar5iv (and A.2.1 says training is 10^5 gradient steps), so warmup = whole run; the code uses 10,000. 03 §6 #5 says "paper typo or rendering artifact": it is in the source text, not a rendering artifact. Present as "paper states 1e5 (= entire training); code default 1e4".
- R1 "GRPO clip ratio ε = 10" (06 §6.5/§15.2) is literally in the R1 v2 text (§3.2.1) and the paper adds "the clip ratio plays a crucial role... lower truncates gradients, higher causes instability". Drop the "verify" hedge; keep "paper-reported; TRL default 0.2".
- MGDT: the 126% IQM comes from a **single training seed** (paper §4.1: "we only evaluated one training seed"; 40M model: IQM 0.95 ± 0.05 over 5 seeds in App.). 01 §6 omits this. Also fine-tuning "1% (~500k)" (01) vs paper text "1% (1M steps)" (the paper is itself inconsistent: 1% of 100M vs "sampled from the 50M step dataset").
- Brandfonbrener Fig. 2: 07 says "horizon H=4 (as printed)"; the paper says "horizon H ≫ 4" and the point is ~10^{H/2} samples (P(g>H/2) ≤ 0.5·0.1^{H/2}). State the exponential in H, not H=4.
- 04 §9: RT-1 code defaults `num_layers=1, layer_size=4096` vs paper "8 self-attention layers, 19M params" (01 §11). Add "defaults are not the published config" so learners do not read 1 layer.
- OBP Table 1 (05 §4.1): Women's Bernoulli-TS CI "±0.056" is copied as printed but is statistically implausible for n=7.77M at 0.64% (expected about ±0.0056, as ALL/Men's rows are ±0.004/±0.008). Do not render that CI; mark "as printed, suspect".
- Q-Transformer (01 §10): 72 eval tasks, categories 18 + 7 + 47 = 72 (paper text says 48, sums to 73). Cosmetic.

### m2 | Minor | Tag-system misuse
- 01 §1 comparison table and several "Official figures ... (teaches: ...)" lines carry no tags; the "teaches" clauses are `[inferred]`.
- 01 §3: the `[code]` tag on the n_embd disagreement is wrong (misread of config; see B1).
- 05 §1.3 UCB1 index tagged `[paper]` but read only from a search snippet (05 §10 admits); tag `[paper-snippet]` or `[inferred]`.
- 05 §3.6 `[computed]` used for a general claim that only the toy supports (M3).
- 03 §9 `[local]` with no script (M6).
- 03 §6 #5: `[inferred]` reasoning about "typo" is fine; the ar5iv text shows it is the paper's own text.
- 06 §6.5 "TRL defaults `beta=0`, `loss_type=dapo`" tagged `[code]` on main; versions drift (TRL v1.18.2); pin a commit like 07 does.
- 06 §10.9/§0 venue names "from background knowledge" are acknowledged; I verified arXiv ids/titles for 18 ids via the arXiv API (see below), but not venues.

### m3 | Minor | Over-complexity / duplication
- DT hyper-parameters are restated in 01 §2, 03 §3 and 04 §2; they already diverged (B1 for TT, "H=4", embed dim). Keep one canonical config table (03 §3) and have 01/04 link to it.
- 00 §(d) keeps an optional worker layer. The heaviest numeric lab here (200,000 x 10 IPS/DR Monte Carlo) is a ~1 s numpy run; in a browser, precompute the table and ship it (labelled toy/[computed]) or run a 5,000-log sample on the main thread. Worker only if a measured block > 50 ms occurs.

---

## What I re-ran / checked and found correct

Re-run or recomputed (all match the notes):
- `04_numpy_rtg_bellman.py` re-executed: output byte-identical to saved output (RTG [6,5,5,3,3]; γ=0.9 → [4.5883, 3.987, 4.43, 2.7, 3.0]; chain Q 1 / 0.9 / 0.81).
- `08_corl_iql_expectile.py` re-executed in `fb-local-test` env: τ=0.7 losses 2.8/1.2, expectile V 4.935 (τ .7), 7.750 (τ .9), target 5.95, exp-adv 0.0498 / 1 / 20.0855 / 100 (clamp) all identical.
- 07 §1.6 GAE (γ .99, λ .95): δ = [0.094, 1.192, −0.404, 1.897]; Â(λ=.95) = [2.435855, 2.490011, 1.380128, 1.897]; λ=0 and λ=1 columns, return targets; recursion equals the direct sum.
- 07 PPO 3-sample table (L^CLIP mean 0.5833 vs unclipped 0.7); 06 PPO/DAPO clip examples; 07 Paster gambling Bayes (P(a1|r=1)=1/3, value −1/6).
- 06 DPO/IPO table (Δ=2, −2; loss 0.5981/0.7981; grad weights 0.4502/0.5498; IPO 9/49), KTO, RLOO, GRPO z-scores (pop vs TRL sample std), KL k3, ORPO (0.6584), SimPO (1.2412), PRM product 0.342, symlog values.
- 05 §3.7 all 10-row estimators (IPS .8167, SNIPS .5158, clip .5167, DM .52, DR variants .5833/.2233), the support-hole 0.17 vs 0.65, LinUCB, UCB1 indices, Chen λ_K table, OBD row sum 26.70M, Monte-Carlo table (see M3).
- 04 / 03 parameter arithmetic: official 727,695, HF Hopper 858,767, HF default 1,256,854, TT 1,225,472 (tok_emb 1601x128, head 16x101x128, blocks 4 x 198,272); D4RL normalised-score arithmetic (see M6); DT Atari raw→gamer-normalised (Breakout (76.9−2)/28 = 267.5; Qbert 15.4; CQL Qbert 14012 → 104.2).

Spot-checked against primary source (16): 
1. DT Table 9 warmup "10^5" + 10^5 steps (ar5iv) ✓ (m1). 2. DT Table 8 Atari hyper-parameters and RTG targets 90/2500/20/1450 ✓. 3. DT Table 2 averages (M1) ✗ printed pair swapped. 4. Diffuser Table 2 average 77.5 + block stacking 58.7/45.6/58.9 ✓. 5. DD Table 1 average 75.3 / 81.8 and per-cell differences (B3). 6. TT App. A (4 layers, 4 heads, 128, 2.5e-4, 2000-update warmup, 80 epochs) ✓; repo `n_embd*n_head` (B1). 7. TT Table 1 averages 74.7/72.6/78.9 and Table 2 AntMaze avg 84.0 ✓. 8. MGDT 10M steps, LAMB, lr 3e-4, 4000 warmup, 156 tokens, 126%, 4.1B steps, model sizes (4/512, 6/768, 10/1280) ✓ (+ single seed). 9. RT-1 Table 2 (97/76/83/59; Gato 65/52/43/35; BC-Z 72/19/47/41; XL 56/43/23/35), 35M, 16M EfficientNet ✓. 10. Q-Transformer 56/33/27/25 and 82% RT-1 at 300k ✓. 11. Brandfonbrener Thm 1 (1/α_f + 2)εH², Cor. 1 (+3), Thm 2 C_f/α_f H²√(2L) ✓ (Fig. 2 note in m1). 12. DPO Eq. 7, gradient, β=.1, batch 64, RMSprop 1e-6, 150 warmup ✓. 13. pi0 flow-matching: A^τ = τA + (1−τ)ε, u = A − ε, Euler τ=0→1, H=50 ✓. 14. R1 first-stage RL hyper-parameters incl. ε=10 ✓. 15. Emmons Table 1 gym/kitchen rows as transcribed in 07 ✓ (DT column = 107.6/108.1 matches). 16. D4RL README licences; DD license none; ODT NOASSERTION (B4). arXiv ids/titles/dates for 2210.13435, 2111.10364, 2110.06206, 2310.03022, 2201.12122, 2211.14655, 2307.02484, 2304.08487, 2306.05167, 2210.14215, 2005.01643, 2310.12036, 2306.14892, 2403.19925, 2204.05618, 2402.14740, 2405.12094 all match the notes (07's Kumar title correction is right: the ICLR 2022 paper is "When Should We Prefer Offline RL Over Behavioral Cloning?").

Good practice worth keeping: version/commit pinning (03, 04), explicit paper-vs-code disagreement tables (03 §6, 06 §3.4, 07 §1.4), "Not verified" sections in every note, 07 §0 corrections to the brief, and 05's refusal to present README `1.198` as a benchmark.

## What I did not inspect
02-rl-foundations.md (ignored per brief); the PDF versions of papers (notes and I used HTML renders; ar5iv PDF fetch returned binary); figure images; Gato, RT-2, ODT, EDT, Prompt-DT, StARformer, Decision S4/DeMa numeric tables; Dudík Thm 2 variance formula; InstructGPT appendix values; TRL/OBP/CleanRL line numbers; venue names. I did not re-run scripts 01-03, 05-07 (they depend on repos under the other session's state dir; script 03 output was read, not re-executed).
