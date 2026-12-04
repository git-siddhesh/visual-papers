# 05 — Decision making from logged data: bandits, off-policy evaluation/learning, slates, ads

Research note for a later interactive lesson. Public sources only (arXiv, official repos, official docs). No Microsoft-internal facts.
Retrieved 2026-11-20. Every claim is tagged:

- **[paper]** read in the cited paper text (arXiv HTML / NIPS abstract page)
- **[code]** read in the cited source file (line numbers = `master` at retrieval time; they can drift)
- **[docs]** read in official docs / README / LICENSE
- **[computed]** produced by my own Python run (script in §9; numpy, seed 0 / seed 1)
- **[inferred]** my reasoning or standard knowledge, **not** verified in a source I opened

Notation used throughout: context $x$, action $a$, reward $r$ (or loss/cost $c$ in VW/CRM), logging (behavior) policy $\pi_b$, target (evaluation) policy $\pi_e$, logged propensity $p_i=\pi_b(a_i\mid x_i)$, importance weight $w_i=\pi_e(a_i\mid x_i)/p_i$, reward model $\hat q(x,a)$, policy value $V(\pi)=\mathbb E_{x,\,a\sim\pi,\,r}[r]$.

---

## 0. One-page map (what to teach, in order)

| # | Concept | Key question | Needs logged propensity? | Primary source |
|---|---|---|---|---|
| 1 | MAB / contextual bandits (ε-greedy, UCB, TS, LinUCB) | How to explore online? | No to *run*; **yes** if you later want to evaluate offline | Auer 2002; Chapelle & Li 2011; Li et al. 2010 |
| 2 | Replay | Offline eval when logging was uniform random | Implicit (uniform = $1/K$) | Li et al. 2011 (arXiv:1003.5956) |
| 3 | IPS / SNIPS / DM / DR / clipping | Value of a *new* policy from old logs | **Yes** (IPS, SNIPS, DR); no for DM | Dudík et al. 2011; Swaminathan & Joachims 2015 |
| 4 | CRM / POEM | *Learn* a policy from logs safely | **Yes** | Swaminathan & Joachims 2015 |
| 5 | Open Bandit Dataset + Pipeline; VW | Reproducible tooling and the only public dataset with two logged policies | Yes (`action_prob`, `pscore`, `p_log`) | Saito et al. 2020/21; VW docs |
| 6 | Top-K REINFORCE; SlateQ | Slates and long-term value | Top-K: yes (estimated $\hat\beta$); SlateQ: needs a choice model | Chen et al. 2019; Ie et al. 2019 |
| 7 | Auto-bidding / pacing with RL (brief) | Budgeted sequential bidding | Needs a market-price model (censored logs) | Cai et al. 2017; Wu et al. 2018 |
| 8 | Offline RL | Same problem with state & horizon | Support/coverage ↔ propensity | Levine et al. 2020 |

**Spine of the lesson [inferred]:** "A log only tells you about actions the old system tried. Everything below is a different way of *correcting for* — or *refusing to extrapolate beyond* — what the log covered."

---

## 1. Multi-armed and contextual bandits

### 1.1 References
| Item | Reference | Link |
|---|---|---|
| UCB1, ε<sub>n</sub>-greedy | Auer, Cesa-Bianchi, Fischer, *Finite-time Analysis of the Multiarmed Bandit Problem*, Machine Learning 47, 2002 (no arXiv) | https://homes.di.unimi.it/~cesabian/Pubblicazioni/ml-02.pdf (PDF — only the search-snippet text was read, see §10) |
| Thompson sampling | Chapelle & Li, *An Empirical Evaluation of Thompson Sampling*, NIPS 24, 2011 (no arXiv) | https://papers.nips.cc/paper_files/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html (abstract only read) |
| LinUCB | Li, Chu, Langford, Schapire, *A Contextual-Bandit Approach to Personalized News Article Recommendation*, WWW 2010. **arXiv:1003.0146 (v2, 1 Mar 2012)** | https://arxiv.org/abs/1003.0146 |
| Bake-off | Bietti, Agarwal, Langford, *A Contextual Bandit Bake-off*, JMLR. **arXiv:1802.04064 (v5, 4 Jun 2021)** | https://arxiv.org/abs/1802.04064 |

### 1.2 Official code and license
- No official code for Auer / Chapelle & Li / Li et al. found [docs: not found].
- Reference implementations of ε-greedy, Bernoulli TS, LinUCB, LinTS, LinEpsilonGreedy live in Open Bandit Pipeline `obp/policy/` (**Apache-2.0**) [docs: README License section + `LICENSE`]; VW provides `--cb_explore`/`--cb_explore_adf` with `--epsilon`, `--first`, `--bag`, `--cover`, `--softmax` (**BSD-3-Clause**, copyright Microsoft Corp, Yahoo! Inc. and contributors) [docs: `LICENSE`, VW tutorial].

### 1.3 Algorithms and equations

**ε-greedy** [paper: Li 2010 §2.2]: with prob. $1-\epsilon$ play $\arg\max_a\hat\mu_{t,a}$, with prob. $\epsilon$ a uniformly random arm. Decaying $\epsilon$ gives vanishing per-step regret.
*Logged propensity of ε-greedy over $K$ arms* [inferred]: greedy arm $1-\epsilon+\epsilon/K$, every other arm $\epsilon/K$. With $K=3,\epsilon=0.1$: $0.9333,\ 0.0333$ [computed].
*Code* [code `obp/policy/contextfree.py:68-74`]: `if rand() > epsilon and action_counts.min() > 0:` exploit (`reward_counts/action_counts`, top `len_list`), else random choice. Note OBP's `epsilon` is the **exploration** probability (default `1.0` = Random). Updates are applied in batches (`batch_size`, lines 88-93).

**UCB1** [paper: Auer 2002, Fig. 1 via snippet]: play the machine $j$ maximizing
$$\bar x_j+\sqrt{\frac{2\ln n}{n_j}}$$
($\bar x_j$ = average reward of $j$, $n_j$ = times $j$ played, $n$ = total plays). Rewards assumed in $[0,1]$. The paper claims logarithmic regret uniformly in $n$ [paper: same snippet]; the exact constants were **not** re-read (see §10).

**Thompson sampling (Bernoulli)** [code `obp/policy/contextfree.py:215-219`]: draw $\theta_a\sim\mathrm{Beta}(\text{successes}_a+\alpha_a,\ \text{failures}_a+\beta_a)$ (priors default to 1,1, lines 203-204), play top-`len_list` by $\theta_a$. Posterior update is a count increment.

**LinUCB (disjoint)** [paper: Li 2010 §3.1, Eqs. 2–5, Algorithm 1]. Assume $\mathbb E[r_{t,a}\mid \mathbf x_{t,a}]=\mathbf x_{t,a}^\top\boldsymbol\theta_a^*$.
$$\mathbf A_a=\mathbf D_a^\top\mathbf D_a+\mathbf I_d,\qquad \hat{\boldsymbol\theta}_a=\mathbf A_a^{-1}\mathbf b_a,\qquad
a_t=\arg\max_{a\in\mathcal A_t}\Big(\mathbf x_{t,a}^\top\hat{\boldsymbol\theta}_a+\alpha\sqrt{\mathbf x_{t,a}^\top\mathbf A_a^{-1}\mathbf x_{t,a}}\Big)$$
with $\alpha=1+\sqrt{\ln(2/\delta)/2}$ (Eq. 4 confidence bound holds w.p. $\ge 1-\delta$) [paper].

Algorithm 1 steps [paper]: for each trial observe all arm features; for new arm init $\mathbf A_a\!\leftarrow\!\mathbf I_d$, $\mathbf b_a\!\leftarrow\!\mathbf 0$; compute $\hat{\boldsymbol\theta}_a$ and the UCB $p_{t,a}$; play $\arg\max p_{t,a}$; observe $r_t$; update $\mathbf A_{a_t}\!\leftarrow\!\mathbf A_{a_t}+\mathbf x\mathbf x^\top$, $\mathbf b_{a_t}\!\leftarrow\!\mathbf b_{a_t}+r_t\mathbf x$.
Hybrid model (shared + per-arm coefficients), Eq. 6 $\mathbb E[r]=\mathbf z^\top\boldsymbol\beta^*+\mathbf x^\top\boldsymbol\theta_a^*$, is Algorithm 2 [paper].
Regret: "$\tilde O(\sqrt{KdT})$" for a fixed arm set, obtained by adapting Auer's LinRel analysis (the paper says it is *not* the focus and does not prove it in full) [paper §3.1].
Complexity: linear in #arms, ≤ cubic in $d$; can cache $\mathbf A_a^{-1}$ periodically [paper].
OBP implementation [code `obp/policy/linear.py:241`]: `ucb_scores = context @ theta_hat + self.epsilon * sigma_hat` — the `epsilon` argument plays the role of $\alpha$; inverse maintained by Sherman–Morrison rank-1 update (lines 73-78).

### 1.4 Data requirements
- Online bandits need only (context, chosen arm, reward) *as they happen* [paper].
- To evaluate or learn from the resulting log **offline**, you must also have logged $\pi_b(a\mid x)$. Deterministic UCB/greedy logs have propensity 0/1 and are close to useless for IPS [inferred]. Randomized TS or ε-greedy logs are usable; OBD's Bernoulli-TS propensities were obtained by Monte-Carlo simulation of the Beta posteriors [paper: OBP paper §3 footnote 3].

### 1.5 Known failure modes
- Linear-payoff misspecification in LinUCB; $\alpha$ from Eq. 4 "may be conservatively large", so tune it [paper].
- ε-greedy explores *unguided*; UCB explores by uncertainty [paper: Li 2010 §2.2].
- In the Bietti et al. bake-off, a simple greedy baseline that "only explores implicitly through the diversity of contexts" was a surprisingly close second to the best method [paper: abstract of 1802.04064].
- Batch updating (OBP `batch_size`) means the logged policy lags the data — propensities must be those of the policy *at serving time* [inferred from code lines 88-93].

### 1.6 Worked numeric examples [computed]
**LinUCB, $d=2,\alpha=1$.** One arm, one observation $\mathbf x_1=(1,0)$, reward 1 ⇒ $\mathbf A=\mathrm{diag}(2,1)$, $\mathbf b=(1,0)$, $\hat{\boldsymbol\theta}=(0.5,0)$.

| query $\mathbf x$ | mean $\hat\theta^\top x$ | width $\sqrt{x^\top A^{-1}x}$ | UCB |
|---|---|---|---|
| (1,0) (seen direction) | 0.5 | 0.7071 | **1.2071** |
| (0,1) (unseen direction) | 0.0 | 1.0000 | **1.0000** |
| (1,1) | 0.5 | 1.2247 | **1.7247** |

After 4 pulls of $(1,0)$ with reward 1: $\hat{\boldsymbol\theta}=(0.8,0)$, widths $0.4472$ (seen) vs $1.0$ (unseen) — uncertainty shrinks only where data exists. *Teaching point:* UCB of an unseen direction stays at $\alpha\cdot1$.

**UCB1 at $n=100$.** A: $\bar x=0.5,n_j=60$ → bonus 0.3918 → index **0.8918**; B: 0.4, 30 → 0.5541 → **0.9541**; C: 0.2, 10 → 0.9597 → **1.1597**. Arm C has the *lowest* mean but the *highest* index → gets pulled.

**Thompson sampling.** Beta(1,1) priors; A 30 succ/30 fail → Beta(31,31) mean 0.500 sd 0.063; B 12/18 → Beta(13,19) mean 0.406 sd 0.085; C 2/8 → Beta(3,9) mean 0.250 sd 0.120. 100 000 posterior draws (seed 1): pick frequency A 0.782, B 0.183, C 0.036 (probability matching; the *propensity* of TS is exactly this pick probability).

### 1.7 Official figures / docs
- Li 2010 **Figure 1**: "A snapshot of the 'Featured' tab in the Today Module on Yahoo! Front Page. By default, the article at F1 position is highlighted at the story position." Teaches: the logged setting (4 candidate articles, 1 featured slot, click = reward) [paper].
- Li 2010 **Figure 2** (a–d): "Parameter tuning: CTRs of various algorithms on the one-day tuning dataset" (deployment vs learning bucket; ε-greedy vs UCB variants). Teaches: algorithm hyper-parameters (ε, α) must be tuned on held-out logged data [paper].
- Li 2010 **Table 1**: one-week CTR of all algorithms vs data size (100 %…1 %), lift over ε-greedy; abstract headline "12.5 % click lift", larger when data is scarce [paper].
- VW contextual-bandit tutorial (see §4): https://vowpalwabbit.org/docs/vowpal_wabbit/python/9.1.0/tutorials/python_Contextual_bandits_and_Vowpal_Wabbit.html [docs].
- Copyright note: arXiv 1003.0146/1103.4601/1502.02362 are under arXiv's non-exclusive licence; 1812.02353v3 shows CC BY-NC-SA 4.0 [paper: arXiv listing]. **Redraw figures; do not copy them** [inferred].

---

## 2. Replay: the first offline evaluator

**Reference:** Li, Chu, Langford, Wang, *Unbiased Offline Evaluation of Contextual-bandit-based News Article Recommendation Algorithms*, WSDM 2011, **arXiv:1003.5956 (v2, 1 Mar 2012)** [paper: abstract]. Also Li 2010 §4, Algorithm 3 "Policy_Evaluator", Theorem 1 [paper].

**Algorithm 3** [paper: Li 2010 §4]: stream logged events $(\mathbf x_1..\mathbf x_K,a,r_a)$; for each of $T$ desired events, loop `repeat get next event until π(h_{t-1}, x) = a`; append event to history, $R_t\!\leftarrow\!R_{t-1}+r_a$; output $R_T/T$.
Theorem 1 [paper]: if the log was collected by a **uniform-random** policy with i.i.d. events, the history distribution under the evaluator equals that of running $\pi$ live; expected events needed to retain $T$ = $KT$ (retain prob. exactly $1/K$).
Weakening to non-uniform randomized logs "using rejection sampling, at cost of decreased efficiency" is asserted but details omitted [paper].

**OBP's `ReplayMethod`** [code `obp/ope/estimators.py:42-113`]:
$$\hat V_{\mathrm{RM}}=\frac{\mathbb E_n[\mathbb I\{\pi_e(x_t)=a_t\}\,r_t]}{\mathbb E_n[\mathbb I\{\pi_e(x_t)=a_t\}]}$$
(code: `estimated_rewards = action_match * reward / action_match.mean()`, line 113; match test is `action_dist[...]==1`, i.e. deterministic $\pi_e$, line ~109).

**Failure modes:** needs uniform-random (or known-propensity) logging; throws away $(1-1/K)$ of data; match events shrink as $K$ grows or as $\pi$ becomes more specific [paper+inferred].

---

## 3. Off-policy evaluation (OPE) and learning (OPL)

### 3.1 References
| Item | Reference |
|---|---|
| DR | Dudík, Langford, Li, *Doubly Robust Policy Evaluation and Learning*, ICML 2011. **arXiv:1103.4601 (v2, 6 May 2011)** |
| CRM / POEM / clipping | Swaminathan & Joachims, *Counterfactual Risk Minimization: Learning from Logged Bandit Feedback*, ICML 2015. **arXiv:1502.02362 (v2, 20 May 2015)** |
| SNIPS | Swaminathan & Joachims, *The Self-Normalized Estimator for Counterfactual Learning*, NIPS 28, 2015 (no arXiv; abstract read) https://papers.nips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html |
| Non-logged propensities | Strehl, Langford, Kakade, Li, *Learning from Logged Implicit Exploration Data*. **arXiv:1003.0120 (v2, 14 Jun 2010)** (abstract read) |
| Shrinkage/DRos | Su, Dimakopoulou, Krishnamurthy, Dudík, *Doubly Robust Off-Policy Evaluation with Shrinkage*, ICML 2020. **arXiv:1907.09623 (v2, 18 Sep 2020)** (abstract read) |

### 3.2 Official code and license
- No official code release found for Dudík 2011 or CRM/POEM in sources I opened (§10).
- Maintained implementations: **OBP** `obp/ope/estimators.py` (Apache-2.0) [code]; **VowpalWabbit/estimators** (`pip install vw-estimators`; BSD-3-Clause, "Copyright (c) 2020, Microsoft Corp and individual contributors") with `src/estimators/bandits/{ips,snips,cressieread,gaussian,clopper_pearson,cs,mle}.py`; API `add_example(p_log, r, p_pred)` computing `w = p_pred / p_log` (snips.py:15-16) [docs: README+LICENSE; code].

### 3.3 Setting and the three assumptions to state in the lesson
Logged data $\mathcal D=\{(x_i,a_i,r_i)\}_{i=1}^n$, $(x_i,a_i,r_i)\sim p(x)\pi_b(a\mid x)p(r\mid x,a)$ i.i.d. [paper: OBP §2.1]. Dudík 2011 allows an adaptive logger $p(a\mid x,h)$ with history $h$ [paper].
1. **Logged propensities (or a good estimate $\hat p$)** — required by IPS/SNIPS/DR [paper].
2. **Support / positivity:** $\pi_e(a\mid x)>0\Rightarrow\pi_b(a\mid x)>0$ [inferred; implicit in $w=\pi_e/\pi_b$ and in Dudík's $\delta=1-p/\hat p$ requiring $\hat p>0$].
3. **No unobserved confounding / i.i.d. stationarity** [inferred; Dudík analysis assumes $\hat p,\hat\varrho$ fixed independently of the evaluation sample, e.g. by splitting — *this one is [paper]*].

### 3.4 Estimator equations (exact)

**Direct method (DM)** [paper: Dudík §2.1; OBP §2.2]
$$\hat V_{\mathrm{DM}}(\pi_e)=\frac1n\sum_{i}\sum_{a}\pi_e(a\mid x_i)\,\hat q(x_i,a)$$
(Dudík writes $\hat\varrho_{\pi(x)}(x)$ for deterministic $\pi$.) Code: `estimated_rewards_by_reg_model` averaged under `action_dist` [code `estimators.py:735-738`]. Bias $=\mathbb E_x[\Delta]$, $\Delta=\hat\varrho-\varrho$ [paper Thm 1].

**Inverse propensity scoring (IPS / IPW)** [paper: Dudík §2.1 (Horvitz–Thompson); OBP §2.2]
$$\hat V_{\mathrm{IPS}}(\pi_e)=\frac1n\sum_{i}w_i r_i,\qquad w_i=\frac{\pi_e(a_i\mid x_i)}{\pi_b(a_i\mid x_i)}$$
Unbiased if $\pi_b$ is known and support holds; "typically has a much larger variance ... more severe when $p(a\mid x,h)$ gets smaller" [paper]. Bias with estimated propensity: $\mathbb E_x[\varrho_{\pi(x)}\delta]$ [paper Thm 1].
Code [code `estimators.py:334-337`]: `iw = action_dist[...]/pscore; iw = np.minimum(iw, lambda_); return reward*iw`.

**Clipped IPS** (Ionides 2008, used by CRM) [paper: Swaminathan & Joachims §4]
$$\hat R^{M}(h)=\frac1n\sum_i\delta_i\min\Big\{M,\frac{h(y_i\mid x_i)}{p_i}\Big\}$$
($\delta$ = *loss*, $\in[-1,0]$ in their convention); "smaller values of $M$ induce larger bias". OBP: `lambda_` (default $\infty$) [code lines 334-337].

**Self-normalized IPS (SNIPS)** [paper: NIPS 2015 abstract: replaces the conventional estimator to avoid "propensity overfitting"; formula from code:]
$$\hat V_{\mathrm{SNIPS}}(\pi_e)=\frac{\sum_i w_i r_i}{\sum_i w_i}$$
Code [code `estimators.py:655-656`]: `iw = ...; return reward * iw / iw.mean()`. VW estimators `snips.py:20-22`: `weighted_reward / weighted_examples_count`. Biased but consistent, invariant to additive reward shift, bounded in the reward range [inferred — standard; the abstract only states it avoids the propensity-overfitting problem].

**Doubly robust (DR)** [paper: Dudík Eq. (1); OBP §2.2]
$$\hat V_{\mathrm{DR}}(\pi_e)=\frac1n\sum_i\Big[\sum_a\pi_e(a\mid x_i)\hat q(x_i,a)+w_i\big(r_i-\hat q(x_i,a_i)\big)\Big]$$
Code [code `estimators.py:981-994`]: `estimated_rewards = np.average(q_hat_at_position, weights=action_dist_at_position); estimated_rewards += iw * (reward - q_hat_factual)`.
- Bias (stationary logger): $\big|\mathbb E[\hat V_{\mathrm{DR}}]-V\big|=\big|\mathbb E_x[\Delta\,\delta]\big|$, with $\Delta=\hat\varrho-\varrho$, $\delta=1-p/\hat p$ [paper Thm 1]. IPS is DR with $\hat\varrho\equiv0$ [paper].
- Variance [paper Thm 2]:
$$\mathrm{Var}[\hat V_{\mathrm{DR}}]=\tfrac1n\Big(\mathbb E[\varepsilon^2]+\mathrm{Var}_x[\varrho_{\pi(x)}+\Delta\delta]+\mathbb E_x\big[\tfrac{1-p}{p}\Delta^2(1-\delta)^2\big]\Big)$$
and for IPS the third term is $\mathbb E_x[\tfrac{1-p}{p}\varrho_{\pi(x)}^2(1-\delta)^2]$ — much larger when $p\ll1$ and $|\Delta|<\varrho$. DM: $\mathrm{Var}=\tfrac1n\mathrm{Var}_x[\varrho_{\pi(x)}+\Delta]$ (no dependence on logger or reward noise).
- "**either** $\Delta\approx0$ **or** $\delta\approx0$ ⇒ approximately unbiased" = double robustness [paper].
- Variance-based claim: DR semiparametrically efficient if $\hat q$ correctly specified; can have larger asymptotic MSE than IPS if misspecified [paper: OBP §2.2, citing Dudík/others].

**Weight-modification family implemented in OBP** (useful for a "slider" demo):
| Estimator | weight $\hat w$ | Code line |
|---|---|---|
| IPW / DR clipping | $\min\{\lambda,w\}$ | `estimators.py:984` |
| Switch-DR | $w\cdot\mathbb I\{w\le\lambda\}$ (DM used elsewhere) | `:1474` |
| DRos (shrinkage) | $\hat w=\dfrac{\lambda w}{w^2+\lambda}$ | `:1671` |
| Sub-Gaussian IPW/DR | $\hat w=\dfrac{w}{1-\lambda+\lambda w}$ | `:1871, 2060` |
| SNDR | $\dfrac{w\,(r-\hat q)}{\mathrm{mean}(w)}$ | `:1353` |
(Shrinkage paper frames $\lambda$ as chosen to minimize an MSE bound [paper: abstract 1907.09623].)

**CRM objective (learning, not just evaluating)** [paper: Swaminathan & Joachims Table 1, §4]
$$\hat h^{\mathrm{CRM}}=\arg\min_{h\in\mathcal H}\ \hat R^{M}(h)+\lambda\sqrt{\frac{\widehat{\mathrm{Var}}(h)}{n}}$$
where $\widehat{\mathrm{Var}}(h)$ is the empirical variance of the clipped importance-weighted losses; derived from an empirical-Bernstein generalization bound [paper]. Three IPS pitfalls the paper lists: (1) not invariant to additive loss shifts → degenerate solutions, so scale $\delta\in[-1,0]$; (2) unbounded variance when $p_i\simeq0$ → clip; (3) different $h$ have very different variances (e.g. $h_2$ explores what $h_0$ didn't) → penalize variance [paper §4]. Algorithm POEM = CRM for exponential-family stochastic linear rules, trained with AdaGrad after "repeated variance linearization" [paper]. Norm-POEM = POEM with the self-normalized estimator [paper: NIPS 2015 abstract].

### 3.5 Algorithm steps (for the lesson's "recipe" card) [inferred synthesis of the sources]
1. Check log has $(x,a,r,\,p)$; check $\pi_e$ support ⊆ $\pi_b$ support; inspect $\max w$, $\mathrm{mean}(w)\approx1$, effective sample size.
2. Fit $\hat q$ on a **separate fold / cross-fit** (OBP benchmark uses cross-fitting with gradient boosting [paper §5.2]).
3. Compute DM, IPS, SNIPS, DR (± clipping λ). Disagreement is a diagnostic, not a nuisance.
4. Bootstrap CIs (OBP `estimate_interval`, `n_bootstrap_samples` default 10 000 for IPW) [code `estimators.py` signature near line 360].
5. For *learning*: optimize a conservative objective (CRM) or add a policy constraint (§6, §8).

### 3.6 Known failure modes
- **Zero/low support** → IPS has no information about $\pi_e$ mass on unlogged actions; it silently estimates only the covered part. Example: $\pi_b=(0.7,0.3,0)$, $\pi_e=(0.1,0.3,0.6)$ ⇒ IPS expectation $=0.1(0.2)+0.3(0.5)=0.17$ vs truth 0.65 [computed by hand from the toy's $q$; §3.7].
- **Large weights / variance** (Dudík, CRM, Chen) [paper]; **clipping adds bias** [paper CRM; code].
- **DM bias** from misspecification, "cannot be easily quantified from data" [paper: OBP §2.2].
- **DR is not free:** its variance depends on the quality of $\hat q$. The correction vanishes in §3.7 only because saturated per-action sample means make residuals sum to zero within every action and weights are constant within action. Fitting on evaluation rows is not a general DR-to-DM identity: see the [contextual counterexample](./08-gap-research-report.md#1-sequential-off-policy-evaluation). Use independent folds for nuisance estimates (Dudík et al., §3).
- **Propensity misestimation / deterministic loggers** → Strehl et al.'s fix is to estimate $\hat p$ (treat a time-varying deterministic logger as randomizing over time) [paper: 1003.0120 abstract; Chen §4.2 summarises].
- **Estimator choice is data-size dependent:** OBD benchmark — DM best in the small-sample regime (n = 10 000) for Men's/Women's, DRos best at n = 300 000; DRos's λ matters a lot and auto-tuning is imperfect [paper: OBP §5.3, Tables 4–6].
- **Slate/position interference** violates "reward depends only on item and position" (OBD's own assumption) [paper: OBP §6].

### 3.7 Worked numeric example: 3 actions, 10 logged rows [computed]
Hidden truth (the learner never sees it): $q=(0.2,0.5,0.8)$; logger $\pi_b=(0.6,0.3,0.1)$ (context-free to keep it small); target $\pi_e=(0.1,0.3,0.6)$.
True values: $V(\pi_b)=0.35$, $V(\pi_e)=0.1(.2)+.3(.5)+.6(.8)=\mathbf{0.65}$.

Log (n = 10; $w=\pi_e/\pi_b$): action 1 → $w=1/6$; action 2 → $w=1$; action 3 → $w=6$.

| i | a | r | w | w·r |
|---|---|---|---|---|
| 1–5 | 1 | 0,1,0,0,0 | 0.1667 | 0.1667 (only i=2) |
| 6–8 | 2 | 1,0,1 | 1 | 2 |
| 9–10 | 3 | 1,0 | 6 | 6 |
Σw = 15.8333 (mean 1.583 — should be ≈1 if the log were representative; a diagnostic), Σwr = 8.1667.

| Estimator | Formula on this log | Value |
|---|---|---|
| IPS | 8.1667 / 10 | **0.8167** |
| SNIPS | 8.1667 / 15.8333 | **0.5158** |
| IPS clipped at λ=3 | w(a3)→3: (0.1667+2+3)/10 | **0.5167** |
| DM, $\hat q$ = per-action empirical mean = (0.2, 0.6667, 0.5) | 0.1·0.2+0.3·0.6667+0.6·0.5 | **0.5200** |
| DR with that same in-sample $\hat q$ | DM + mean($w(r-\hat q)$) = 0.52 + 0 | **0.5200** (= DM; residuals sum to 0 within each action) |
| DM with an *external* constant model $\hat q\equiv0.4$ | 0.4 | **0.4000** |
| DR with $\hat q\equiv0.4$ | 0.4 + mean($w(r-0.4)$) = 0.4+0.18333 | **0.5833** |
| DM with an *external biased* model $\hat q=q+0.2$ | 0.85 | **0.8500** |
| DR with $\hat q=q+0.2$ | 0.85 − 0.62667 | **0.2233** |
(On a single 10-row log everything is noisy: the lone $a_3$ success with $w=6$ contributes 0.6 to IPS.)

**Monte-Carlo over 200 000 fresh 10-row logs** (numpy `default_rng(0)`; truth 0.65) [computed]:
| Estimator | mean | bias | sd | RMSE |
|---|---|---|---|---|
| IPS | 0.6508 | +0.0008 | 0.5105 | 0.5105 |
| SNIPS | 0.5877 | −0.0623 | 0.2673 | 0.2745 |
| IPS, clip λ=3 | 0.4105 | −0.2395 | 0.2653 | 0.3574 |
| DM (in-sample per-action mean; 0.5 if action unseen) | 0.5876 | −0.0624 | 0.2142 | 0.2231 |
| DR with that in-sample $\hat q$ | 0.5876 | −0.0624 | 0.2142 | 0.2231 (identical to DM) |
| DM, fixed biased $\hat q=q+0.2$ | 0.8500 | +0.2000 | 0 | 0.2000 |
| DR, fixed biased $\hat q=q+0.2$ | 0.6502 | +0.0002 | 0.2769 | 0.2769 |
Lessons: IPS is unbiased with known logging propensities and overlap, but its standard deviation is 0.51 on these 10-row logs. SNIPS and clipping trade bias for variance (clipping at 3 gives bias about −0.24). With those propensities and a fixed imperfect reward model, DR remains unbiased and brings sd to 0.28. It does **not** minimize every error metric: here the fixed biased DM has smaller RMSE (0.2000) than fixed-model DR (0.2769). In-sample DR equals DM only for the tabular fit as specified above. (Monte Carlo standard errors are sd/√200 000.)

### 3.8 Official figures / docs
- Dudík 2011 **Figure 1**: "Bias (upper) and rmse (lower) of the three estimators for classification error. See Table 2 for precise numbers." Teaches: on 9 UCI datasets with $p=1/k$ known, IPS and DR are unbiased while DM (linear loss model) has much larger bias, and DR has lower rmse than IPS [paper]. Setup: multiclass classification → bandit by revealing one uniformly-chosen label's loss (a reusable generator for lesson data) [paper §5.1.1]. **Figure 2** (policy optimization with IPS- vs DR-completed losses; DM dropped as "significantly worse") [paper §5.1.3].
- CRM paper Table 1 (supervised vs batch-bandit learning side-by-side: data $\{x,y,\delta,p\}$, objective $\hat R^M+\lambda\sqrt{\mathrm{Var}/n}$) — a ready-made "what changes when feedback is partial" slide [paper].
- OBP docs "Evaluation of OPE" with algorithm image `evaluation_of_ope_algo.png` (protocol in §5.3) [docs]: https://zr-obp.readthedocs.io/en/latest/evaluation_ope.html

---

## 4. Tooling: Open Bandit Pipeline / Open Bandit Dataset, and Vowpal Wabbit

### 4.1 Open Bandit Dataset (OBD) and Pipeline (OBP)
- **Reference:** Saito, Aihara, Matsutani, Narita, *Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation*, NeurIPS 2021 Datasets & Benchmarks. **arXiv:2008.07146 (v5, 26 Oct 2021)** [paper: arXiv abs]. (v1 title on ZOZO site: "Large-scale Open Dataset, Pipeline, and Benchmark for Bandit Algorithms" [docs: research.zozo.com/data.html].)
- **Code:** https://github.com/st-tech/zr-obp — **Apache License 2.0** [docs: README + `LICENSE`]; `pip install obp`; Python ≥3.7 [docs]. Docs https://zr-obp.readthedocs.io/en/latest/ . Source headers: "Copyright (c) Yuta Saito, Yusuke Narita, and ZOZO Technologies, Inc." [code].
- **Data:** full set https://research.zozo.com/data.html ; 10 000-row-per-(campaign, policy) sample in the repo's `obd/` [docs]. **Licence: CC BY 4.0** per the paper's footnote 4 [paper]; the repo README and the ZOZO page do not restate it in the text I read (see §10).
- **What it is** [paper Table 1, §3]: 7-day experiment (late Nov 2019) on ZOZOTOWN, three campaigns (ALL/Men's/Women's), each impression randomly served by either the **Random** policy or **Bernoulli Thompson Sampling**; 3 recommendation *positions*; reward = click; context = hashed user features + user-item affinity; item features.

| Campaign | Policy | #Data | #Items | CTR ± 95 % CI | Rel. CTR |
|---|---|---|---|---|---|
| ALL | Random | 1,374,327 | 80 | 0.35 % ± 0.010 | 1.00 |
| ALL | Bernoulli TS | 12,168,084 | 80 | 0.50 % ± 0.004 | 1.43 |
| Men's | Random | 452,949 | 34 | 0.51 % ± 0.021 | 1.48 |
| Men's | Bernoulli TS | 4,077,727 | 34 | 0.67 % ± 0.008 | 1.94 |
| Women's | Random | 864,585 | 46 | 0.48 % ± 0.014 | 1.39 |
| Women's | Bernoulli TS | 7,765,497 | 46 | 0.64 % ± 0.056 | 1.84 |
(sum of rows ≈ 26.7 M, "about 26M" [docs: obd/README]) [paper].
- **Fields** (`obd/README.md`) [docs]: `timestamp`, `item_id`, `position` (1,2,3 = left/center/right), `click`, **`action_prob`** ("the probability of an item being recommended at the given position"), `user_features`, `user_item_affinity`; `item_context.csv` with item features. (ZOZO site names the same field `propensity_score` — naming differs between sources.) Propensities for TS were computed by Monte-Carlo from the policy parameters [paper fn. 3].
- **Why unique** [paper Tables 2–3]: only public data with **two logged policies on the same platform + code of the logging policies** ⇒ ground truth for OPE: estimate $V(\pi_e)$ from $\pi_b$'s log and compare to the on-policy mean of $\pi_e$'s log. (Criteo and Yahoo! R6A/B have one policy; Yahoo R6 is uniform-random only.)
- **OPE-evaluation protocol** [paper §5.1; docs `evaluation_ope`]: (1) estimate $\hat V(\pi_e;\mathcal D^{(b)})$; (2) $\mathrm{SE}=(\hat V-V_{\mathrm{on}}(\pi_e))^2$ with $V_{\mathrm{on}}=\frac1{n^{(e)}}\sum r^{(e)}$; (3) bootstrap $T$ times, $\mathrm{RMSE}=\sqrt{\frac1T\sum SE}$. Docs add *relative-EE* $=|\hat V-V_{\mathrm{on}}|/V_{\mathrm{on}}$, with in-sample vs out-of-sample (time-split) variants [docs].
- **Estimators** [docs: README list] — online: Replay; offline: DM, IPW, SNIPW, DR, Switch, MRDR, DRos, SGIPW, SGDR, DML; slate: IIPS, RIPS, Cascade-DR; continuous actions: kernelized IPW/SNIPW/DR. Policies: Random, EpsilonGreedy, BernoulliTS, LinEpsilonGreedy, LinTS, LinUCB, Logistic variants; offline learners: IPWLearner, NN policy learner.
- **README quickstart** (verbatim pattern) [docs]: `OpenBanditDataset(behavior_policy='random', campaign='all')` → `bandit_feedback` (contains `action`, `reward`, `pscore`, `position`, `context`) → `BernoulliTS(..., is_zozotown_prior=True).compute_batch_action_dist(n_sim=100000, ...)` → `OffPolicyEvaluation(bandit_feedback, ope_estimators=[IPW()]).estimate_policy_values(action_dist)`; printed `relative_policy_value_of_bernoulli_ts = 1.198126...`.
- **Benchmark findings** [paper §5.3]: DRos with automatic hyper-parameter tuning best on all three campaigns at n = 300 000 (≈30–60 % more accurate than second-best); at n = 10 000 DM wins for Men's/Women's; automatic tuning prefers large λ (low bias/high variance), good for Random→BTS but suboptimal for BTS→Random. Authors' limitation: assumes item reward independent of the other slate items [paper §6]; only two policies ⇒ overfitting risk to this benchmark [paper §6].
- **Official figures** (README images in `images/`) [docs]:
  - `recommended_fashion_items.png` — "Recommended fashion items as actions in the ZOZOTOWN recommendation interface" (3 positions; teaches what "action" and "position" mean).
  - `overview.png` — "Overview of the Open Bandit Pipeline" (dataset → policy → simulator → ope modules).
  - `dataset.png` (in `obd/README.md`) — "Structure of Open Bandit Dataset".
  - `obd_stats.png` — dataset statistics table (no caption).
  - `ope_results_example.png` — "Performance of IPWLearner estimated by OPE" (bar chart of DM/IPW/DR estimates with CIs on synthetic data).
  - Paper **Figure 1**: "Fashion items as actions displayed in ZOZOTOWN recommendation interface." Tables 4–6 hold the RMSE comparisons (row labels were stripped in the HTML I read — consult the PDF).

### 4.2 Vowpal Wabbit (VW) contextual-bandit tooling
- **Repo:** https://github.com/VowpalWabbit/vowpal_wabbit — **BSD 3-Clause** ("Copyright © Microsoft Corp 2012-2014, Yahoo! Inc. 2007-2012, and many individual contributors") [docs: `LICENSE`].
- **Docs read:** "Contextual Bandits" tutorial (v9.1.0) https://vowpalwabbit.org/docs/vowpal_wabbit/python/9.1.0/tutorials/python_Contextual_bandits_and_Vowpal_Wabbit.html [docs].
- **Modes** [docs]: `--cb K` (optimize a policy from already-collected data, no exploration), `--cb_explore K` (fixed action set; needs an exploration algorithm), `--cb_explore_adf` (changing action set / rich per-action features; one line per action, features per (context, action) recommended).
- **Input format** [docs]: `action:cost:probability | features`, e.g. `1:2:0.4 | a c` — **a *cost* (lower is better), and the probability field is the logged propensity**; for ADF the action field is ignored and label info is allowed on exactly one action line.
- **Estimator for learning** `--cb_type` [docs]: `ips`, `dr`, `dm`, `mtr` (multi-task regression/importance-weighted regression).
- **Exploration** [docs]: `--first N`, `--epsilon ε`, `--bag m`, `--cover m` (Online Cover, arXiv:1402.0555), `--softmax` (ADF only). `--epsilon 0.2` ⇒ greedy w.p. 0.8, uniform w.p. 0.2.
- **OPE-only library:** VowpalWabbit/estimators (BSD-3) [docs]: IPS, SNIPS, Cressie–Read, Gaussian / Clopper–Pearson / confidence-sequence intervals; streaming `add_example(p_log, r, p_pred)` [code `snips.py:15-22`]. Per README: "given data logs collected by using a logging policy, off-policy evaluation can estimate the expected rewards for different target policies and provide confidence intervals" [docs].
- **Bake-off** (algorithm choice evidence): Bietti–Agarwal–Langford, arXiv:1802.04064v5 — optimism-based method best overall, greedy a close second, Online Cover robust [paper: abstract].
- **Teaching hook:** same data in two dialects — VW (`a:cost:p | f`) vs OBP (`action, reward, pscore`) — note cost vs reward sign flip [inferred from the two formats].

---

## 5. Slate / top-K recommender RL

### 5.1 Top-K off-policy correction for a REINFORCE recommender (YouTube)
- **Reference:** Chen, Beutel, Covington, Jain, Belletti, Chi, *Top-K Off-Policy Correction for a REINFORCE Recommender System*, WSDM 2019 (DOI 10.1145/3289600.3290999). **arXiv:1812.02353 (v3, 15 Dec 2021)**; license shown on arXiv: CC BY-NC-SA 4.0 [paper: arXiv listing].
- **Official code:** none found (production system) [docs: not found in the paper or arXiv page I read].
- **Setup** [paper §3–4]: policy gradient (REINFORCE) on trajectories; $R_t=\sum_{t'\ge t}\gamma^{t'-t}r(s_{t'},a_{t'})$.
 On-policy gradient: $\nabla_\theta J(\pi_\theta)=\mathbb E_{s_t\sim d_t^\pi,a_t\sim\pi}\big[R_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\big]$ (Eq. 2).
 Logged data comes from a mixture of historical policies $\beta$. Exact correction (Eq. 3): weight $\omega(s_t,a_t)=\frac{d_t^\pi(s_t)}{d_t^\beta(s_t)}\frac{\pi_\theta(a_t|s_t)}{\beta(a_t|s_t)}\prod_{t'=t+1}^{|\tau|}\frac{\pi_\theta(a_{t'}|s_{t'})}{\beta_\theta(a_{t'}|s_{t'})}$ — unbiased but huge variance.
 **First-order approximation (Eq. 4)** drops state-visitation ratio and future-step products:
 $$\nabla_\theta J\approx\sum_{s_t\sim d_t^\beta,\ a_t\sim\beta}\frac{\pi_\theta(a_t|s_t)}{\beta(a_t|s_t)}\,R_t\,\nabla_\theta\log\pi_\theta(a_t|s_t)$$
 biased, but the loss impact is bounded by $O(\mathbb E_{s\sim d^\beta}[D_{TV}(\pi|\beta)[s]])$ (Achiam et al. 2017, cited) [paper].
- **Policy parametrisation** [paper §4.1]: RNN user state $\mathbf s_{t+1}=f(\mathbf s_t,\mathbf u_{a_t})$ (Chaos-Free-RNN cell); softmax policy $\pi_\theta(a|\mathbf s)=\exp(\mathbf s^\top\mathbf v_a/T)/\sum_{a'}\exp(\mathbf s^\top\mathbf v_{a'}/T)$ (Eq. 6), sampled-softmax training over millions of items.
- **Behavior-policy estimation (the "missing propensity" fix)** [paper §4.2]: logging $\beta$ is infeasible (many agents, some deterministic) so they learn $\hat\beta_{\theta'}(a|s)$ with a second softmax head sharing the user state, gradient blocked into the RNN, trained on *all* trajectory items; following Strehl et al. 2010, a deterministic logger that picks $a$ then $b$ over time can be treated as randomizing.
- **Top-K correction** [paper §4.3]: assumes at most one item of the returned set gets non-zero reward and item returns are independent of the other items in the set. Set built by sampling $K$ times from $\pi_\theta$ and de-duplicating ⇒ inclusion probability
 $$\alpha_\theta(a\mid s)=1-\big(1-\pi_\theta(a\mid s)\big)^K,\qquad \text{gradient (Eq. 7):}\ \sum\frac{\pi_\theta}{\beta}\,\underbrace{\frac{\partial\alpha}{\partial\pi}}_{\lambda_K}R_t\nabla_\theta\log\pi_\theta,\quad \lambda_K(s,a)=K\big(1-\pi_\theta(a|s)\big)^{K-1}\ (\text{Eq. 8}).$$
 Behaviour [paper]: $\pi\to0\Rightarrow\lambda_K\to K$ (push harder), $\pi\to1\Rightarrow\lambda_K\to0$ (stop pushing; lets 2nd-best items keep mass); larger $K$ zeroes the gradient sooner.
- **Variance reduction** [paper §4.4]: weight capping $\bar\omega_c=\min(\pi/\beta,c)$ (Eq. 9; smaller $c$ ⇒ less variance, more bias); normalized importance sampling $\omega/\sum\omega'$ ("equivalent to tuning down the learning rate" as $n$ grows); TRPO-style KL penalty "similar effect as weight capping".
- **Exploration** [paper §5]: Boltzmann sampling from the softmax (not ε-greedy) via nearest-neighbour retrieval of top $M\gg K$ items; return top $K'$ + sample $K-K'$ from the rest. Live result: 90/5/5 split, stochastic-policy model trained with exploration data gave **+0.07 % ViewTime** (statistically significant) from only 5 % of users on the stochastic policy [paper §6.2.1].
- **Data requirements:** logged (state/trajectory, action, reward) + a $\hat\beta$ (logged or learned); exploration data helps [paper].
- **Failure modes** [paper]: very large weights when $\pi\gg\beta$ or $\hat\beta$ noisy; bias from first-order approximation and capping; the single-interaction/independence assumptions; naive (uncorrected) gradient converges to $\pi(a_i)\propto r(a_i)\beta(a_i)$ and mimics a bad logger.
- **Worked numbers** [computed] — $\lambda_K=K(1-\pi)^{K-1}$:

| $\pi_\theta(a|s)$ | K=1 | K=2 | K=16 |
|---|---|---|---|
| 0 | 1 | 2 | 16 |
| 0.01 | 1 | 1.98 | 13.76 |
| 0.1 | 1 | 1.80 | 3.294 |
| 0.5 | 1 | 1.00 | 0.000488 |
| 0.9 | 1 | 0.20 | ≈0 |
and $\alpha=1-(1-\pi)^{16}$: $\pi=0.01\Rightarrow0.1485$; $\pi=0.1\Rightarrow0.8147$.
- **Official figures** [paper]: **Fig. 1** "A diagram shows the parametrisation of the policy $\pi_\theta$ as well as the behavior policy $\beta_{\theta'}$" (shared RNN state, two softmax heads). **Fig. 2** "learned policy $\pi_\theta$ when behavior policy $\beta$ is skewed to favor the actions with least reward, i.e. $\beta(a_i)=\frac{11-i}{55}$ (left: without off-policy correction; right: with)" — teaches that without correction the learner copies the logger; with correction it finds the best arm (10 items, $r(a_i)=i$). **Fig. 3** "Learned policy $\pi_\theta$ (left): with standard off-policy correction; (right): with top-k correction for top-2 recommendation" (10 items, $r=10,9,1,\dots,1$; $\beta$ uniform) — standard correction puts ≈all mass on item 1; top-K keeps substantial mass on item 2. These are the best candidates to **re-simulate** in the lesson (10-item stateless softmax, update rule given in §6.1.2 of the paper: $\theta_j\mathrel{+}=\eta\lambda_K(a_i)\frac{\pi_\theta(a_j)}{\beta(a_j)}r(a_i)[\mathbb I(j=i)-\pi_\theta(a_j)]$).

### 5.2 SlateQ (value-based slate RL)
- **Reference:** Ie, Jain, Wang, Narvekar, Agarwal, Wu, Cheng, Lustman, Gatto, Covington, McFadden, Chandra, Boutilier, *Reinforcement Learning for Slate-based Recommender Systems: A Tractable Decomposition and Practical Methodology*. **arXiv:1905.12767 (v2, 31 May 2019)**; short version IJCAI 2019 [paper: arXiv abs].
- **Official code:** RecSim (https://github.com/google-research/recsim, **Apache-2.0**, "This is not an officially supported Google product") — `recsim/agents/slate_decomp_q_agent.py` (SlateQ agent; also `full_slate_q_agent.py` = non-decomposed baseline) [code; docs]. RecSim paper: Ie et al., arXiv:1909.04847 [docs: README].
- **Assumptions** [paper §4]: **SC** single choice (user consumes ≤1 item per slate, incl. a null item ⊥); **RTDS** reward and transition depend only on the consumed item.
- **Decomposition (Prop. 1)** [paper]:
 $$Q^\pi(s,A)=\sum_{i\in A}P(i\mid s,A)\,\overline Q^\pi(s,i),\qquad \overline Q^\pi(s,i)=R(s,i)+\gamma\sum_{s'}P(s'|s,i)V^\pi(s')$$
 with a (known/learned) choice model, e.g. conditional logit $P(j|A)=e^{u(x_{ij})}/\sum_{\ell\in A}e^{u(x_{i\ell})}$ (Eq. 1) or general $v(x_{ij})/\sum_{\ell\in A}v(x_{i\ell})$ (Eq. 2).
- **TD update** [paper]: given consumed item $i$ at $s$, reward $r$, next state $s'$ and next slate $A'=\pi(s')$:
 $$\overline Q^\pi(s,i)\leftarrow\alpha\Big(r+\gamma\sum_{j\in A'}P(j|s',A')\,\overline Q^\pi(s',j)\Big)+(1-\alpha)\overline Q^\pi(s,i)$$
 Code [code `slate_decomp_q_agent.py:24-44, 241-256`]: `all_probs = all_scores / reduce_sum(all_scores)` over slate scores + no-click score, and `target = reward + gamma * sum(p_selected * q_selected) * (1 - terminal)`.
- **Slate optimisation** [paper §1/§5]: fractional MIP → exact **LP** in polynomial time (two-step reduction); simple **top-k** and **greedy** heuristics have no guarantees but work in practice. Exploration/generalisation problem solved because Q-values are learned per *item*, not per slate ($\binom{|\mathcal I|}{k}k!$ actions) [paper].
- **Methodology** [paper §8]: reuse an existing myopic (pCTR-style) pipeline to train/serve LTV Q-values; YouTube live experiment used SARSA (one-step policy improvement) [paper].
- **Data requirements:** logged $(s,A,\text{selected }i,r,s',A')$ with the slate shown (so $P(i\mid s,A)$ can be fit/used) — it is **on-policy / near-on-policy TD** learning, *not* an importance-weighted OPE method; SARSA "estimates the value of the data-generating policy" and policy improvement needs sufficient randomness in that policy [paper §3].
- **Failure modes:** SC/RTDS violated (multi-click slates, impression effects on latent state) — authors note extensions (multiple selection correction) [paper §4]; ignores position/ordering effects [paper §3]; Q-learning needs slate optimisation at *training* time too, not only serving [paper §3]; results in §7 are simulation (RecSim-style) and one live YouTube experiment [paper].
- **Worked example** [computed]: slate of 3 items with choice scores $v=(2,1,1)$, null score $1$ ⇒ $P=(0.4,0.2,0.2)$, $P(\bot)=0.2$; item LTVs $\overline Q=(5,3,4)$ ⇒ $Q(s,A)=0.4\cdot5+0.2\cdot3+0.2\cdot4=\mathbf{3.4}$. Swapping item 3 for a "clicky but low-LTV" item (score 4, $\overline Q=1$) gives $P=(2,1,4)/8$ (total $2+1+4+1$ for the null item $=8$) and $Q=\mathbf{2.125}$ [corrected after critic-1 M4: earlier text said /9] — more clicks (CTR-myopic gain: $P(\text{click})=7/8$ vs $0.8$) but lower long-term value.
- **Official figures** [paper]: simulation table (Avg. Return/Quality for MYOP, SARSA, Q-learning with different training/serving slate optimizers; e.g. QL-OT-GS gives "105.6 % greater improvement than MYOP" relative to Random) and the YouTube live-experiment results (§9; not re-read, see §10). RecSim Colab tutorials: `recsim/colab/RecSim_Overview.ipynb` [docs].

### 5.3 Slate OPE pointers
OBP implements slate estimators IIPS, RIPS, Cascade-DR [docs: README]; Chen cites Swaminathan et al. 2017 "pseudo-inverse estimator" for slate OPE and Gilotte et al. 2018 [paper: Chen §2] — **not read** (§10).

---

## 6. Auto-bidding / budget pacing with RL (brief)

Only two primary sources were opened; stated claims are limited to them.

| Item | Reference | Notes |
|---|---|---|
| RLB (model-based) | Cai, Ren, Zhang, Malialis, Wang, Yu, Guo, *Real-Time Bidding by Reinforcement Learning in Display Advertising*, WSDM 2017. **arXiv:1701.02490 (v2, 12 Jan 2017)** | MDP + dynamic programming + NN value approximation |
| Model-free | Wu, Chen, Yang, Wang, Tan, Zhang, Xu, Gai, *Budget Constrained Bidding by Model-free Reinforcement Learning in Display Advertising*, CIKM 2018. **arXiv:1802.08365 (v6, 23 Oct 2018)** | reward design under a budget constraint |
Official code/licence: not located for either (§10).

**Cai et al. formulation** [paper §3]: episodic; each episode has $T$ auctions, initial budget $B$. State $(t,b,\mathbf x)$ = remaining auctions, unspent budget, bid-request features; action = bid $a\in\{0,\dots,b\}$; market price $\delta\sim m(\delta,\mathbf x)$; win iff $a\ge\delta$ → pay $\delta$ (second-price), reward = predicted CTR $\theta(\mathbf x)$, budget $b\to b-\delta$; lose → reward 0, $b$ unchanged. Transitions (Eq. 1): $\mu\big(a,(t,b,\mathbf x_t),(t-1,b-\delta,\mathbf x_{t-1})\big)=p_x(\mathbf x_{t-1})m(\delta,\mathbf x_t)$ for $\delta\le a$; lose-case probability $p_x(\mathbf x_{t-1})\sum_{\delta>a}m(\delta,\mathbf x_t)$. Bellman (γ = 1, Eq. 2–3): $V^\pi(s)=\sum_{s'}\mu(\pi(s),s,s')\big(r+V^\pi(s')\big)$, $\pi^*(s)=\arg\max_a\sum_{s'}\mu(a,s,s')(r+V^*(s'))$; terminal $V(0,b)=0$. The paper chooses a **model-based** solution because it can reuse prior work on utility (pCTR via logistic regression) and **bid-landscape / market-price** models; it notes advertisers see market prices only for **won** impressions (censoring) [paper §2]. Reported: +16.7 % and +7.4 % vs. state of the art on two datasets, +44.7 % clicks in a live A/B vs. a "most widely used method" [paper §1].
**Wu et al.** [paper: abstract]: budget-constrained bidding as an MDP, model-free RL; "the immediate reward from environment is misleading under a critical resource constraint" → new reward-design methodology; DNN learns the reward; designed to scale to industrial deployment.
**Relevance to logged-data theme** [inferred]: the logged "action" is the bid; auction win is *censored* feedback, so the missing quantity is the **market-price distribution** (analogue of the missing propensity); budget pacing in Cai's framing is "an additional control step ... to constrain the budget spending" used when the static optimum doesn't hold [paper §1].
**Failure modes** [paper]: static bid-optimization breaks when "the true data distribution heavily deviates from the assumed one"; model-based DP does not scale without value approximation; model-free faces sparse/stochastic rewards and misleading immediate reward under constraints.
**Figures:** Cai **Figure 1** "Diagram of reinforcement learning to bid" (agent ↔ auction environment, state includes remaining budget/auctions). Table 1 = notation [paper].
No numeric worked example is given here; a toy DP over $(t,b)$ with a discrete market price is easy to build from Eq. 1–3 for the lesson [inferred].

---

## 7. How offline RL relates (distribution shift = missing propensity / support)

- **Reference:** Levine, Kumar, Tucker, Fu, *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems*. **arXiv:2005.01643 (v3, 1 Nov 2020)**.
- **Definition** [paper §2]: static dataset $\mathcal D=\{(s^i_t,a^i_t,s^i_{t+1},r^i_t)\}$ with $s\sim d^{\pi_\beta}(s)$, $a\sim\pi_\beta(a|s)$; learn the best policy without further interaction.
- **Core quote** [paper §2]: "offline reinforcement learning is about making and answering **counterfactual queries**... 'what if' questions" and "The fundamental challenge with making such counterfactual queries is **distributional shift**: while our function approximator ... might be trained under one distribution, it will be evaluated on a different distribution, due both to the change in visited states for the new policy and, more subtly, by the act of maximizing the expected return."
- **Mitigation family** [paper §2]: constrain the learned policy to stay near $\pi_\beta$ (bounding state distribution shift; cites Kakade & Langford 2002, Schulman et al. 2015).
- **Horizon cost** [paper §2, Ross et al. 2011-style analysis]: with optimal action labels, offline error bound is $O(H^2)$ vs $O(H)$ online, because the learned policy can enter states far outside $d^{\pi_\beta}$.
- **Figure 1 caption** [paper]: "Pictorial illustration of classic online reinforcement learning (a), classic off-policy reinforcement learning (b), and offline reinforcement learning (c)..." Teaches: (a) data from $\pi_k$ itself; (b) replay buffer of $\pi_0..\pi_k$; (c) fixed $\mathcal D$ from unknown $\pi_\beta$, no interaction until deployment.
- **Bridges to this note** (the "missing propensity = missing support" mapping is **[inferred]**, except where a paper line is cited):
  | Bandit/OPE idea | Offline-RL counterpart |
  |---|---|
  | Support condition $\pi_b(a|x)>0$ whenever $\pi_e(a|x)>0$ | Coverage of $\pi$'s state-action distribution by $d^{\pi_\beta}$; out-of-distribution actions/states |
  | IPS weight $w=\pi_e/\pi_b$ explodes where $\pi_b\to0$ | Trajectory importance weights multiply across steps (Chen Eq. 3: $\omega=\frac{d^\pi}{d^\beta}\frac{\pi}{\beta}\prod\frac{\pi}{\beta}$) |
  | Clipping $\min(w,M)$ (CRM); weight capping (Chen Eq. 9) | Policy-constraint / KL-trust-region methods — Chen says TRPO "achieves similar effect as the weight capping" [paper] |
  | DM extrapolates $\hat q$ to unlogged actions | Value over-estimation for OOD actions when maximizing (the "act of maximizing" in Levine's quote) |
  | Learn $\hat\beta$ when propensity not logged (Strehl 2010; Chen §4.2) | Behavior-policy estimation used by constraint-based offline RL |
  | Chen: "Off-policy evaluation corrects for a similar data skew as off-policy RL and similar methods are applied on both problems" [paper §2] | — |
  | Bandit = horizon 1 → no $d^\pi$ shift, only action shift | Full MDP adds state-distribution shift and compounding $H^2$ error |

---

## 8. Cross-cutting "what the lesson should let a learner *do*" [inferred]
1. Slider: logger $\pi_b$ vs target $\pi_e$ overlap → live IPS/SNIPS/DM/DR bias-variance (use §3.7 numbers as the default scenario; MC reproduces in <1 s).
2. Contrast saturated per-action means on the same rows with a fixed model, making clear why the residual correction vanishes only in the first toy case. Cross-fitting is a separate procedure, not implemented in the example.
3. Clipping/shrinkage λ slider with the OBP formulas (`min`, $\lambda w/(w^2+\lambda)$, $w/(1-\lambda+\lambda w)$).
4. Support-hole toggle: set $\pi_b(a_3)=0$ and watch IPS silently converge to 0.17 instead of 0.65.
5. Replay vs IPS on a uniform log (retain rate $1/K$).
6. Top-K: reproduce Chen Fig. 2/3 (10-item softmax) and plot $\lambda_K(\pi)$.
7. SlateQ: slate Q = Σ P(i|A)·Q̄(i) widget with a null item.
8. Real data: OBD small sample (10 000 rows per pair, in repo) for a "ground-truth OPE" demo (BTS→Random) using the protocol in §4.1.

---

## 9. Reproduction script (numpy) for every [computed] number

```python
import numpy as np
pb=np.array([.6,.3,.1]); pe=np.array([.1,.3,.6]); q=np.array([.2,.5,.8])
a=np.array([0]*5+[1]*3+[2]*2); r=np.array([0,1,0,0,0, 1,0,1, 1,0.])
w=pe[a]/pb[a]
ips=(w*r).mean(); snips=(w*r).sum()/w.sum()
qhat=np.array([r[a==k].mean() for k in range(3)])         # in-sample per-action mean
dm=pe@qhat; dr=dm+(w*(r-qhat[a])).mean()                   # -> 0.52, 0.52
wc=np.minimum(w,3); ips_clip=(wc*r).mean()                 # -> 0.5167
qb=np.array([.4,.4,.4]); dr_const=pe@qb+(w*(r-qb[a])).mean()   # -> 0.5833
qb2=q+.2; dr_bias=pe@qb2+(w*(r-qb2[a])).mean()             # -> 0.2233
# Monte Carlo: A=rng.choice(3,size=(200000,10),p=pb); R=(rng.random(A.shape)<q[A]); W=(pe/pb)[A]
# IPS=(W*R).mean(1); SNIPS=(W*R).sum(1)/W.sum(1); DR_fixed=pe@qb2+(W*(R-qb2[A])).mean(1)
# (full table in §3.7 was produced with default_rng(0))
```

---

## 10. Not verified / open questions

**Inaccessible or only partially read**
- Auer et al. 2002 PDF returned binary through the fetcher: UCB1 index taken from the search-engine snippet of the same PDF; the regret theorem constants ($8\sum\ln n/\Delta_i+\dots$) **not** re-read here.
- Chapelle & Li 2011: only the abstract page read; Bernoulli-TS algorithm is verified via OBP code, not via the paper.
- Swaminathan & Joachims NIPS 2015 (SNIPS): only abstract read; the SNIPS formula was verified in OBP/VW code, the properties "biased but consistent / shift-invariant / bounded" are standard knowledge **[inferred]**. Section 5 of CRM (POEM gradient decomposition, λ rule of thumb) and the Bernstein bound statement were not read in detail.
- Dudík et al. 2011: Appendices and the rest of §5 (policy-optimization Figure 2 numbers; §5.2 "estimation of average user visits to an Internet portal" experiment) not fully read; ICML version may differ from arXiv v2. Note the **Dudík/Erhan/Langford/Li 2014 Statistical Science journal version** cited in the OBP docstring (*Doubly Robust Policy Evaluation and Optimization*) was not opened.
- Strehl et al. 2010, Su et al. 2020, Li et al. 2011 (replay): abstracts only.
- SlateQ: LP formulation, §8 methodology details, §9 live-experiment numbers, and Figures not read; YouTube live result magnitude therefore not reported.
- Chen et al.: §6.2.2–6.2.3 (live off-policy correction and top-K results) not read; only Figs. 1–3 and exploration experiment reported.
- Wu et al. 2018 body, Cai et al. §4–6 (value-approximation, experiments) not read; no code links/licences found for either; **no primary source read on classical budget pacing** (LinkedIn/Google pacing papers) — omitted rather than guessed. Newer offline/auto-bidding benchmarks (e.g. AuctionNet, diffusion/decision-transformer bidders) were not searched.
- OBP paper Tables 4–6 numeric RMSE rows were scrambled in the HTML (row labels missing); only the textual conclusions are reported. Appendix B (formal definitions of SNIPW, Switch, MRDR, DRos) not read — code was used instead.
- OBP dataset licence: CC BY 4.0 comes from the paper's footnote only; the ZOZO page text I read has no licence statement — **re-check before redistributing OBD files**. Field naming differs (`action_prob`/`user_features` in repo `obd/README.md` vs `propensity_score`/`user feature 0-4` on the ZOZO page).
- OBP README quickstart prints `1.198126…` for BernoulliTS/Random relative value; whether that uses the 10k-row sample (default `data_path`) or the full data was **not verified** — the paper's on-policy relative CTR is 1.43 (ALL). Do not present 1.198 as a benchmark result.
- VW docs: only the v9.1.0 tutorial was read (the `latest` URL and `cmd_line` pages returned 404). VW's exact `--cb_type dr/mtr` update formulas and `--explore_eval`/offline-evaluation docs were **not** read; the "bake-off" claim is from its abstract.
- No official code located for: Dudík 2011, CRM/POEM, Chen top-K, Cai/Wu bidding, LinUCB (original).
- Code line numbers refer to `master` at retrieval time and will drift.

**Open questions worth resolving before building the lesson**
1. Should the lesson present **DR in-sample collapse** (computed here) as a main "gotcha"? Need a citation: look for cross-fitting guidance in OBP docs / Chernozhukov et al. DML (OBP README links arXiv:2002.08536) — not read.
2. A citable public statement of **effective sample size / weight diagnostics** for OPE (not found in the sources read).
3. Primary source for **budget pacing** (non-RL baseline) to contrast with RL bidding.
4. Whether to include **slate OPE** (Swaminathan et al. 2017 pseudo-inverse; Gilotte et al. 2018) — pointers only, unread.
5. Whether the Yahoo! R6 / Criteo datasets (mentioned in OBP Table 2) are redistributable (Yahoo Webscope terms) — not checked.
6. Exact support-violation behaviour of OBP (`check_ope_inputs`) — whether it warns on zero `pscore`; not inspected.
