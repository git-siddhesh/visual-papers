# H-Net: material research and teaching review

Review date: 2026-11-18. Artifact: current canonical H-Net lesson.
Reader: a technically curious learner who wants to explain the paper's
mechanism and relate it to its public implementation, not just operate toys.
This review did **not** change the lesson or rerun a checkpoint.

## Verdict

> **Status update (2026-11-18, after remediation):** R1–R6 were addressed in the lesson (see [VALIDATION.md](./VALIDATION.md)) and re-reviewed independently: the critic judged R1–R6 closed with no scientific/pedagogical blockers; the code reviewer found no blockers in the new core, tests and lesson logic (26 numerical and 8 browser tests pass). The findings below are preserved as the original review, not as current open defects. Nonblocking carry-over: keep README/SOURCE-AUDIT synchronized, positional-encoding omission remains disclosed.

**REVISE for that learning goal.** The current lesson is substantially
better and its declared toy arithmetic is not thereby invalid. The remaining
problem is that correct operator calculations still do not explain all the
essential learned behavior, evidence and practical tradeoffs.

No new high-impact numerical or public-release mechanism error was
established in the inspected path. Findings below are material omissions
and demonstration limits, not a claim that everything is hallucinated.
Earlier reviewers' PASS applied to inspected correctness and declared
scope; it did not establish sufficient depth for this broader learning goal.

Most valuable corrections:

1. Show how earlier/skipped bytes affect a retained representation and its
   projected router score, instead of starting after that computation.
2. Show one real chain of a **declared toy** parameter learning from the
   downstream loss, including the distinct surrogate gradient paths.
3. Make the recursive example nondegenerate: its deepest main currently
   receives exactly one vector in every available two-stage combination.

## Findings

### R1 -- Major / required omission: information accumulation is still a black box

- **Location:** [primary process](./index.template.html), lines 91–108;
  [forwardFixture](./hnet-core.js), supplied outer encoder states and identity
  router projections; [full architecture reference](./original-material/hnet-world.html),
  its E/D and tensor-contract descriptions.
- **Expected:** paper v2 §2.1.2 gives the encoder two jobs: retain fine
  detail and compress useful history into retained vectors. Appendix E.1
  compares gather with pooling/cross-attention and attributes successful
  gathering to information already accumulated by the encoder.
- **Observed:** the numerical seam is honestly disclosed, but it skips the
  operation needed to answer "how can one retained vector carry information
  from bytes that were not retained?" The decoder is also substituted;
  naming Mamba layers and norms is not a walkthrough of their relevant job.
  All executable router projections in this fixture are identities.
- **Consequence:** a learner can calculate gathering while still imagining
  it selects isolated byte embeddings or a completed word. They cannot
  explain the context-dependent compression that makes gather useful.
- **Minimum fix:** add a small, explicitly synthetic causal encoder trace
  beginning with embeddings. Change an earlier byte while keeping the
  current byte fixed; show the later encoder vector and projected routing
  score change. Explain how the real Mamba encoder serves this role, without
  claiming the toy is Mamba or requiring its entire kernel implementation.
- **Acceptance:** a computed retained vector depends on a previously
  unselected input. Include a nonidentity Wq/Wk witness rather than hiding
  their distinction behind an identity-only example.
- **Confidence/state:** high, source-verified omission; projection-order
  arithmetic independently probed below.

### R2 -- Major / required omission: loss evaluation is not the learning story

- **Location:** [learning section](./index.template.html), lines 246–260;
  [process head panel](./lesson.js), final branch of `renderProcess`;
  retained `basics-learn` and `full-training` chapters.
- **Expected:** paper v2 §§2.2–2.3 connects selected-score smoothing, STE and
  ratio loss to joint learning. The actual STE is in
  [HNet source](./assets/official/hnet.source.py); it precedes residual addition.
- **Observed:** equations, a direct scalar-p optimization and forward-only
  losses exist. There is no connected example from downstream prediction
  error through these distinct paths to a router/encoder parameter update.
  The lesson correctly admits that no backward pass is executed.
- **Consequence:** "learned end-to-end" remains a statement to accept.
  The learner cannot distinguish how a skipped position gets a surrogate
  signal from how a retained score affects EMA.
- **Minimum fix:** one hand-checkable toy update with named parameters,
  fixed hard-mask scope, and separate EMA/STE/ratio contributions. Explain
  which paths are ordinary derivatives and which are surrogate estimates.
  A full training run is not necessary.
- **Acceptance:** show before/after parameter, score and loss, including a
  skipped-position case. Holding coarse vector u fixed, the STE-only local
  term must use `(2b−1) * dot(dL/dy,u)`. Do not misdiagnose the intentional
  STE-versus-forward-finite-difference discrepancy as an implementation bug.
- **Confidence/state:** high, source-verified gap; the proposed update has
  not been executed in this review.

### R3 -- Major / demonstration limit: every two-stage case has singleton deepest attention

- **Location:** [forwardFixture.stage](./hnet-core.js), inner encoder and
  recursive branch; [recursive test](./forward-fixture.test.cjs).
- **Expected:** the central recursive idea should expose multiple inner
  events, their causal interaction, distinct stage clocks and both returns.
- **Observed:** directly enumerated all **12** available two-stage settings:
  three supplied-vector choices × two conventions × two clamp settings.
  Every one has deepest length **1** and attention weights **[1]**.
  The default ancestry is `4 → 2 → 1 → 2 → 4`.
- **Consequence:** the example really executes recursion and both residuals,
  but its deepest attention cannot show relationships between chunks or a
  later deepest update. It can pass while leaving that central behavior
  unillustrated. This is not an incorrect softmax or fake recursive call.
- **Minimum fix:** add one longer declared example with at least two
  deepest retained positions and skipped positions at both stages.
- **Acceptance:** show nontrivial deepest attention, a later inner-state
  update, correct ancestry and unchanged computed prefixes after a future
  perturbation. Do not merely add more stage labels.
- **Confidence/state:** high, execution-verified for the finite UI domain.

### R4 -- Major / required omission: design choices lack their decisive ablation evidence

- **Location:** primary smoothing/learning sections and retained
  `full-training` stability paragraph. They explain operations but not the
  relevant controlled component-removal results.
- **Expected:** paper v2 §3.3/Fig. 7 tests no smoothing, no cosine router and
  no STE. Fig. 8 tests E/D layer choices; Appendix E.1/Fig. 13 tests gather
  against explicit pooling/cross-attention.
- **Observed:** the lesson names stability techniques and offers an
  alignment illustration, but does not walk through these comparisons.
  Therefore "why these particular primitives?" is still underexplained.
- **Consequence:** EMA can look like cosmetic blending, Mamba like an
  arbitrary brand choice, and simple gather like an unexamined shortcut.
- **Minimum fix:** a compact evidence table: component removed/replaced,
  variables controlled, observed effect, authors' interpretation, limits.
  Explain why smoothing was especially important in those experiments.
- **Acceptance:** the learner can separate an operational explanation from
  an empirically supported design rationale. Do not generalize text
  ablations to every modality or require local retraining.
- **Confidence/state:** high, source-verified omission; no ablation reproduced.

### R5 -- Major / missing decision evidence: generic speed caveats omit published adverse costs

- **Location:** primary recap and retained `full-compute`. Both correctly
  say inner-work savings are not latency guarantees.
- **Expected:** paper v2 §4 explicitly reports that its implementation may
  be approximately **up to 2× slower during training** than an isotropic
  model, and discusses dynamic-memory overflow and unequal batched work.
- **Observed:** those concrete adverse implementation observations are not
  conveyed. The analytic calculator excludes the costs instead.
- **Consequence:** a research reader sees positive compute/quality numbers
  but lacks important evidence when judging practical engineering benefit.
- **Minimum fix:** put the paper's scoped negative observations beside the
  efficiency discussion, distinguish training from decode, and identify
  what would need measurement on a chosen release/hardware.
- **Acceptance:** do not present that historical training observation as a
  current inference benchmark, universal slowdown or measurement of this
  lesson. Dynamic memory and batching risks should be explicit.
- **Confidence/state:** high, source-verified, author-reported observation.

### R6 -- Important / required context: reported metrics are not yet sufficiently interpretable

- **Location:** retained `full-evidence` table; primary version section's
  compute-to-validation and compute-to-OLMES numbers.
- **Expected:** a reader must know what is normalized and compared before
  interpreting empirical improvements; paper v2 §3 and both author blogs
  establish different experimental settings and comparisons.
- **Observed:** directions and historical attribution are present, as are
  useful fairness caveats. Missing is a worked metric bridge: byte NLL/BPB,
  token-level versus byte-level likelihood, and the difference between
  downstream BPB/transfer curves and the paper's seven-task accuracy average.
  OLMES is named rather than explained.
- **Consequence:** a learner can repeat numbers without knowing whether
  their own loss/accuracy is comparable. Tokenization/probability corrections
  are mentioned but cannot yet be reasoned through.
- **Minimum fix:** define BPB for a supplied byte likelihood as
  `total negative log likelihood in nats / (evaluated bytes * ln(2))`;
  explain that a token model's comparable byte-string likelihood requires
  its tokenization/probability convention. Add one metric/budget table
  separating the paper and each blog experiment.
- **Acceptance:** explain why equal token loss is not automatically equal
  byte loss, why BPB is not accuracy, and which conditions make each quoted
  comparison meaningful. Keep inference speed out of those quantities.
- **Confidence/state:** high, source-verified explanation gap, not an
  allegation that the transcribed benchmark values are fabricated.

## What is already correct -- do not break it to satisfy the critique

- Ordered gather, selected-only EMA, causal repeat, STE-forward-one,
  residual-before-decoder and the specific public Large width/norm map.
- Actual recursive inner-decoder return into outer smoothing.
- Paper/release threshold and q/k-order distinctions.
- Clear synthetic-state/head disclaimers and full 256-way normalization.
- Public 2025 mechanism versus improved internal 2026-blog separation.
  Fresh fetches of both supplied blogs confirmed their displayed dates;
  the version distinction is not itself a new finding.
- Existing fixed-selection gradient lab, ratio formula and cache ledger.
  R2 concerns missing integration, not absence of all gradient discussion.
- Not running a trained checkpoint is not automatically a teaching defect.
  The minimum fixes above can start with transparent, nondegenerate toys.

## What prior tests do and do not establish

The earlier receipt's numerical/browser counts describe toy and UI checks.
They are not proof that the lesson is pedagogically complete or that a
released checkpoint matches the widgets. This review did not rerun those
suites or treat their previous PASS as a completeness certificate.

Remaining source-fidelity checks, if stronger implementation claims are
desired: nonidentity router projections, a nontrivial multi-event recursive
case, and a bounded stateful prefill-versus-step comparison. Their absence
is **unverified behavior**, not a demonstrated upstream implementation bug.

## Reproducible probes executed in this review

From the H-Net directory, enumerate the actual domain with:

```javascript
const { forwardFixture, route } = require("./hnet-core.js");
for (const v of ["selected", "tie", "merge"])
  for (const mode of ["code", "paper"])
    for (const clamp of [false, true]) {
      const t = forwardFixture(v, mode, clamp, 2);
      console.log(v, mode, clamp, t.child.gathered.length,
                  t.child.attention.map(row => row.weights));
    }
// Observed in all 12 cases: length 1; weights [[1]].
```

Independent projection-order witness: previous `[1,0]`, current `[0,1]`,
Wq = a 90-degree rotation, Wk = identity. The released association gives
cosine `+1`, p=`0`, skip; the paper association gives cosine `−1`, p=`1`,
keep. Executed this arithmetic with already projected vector arguments to
`route`; this verifies the witness, **not** an upstream Torch parity test.

All execution here was bounded four-position local arithmetic. No model,
training, dependency installation, browser run or performance measurement.

## Coverage and inspection limits

| Essential topic | Current status for this reader |
|---|---|
| Recursive operation order, gathering, EMA, repeat and skips | Explained and computed under declared substitutions |
| Outer encoder information accumulation and contextual routing | Mentioned; not computed from input |
| Joint learning through the actual collection of gradient paths | Explained separately; not demonstrated as a connected update |
| Multiple deepest updates and cross-chunk recursive attention | Not exercised by the available two-stage fixture |
| Core ablations and why these component choices matter | Underexplained |
| Positive reported evidence and version separation | Present, with metric interpretation gaps |
| Published adverse engineering observations | Missing from the efficiency account |
| Checkpoint parity and production performance | Unverified and not claimed as executed |

Inspected current template, UI logic, numerical core and relevant tests;
retained beginner/training/inference/compute/evidence chapters and generated
worked-note definitions; pinned local routing and HNet forward/step code;
paper v2 relevant methods, §3.3, Appendix E.1 and §4 passages in the previously
extracted supplied PDF; fresh first portions/date displays of both blogs.
Earlier full-source audit remains separate evidence. This was not a new
exhaustive read of all 39 pages or every repository file.

Excluded: cosmetic preferences, more animation for its own sake, the
pre-existing near-zero-cosine snap, full Mamba kernel reimplementation,
mandatory GPU inference and claims that existing correct formulas are wrong.
No guarantee that no further issue exists is implied.

## Structural skeptic receipt

```json
{
  "role": "skeptic",
  "round": 1,
  "score": 3,
  "load_bearing_claims": [
    "The lesson is sufficient to explain the paper's learned compression, not only its declared arithmetic.",
    "The recursive example demonstrates the important interactions of multiple inner events.",
    "Correctness review and passing toy/UI tests are sufficient acceptance evidence for the broader learning goal."
  ],
  "strongest_unaddressed_counter_position": "A learner can reproduce every displayed number yet still cannot explain how retained states acquire skipped-byte information or how the router learns from prediction error; every two-stage case also has a singleton deepest main.",
  "top_3_failure_modes": [
    "A learner traces encoder outputs but cannot derive their dependency on earlier skipped bytes.",
    "An implementer confuses a forward loss calculation and a direct scalar-p update with the complete surrogate parameter-learning path.",
    "A reader accepts the recursive demonstration without ever seeing multiple deepest positions interact or a later deepest update."
  ],
  "top_3_issues": [
    "Information accumulation is supplied rather than demonstrated",
    "The learning paths are not connected in a worked update",
    "All available two-stage examples have singleton deepest attention"
  ],
  "causality_gaps": [],
  "would_block": true,
  "irreducible": false,
  "notes": "Block the broader completeness claim, not the validity of the explicitly bounded toy. Targeted additions and better evidence interpretation can resolve the findings."
}
```

Correction order: R1 → R2; R3 can follow once a longer causal fixture exists.
R4–R6 can be addressed independently from their cited sources.

**The next most valuable correction is an input-conditioned encoder/router
walkthrough because that is where the current example supplies the very
information compression it is meant to explain.**
