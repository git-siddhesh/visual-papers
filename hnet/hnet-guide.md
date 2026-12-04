# H-Net: complete learning guide

> Historical v1 guide (research date 2026-11-15), not the current source
> reconciliation. Start with the [corrected canonical lesson](./index.html),
> [v2/blog source audit](./SOURCE-AUDIT.md) and [current provenance](./provenance.json).
> The remaining guide text describes the historical interface and examples;
> use the canonical lesson above for the connected trace and current sources.
> Links in the historical sections below point to archived sources, not a
> second recommended interface. Historical browser-suite filenames are marked
> unavailable where the snapshot does not contain them.

## Scope, sources, and how to open the lesson

This explains **Hierarchical Networks with Dynamic Chunking**, not hypernetworks. Primary paper: *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling*, Sukjun Hwang, Brandon Wang and Albert Gu, 2025.

- [Original paper v1](https://arxiv.org/html/2507.07955v1).
- [Official repository snapshot](https://github.com/goombalab/hnet/tree/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2).
- Research date: 2026-11-15.
- [Interactive lesson (current canonical entry)](./index.html). Open this HTML in a browser with [the numerical core](./hnet-core.js) beside it. It has no external assets and does not need internet for its controls. External source links require internet.
- [Focused numerical tests](./hnet-core.test.cjs): `node --test hnet-core.test.cjs` from this directory.

The interface uses actual UTF-8 encoding and source-based routing/reconstruction equations with invented scalar values. It does **not** run a trained H-Net, reproduce embeddings, simulate Mamba/attention, predict text, or measure hardware performance.

## 1. The idea in one sentence

**Read and predict at byte resolution, but let a learned causal router decide which contextual representations deserve the larger network's deeper computation.**

Normal tokenized LMs have a hidden hierarchy: bytes/characters -> tokenizer -> subword IDs -> LM -> decoded text. H-Net moves the segmentation decision into the learned architecture.

It keeps the compression benefit of shorter sequences while avoiding a fixed subword vocabulary. The byte alphabet, integer input IDs, floating-point embeddings, and next-symbol classification still exist. “Tokenizer-free” means no external learned subword segmentation for these byte experiments, not “no representation conversion.”

### Why not just use bytes in an ordinary Transformer?

Bytes create longer sequences than BPE tokens for the same text. Running a large model on every byte costs more. Reducing the model to match compute can sacrifice capacity. H-Net uses small efficient outer networks at full resolution and larger inner networks at shorter resolutions.

### What is learned?

The encoder's contextual features, router projections, main network, residual projections, decoder and output head. Boundaries follow from learned geometry and the next-byte objective plus a compression regularizer. No ground-truth word-boundary labels are required.

## 2. Bytes, characters and chunks

UTF-8 converts text into byte IDs. ASCII characters usually occupy one byte. Other Unicode scalars may occupy multiple bytes; a displayed grapheme may contain multiple scalars.

An H-Net chunk is not a new token in a finite dictionary. It is a selected **continuous contextual vector**. Two instances of the same text can have different representations and boundaries because preceding context differs.

Do not assume boundaries must align with complete characters, words or sentences. Qualitative paper figures show meaningful patterns, not a universal semantic alignment guarantee.

The inspected byte tokenizer uses 256 IDs and reserves 254/255 for BOS/EOS. The interactive byte inspector omits these special symbols. These details are implementation conventions, not learned subword tokenization.

Source: [ByteTokenizer](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/utils/tokenizers.py).

## 3. Architecture and tensor contracts

Use B for batch, L_s for stage length, D_s for stage width. Simplified padded shapes:

1. Byte IDs: `[B,L_0]`.
2. Embedding: `[B,L_0,D_0]`.
3. Encoder E_s: `[B,L_s,D_s] -> [B,L_s,D_s]`.
4. Router: scores `[B,L_s,2]`, boolean boundaries `[B,L_s]`, selected decision confidence `[B,L_s,1]`.
5. Gather: `[B,L_s,D_s] -> [B,L_(s+1),D_s]`, with valid lengths/masks.
6. Optional width expansion: append a shared learned vector to reach D_(s+1).
7. Main network or recursive H-Net.
8. Return to D_s by slicing leading dimensions.
9. Smooth and repeat to `[B,L_s,D_s]`.
10. Add the projected encoder residual.
11. Decoder returns `[B,L_s,D_s]`.
12. Outermost head: `[B,L_0,D_0] -> [B,L_0,256]`.

Each batch member can select a different number of positions. Padded mode uses masks; packed mode concatenates valid sequences with cumulative lengths. The paper often suppresses B; the implementation uses both representations.

### Recursive definition: paper Eqs. 1–3

```text
xhat_s = E_s(x_s)
(x_(s+1), p_s) = Chunk(xhat_s)
zhat_S = M(x_S)
z_s = Dechunk(zhat_(s+1), p_s) + Linear(xhat_s)
zhat_s = D_s(z_s)
```

One stage: E0 -> chunk0 -> M -> dechunk0 -> D0.

Two stages: E0 -> chunk0 -> E1 -> chunk1 -> M -> dechunk1 -> D1 -> dechunk0 -> D0. Each encoder has a skip to its corresponding restoration level.

### Released Large configurations

| Component | One-stage Large | Two-stage Large |
| --- | --- | --- |
| D0 | 1024 | 1024 |
| D1 | 1536 | 1024 |
| D2 | Not applicable | 1536 |
| E0 / D0 | 4 Mamba-2 blocks each | 4 Mamba-2 blocks each |
| E1 | Not applicable | 1 Transformer, then 4 Mamba-2 |
| D1 | Not applicable | 4 Mamba-2, then 1 Transformer |
| M | 22 Transformer blocks | 26 Transformer blocks |
| Byte vocabulary | 256 | 256 |
| Embedding/head tied? | No | No |

Lowercase `m` in the config means a Mamba block without the extra MLP path; uppercase `T` denotes the Transformer block including its MLP. Encoder/main/decoder components each end in RMSNorm.

Sources: [one-stage config](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/configs/hnet_1stage_L.json), [two-stage config](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/configs/hnet_2stage_L.json), [Isotropic](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/modules/isotropic.py).

### Why Mamba outside and Transformers inside?

The outer networks must process long, fine-grained sequences and create useful compressed contextual features. The paper's ablations favor Mamba-2 there. The authors hypothesize that its state-compression bias fits this role. That rationale is not a proof that an SSM is always superior.

The inner sequence is shorter, making expensive attention/MLP blocks more economical. H-Net's main network need not be a Transformer; the paper also tests SSM/hybrid choices. H-Net is the hierarchy, not one particular mixer.

## 4. Routing: paper Eq. 4

At adjacent positions:

```text
q_t = Wq xhat_t
k_(t-1) = Wk xhat_(t-1)
p_t = (1 - cosine(q_t, k_(t-1))) / 2
b_t = 1[p_t >= 0.5]
p_first = 1
```

Wq and Wk are learned D-by-D bias-free projections, initialized to identity in the inspected implementation.

- Same projected direction: cosine 1 -> p 0.
- Orthogonal: cosine 0 -> p 0.5.
- Opposite: cosine -1 -> p 1.

The router's p is a bounded confidence score. The paper calls it probability informally, not a formally calibrated probability of a human-defined semantic event.

### Important paper/code differences

At the pinned commit, the released code computes:

```text
p_t = (1 - cosine(Wq xhat_(t-1), Wk xhat_t)) / 2
b_t = 1[p_t > 0.5]
```

It swaps the current/previous projection association relative to the paper. The batch `argmax([1-p,p])` selects no-boundary on a tie; `step()` uses strict `> 0.5`. Identity projections agree on p; arbitrary trained Wq/Wk need not.

The lesson explicitly exposes the tie convention and uses identity-projection vectors in its angle widget. It does not claim numerical agreement for arbitrary trained projections.

Source: [RoutingModule](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/modules/dc.py).

## 5. Downsampling is selection, not pooling

Let selected indices be i0, i1, ..., i_(M-1). Then:

```text
x_next[j] = xhat[i_j]
P[j] = p[i_j]
```

The released ChunkLayer gathers selected encoder outputs. It does not average all vectors in each visible span or pool future characters.

The encoder already mixes **past** context into the vector. A selected position can summarize what has been seen so far. That is different from an ordinary whole-word embedding produced after reading all characters in a word.

Discarding positions from the coarse path does not mean their information vanishes from the model: every position still passes through the fine-detail residual/decoder path. It also does not guarantee that all long-range information survives.

## 6. Dechunking: smoothing and causal expansion

In selected-position space:

```text
zbar[j] = P[j] * v[j] + (1-P[j]) * zbar[j-1]
zbar[-1] = 0
```

Here v is the returned main-network output, not the raw byte embedding.

For original position t:

```text
j(t) = sum(b[0:t+1]) - 1
ztilde[t] = zbar[j(t)]
```

A high P trusts the new vector. P near the selection threshold mixes more prior context. Nonselected positions reuse the most recent smoothed vector.

The code computes this EMA with a Mamba-2 scan kernel. That is a computational implementation of the smoothing recurrence; the smoothing module is not a separate full learned Mamba language model.

For numerical safety the code clamps selected P into `[1e-4,1-1e-4]`. The lesson's default uses the exact conceptual equation; a toggle reproduces that coefficient clamp. It does not emulate bfloat16 kernel rounding.

### Exact toy dry-run

```text
p = [1, .2, .8, .3, .6, .1, .9, .2]
v = [2, 99, 10, 99, -4, 99, 6, 99]
selected = [0,2,4,6]
selected v = [2,10,-4,6]

EMA:
1*2 + 0*0                  = 2
.8*10 + .2*2               = 8.4
.6*(-4) + .4*8.4           = .96
.9*6 + .1*.96              = 5.496

repeat:
[2,2,8.4,8.4,.96,.96,5.496,5.496]
```

The 99 values are ignored by the coarse path. Changing a future selected v does not alter earlier repeated values.

After dechunking the real model adds the learned projected encoder residual, runs a causal decoder, and projects to next-byte logits. The scalar toy intentionally stops before those learned computations.

## 7. STE: a forward-one, backward-continuous gate

Paper Eqs. 6–9:

```text
c_t = p_t if b_t=1, else 1-p_t
STE(c_t) = c_t + stopgradient(1-c_t)
upsampled_output_t = STE(c_t) * ztilde_t
```

Forward, STE(c)=1, so the model does not scale the displayed value down by confidence.

Backward, the derivative with respect to c is 1; when holding ztilde fixed, d(output)/dc = ztilde. This gives selected and nonselected routing decisions a continuous surrogate path.

The custom PyTorch function in the code returns ones forward and passes gradients backward. Threshold/gather indices remain discrete. The estimator is not exact or generally unbiased differentiation of a changing selection set.

The smoothing path additionally has, for a fixed mask:

```text
d zbar[j] / d P[j] = v[j] - zbar[j-1]
```

Do not claim this differentiates through the selection threshold. The paper's ablations support the empirical stability/performance of these components.

## 8. Compression ratio loss and training

Without a budget, the router can select nearly everything or compress too aggressively.

Paper Eq. 10, with target N>1:

```text
F = mean(b)                     # hard selected fraction
G = mean(p)                     # continuous mean score
Lratio = N/(N-1) * ((N-1)*F*G + (1-F)*(1-G))
Ltotal = Lautoregressive + alpha * sum_stages(Lratio)
alpha = 0.03 in the paper's experiments
```

For a fixed hard mask:

```text
d Lratio / d G = N/(N-1) * (N*F - 1)
```

F above 1/N makes this derivative positive, encouraging lower G under gradient descent; F below 1/N does the opposite. The next-byte objective supplies other gradients. F is discrete and the sign changes when its mask changes.

Along F=G, the loss has its minimum 1 at F=G=1/N. Off that diagonal it can fall below 1. This is not an exact constraint imposing N positions per chunk.

Paper targets: N0=6 for one stage; N0=N1=3 for two stages. Reported English average bytes per innermost chunk are approximately 4.8 and 7.0 at Large, not exactly 6 and 9.

### Stability and optimization

- Final RMSNorm on every network component balances coarse and skip scales.
- Residual projection separates fine-detail and coarse roles.
- Its weight starts at zero in inspected code; avoid claiming every residual parameter is identically zero.
- Shared learned padding handles width increases without an extra widening projection.
- Residual-path initialization accounts for combined depth.
- Stage-specific learning-rate modulation accounts for dimensions and effective lengths.
- The paper uses AdamW with warmup-stable-decay scheduling; these are historical experimental choices, not mandatory hyperparameters for every H-Net.

The repository release is primarily architecture/inference code. Do not assume the presence of a full reproducible training/evaluation pipeline merely because a source comment refers to training utilities.

## 9. Causal generation and state

To predict byte t+1, use only bytes through t. The router compares current and previous contextual representations. The inner networks are causal. EMA only uses previous selected states. Repetition chooses the most recent selected state.

Prefill processes the prompt and builds:

1. Encoder state.
2. Router's previous hidden vector and first-input bookkeeping.
3. Main/recursive state.
4. Last dechunk EMA value.
5. Decoder state.

Mixer state may be attention KV or SSM state depending on the block.

On each newly read/generated byte, the outer encoder and decoder advance. The inner main advances only if a boundary is selected. At nested stages a first-stage update may or may not trigger the next stage. This is input-dependent depth/compute, not expert choice.

The released `HNetForCausalLM.step()` asserts B=1. Its deeper classes maintain masks/states, but do not confuse that with supported batched generation in this release.

The model samples one byte per outer autoregressive step; learned chunks are not whole strings emitted in a single ordinary step. UTF-8 decoding may need to buffer partial characters.

## 10. Compute intuition, carefully scoped

For observed ratios r0 and r1:

```text
L1 roughly L0/r0
L2 roughly L0/(r0*r1)
```

Comparing the same-width/depth inner network to one applied at byte resolution:

- Position-wise linear/MLP work scales roughly with Linner/L0.
- Global attention interaction count scales roughly with (Linner/L0)^2.

For 8192 bytes and r0=r1=3, the analytic inner length is about 910.2; linear fraction about 1/9 and attention interaction fraction about 1/81.

Fractional positions are an expectation/approximation, not an actual packed sequence length. Wider inner models, outer work, gathering/scattering, kernels, masks, padding and scheduling all matter. The lesson's plot is not a total FLOP estimate or latency measurement.

## 11. What experiments show

All results below are **historical paper-reported**, not locally reproduced.

### Data and metrics

English models train on the 100B-token FineWeb-Edu subset. Byte models process 8192 UTF-8 bytes per sequence; the comparison uses 1792 GPT-2 tokens, roughly equivalent text length. Budgets are matched on underlying data and training FLOPs, not model parameter count.

The metric BPB divides total negative log likelihood in bits by underlying bytes:

```text
BPB = total negative log likelihood / (number of bytes * ln(2))
```

This makes token and byte likelihoods comparable on the same text; directly comparing token perplexity to byte perplexity would not.

### Main results, Tables 1–2

| Budget scale | Model | Parameters | FineWeb-Edu BPB | Seven-task average % |
| --- | --- | --- | --- | --- |
| Large | Tokenized Transformer | 760M | 0.756 | 53.3 |
| Large | One-stage H-Net | 680M | 0.755 | 53.6 |
| Large | Two-stage H-Net | 870M | 0.743 | 55.5 |
| XL | Tokenized Transformer | 1.3B | 0.730 | 55.5 |
| XL | One-stage H-Net | 1.3B | 0.728 | 56.2 |
| XL | Two-stage H-Net | 1.6B | 0.715 | 58.2 |

Large two-stage improves average by 2.2 percentage points, about 4.13% relative to 53.3. XL printed values imply +2.7 points, about 4.86% relative to 55.5; the paper prose says 2.6, so this guide explicitly reports the discrepancy.

“Matches a model twice its size” is approximate abstract framing across selected model scales/metrics. In Table 1 the Large two-stage model is 870M, compared with the XL Transformer at 1.3B; this is not a literal 2:1 parameter ratio.

The seven-task average covers LAMBADA, HellaSwag, PIQA, ARC-easy, ARC-challenge, WinoGrande and OpenBookQA. This is not a comprehensive evaluation of current production chat models.

### Additional evidence

- HellaSwag text-perturbation evaluations favor two-stage H-Net in the paper's average/robustness metrics despite clean-data training.
- Chinese XWinograd: tokenized Transformer 59.9%, two-stage H-Net 66.3% (Table 4); lower BPB also favors H-Net in that experiment.
- Code: both H-Net(space) and two-stage H-Net outperform the tokenized baseline; their own code BPB values are very close, so dynamic chunking is not uniquely responsible for all that improvement.
- DNA: roughly 3.6x fewer training data to match a specified isotropic baseline perplexity in the stable-phase curves. This is not inference speedup.
- Ablations find smoothing important for stability and favor Mamba-heavy outer components; hierarchy/router/normalization/optimization changes each contribute.

The HTML rendering contains an apparent inverted wording in one DNA paragraph; the figure caption and abstract explicitly describe **less data**, and this guide follows those sources.

## 12. Comparisons without conflating mechanisms

| Architecture | Segmentation or processing | Difference from H-Net |
| --- | --- | --- |
| BPE LM | Fixed subword vocabulary/segmentation before LM training | H-Net learns contextual boundaries within the model |
| Isotropic byte LM / MambaByte | Main stack processes each byte | H-Net allocates most capacity to compressed resolutions |
| MegaByte | Fixed grouping | H-Net chooses variable, context-dependent selections |
| SpaceByte | Space-like delimiter heuristic | H-Net's boundary scores are learned |
| BLT | Entropy-based patching using an auxiliary predictor | H-Net jointly trains its internal chunking; this paper does not provide a controlled BLT baseline |
| U-Net / Hourglass | Hierarchical down/up processing, often fixed pooling | H-Net uses causal learned subsampling and smoothing |
| MoE | Select experts for a position | H-Net selects positions for deeper shared processing |
| Hypernetworks | Generate model weights using another network | Unrelated use of “H-net” |

## 13. Limits and open questions

1. Compression can omit useful long-range information.
2. Discrete routing complicates optimization; STE is a heuristic gradient estimator.
3. Excessive smoothing can blur representations.
4. Variable sequence lengths complicate efficient batching and kernels.
5. Byte-level generation still needs many outer updates.
6. FLOP-matched training does not establish serving latency, throughput or memory superiority.
7. Meaningful qualitative spans do not prove exact human semantic units or reasoning ability.
8. More hierarchy is not automatically better; layer/width/ratio allocation needs tuning.
9. Public checkpoint scales and benchmarks do not establish universal superiority to modern frontier models.
10. The released code's runtime dependencies and B=1 decode limitation matter operationally.

## 14. How to inspect actual H-Net behavior next

Do not install heavyweight dependencies or download checkpoints merely to make a concept diagram.

For a separately approved real-model experiment:

1. Pin official code, matching config/checkpoint, PyTorch, Mamba and FlashAttention dependencies.
2. Verify the GPU/runtime and memory requirement rather than assuming CPU fallback will work.
3. Encode one short UTF-8 prompt; record special-symbol handling.
4. Run `HNetForCausalLM` in evaluation/inference mode.
5. Read the returned `bpred_output` entries for each stage: scores and selected mask.
6. Preserve causal mappings from selected indices to original byte positions.
7. Capture a small set of intermediate tensors via explicit PyTorch hooks; validate any generic NNsight instrumentation. Do not assume a standard TransformerLens adapter supports H-Net.
8. Save a compact trace with checkpoint/revision, source, dtype, input bytes and tensor axes.
9. Render the actual trace separately from the mathematical toy.

For teaching, plain SVG/JavaScript is sufficient here. marimo/anywidget would be appropriate for a Python-backed real trace; Manim would help a narrated gradient walkthrough but would not replace the live numeric controls.

## 15. Source map

| Claim | Primary source |
| --- | --- |
| Hierarchy / projected skip / dimensions | Paper §2.1, Eqs. 1–3 |
| Router / gather | Paper §2.2.1, Eq. 4; pinned dc.py |
| EMA / repeat / confidence / STE | Paper §2.2.2, Eqs. 5–9; pinned dc.py and hnet.py |
| Ratio loss / norms / LR modulation | Paper §2.3, Eq. 10 |
| Causal training and generation | Paper §2.4; pinned hnet.py and mixer_seq.py |
| Configurations / BPIC / parameters | Paper Table 1; released JSON configurations |
| BPB / seven-task results | Paper §3.1, Table 2 |
| Perturbation robustness | Paper Table 3 |
| Chinese/code/DNA | Paper §3.2, Tables 4–5 and Figure 6 |
| Component/encoder ablations | Paper §3.3, Figures 7–10 |
| Byte alphabet / BOS/EOS | pinned hnet/utils/tokenizers.py |

Source paths:

- [dc.py](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/modules/dc.py)
- [hnet.py](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/models/hnet.py)
- [mixer_seq.py](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/models/mixer_seq.py)
- [isotropic.py](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/hnet/modules/isotropic.py)
- [generate.py](https://github.com/goombalab/hnet/blob/3673fe1217ebeb0d1438c7c71d58d32bdd190ec2/generate.py)

## Main takeaway

H-Net does not replace language modeling with a smarter fixed tokenizer. It makes **the resolution at which deeper language modeling happens a learned part of the causal network**, while retaining fine-detail processing and next-byte prediction.

## Validation receipt

Completed 2026-11-15:

- `node --test hnet-core.test.cjs`: 7 tests passed. Covers projection-angle scores, paper/code threshold ties, selected-only EMA, hand-calculated repetition, causal prefix behavior, all/one-boundary cases, kernel coefficient clamp, ratio-loss derivative, analytic cost ratios and invalid-input errors.
- Inline JavaScript parsed successfully using Node's `Function` constructor.
- Integrated Chromium browser: default EMA values matched the independent hand calculation; orthogonal tie differed correctly between paper/code; changing an unselected value left the coarse trace unchanged; invalid first scores showed an explicit error; reset restored the example; one/two-stage maps had 7/11 nodes; UTF-8 inspection encoded "é" as two bytes.
- Initial browser harness assertion used mismatched list lengths while expecting a first-score error. The app correctly returned the length error; the test was corrected to isolate the first-score requirement and passed. No app bug was hidden by this correction.
- Layout: no node overlap/clipping, sampled edges through unrelated node interiors, or edge-label collisions in checked layouts. Visual inspection found an edge crossing a nested-group label; the label was moved and both stage layouts passed edge-label checks.
- Checked 904px, 1440px and 390px viewport widths for the relevant layout cases; narrow layout has locally scrollable diagram/table containers and no whole-page horizontal overflow.
- Reduced-motion preference disabled the initial continuous flow. A normal-motion desktop view was restored for delivery.
- Browser resource inspection reported no external assets. Local preview returned HTTP 200 for HTML and its numerical script.
- Preview: `http://127.0.0.1:18766/hnet-flow-diagram.html`, served by detached shell `hnet-preview`; the previously shared serving-systems page and server were left unchanged.

Not verified: trained-model runtime compatibility, actual checkpoint outputs, bfloat16 scan-kernel numerical equality, benchmark reproduction, other browsers, exhaustive accessibility or every possible viewport/input. The static local-file mode is supported by the file structure but was not separately browser-executed; the tested mode was local HTTP.

## Added beginner path: H-Net, slowly

The original nine sections and their calculations are retained. An additional [start-from-zero page (archived)](./original-material/hnet-start-here.html) provides a slower prerequisite path:

1. Why keep an outer path at every byte and a deeper path at selected positions?
2. Plain-English definitions of embedding, contextual vector, encoder, router, gather, main network, dechunker, skip, decoder and output head.
3. An interactive `cat!` / `car!` reader that hides unread bytes and shows six processing steps after each byte. Its prepared routing scores and hypothetical main outputs are explicitly invented.
4. A scalar blend of old value 2 and new value 10, linked to the reader's routing score.
5. A two-coordinate residual-addition and three-candidate output-head toy: the coarse vector stays fixed while projected detail changes. The toy decoder is explicitly identity; this is not the real decoder or a trained predictor.
6. A symbolic 6 -> 3 -> 2 -> 3 -> 6 hierarchy with both skip paths and smoothing levels.
7. A fixed-selection toy gradient step using squared error, explicitly separated from actual next-byte cross-entropy and STE training.
8. Expandable comprehension checks and links back to the original equations and evidence.

The added [basics numerical core](./hnet-basics-core.js) reuses the original reconstruction function instead of duplicating the EMA/selection mechanism. Run both focused suites together:

```powershell
node --test .\hnet-core.test.cjs .\hnet-basics-core.test.cjs
```

The new reader is a causal scheduling/mathematics demonstration, not a trained encoder. Prefix text is human-readable metadata about the input already seen; it is not claimed to be stored literally in a neural vector. The same invented deeper output is used for both third-byte alternatives, so the counterfactual validates prefix causality rather than semantic discrimination.

### Additive-update validation

- Both numerical suites: 13 tests passed (7 original, 6 added).
- SHA-256 checks confirmed the original HTML's entire main content, stylesheet and inline script, and the original numerical core are byte-for-byte unchanged. Only links were inserted into the original header/navigation.
- Browser checks passed for initially hidden unread bytes, byte-by-byte progression, unchanged prefix state after swapping an unread suffix, selected-only EMA, strict threshold ties, reset, detail-dependent probabilities and live gradient steps.
- The 0.896 and 0.86912 consecutive toy gradient scores remained consistent with the slider; out-of-range proposed steps were disabled with an explanation.
- Desktop 1440px and narrow 390px layouts had no page-wide horizontal overflow or checked content clipping.
- The original page still contains all nine sections; its new beginner link successfully opens the added subpage.
- Before/after UI states were captured; the active browser was left on the new beginner page in its initial unread state.
- No model inference, training or new benchmark validation was performed.

## Added isometric miniature-world page

[The miniature-world add-on (archived)](./original-material/hnet-isometric.html) uses the requested light palette
and a dependency-free SVG orthographic projection. Six buildings illustrate
encoder, router, main, fine detail, smooth/join, and decoder/head. Thin leaders
connect labels to buildings. Pieces drop from 40 screen pixels above their final
positions, with a small bounce and 50 ms staggering (three nominal 60 Hz frames).
Roofs lift during inspection; the camera only translates horizontally. Pause,
manual stepping, keyboard activation and reduced-motion support are included.

The page reuses the existing causal reader and separate head toy. No trained
network is simulated. The head toy's fixed vector [2,1] is explicitly separate
from the reader's scalar EMA; diagram paths are simplified to a common symbolic
width D. Roof-opening order is educational, not a runtime scheduling claim.

[Projection/UI script (archived)](./original-material/hnet-isometric.js) and
[projection tests (archived)](./original-material/hnet-isometric.test.cjs) accompany the page. Historical invocation:

```powershell
node --test .\hnet-core.test.cjs .\hnet-basics-core.test.cjs .\hnet-isometric.test.cjs
```

Both previous pages gained only a link to the add-on. Their previous explanations
and controls remain in place. No external assets, libraries or model downloads
are needed.

### Isometric validation receipt

Verified 2026-11-15:

- 16 tests passed together: 13 existing numerical tests, two projection tests,
  and one integrated browser test covering the new controls and edge cases.
- The projection's axes have equal length and pairwise 120-degree separation.
  Parallel displacements do not shrink with depth.
- Headless Edge verified six keyboard-accessible roof controls, exactly one
  open roof, 82-unit vertical roof lifts, translation-only camera movement,
  a 40-CSS-pixel drop after scale compensation, and 50 ms entrance staggering.
- The reader preserved the prefix after swapping an unread suffix, waited at an
  unselected byte, produced scalar 8.4 at p=0.8, and held scalar 2 at the strict
  p=0.5 tie. The separate detail control changed head probabilities.
- Walkthrough playback stopped at its final step. Pause disabled playback;
  reduced motion disabled animations while manual inspection remained usable.
- All element IDs were unique. No external runtime resources or page errors
  were observed in the final browser check.
- Desktop 1440px and mobile 390px checks found no page-wide horizontal overflow.
  The miniature scene deliberately scrolls locally on narrow screens.
  Desktop/mobile screenshots were visually inspected; the checked scene geometry
  stayed within its SVG bounds.
- SHA-256 comparison after subtracting each added link exactly recovered both
  previous HTML files. Both previous numerical cores were unchanged.
- Initial browser validation caught a duplicate ID shared by the fine-detail
  building and its slider; the building ID was renamed before successful tests.
  The shared browser client later disconnected, so final validation used an
  isolated headless Edge process, which was closed after testing.

The optional historical browser test `hnet-isometric.browser.test.cjs` (not retained in this snapshot) requires the Node
Playwright package, installed Microsoft Edge, and the preview server on port
18766. With those prerequisites available:

```powershell
node --test .\hnet-isometric.browser.test.cjs
```

The page itself needs none of those testing dependencies. Temporary test tooling
and screenshots are not part of the lesson deliverable. Actual trained-model
behavior, other browsers, exhaustive accessibility and benchmark reproduction
remain untested.

## Complete miniature-world edition

**Current routing supersedes the historical preservation notes below:** the
three previous HTML entry URLs now redirect into the unified edition. Their
original contents are non-rendered `.html.txt` build inputs under
`source-lessons`, not separate lesson designs or navigation destinations.
No link to those retired pages appears in the unified lesson.

The [complete edition (archived)](./original-material/hnet-world.html) brings the original town and **all 17
sections from both earlier lessons** into one light, isometric-themed page.
The [inventory (archived)](./original-material/hnet-world-manifest.json) records source fingerprints, section
IDs, namespacing and runtime-asset fingerprints. Original HTML pages and both
numerical cores remain unchanged.

The original explanations, equations, input controls, architecture contracts,
editable trace, plots, tables, caveats, questions, citations and footers are
preserved. The old precise contract map remains available alongside the new
miniature interpretation. No iframe, runtime content fetching or summary-only
substitution is used.

### Added interactive articles

Every migrated section has an additional miniature article, with manual
roof inspection, keyboard activation, sequential playback and moving connectors:

- Beginner: two paths; six vocabulary buildings; synchronized causal reader;
  selected-only blending; fine-detail/head arithmetic; 6 -> 3 -> 2 -> 3 -> 6
  nesting; fixed-selection gradient steps; a comprehension quiz.
- Full lesson: UTF-8 inspection; one/two-stage architecture; angle and threshold
  conventions; the editable full trace; three gradient routes; causal inference;
  analytic inner work; historical evidence by budget/metric; H-Net versus MoE
  comprehension.

New controls drive the existing source controls and reuse their numerical cores.
In particular, score 0.5 still skips under the code convention, invalid inputs
remain explicit errors, and gradient steps are never silently clipped. The
deeper connector stops at an unselected reader position. Evidence selectors
retain the historical/not-reproduced qualification and XL 2.7 versus 2.6
reporting discrepancy.

Miniatures share the original tested orthographic projection through the
additive `HNetIsometric.project` browser export in
[hnet-isometric.js (archived)](./original-material/hnet-isometric.js). They use three flat face tones,
40-CSS-pixel compensated entrance drops, 50 ms staggering, lifted roofs and thin
leader lines. Building size is explicitly illustrative, not quantitative.
Offscreen articles stop their autoplay and decorative flow. Global pause and
reduced-motion settings also cover the original town and original diagram.
Small panels have local scene scrolling; prose and controls remain responsive.
Historical color names in preserved captions are explained by the edition's
palette note.

### Rebuild and validate

The source HTML files are inputs, not overwritten outputs.

```powershell
node .\build-hnet-world.cjs
```

The [builder (archived)](./original-material/build-hnet-world.cjs) creates the complete HTML and manifest,
prefixes IDs and internal links, scopes the original UI scripts/styles, maps
the palette, and fingerprints local JS/CSS URLs to avoid stale cached assets.
[hnet-world.js (archived)](./original-material/hnet-world.js) adds the article interactions;
[hnet-world.css (archived)](./original-material/hnet-world.css) supplies their presentation.
Rebuild after changing source lessons or runtime JS/CSS so the inventory and
cache keys remain consistent.

The optional historical full-edition browser suite `hnet-world.browser.test.cjs` (not retained in this snapshot) requires
Node Playwright on the module search path and installed Microsoft Edge. It
starts and closes its own loopback fixture server on an ephemeral port by
default; `HNET_BASE_URL` can override that target. The older miniature browser
suite still expects the preview on port 18766.

```powershell
node --test .\hnet-core.test.cjs .\hnet-basics-core.test.cjs .\hnet-isometric.test.cjs .\hnet-isometric.browser.test.cjs .\hnet-world.browser.test.cjs
```

### Complete-edition validation receipt

Verified 2026-11-15:

- **20 tests passed together:** 15 numerical/projection tests, the original
  miniature browser test, and four new full-edition browser tests.
- Browser comparison recovered the complete normalized visible text of each
  original lesson, including generated numerical output, after subtracting the
  added article layer. Every original control and citation matched, with only
  the documented ID/internal-link remapping.
- All 17 original sections and all 17 added article scenes were present. There
  were no duplicate IDs, broken internal fragment links, unresolved input
  labels, external runtime resources or observed page errors in the checks.
- Source HTML SHA-256 fingerprints were unchanged. Rebuilding the complete page
  was deterministic; manifest fingerprints and JS/CSS cache keys matched.
- Browser checks covered strict routing ties, future-suffix independence,
  unchanged coarse output after editing an unselected value, invalid trace and
  text input, consecutive 0.896 / 0.86912 gradient scores, invalid-step guards,
  live detail/head changes, one/two-stage switching, evidence selectors and both
  comprehension quizzes.
- Every article's roof was keyboard-operable with exactly one open roof.
  Checked geometry stayed inside the scene bounds without building overlap.
  Playback stopped at the final roof. Global pause, the retained flow control
  and reduced-motion changes stayed synchronized.
- Layout checks at 1440, 904 and 390 CSS pixels found no page-wide horizontal
  overflow, including a 64-character unbroken input. Desktop, intermediate and
  mobile article screenshots were inspected. Local scene scrolling is
  intentional on narrow panels.
- Direct `file:` execution also passed, including reader interaction and the
  original architecture map. Keep the referenced JS/CSS files beside the HTML.
- The integrated browser was opened on the complete edition and confirmed 17
  migrated sections, 17 interactive articles and versioned script URLs.

During validation, parallel suites encountered connection refusals from the
shared preview; the new suite was moved to its own isolated fixture server.
Reduced-motion assertions were adjusted to wait for actual browser change
events rather than race them. Runtime assets now have content-derived query
versions so cached older scripts cannot silently mix with the new edition.
Temporary test dependencies and screenshots are not runtime deliverables.

No trained H-Net inference, training, benchmark reproduction or latency
measurement was added. Other browsers and exhaustive accessibility remain
untested.

## Unified navigation and design verification

The initial migration retained duplicate header links and archive destinations.
That was navigation debt, not missing instructional content. It is now corrected:

- One canonical [unified lesson (historical edition, archived)](./original-material/hnet-world.html), with one top-level chapter
  navigation. The chapter links scroll to sections on that page; they do not open
  another design.
- Previous entry URLs for the miniature, beginner lesson and full lesson redirect
  to the same unified page. Existing `#reader`, `#learn` and `#router` bookmarks are
  mapped to their namespaced in-page sections, with query parameters preserved.
- Duplicate “Complete beginner path”, “Complete deep dive”, “The slower beginner
  lesson” and “The original full lesson” header links were removed. Retired-page
  and archive-design links were removed from the lesson and inventory.
- All 17 educational sections, 17 miniature articles, numerical controls,
  equations, tables, source citations and question explanations remain.
  Historical navigation/presentation metadata was replaced, not teaching content.
- Both chapters explicitly use `color-scheme:light` and the miniature palette.
  Captions now name ink/slate/orange rather than the old neon colors.
- The full tensor-contract map is an **alternate view inside the architecture
  section**, using the same theme. Its animated connectors, block inspection,
  exact layer counts, weight contracts and one/two-stage controls are retained.
  Nothing requires opening a previous design to see that motion.
- Exact original source fingerprints are retained in the manifest. The original
  HTML inputs are stored as text snapshots; the builder reads those snapshots and
  reproducibly generates the canonical page, manifest and redirect entry files.

Additional verification checks compare every educational section and all source
controls/citations against those snapshots, allowing only documented navigation,
caption and presentation edits. Tests also check zero retired-design links,
light color schemes, redirected URL/bookmark behavior including local-file mode,
and running/paused alternate-map connectors.

The shared browser opened the **previous miniature URL** and verified that it
landed on the unified page with **17 sections, 17 articles, zero retired-page
links, zero duplicate header links, and the alternate map present**. Prior
receipts referring to separate unmodified HTML pages describe historical state,
not the current navigation.

Final validation: **22 tests passed** (21 numerical/full-edition checks plus the
original miniature browser regression through its redirected URL). This includes
all section/control/citation comparisons, both dark-source fingerprints,
light-theme/link audits, all retired entry URLs, preserved section bookmarks,
the in-page animated alternate map, responsive layouts, reduced motion and
direct local-file execution. A supplementary shared-browser screenshot timed
out while waiting for element stability; no new screenshot verification is
claimed. The shared-browser navigation audit and isolated Edge tests succeeded.
