# Implementation and validation receipt

Canonical page: **http://127.0.0.1:18768/hnet/index.html**.

## What changed

- **2026-11-18 correction:** supplied paper v2 fingerprinted; both author blogs and pinned release reconciled. The blogs explicitly describe an improved internal successor, not identical public code. Claim/source map: [SOURCE-AUDIT.md](./SOURCE-AUDIT.md).
- **2026-11-18 material-gap remediation ([CRITICAL-REVIEW.md](./CRITICAL-REVIEW.md) R1–R6):** a declared causal toy encoder with non-identity Wq/Wk shows a retained vector depends on a skipped byte (`cat!` versus `cot!`); the main trace can start from computed bytes and has an eight-byte two-stage example with two deepest events and skips at both stages; a one-parameter learning lab separates fixed-mask EMA/ratio derivatives from the STE surrogate and shows the surrogate step can raise immediate loss; new ablation, published-cost and metric chapters. These add explanation and executable toy evidence; they do not reproduce paper experiments or run a checkpoint.
- New complete symbolic release pipeline plus executable supplied-encoder-state trace, computed causal main attention, actual two-stage return, both skips, 256-way head and shifted losses. Each synthetic substitution and omitted norm/encoder is disclosed.
- Dedicated training/STE/ratio, generation/cache-clock and blog-comparison sections. Added original paper v2 Figure 2 with CC BY 4.0 attribution. Corrected prior completeness wording; old scalar labs remain clearly separate.
- Original eight-step illustrated article is now primary, using one persistent four-byte example, ordinary-language questions, reader predictions and exact takeaways.
- New reversible UTF-8, causal reader, routing, smoothing, residual/head and comprehension interactions; global reset.
- All 17 original educational sections and original numerical UI scripts retained in opt-in same-page reference chapters. All 17 extra worked-explanation definitions retained as synchronized textual notes rather than forced building illustrations.
- Byte-for-byte pre-upgrade sources retained under `original-material`; hashes and section inventory in `provenance.json`. Original scalar core APIs preserved; the current core additionally implements the connected synthetic trace.
- Official architecture PNG plus two explicitly documented panel crops, with local MIT notice, full attribution, source revision, hashes, dimensions and exact crop rectangles. No generated imagery and no embedded GIFs.
- Historical session page now automatically redirects to the canonical page, preserving reference fragments/query strings and mapping retired town anchors. Original source remains archived. Existing servers untouched.

## Verified checks

Run the README commands. `verification\receipt.json` is the current machine-readable result; `verification\numerical-tests.txt` contains the exact numerical test output.

- **26/26 numerical tests:** routing/paper-release tie, selection, selected-only smoothing, causal repetition, future independence, clamp, ratio loss/derivative, cost ratios, reader, toy gradient, residual/head and invalid input handling.
- **8/8 browser integration tests:** the encoder chapter's skipped-byte comparison, computed eight-byte two-stage trace with two deepest events and paper/release switch, STE/EMA/ratio learning lab and its surrogate warnings, ablation/cost/metric chapters and metric calculator; connected masked attention, actual recursive inner return, convention switches, 256-way probabilities, primary source/version sections and global reset; original section DOM (except one documented obsolete caption) and exact snapshot hashes; causal future independence/undo; strict routing tie and synchronized smoothing; head probabilities/reset/quiz; official image decode/dimensions/hashes/anchors/deep links/retained labs; desktop/mobile geometry, keyboard and reduced motion.
- **1440px / 390px:** no whole-page horizontal overflow, no checked primary-container clipping. Wide retained tensor maps scroll inside their own container.
- **All 4 local PNGs:** `complete` and positive `naturalWidth`, exact expected dimensions; checksums match provenance.
- **No observed page exceptions or unexpected failed resource requests.** Specific aborted legacy-script preloads during the redirect test are recorded separately if encountered, not erased from the receipt. All source anchors resolve; IDs are unique. Reference deep links expand the correct collapsed chapter.
- Static official images cannot animate. Reduced-motion mode has no running animation; retained connector motion has a working pause button.

## Screenshots

Before any old-page edit: `verification\before-1440.png`, `verification\before-390.png`.

Current primary path: `verification\grounded-v2-after-1440.png`, `verification\grounded-v2-after-390.png`. Previous edition: `verification\after-1440.png`, `verification\after-390.png`.

New mechanism views: `verification\grounded-v2-main-1440.png`, `verification\grounded-v2-recursion-1440.png`. The pre-correction 1440px capture is retained in the session evidence as `files\hnet-v2-before-1440.png`.

## Independent same-task reviews

- **Scientific/pedagogical critic:** no scientific/pedagogical blockers after inspecting the implemented composed trace, actual recursion, both skips, source/version separation and synthetic head/loss framing; independently ran all four new fixture tests. Positional-encoding omission and per-sequence shape notation were then made explicit.
- **Public-code reviewer:** PASS, no high-confidence bugs or incorrect release claims; independently ran 17 numerical tests, syntax checks and 24 fixture combinations. Verified inner decoder return feeds outer EMA, merge/decoder order, 256-way normalization and shifted targets.
- Original reports and final-review fingerprints are retained in session files `hnet-v2-critic.md` and `hnet-v2-code-review.md`. Neither verdict claims browser/model/benchmark validation; browser results are in the separate machine receipt.

Section captures: `verification\causal-1440.png`, `verification\causal-390.png`, `verification\mix-1440.png`, `verification\mix-390.png`, `verification\official-1440.png`, `verification\official-390.png`.

## Limitations and development corrections

- No trained model inference, training, performance measurement or paper-result reproduction. Numbers in widgets are explicitly toy values; historical paper numbers remain labeled in reference material.
- This was not a screen-reader user study. Keyboard controls, semantics, focus, image descriptions and reduced motion were checked.
- Source links are external; the lesson runtime itself uses only local files.
- The architecture figure is rehosted based on the official repository MIT notice and absence of separate asset attribution in the inspected source README/license. Original bytes and notice are retained; crop derivations are documented, not mislabeled as unmodified full figures.
- Removing the old navigation initially removed its pause button too; the button was relocated and the runtime-error regression is covered.
- **Correction after focused follow-up:** all six browser test bodies completed, including their awaited page closures. However, browser disconnection did not prove complete OS teardown: a stale owned runner and Edge chain remained and were terminated by exact PID. `--test-force-exit` masks an unresolved Playwright/Edge teardown/resource issue, not merely proven harmless profile cleanup. A focused check additionally verified the context close event and zero remaining context pages; its browser-close promise still exceeded five seconds. See `verification\followup-clarification.json` for exact captured process identities and post-cleanup status. Unattributed/shared processes and all preview servers were left untouched.
- The identified helper PIDs are no longer running, but removing the owned follow-up profile was only partial: `verification\followup-edge-profile\Default\Cache\No_Vary_Search\journal.baj` remained locked. Its lock holder was not established; no unrelated process was killed to release it. This residual resource-cleanup limitation remains open.
- The numerical subprocess initially inherited Node's test-runner environment and was skipped; the runner now clears `NODE_TEST_CONTEXT` for that subprocess and persists its actual numerical transcript (now 17 tests).

## Continue here

Inspect `README.md`, `provenance.json`, then `verification\receipt.json`. Edit `index.template.html`, `lesson.css` and `lesson.js`, not just generated `index.html`; rebuild with `node .\build.cjs`. If regenerating panel crops on Windows, run `.\prepare-figure-crops.ps1` before the build. Do not edit the project-root instructions or other lesson folders.
