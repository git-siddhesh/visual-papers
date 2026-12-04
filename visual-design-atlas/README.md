# Beyond isometric miniatures: a visual explanation atlas

Research date: **2026-11-16**. Scope: technical teaching, mathematical intuition, algorithms and LLM/inference-system explanations.

**You are right about the repetition.** A building with a different label is still the same visual grammar. Changing its palette, camera or entrance animation does not make it explain a different mechanism.

The better rule is **choose an encoding that exposes the concept's structure**:

- A numerical relationship needs axes, values and a manipulable assumption.
- A tensor operation needs visible dimensions and contributing elements.
- A scheduler needs time, queues and overlap.
- An algorithm needs inspectable state and reversible steps.
- A claim about a mechanism needs a controlled intervention, not just attractive motion.

This report separates **teaching principles**, **visual treatments**, **animation libraries**, and **agent skills**. They are not interchangeable.

## Open the examples

- **[Live gallery: thirteen original working examples](./index.html)**. Open directly in a modern browser; no installation, account, model, CDN or server required.
- **[Contact sheet: all thirteen examples](./assets/contact-sheet.png)**. A static image for quick comparison; the HTML retains the controls and motion.
- **[Original screenshot of the whole gallery](./assets/gallery-desktop.png)**.
- **[Follow-up: nine visual skills, source audit and examples](./skill-study.md)** / **[interactive comparison](./skill-study.html)**. Covers the ten supplied links, listing mismatches, actual upstream demos and original teaching previews.

The prototypes use plain HTML/CSS/JavaScript/SVG so the examples stay small and inspectable. They demonstrate the principles; **they are not outputs produced by the third-party libraries or skills listed below**. No upstream artwork, codebase or model weights were copied into the gallery.

README + live HTML is the primary deliverable because a PDF cannot retain these interactions. The contact sheet supplies a portable image preview; the HTML also has a print stylesheet if you want static pages.

![Thirteen different visual grammars, from plots and equation terms to timelines, state machines and tensor lenses](./assets/contact-sheet.png)

## Quick selection map

| What the reader is trying to understand | Prefer | Why this is different from a miniature |
| --- | --- | --- |
| “What if I change a parameter?” | Parameter laboratory | Position on axes exposes the quantitative relationship |
| “Where did this equation come from?” | Equation choreography | Terms retain identity through valid operations |
| “How does this selected item relate to the other views?” | Linked lenses | One selection coordinates several encodings |
| “What exactly happens on this iteration?” | Execution microscope | Code/data/variables describe one precise state |
| “What overlaps, waits or finishes first?” | Swimlanes | Time and concurrency are the primary geometry |
| “How do configurations differ?” | Small multiples | Identical scales make contrasts directly comparable |
| “What is inside this component?” | Semantic zoom | Drilling in reveals a new level of information |
| “What must I learn before the next step?” | Scrollytelling | Narrative progression controls a persistent figure |
| “Does the state converge or oscillate?” | Phase portrait | A trajectory exposes the dynamics |
| “Which events and transitions are legal?” | State machine | The picture is driven by actual transition rules |
| “Which identity moved or changed rank?” | Object constancy | Stable entities remain trackable through change |
| “What changes when I remove this path?” | Counterfactual workbench | Recompute with a controlled intervention |
| “Which numbers produced this tensor element?” | Tensor-operation lens | Highlight the actual contributing row/column |

## The thirteen principles, each with a working example

The recommendations and “avoid” guidance below are design judgments. Primary sources support the underlying approaches, not a claim that one approach is universally best.

<a id="parameter-lab"></a>
### A parameter laboratory

**Principle:** direct manipulation with immediate numerical feedback. Keep the relationship visible while the reader changes an assumption.

**[Our live example](./index.html#parameter-lab):** change a uniform quantizer's bit count and input. The staircase, selected point and error update together. This is endpoint-inclusive uniform quantization, **not an IEEE floating-point emulator**.

**Use for:** exponent/mantissa explorers, precision, thresholds, context-memory formulas, sampling temperature. **Avoid:** a slider that only changes a number printed next to an otherwise unchanged diagram.

**Study:** [Bret Victor's Explorable Explanations](https://worrydream.com/ExplorableExplanations/), [Red Blob Games' A* explanation](https://www.redblobgames.com/pathfinding/a-star/introduction.html), [Seeing Theory](https://seeing-theory.brown.edu/). Red Blob connects movable graph-search inputs to paths and step-through frontier expansion. Seeing Theory is marked archived: useful design reference, not a maintenance recommendation.

**Build:** first implement a tested numerical function, then bind one input to all its dependent views. Native SVG/Canvas works; D3/Observable Plot or Python widgets help with more complicated data.

<a id="equation"></a>
### Equation choreography

**Principle:** preserve the identity of terms while you expand, substitute, rearrange or simplify an equation. Movement should explain a correspondence, not merely decorate a formula.

**[Our live example](./index.html#equation):** `[a,1]·[3,4] → a×3 + 1×4 → 3a + 4 → result`. Step controls preserve the two colored term groups; changing `a` recomputes the numbers.

**Use for:** attention scaling, normalization, gradients, recurrences. **Avoid:** smoothly morphing two unrelated expressions and implying a mathematically valid derivation.

**Study/build:** [Manim Community matching-parts transforms](https://docs.manim.community/en/stable/reference/manim.animation.transform_matching_parts.TransformMatchingTex.html), [example gallery](https://docs.manim.community/en/stable/examples.html), [repository](https://github.com/ManimCommunity/manim). Matching parts use correspondence keys; the exact rendered gallery example was not browser-verified in this research.

Manim is a strong rendered-animation route. For arbitrary live numeric inputs, retain a browser/Python computation path instead of pretending a pre-rendered video recalculates.

<a id="linked-views"></a>
### Linked, coordinated lenses

**Principle:** select one object once; all relevant views highlight that same object. Each view reveals a different property, rather than duplicating the same diagram.

**[Our live example](./index.html#linked-views):** a dropdown selects one invented activation vector. A scatter point, channel bars and numeric norm agree on the selection.

**Use for:** tokens, attention heads, activation distributions and tensor inspectors. **Avoid:** presenting a highlighted activation/attention weight as evidence of causal importance.

**Study:** [Transformer Explainer live](https://poloclub.github.io/transformer-explainer/) and [repository](https://github.com/poloclub/transformer-explainer). Its README explicitly describes typed input driving a live GPT-2 model in the browser. Our prototype does **not** load that model.

**Build:** one selected-ID state, stable data identities, and projections of the same selected record in each view. [D3](https://github.com/d3/d3) and [Observable Plot](https://github.com/observablehq/plot) are implementation options, not automatic lesson generators.

<a id="execution"></a>
### An execution microscope

**Principle:** show the state after a real logical step: variables, array/memory structure and a short explanation. The reader can stop, reverse and inspect.

**[Our live example](./index.html#execution):** binary search with `lo`, `hi`, `mid`, eliminated cells and present/absent targets.

**Use for:** cache lookup, allocation, recursion, aliasing and algorithm debugging. **Avoid:** an endless moving packet with no correspondence to actual state.

**Study:** [Python Tutor](https://pythontutor.com/visualize.html), [Mike Bostock's Visualizing Algorithms](https://bost.ocks.org/mike/algorithms/), [Red Blob's frontier steps](https://www.redblobgames.com/pathfinding/a-star/introduction.html).

**Build:** produce immutable trace snapshots first; render snapshot `i`; animate only the transition between `i` and `i+1`. The trace, not animation timing, is the source of truth.

<a id="timeline"></a>
### Swimlanes and time

**Principle:** actor identity occupies one dimension; time occupies another. Waiting, intervals, messages and overlap become directly inspectable.

**[Our live example](./index.html#timeline):** scrub a deliberately invented A/B/C request trace. The readout separates active requests from those waiting. Units are illustrative, **not milliseconds or measured engine latency**.

**Use for:** prefill/decode overlap, batching, distributed calls and transfer/compute overlap. **Avoid:** treating arbitrary animation speed or bar width as a benchmark.

**Study/build:** [Mermaid sequence-diagram documentation](https://mermaid.js.org/syntax/sequenceDiagram.html) and [live editor](https://mermaid.live/). A sequence diagram conveys ordering/messages; it is **not automatically a duration-scaled Gantt trace**. Use explicit timestamps with SVG/D3 for metric timelines.

<a id="small-multiples"></a>
### Small multiples

**Principle:** repeat a small, aligned view on the same scale while changing one condition. Simultaneous visibility can be clearer than any animation.

**[Our live example](./index.html#small-multiples):** cold, warm and edited six-position prompts use identical token-slot geometry. Changing reuse granularity changes the counts.

**Use for:** cache scenarios, model ablations, quantization variants and parameter sweeps. **Avoid:** independent scales, hidden baselines or “winner” colors without evidence.

**Study:** [Ladder of Abstraction](https://worrydream.com/LadderOfAbstraction/) as broader inspiration for moving beyond one concrete run. Only its introductory framing was inspected; this local six-slot design is original, not a reproduction of that essay.

**Build:** share axes, domains, units and selection state. CSS grid + SVG is enough for a bounded comparison; facets in a plotting library help with larger datasets.

<a id="semantic-zoom"></a>
### Semantic zoom

**Principle:** change the *kind of information* shown at different levels. Overview, block internals and element-level operations should not all be the same box-and-arrow picture at a larger font size.

**[Our live example](./index.html#semantic-zoom):** Model → Block → Attention. New operations and shape contracts appear when opening the highlighted component.

**Use for:** LLM architectures and deeply nested systems. **Avoid:** camera travel through a dense scene without a clear hierarchy, breadcrumbs or a way back.

**Study:** [LLM Visualization](https://bbycroft.net/llm) / [repo](https://github.com/bbycroft/llm-viz), [Transformer Explainer](https://poloclub.github.io/transformer-explainer/). The former's repository identifies it as a 3D GPT-style visualization; its client-rendered walkthrough was not exercised here. **3D tensors are one option, not the new mandatory replacement for buildings.**

**Build:** a hierarchy with explicit per-level content and contracts. [React Flow + ELK example](https://reactflow.dev/examples/layout/elkjs) is useful when real graph layout is needed. A few fixed teaching levels do not require a full graph editor.

<a id="scrollytelling"></a>
### Scrollytelling

**Principle:** a stable figure changes with the narrative. Keep the spatial context while adding the next fact.

**[Our live example](./index.html#scrollytelling):** a local scrollable story moves through scores → softmax → weighted contributions → result. Previous/Next also work; page scrolling is not hijacked.

**Use for:** a carefully ordered first explanation. **Avoid:** unskippable scroll performances, missing keyboard controls and animations that prevent revisiting a step.

**Study/build:** [Scrollama repository](https://github.com/russellsamora/scrollama) and [basic example](https://russellsamora.github.io/scrollama/basic). Its mechanism is IntersectionObserver-driven scroll steps. CSS `position: sticky` supplies the persistent figure. [The Pudding](https://pudding.cool/) is an additional editorial browsing lead, **not independently inspected in this pass**.

<a id="phase-space"></a>
### A phase-space portrait

**Principle:** represent state as a point and time as a trajectory. This reveals convergence, oscillation and instability better than particles traveling along arbitrary arrows.

**[Our live example](./index.html#phase-space):** `u[t+1] = r R(18°) u[t]`, starting at `[1,0]`. Damping below 1 contracts the radius, 1 preserves it, and above 1 expands it. Scrub or explicitly play the computed trajectory.

**Use for:** recurrence intuition, stability and numerical dynamics. **Avoid:** labeling a pretty noise/particle field “Mamba state” without a corresponding calculation.

**Study:** [Visualizing Algorithms](https://bost.ocks.org/mike/algorithms/) for rule-driven visualization; [Anthropic's algorithmic-art skill](https://github.com/anthropics/skills/tree/main/skills/algorithmic-art) for a separate generative-art authoring workflow. That skill does **not** guarantee scientific correctness.

**Build:** compute a deterministic state sequence and render its actual positions. Use SVG for a few states, Canvas/p5.js for many particles; never choose the equation merely to justify decorative motion.

<a id="state-machine"></a>
### State-machine theater

**Principle:** animation is driven by legal events and transitions. The active state is explicit.

**[Our live example](./index.html#state-machine):** submit → queued → running → cached, with failure/retry and reuse/eviction paths. Impossible events are disabled.

**Use for:** lifecycle, cancellation, retry and recovery. **Avoid:** a visual transition that jumps over required checks.

**Study/build:** [Stately state-machine/statechart concepts](https://stately.ai/docs/state-machines-and-statecharts), [XState](https://github.com/statelyai/xstate), [Rive state-machine overview with visual/video examples](https://rive.app/docs/editor/state-machine). XState runs application logic; Rive connects authored animation timelines with state-machine logic. Neither automatically produces a correct educational diagram from a paper.

<a id="object-constancy"></a>
### Object constancy

**Principle:** an entity stays recognizably the same while it moves, changes magnitude, enters or leaves.

**[Our live example](./index.html#object-constancy):** change a four-element score vector. A–D keep their names and colors while their stable SVG groups reorder. The values are invented normalized scores.

**Use for:** rankings, routing weights, filtering and allocation changes. **Avoid:** join-by-index updates that quietly assign one object's identity to another.

**Study:** [Mike Bostock's Object Constancy](https://bost.ocks.org/mike/constancy/) includes a live age-bracket ranking example and explains keyed joins. The same article warns against meaningful-looking transitions between unrelated datasets.

**Build:** stable IDs/keys first; interpolate the same object's geometry second. D3 keyed joins, Motion layout animation or a small FLIP implementation can help. Color alone is not identity: keep names visible.

<a id="counterfactual"></a>
### A counterfactual workbench

**Principle:** show a baseline beside an intervention while holding the other relevant inputs fixed. Calculate what changes.

**[Our live example](./index.html#counterfactual):** remove the `b` path from `y=2a+3b` and compare against the unchanged baseline. The exact difference is `−3b`.

**Use for:** ablations, sensitivity and testing a proposed mechanism. **Avoid:** calling a correlation, attention heatmap or plausible-looking animation a causal proof.

**Study:** [Explorable Explanations](https://worrydream.com/ExplorableExplanations/) supplies a what-if interaction philosophy, not validation of any particular causal model. For a real LLM, perform the actual controlled intervention and document the scope/caveats.

**Build:** compute both outputs using the same inputs and a documented intervention. A pair of fixed-scale views is often better than a dramatic “before/after” wipe.

<a id="tensor-lens"></a>
### A tensor-operation lens

**Principle:** expose which indexed elements participate in an operation and what shape comes out.

**[Our live example](./index.html#tensor-lens):** choose a result cell in `[2,3] × [3,2] → [2,2]`. Its contributing row and column are highlighted, and the actual dot product is printed.

**Use for:** matmul, attention, convolution and tensor contraction. **Avoid:** a stack of anonymous cubes labeled “tensor” without indices, values or an operation.

**Study:** [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) and [CNN Explainer](https://poloclub.github.io/cnn-explainer/) / [CNN repo](https://github.com/poloclub/cnn-explainer). Their repository descriptions were inspected; CNN's precise hover/convolution interactions were not browser-verified.

**Build:** keep dimensions, selected indices and arithmetic in one model. SVG suffices for small examples; use WebGL only when genuinely needed for large spatial tensors.

<a id="motion-principles"></a>
## Motion principles that prevent “same diagram, different labels”

| Principle | Concrete rule | Example here |
| --- | --- | --- |
| Encode meaning before styling | Decide what x/y, area, color, line width and time actually mean | [Time is horizontal](./index.html#timeline), [state is position](./index.html#phase-space) |
| Preserve identity | Keep IDs, labels and semantic colors stable across changes | [Reordering bars](./index.html#object-constancy) |
| Stage the reasoning | Reveal one logical transformation at a time; keep a replayable state | [Dot-product steps](./index.html#equation) |
| Show correspondence | Highlight the exact inputs responsible for the selected output | [Tensor cell](./index.html#tensor-lens) |
| Externalize state | Print the numbers and intermediate state, not just an animation | [Binary search](./index.html#execution) |
| Keep comparisons honest | Fix scales/units; show baseline and scope; label synthetic data | [Small multiples](./index.html#small-multiples) |
| Use motion only when it helps | Prefer a cut/static comparison for unrelated states; no endless ambient motion | The atlas has no autoplay on load |
| Keep controls reversible | Back/Next/scrub should work without waiting for a film to finish | [Execution](./index.html#execution), [story](./index.html#scrollytelling) |
| Respect motion sensitivity | Disable nonessential motion; preserve information and manual controls | Global Motion toggle and `prefers-reduced-motion` |
| Avoid automatic 3D | Use depth only when spatial relationships are themselves the lesson | Flat matrix/timeline examples intentionally avoid a camera |

Sources: [Bostock on meaningful transitions](https://bost.ocks.org/mike/constancy/), [Google Design: making motion meaningful](https://design.google/library/making-motion-meaningful), [Material motion](https://m2.material.io/design/motion/understanding-motion/), [W3C: Animation from Interactions](https://www.w3.org/WAI/WCAG22/Understanding/animation-from-interactions.html). The W3C page distinguishes interaction-triggered animation from automatically started motion; respecting reduced motion does not by itself establish full WCAG compliance.

## Visual treatments: useful, but not a substitute for a principle

| Treatment | Best role | Original example |
| --- | --- | --- |
| Scientific instrument | Precise axes, units, neutral background, direct readouts | [Quantization laboratory](./index.html#parameter-lab) |
| Dark mathematical stage | Isolate terms, transformations and geometric relationships | [Equation choreography](./index.html#equation) |
| Engineering blueprint | Nested boundaries, interfaces and shape contracts | [Semantic zoom](./index.html#semantic-zoom) |
| Editorial article | Persistent graphic with a guided reading order | [Scrollytelling](./index.html#scrollytelling) |
| Diagnostic trace/debugger | Dense but inspectable variables, intervals and code state | [Execution microscope](./index.html#execution) |
| State-space oscilloscope | Trajectory, reference circle and numerical state | [Phase portrait](./index.html#phase-space) |

Hand-drawn comics, collage, low-poly worlds, glassmorphism and neon are additional aesthetic options, not automatically better teaching mechanisms. Do not select one as a universal template. Realistic metaphors can help, but should state their mapping and limits.

<a id="tools"></a>
## Tools: when to use what, how, and an example

These are authoring/runtime tools, **not Claude skills**. The gallery deliberately does not install them. “Open source core” does not guarantee every editor, example asset, hosting option or commercial use is free.

| Tool / repository | When and how to use it | Concrete example | Limits / license evidence |
| --- | --- | --- | --- |
| [D3](https://github.com/d3/d3) / [Observable Plot](https://github.com/observablehq/plot) | Bind actual data to marks; use shared domains and keyed identity; Plot for conventional charts/facets | [Bostock's keyed ranking](https://bost.ocks.org/mike/constancy/) and [our linked lenses](./index.html#linked-views) | Data/interaction tools, not automatic teaching plans. License excerpts inspected by research agent; recheck exact files/assets before reuse |
| [Scrollama](https://github.com/russellsamora/scrollama) | Map narrative step entry to figure state with IntersectionObserver | [Official basic example](https://russellsamora.github.io/scrollama/basic) | MIT shown upstream; supply keyboard/step alternatives |
| [Motion](https://github.com/motiondivision/motion) | React/JS/Vue state and layout transitions; keep stable keys; springs for appropriate UI transitions | [Official docs with runnable examples](https://motion.dev/docs), [our identity principle](./index.html#object-constancy) | MIT core shown upstream; Motion+ examples/tooling have separate paid access |
| [Anime.js](https://github.com/juliangarnier/anime) | SVG/DOM sequencing, timelines, layout and controlled staggering | [Official documentation/examples](https://animejs.com/documentation/) | MIT shown upstream; an animation engine does not supply semantic correctness |
| [GSAP](https://gsap.com/resources/get-started/) | Scrubbable, coordinated DOM/SVG timelines; useful for complex author-directed sequences | [Official introductory live examples](https://gsap.com/resources/get-started/) | Check current GSAP terms; do not assume MIT merely because code is visible |
| [Manim Community](https://github.com/ManimCommunity/manim) | Render a mathematical scene with explicitly matched terms/shapes | [Matching-term reference](https://docs.manim.community/en/stable/reference/manim.animation.transform_matching_parts.TransformMatchingTex.html), [gallery](https://docs.manim.community/en/stable/examples.html) | MIT reported by inspected license excerpt; rendered video is not arbitrary live recomputation |
| [Motion Canvas](https://github.com/motion-canvas/motion-canvas) | TypeScript generator-based scene sequencing; coordinate narration and animation | [Live editor/example](https://motioncanvas.io/editor/quickstart), [animation-flow documentation](https://motioncanvas.io/docs/flow/) | MIT shown upstream; primarily an authored-animation workflow, not a replacement for a scientific model |
| [Remotion](https://www.remotion.dev/) | Make deterministic React video compositions and frame-addressable renders | [Official showcase](https://www.remotion.dev/showcase) | [License/pricing](https://www.remotion.dev/docs/license): commercial eligibility/terms apply; not universally free |
| [Rive](https://rive.app/docs/editor/state-machine) | Author vector animations and drive their states with data/events | [Official state-machine diagrams and videos](https://rive.app/docs/editor/state-machine) | Editor/runtime/assets can have different terms; data binding is recommended for new work in current docs |
| [Lottie Web](https://github.com/airbnb/lottie-web) | Play an authored vector animation, scrub it or synchronize it with a lesson | [Upstream demos](https://github.com/airbnb/lottie-web/tree/master/demo) | MIT runtime shown upstream; animation assets and After Effects are separate. Not a general numeric simulator |
| [React Flow](https://reactflow.dev/examples) + [ELK.js](https://github.com/kieler/elkjs) | Graph editor/view + layered layout; port direction/spacing still need validation | [Official ELK tree example](https://reactflow.dev/examples/layout/elkjs) | React Flow distinguishes MIT examples from Pro examples; ELK license not fully audited here. Layout does not prove a correct DAG |
| [XState](https://github.com/statelyai/xstate) | Run the actual legal transition model; render its active state | [Stately concepts/examples](https://stately.ai/docs/state-machines-and-statecharts), [our toy lifecycle](./index.html#state-machine) | MIT license excerpt inspected; Stately's hosted editor/plans are a separate product |

For 3D tensor-specific needs, additionally study [LLM-viz](https://github.com/bbycroft/llm-viz), but do not choose a WebGL scene merely because it looks more elaborate. For scientific Python workflows, the [existing project tool catalog](../instructions/interactive-explainer-ecosystem-research.md) already covers marimo, anywidget, Panel and inspection libraries.

Another complete work worth studying is [Parable of the Polygons](https://ncase.me/polygons/): a playable, rule-driven agent simulation with manual interaction, adjustable assumptions and aggregate outcomes. It is an example of a different narrative/interaction approach, not an algorithm or artwork copied into this atlas. Its page was inspected, but a repository/license identity was not confidently resolved, so no reusable-code license is claimed.

<a id="claude-skills"></a>
## Claude skills and agent-tooling repositories

**A skill is a workflow instruction package, not a rendering engine or a proof of correctness.** The following were researched as resources. None was installed or invoked to produce these prototypes. Local links in the “example” column illustrate a suitable task/output type, **not a claim that the skill generated it**.

| Verified source | What it is useful for | Example task / linked visual | Important boundary |
| --- | --- | --- | --- |
| [Anthropic frontend-design](https://github.com/anthropics/skills/tree/main/skills/frontend-design) | Subject-specific visual direction, typography, hierarchy and critique against templated defaults | “Design an instrument panel for this [quantization lab](./index.html#parameter-lab), not a building scene.” | Directly read current `SKILL.md`; it emphasizes grounding design in the subject and using non-user-triggered motion sparingly |
| [Anthropic algorithmic-art](https://github.com/anthropics/skills/tree/main/skills/algorithmic-art) | p5.js, seeded generative systems, flow fields and parameter exploration | “Render this declared [state-space rule](./index.html#phase-space); do not invent particle dynamics.” | Art-oriented; test equations separately. Do not claim a visual is scientifically accurate because this skill was used |
| [Anthropic canvas-design](https://github.com/anthropics/skills/tree/main/skills/canvas-design) | Original static posters, PNG/PDF composition and visual hierarchy | “Create a static [contact sheet](./assets/contact-sheet.png) that shows the differences among the approaches.” | Static art workflow; no sliders, simulation or live recomputation by itself |
| [Anthropic web-artifacts-builder](https://github.com/anthropics/skills/tree/main/skills/web-artifacts-builder) | Complex React/TypeScript artifact scaffolding and single-HTML packaging | “Package a multi-view [linked inspector](./index.html#linked-views) with shared state.” | Explicitly not intended for simple single-file artifacts. Its scripts/dependencies were not executed here; Windows/host support needs checking |
| [Remotion agent skills](https://github.com/remotion-dev/skills) | Current Remotion authoring, rendering and documentation guidance | “Turn the [equation steps](./index.html#equation) into a narrated, frame-addressable clip”; [actual Remotion showcase](https://www.remotion.dev/showcase) | Official repo lists skills such as best practices, create, markup and render. Framework licensing and skill installation are separate concerns |
| [Motion AI Kit](https://motion.dev/docs/ai-kit) | Official Motion skill/MCP: current docs, best practices, examples and animation tooling | “Keep [bar identities](./index.html#object-constancy) stable during a layout transition.” | Official docs distinguish free best-practice/docs search from Motion+ features. Not a blanket free skill/example collection |

The four listed Anthropic skill directories each exposed an **Apache-2.0 license header** in their own `LICENSE.txt` during this research. Check the full license, exact revision and bundled dependencies before copying or redistributing. No skill was copied into this project.

**Why I did not list dozens of “awesome skills” mirrors:** a searchable fork is not proof of an authoritative upstream, working script or permissive license. Search surfaced scientific-skill mirrors, but the attempted original raw paths returned 404; those unverified candidates are deliberately not recommended as working sources.

## A better instruction to use in future explainers

Originally proposed here on 2026-11-16. On 2026-11-17, the user requested applying these ideas: they are now incorporated into [system prompt revision 5](../instructions/interactive-technical-explainer-system-prompt.md), with [13 companion workflows](../instructions/skills/README.md) and a manual Gemini/ChatGPT image handoff. This updates the reusable prompt, not the existing lesson designs.

> Before choosing a visual style, identify the question each section must answer and the state/data structure that makes the answer visible. Choose its visual grammar accordingly: plot, trace, timeline, linked views, matrix lens, equation transformation, state machine, semantic zoom or controlled comparison. Do not reuse the same scene with different labels. Keep typography, navigation and interaction conventions coherent, but let each concept use the representation it needs. Treat isometric miniatures as one optional metaphor, not the default for every concept. Every moving quantity must have a stated meaning or be explicitly decorative. Provide numerical readouts, worked examples, source links, reversible controls and reduced-motion behavior.

## A tailored redesign plan for your inference lesson

This is a recommendation, **not a migration already applied**:

| Concept | Better primary representation | Meaningful interaction |
| --- | --- | --- |
| Paged KV addressing | Logical-token tape + physical-memory grid + block table | Select a token; highlight its precise physical slot |
| Attention arithmetic | Tensor lens + weights chart + numeric output | Select query/visible prefix; recompute scores/softmax/output |
| Radix prefix reuse | Actual branching trie with split/match trace | Insert/edit token paths; show the first divergence |
| Continuous batching | Time-scaled swimlanes + queue/capacity state | Step/scrub scheduling iterations; inspect admitted work |
| Hybrid recurrent state | State trajectory + checkpoint timeline | Edit prefix/endpoint; invalidate incompatible checkpoints |
| Shared-state eviction | Dependency/ownership graph + unique-byte accounting | Release one owner; free only unreferenced storage |
| Framework comparison | Fixed-scale small multiples and measured distributions when available | Same workload, selected scenario, explicit version/configuration |

Keep a unified shell, not a unified scene. The existing serving-system and H-Net pages were not changed by this atlas.

## Evidence, reproducibility and limitations

- Public web search plus primary documentation, GitHub pages/raw skill files and design essays were inspected. Links on mutable `main`, `latest` and `stable` branches are dated research references, not immutable guarantees.
- A research agent inspected explorable explanations, Scrollama, algorithm/trace references and model-explainer repositories; this pass independently inspected official skill files, animation tools and motion/accessibility guidance.
- Static fetches do not prove interactive behavior. Transformer Explainer's live-model capability is supported by its README. CNN Explainer and LLM-viz returned client-rendered shells; their exact runtime interactions were not exercised. Observable's requested brushable example returned 429, so it is not presented as an executed example.
- Manim's matching-parts base mechanism was source-inspected; the exact rendered matching-Tex gallery example was not browser-verified. Stately's embedded machine was described in docs, not executed.
- Upstream package installability, Windows build support, editor subscriptions and commercial redistribution were not comprehensively tested. License notes are scoped observations, not legal advice.
- All thirteen local examples are newly authored, synthetic teaching demonstrations. They do not execute LLMs, inference engines, third-party skills or upstream example code.
- The browser gallery uses local classic scripts; direct-file operation has no network requirement. Upstream reference links naturally require internet.

### Files and checks

- [catalog.js](./catalog.js): the thirteen approaches and source links.
- [models.js](./models.js): numerical and state-transition models.
- [app.js](./app.js) / [styles.css](./styles.css): original renderers and interaction.
- [models.test.cjs](./models.test.cjs): focused numerical/state tests.
- [gallery.browser.test.cjs](./gallery.browser.test.cjs): browser interactions, motion, responsive geometry and screenshot capture.
- [capture-contact-sheet.ps1](./capture-contact-sheet.ps1): Windows/System.Drawing crop-and-compose script for the original screenshots; no Pillow dependency.

Numerical/syntax checks:

```powershell
node --test models.test.cjs
node --check app.js
```

Optional browser validation requires installed Microsoft Edge and Node Playwright, not runtime dependencies of the lesson:

```powershell
npm install --prefix '<temporary-tools-directory>' --no-save --package-lock=false playwright
$env:NODE_PATH = '<temporary-tools-directory>\node_modules'
node --test models.test.cjs gallery.browser.test.cjs
```

Set `ATLAS_CAPTURE_DIR` to capture full-page screenshots and per-example bounding rectangles for cropping. Test fixtures use their own ephemeral loopback port and close themselves.

Generate the two README images from those captures on Windows:

```powershell
.\capture-contact-sheet.ps1 -CaptureDirectory $env:ATLAS_CAPTURE_DIR
```

The script uses the exact captured figure boundaries rather than cropping through controls. It preserves the full desktop original and assembles previews of all thirteen examples.

### Verification record

- **13 tests passed:** 6 numerical/state tests and 7 browser tests. `node --check app.js` passed.
- All thirteen examples have a working local example link, a matching research anchor, labeled form controls and unique DOM IDs.
- Tested desktop **1440 CSS pixels** and mobile **390 CSS pixels**: no page-level horizontal overflow; diagrams deliberately scroll within their containers on narrow screens. SVG label bounds include parent transforms.
- Browser checks cover arithmetic, changing inputs, preserved term/bar identities, found/absent search, legal lifecycle transitions, narrative step revisiting, zoom, causal toy differences, tensor indices, autoplay stop and runtime reduced-motion changes.
- Full-page desktop/mobile originals were captured with reduced motion. The contact sheet and desktop original were generated from those captures. All thirteen contact-sheet previews were visually inspected; this is not an exhaustive audit of every possible input state.
- The initial geometry test used untransformed SVG text bounds and falsely flagged translated terms/bars. It was corrected to root-SVG coordinates, then the full suite passed.
- Local document/asset links resolve; every catalog approach has both a live example and a research entry. The separate atlas preview and contact sheet returned HTTP 200 on port 18768. Existing serving-system preview processes were not changed.
- No claim is made that every upstream demo was browser-executed, that every package was installed, or that a third-party skill generated the local examples.
