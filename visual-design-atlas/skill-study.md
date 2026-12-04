# Nine visual skills: source audit and examples

Inspected on **2026-11-16**. The user's ten links cover **nine distinct resources**: the first two point to the same Anthropic skill.

**Previously explored:** Anthropic's algorithmic-art. Lottie as a format/tool was also in the earlier atlas, but that is not the same as inspecting diffusionstudio's text-to-lottie skill. The other specific listings were not previously source-audited.

**[Open the new comparison and interactive examples](./skill-study.html)**. This supplements, rather than replaces, the [thirteen-principle atlas](./index.html).

## What these things are

- **Skill:** agent instructions, often accompanied by templates, references and scripts. It tells an agent how to perform a task; it is not itself a model, renderer or guarantee of correctness.
- **Plugin:** a package containing multiple capabilities/skills. PM Visuals is one.
- **Library/runtime:** code that executes or renders output, such as p5.js, a Lottie player or a diagram exporter.
- **Directory listing:** a third-party discovery page. Its slug, popularity count, install snippet or description can differ from upstream. The listing's star count is not evidence that the individual skill was tested.

We inspected all ten supplied directory/source pages, all nine upstream skill files or plugin definitions, PM Visuals' sequence skill, and selected supporting examples. **None was installed or executed.** Source-inspected capability and runtime-verified capability are different.

## Selection at a glance

| Resource | What it produces | Fit for our technical lessons | Example |
| --- | --- | --- | --- |
| Anthropic algorithmic-art | Seeded p5.js generative art and interactive viewer | Conditional: pattern/field intuition, not mechanism proof | [Original deterministic field preview](./skill-study.html#art) |
| Baoyu article illustrator | Article illustration plan, saved prompts, raster images inserted into an article | High for deciding what to illustrate; static output needs a separate interactive layer | [Original article-to-visual-brief demo](./skill-study.html#article) |
| Banner design | HTML/CSS banner options and image export when capture tools exist | Supporting: covers, heroes, chapter openers | [Two original art directions](./skill-study.html#banner) |
| Architecture diagram creator | HTML/SVG system documentation | High for component relationships; numerical dynamics must be added | [Original request-contract stepper](./skill-study.html#architecture) |
| Draw.io skill | Editable `.drawio`, source-backed import/sync/checks and optional exports | High when editability and architecture maintenance matter | [Original editable diagram](./toy-request.drawio) |
| Text-to-Lottie | Lottie/Bodymovin JSON scenes, optional controls, official Skottie preview | High for compact motion assets, not a complete numerical explorer | [Upstream animated GIF](https://github.com/diffusionstudio/lottie/blob/main/assets/demo-1.gif) |
| PM Visuals | Diagram/chart/card plugin bundle, including Mermaid sequence diagrams | High for sequence, flow, architecture and comparison views | [Original hit/miss sequence preview](./skill-study.html#pm), [upstream playground](https://mohitagw15856.github.io/pm-claude-skills/skill/sequence-diagram.html) |
| 8-bit Orbit video template | Three-scene retro Hyperframes HTML composition; upstream MP4 showcase | Conditional: optional recaps, not dense explanation pacing | [Original scrubbed storyboard](./skill-study.html#orbit), [upstream MP4](https://repo-assets.open-design.ai/resources/videos/skills/8-bit-orbit-video-template/default-showcase.mp4) |
| Ad creative | Campaign concepts, hooks, copy variations, visual briefs/review workflows | Low for teaching; useful for promoting a finished lesson | [Original non-quantitative invitation](./skill-study.html#ad) |

Ratings are design judgments for this learning project, not measured quality scores.

## 1. Anthropic algorithmic-art

[Upstream skill](https://github.com/anthropics/skills/blob/1780c5e5a552fd4d1c9d6a7b0cab26b0c2bef064/skills/algorithmic-art/SKILL.md) / [supplied listing](https://claudecowork.im/resources/algorithmic-art).

**Actual workflow:** define an algorithmic aesthetic, then implement original p5.js art with seeded randomness and meaningful parameter controls. Its skill text prescribes a specific bundled viewer and branding; it is not a generic promise to adapt to every visual system.

**Useful example request:** “Create an original seeded vector-field explorer with visible direction vectors, adjustable twist, reset and reproducible seed. State the actual field equation.”

**Demo:** our native-SVG field uses 24 seeded starting positions and a stated deterministic equation. It demonstrates the idea but does not follow or execute the skill's p5.js template.

**Important mismatch with scientific teaching:** the skill emphasizes aesthetic interpretation and subtle conceptual references. Our explanations need explicit definitions, equations and provenance instead. Never label artistic particles “attention” unless their movement actually encodes computed attention values. Good for a mathematical-art sidebar; insufficient on its own for H-Net or PagedAttention.

## 2. Baoyu article illustrator

[Upstream skill](https://github.com/JimLiu/baoyu-skills/blob/ca703c2d7c2c4399a1dc0cf82224f8551e05a96d/skills/baoyu-article-illustrator/SKILL.md) / [supplied listing](https://claudecowork.im/resources/baoyu-article-illustrator-3).

**Actual workflow:** analyze the article, find places needing a visual, confirm settings, save an outline and per-image prompts, generate raster images, insert relative image links.

**Best discovery for our repetition problem:** it separates **Type x Style x Palette**. A flowchart and a comparison are different information structures; watercolor and neon are render treatments. Changing the latter does not fix a wrong structure.

**Useful example request:** “Analyze my verified PagedAttention article. Propose a logical-to-physical block illustration, an aligned shared-prefix comparison and a request timeline. Use a different information structure when the explanation needs it; confirm before image generation.”

**Demo:** change the article passage to see the recommended visual type and concrete brief. This is a planning demonstration, **not an image produced by Baoyu**.

**Requirements/limits:** the inspected skill requires initial preference setup, confirmation and an image backend; it explicitly rejects substituting SVG/HTML for its final raster images. Generating actual illustrations may consume image-service credits. Images are not live simulations, and technical labels/data still require verification.

**Listing correction:** the actual skill is `baoyu-article-illustrator`, not the listing slug `baoyu-article-illustrator-3`. Do not blindly copy the directory's generated install command.

## 3. ckm:banner-design / upstream banner-design

[Upstream skill](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill/blob/e59ff376a41f7ca47b7541ad5c116495cbade3ee/.claude/skills/banner-design/SKILL.md) / [supplied listing](https://claudecowork.im/resources/ckmbanner-design).

**Actual workflow:** gather purpose, dimensions, content and brand constraints; choose art directions; create HTML/CSS banners; optionally generate imagery; capture and check exports when tooling exists.

**Useful example request:** “Create editorial and blueprint chapter-openers for a lesson called ‘Follow one token’. Keep all headline text editable. No invented performance claims.”

**Demo:** switch between two compositions of the same truthful lesson invitation.

**Limits:** visual hierarchy and safe zones are useful, but a banner does not explain an algorithm. This preview is responsive HTML, not a verified exact-size social-platform export. Print production and current platform ad policies need separate checks; we did not validate every rule asserted in the skill.

**Listing correction:** upstream frontmatter says `name: banner-design`; it is under `.claude/skills/banner-design`. The listing's `ckmbanner-design` identifier and sibling-skill dependency description do not match the inspected self-contained upstream recipe.

## 4. Architecture Diagram Creator

[Upstream skill](https://github.com/mhattingpete/claude-skills-marketplace/blob/b5b34bcf4c920bb72cee1c391b54a33cb5353c12/visual-documentation-plugin/skills/architecture-diagram-creator/SKILL.md) / [supplied listing](https://claudecowork.im/resources/architecture-diagram-creator).

**Actual workflow:** inspect project context, then create HTML sections for objectives, data flow, pipeline, layered architecture, features and deployment.

**Useful example request:** “From the verified source, show request admission, scheduling, cache lookup, worker execution and output streaming. Annotate input/output contracts; separate confirmed components from inferred ones.”

**Demo:** step through a much simpler invented Client -> Queue -> Worker -> Response system. Each stage exposes its packet contract. These controls are our additions.

**Limits:** the skill is a concise diagram/documentation recipe, not an automatic DAG-layout or numerical-simulation engine. It does not by itself guarantee no overlaps, source correctness, shape propagation or accessibility. Do not copy its sample layout into every explanation.

## 5. Draw.io skill

[Upstream skill](https://github.com/Agents365-ai/drawio-skill/blob/6550495129d9a42eff7e71434d15bfc9846b6202/skills/drawio-skill/SKILL.md) / [supplied listing](https://claudecowork.im/resources/drawio-skill).

**Actual workflow:** editable draw.io artifacts; current instructions route between XML authoring, source import, Diagram IR, sync, view generation, semantic checks, queries, story walkthroughs and export. It is substantially richer than the listing's truncated description.

**Useful example request:** “Create an editable system diagram from these verified relationships. Preserve stable IDs and manual layout on update. Supply `.drawio` source as well as an inspected export.”

**Demo:** [toy-request.drawio](./toy-request.drawio) is an original uncompressed four-node diagram. Open it in diagrams.net and move nodes; connectors reference stable node IDs. XML structure was checked, but native rendering/export and the upstream Python validator were not run.

**Requirements/limits:** core workflows use Python 3; native exports require a draw.io executable, and Graphviz is optional. Its frontmatter disables automatic model invocation in supporting clients. Treat it as an explicit editable-diagram tool, not a requirement to use draw.io for every small equation.

## 6. Text-to-Lottie

[Upstream skill](https://github.com/diffusionstudio/lottie/blob/3c72912fad543897f90045ed4d355813837927fc/skills/text-to-lottie/SKILL.md) / [README with actual examples](https://github.com/diffusionstudio/lottie/blob/3c72912fad543897f90045ed4d355813837927fc/README.md) / [supplied listing](https://claudecowork.im/resources/text-to-lottie).

**Actual workflow:** author or repair Lottie JSON in the official local player project, optionally expose controls, validate JSON and inspect pinned frames in **Skia Skottie**. Its declared output is a rendered scene, not merely syntactically valid JSON.

**Useful example request:** “Create a 90-frame, 30-fps path-trace animation showing a toy cache hit. Make the active path and background configurable. Verify frame 0, midpoint and the last frame in the official player. Do not imply measured latency.”

**Actual examples:** [demo 1](https://github.com/diffusionstudio/lottie/blob/3c72912fad543897f90045ed4d355813837927fc/assets/demo-1.gif), [demo 2](https://github.com/diffusionstudio/lottie/blob/3c72912fad543897f90045ed4d355813837927fc/assets/demo-2.gif). Upstream examples are linked, not copied or claimed as our outputs.

**Limits:** portable motion assets are useful, but live scientific computation belongs in host code. JSON validation is not rendering validation; renderer support, fonts and feature compatibility matter. The skill's verification contract specifies Skottie even though the README also shows downstream lottie-web use. We did not install its player or produce a verified Lottie scene.

## 7. PM Visuals

[Upstream plugin manifest](https://github.com/mohitagw15856/pm-claude-skills/blob/e0009a385c480fb0b5687e7412df67c7c64f7cee/plugins/pm-visuals/.claude-plugin/plugin.json) / [sequence skill](https://github.com/mohitagw15856/pm-claude-skills/blob/e0009a385c480fb0b5687e7412df67c7c64f7cee/plugins/pm-visuals/skills/sequence-diagram/SKILL.md) / [supplied listing](https://claudecowork.im/resources/pm-visuals).

**Actual package:** a plugin bundle, not a single `pm-visuals/SKILL.md`. Its manifest describes flowchart, architecture, sequence, journey, org chart, mind map, roadmap, ER, chart and card workflows. We inspected the manifest, tree and sequence skill, not every bundled recipe.

**Useful example request:** “Diagram a cache hit and miss as alternative message sequences. Declare the actual participants, differentiate requests/returns and include an error path when it is supported by the source.”

**Demo:** our simplified hit/miss sequence is rendered with original SVG. [The upstream sequence playground](https://mohitagw15856.github.io/pm-claude-skills/skill/sequence-diagram.html) offers its own browser workflow; the landing page was inspected, but prompt execution/export was not tested.

**Limits:** Mermaid expresses sequence order, not measured timing. An ordinary key/value cache sequence is not an exact prefix-cache execution trace. The directory's generic “copy SKILL.md into plugins” advice is not a faithful representation of the actual plugin bundle.

## 8. 8-bit Orbit video template

[Upstream skill](https://github.com/nexu-io/open-design/blob/59e4f2ae85de7e7318a5e6bdcf3a34584c4b7582/skills/8-bit-orbit-video-template/SKILL.md) / [upstream example page source](https://github.com/nexu-io/open-design/blob/59e4f2ae85de7e7318a5e6bdcf3a34584c4b7582/skills/8-bit-orbit-video-template/example.html) / [supplied listing](https://claudecowork.im/resources/8-bit-orbit-video-template).

**Actual workflow:** start from its bundled Hyperframes HTML template, retain three-scene structure and short holds unless pacing changes are requested, customize content/palette, preserve a deterministic timeline.

**Useful example request:** “Make an optional three-scene retro recap: input, queue, output. Keep the primary explanation unhurried and separately navigable. Include manual scrubbing and reduced-motion behavior.”

**Examples:** our original manual three-scene storyboard and the [actual upstream MP4 showcase](https://repo-assets.open-design.ai/resources/videos/skills/8-bit-orbit-video-template/default-showcase.mp4). The MP4 URL is supplied by the upstream skill; we did not render it, download it or inspect every video frame.

**Limits:** its default short scene holds are unsuitable for equations and detailed first-time learning. It is a specific aesthetic/template, so using it universally would repeat the same mistake as universal miniature buildings. Interactive preview controls do not make an exported video a numerical explorer.

## 9. Ad creative

[Upstream skill](https://github.com/coreyhaines31/marketingskills/blob/1f837447b20bb6f0e72d87b80ece1c221c362c7d/skills/ad-creative/SKILL.md) / [supplied listing](https://claudecowork.im/resources/ad-creative).

**Actual scope:** campaign strategy, headlines, copy variations, visual-format briefs, review and iteration informed by evidence. It is not simply an animation/image tool.

**Useful example request:** “Write three truthful invitations to a completed interactive inference lesson, using only its verified features. Do not invent speedups, learner outcomes, testimonials or conversion performance.”

**Example:** “Where does a token live? Trace a toy request and inspect the storage path.”

**Limits:** optimizing persuasion is different from optimizing understanding. No ad campaign was run and no effectiveness was measured. The inspected skill's scaled-production mode requires a grounded corpus of real brand/performance inputs; our one-line illustrative lesson invitation is not a claimed execution of that mode.

## How to combine them without creating another repetitive design

1. Start with verified technical material and the reader's unresolved question.
2. Use article-planning ideas to decide **where** and **why** a visual belongs.
3. Use architecture/PM diagrams for structure and message order.
4. Use tested live functions and controls for numerical behavior.
5. Add draw.io when an editable system-diagram deliverable matters.
6. Add Lottie for compact purposeful motion; keep controls/state in the host app.
7. Use a short video recap as an optional second path, not mandatory pacing.
8. Use banner/art treatments around the explanation, not instead of it.
9. Keep marketing copy and unmeasured performance promises out of scientific claims.

**Analogy:** article planning is the lesson editor; diagram tools are the whiteboard; Lottie is the reusable animated inset; banner design is the book cover; ad creative is the invitation. None replaces the underlying experiment or calculation. This analogy describes roles, not an exact software dependency chain.

## Provenance and limitations

The source links above pin the following inspected repository HEAD revisions:

| Repository | Revision |
| --- | --- |
| anthropics/skills | `1780c5e5a552fd4d1c9d6a7b0cab26b0c2bef064` |
| JimLiu/baoyu-skills | `ca703c2d7c2c4399a1dc0cf82224f8551e05a96d` |
| nextlevelbuilder/ui-ux-pro-max-skill | `e59ff376a41f7ca47b7541ad5c116495cbade3ee` |
| mhattingpete/claude-skills-marketplace | `b5b34bcf4c920bb72cee1c391b54a33cb5353c12` |
| Agents365-ai/drawio-skill | `6550495129d9a42eff7e71434d15bfc9846b6202` |
| diffusionstudio/lottie | `3c72912fad543897f90045ed4d355813837927fc` |
| mohitagw15856/pm-claude-skills | `e0009a385c480fb0b5687e7412df67c7c64f7cee` |
| nexu-io/open-design | `59e4f2ae85de7e7318a5e6bdcf3a34584c4b7582` |
| coreyhaines31/marketingskills | `1f837447b20bb6f0e72d87b80ece1c221c362c7d` |

Skill content was fetched through upstream `main` URLs; HEAD revisions were recorded in the same research interval, not through an atomic checkout. Pins provide a reproducible reference point; no byte-for-byte equality audit between the moving fetch and commit object was performed.

No third-party skills, scripts, artwork or model weights were installed or copied into the examples. No API image generation was run. License review for redistribution or commercial use remains a separate requirement; a directory listing or free skill does not make all downstream APIs, fonts, assets or runtimes free.

The original preview has no external runtime dependencies, autoplay or timed playback. SVGs have accessible names; controls are native form elements. Diagrams may scroll internally at narrow widths. External demos require internet and retain their upstream licensing.

### Validation

See [the focused browser test](./skill-study.test.cjs) for reproducibility. It checks deterministic fields and invalid seeds, article-brief changes, layout switching, request stepping/reset, both cache paths, storyboard boundaries, local navigation and XML graph structure.

**Result: 3 tests passed, zero failures**, using Node 24.20.0, Playwright and installed Microsoft Edge in headless mode. The page was also opened in the integrated browser. Desktop 1440px and mobile 390px checks found no page-level horizontal overflow or browser script errors. Full-page screenshots were captured as session verification evidence.

Run `node --test skill-study.test.cjs` from this folder with Playwright resolvable through Node and Microsoft Edge installed. For this run, missing Playwright was installed in an isolated session tools directory and exposed through `NODE_PATH`; it is not a runtime dependency of the page and no project dependency manifest was changed.

Existing lessons and the reusable revision-4 system prompt were not modified by this study. No upstream skill runtime, Lottie renderer, Hyperframes video render or draw.io native export is claimed as tested.
