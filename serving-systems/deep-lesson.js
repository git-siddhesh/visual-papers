(function () {
  "use strict";
  const D = globalThis.ServingDeep, q = id => document.getElementById(id);
  const escape = value => String(value).replace(/[&<>"']/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
  const f = number => number.toFixed(6);
  function attention() {
    const result = D.pagedAttention(+q("attention-count").value, +q("attention-query").value, +q("attention-layout").value);
    q("attention-count-value").textContent = result.rows.length;
    q("attention-result").innerHTML = `<h3>Logical reads → softmax → weighted sum</h3><div class="scroll"><table><thead><tr><th>t</th><th>Physical:offset</th><th>K</th><th>V</th><th>Score</th><th>Weight</th></tr></thead><tbody>${result.rows.map(row => `<tr><td>${row.t}</td><td>${row.physical}:${row.offset}</td><td>[${row.key.map(f).join(", ")}]</td><td>[${row.value.join(", ")}]</td><td>${f(row.score)}</td><td>${f(row.weight)}<div class="weight-bar" style="width:${row.weight * 100}%"></div></td></tr>`).join("")}</tbody></table></div><p class="equation">q = [${result.q.join(", ")}]<br>o = [${result.output.map(f).join(", ")}]</p><p>Softmax is normalized across <strong>all ${result.rows.length} visible positions</strong>, not separately within each page. Later toy rows are masked. Change the physical layout to test that the output stays the same.</p>`;
  }
  function treeSVG(tree) {
    let lane = 0, index = 0;
    const nodes = [], paths = [];
    function linesFor(node) {
      const lines = [];
      for (const token of node.tokens.length ? node.tokens : ["root"]) {
        if (lines.length && lines[lines.length - 1].length + token.length + 1 <= 11) lines[lines.length - 1] += ` ${token}`;
        else lines.push(token);
      }
      return lines;
    }
    function tallest(node) {
      return Math.max(32, linesFor(node).length * 15 + 14, ...node.children.map(tallest));
    }
    const maxHeight = tallest(tree), spacing = Math.max(90, maxHeight + 40);
    function visit(node, depth) {
      const current = { node, lines: linesFor(node), x: 65 + depth * 155, y: 0, id: index++ };
      nodes.push(current);
      const children = node.children.map(child => visit(child, depth + 1));
      current.y = children.length ? children.reduce((sum, child) => sum + child.y, 0) / children.length : 24 + maxHeight / 2 + lane++ * spacing;
      children.forEach(child => paths.push(`<path d="M${current.x + 55},${current.y}H${current.x + 82}V${child.y}H${child.x - 55}"/>`));
      return current;
    }
    visit(tree, 0);
    const width = Math.max(720, ...nodes.map(node => node.x + 70)), height = Math.max(120, 48 + maxHeight + (lane - 1) * spacing);
    const nodeMarkup = nodes.map(({ node, lines, x, y }) => {
      const boxHeight = Math.max(32, lines.length * 15 + 14);
      return `<g><rect x="${x - 55}" y="${y - boxHeight / 2}" width="110" height="${boxHeight}" rx="7"/><text text-anchor="middle" x="${x}" y="${y - (lines.length - 1) * 7.5 + 4}">${lines.map((line, i) => `<tspan x="${x}" dy="${i ? 15 : 0}">${escape(line)}</tspan>`).join("")}</text>${node.terminal ? `<circle cx="${x + 49}" cy="${y - boxHeight / 2 + 5}" r="4"/>` : ""}</g>`;
    }).join("");
    return `<div class="radix-tree"><svg class="radix-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Compressed token-label radix tree. Orange dots mark cached sequence ends.">${paths.join("")}${nodeMarkup}</svg></div>`;
  }
  function radix() {
    const target = q("radix-result");
    try {
      const sequences = ["radix-a", "radix-b", "radix-c"].map(id => D.parseTokens(q(id).value));
      const incoming = D.parseTokens(q("radix-request").value), size = +q("radix-page").value;
      const result = D.radix(sequences, incoming, size, q("radix-identity").checked);
      target.innerHTML = `<h3>Compressed tree after insertion</h3>${treeSVG(result.tree)}<p class="small">Orange dot = cached sequence endpoint. Edges may contain multiple labels; device KV is not duplicated by this tree drawing.</p><p class="world-readout">Raw token prefix: ${result.matched} · eligible reuse: ${result.reused} · positions to compute: ${result.computed}</p><p>${q("radix-identity").checked ? `Floor(${result.matched}/${size}) × ${size} = ${result.reused} eligible positions.` : "Token labels match, but identity is incompatible: reuse is zero."}</p><h4>Insertion split log</h4>${result.splits.length ? `<ol>${result.splits.map(split => `<li>[${escape(split.before.join(" "))}] splits into shared [${escape(split.shared.join(" "))}] and old suffix [${escape(split.oldSuffix.join(" "))}]; the new path continues from the shared node.</li>`).join("")}</ol>` : "<p>No edge split needed for these insertions.</p>"}<p class="equation">Read/recompute suffix: [${escape(incoming.slice(result.reused).join(" "))}]</p>`;
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      target.innerHTML = `<p class="error" role="alert">${escape(error.message)}</p>`;
    }
  }
  function owners() {
    const result = D.ownership(q("release-a").checked, q("release-b").checked);
    q("ownership-result").innerHTML = `<table><thead><tr><th>KV block</th><th>Remaining owners</th><th>Status</th></tr></thead><tbody>${result.refs.map(block => `<tr><td>${block.id}</td><td>${block.owners.join(", ") || "none"}</td><td>${block.owners.length ? "resident" : "freed once"}</td></tr>`).join("")}</tbody></table><p><strong>${result.resident} unique resident KV blocks.</strong> ${result.units.map(unit => `${unit.checkpoint}: ${unit.released ? "released" : "retained"}`).join(" · ")}. Releasing A alone cannot free block 7 while B still owns it.</p>`;
  }
  function compare() {
    const scenario = q("compare-case").value, hybrid = q("compare-hybrid").checked;
    const incoming = scenario === "edited" ? ["SYS", "X", "B", "Q"] : ["SYS", "A", "B", "Q"];
    const result = D.workload({ cached: ["SYS", "A", "B"], incoming, pageSize: +q("compare-page").value, hybrid, checkpoint: q("compare-checkpoint").checked, identityMatches: scenario !== "cold", outputTokens: +q("compare-output").value });
    q("compare-output-value").textContent = q("compare-output").value;
    q("comparison-result").innerHTML = `<h3>Work counts under declared toy policies</h3><p class="contract">Incoming [${incoming.join(" ")}] · compatible prefix ${result.matched}<br>Model: ${hybrid ? "hybrid attention/recurrent" : "dense attention-only"}</p><div class="scroll"><table><thead><tr><th>Scenario column</th><th>Reused prompt positions</th><th>Uncached prefill positions</th><th>Requested outputs</th></tr></thead><tbody>${result.rows.map(row => `<tr><th>${row.name}</th><td>${row.reused}</td><td>${row.prefill}</td><td>${row.outputTokens}</td></tr>`).join("")}</tbody></table></div><p>The output target is the same in every column. It is not automatically that many extra decode iterations: the first token may come from prefill logits. No elapsed time, memory transfer or engine-specific boundary/logit behavior is modeled here.</p><p><strong>${hybrid && !q("compare-checkpoint").checked ? "Without any complete compatible hybrid checkpoint, matching KV alone cannot resume this toy." : "A smaller prefill count is one factor, not a measured TTFT or throughput ranking."}</strong></p>`;
  }
  [["attention-count", attention], ["attention-query", attention], ["attention-layout", attention],
    ...["radix-a", "radix-b", "radix-c", "radix-request", "radix-page", "radix-identity"].map(id => [id, radix]),
    ["release-a", owners], ["release-b", owners],
    ...["compare-case", "compare-page", "compare-hybrid", "compare-checkpoint", "compare-output"].map(id => [id, compare])]
    .forEach(([id, update]) => q(id).addEventListener("input", update));
  q("attention-reset").onclick = () => { q("attention-count").value = "4"; q("attention-query").value = "0"; q("attention-layout").value = "0"; attention(); };
  q("radix-reset").onclick = () => { ["SYS A B C", "SYS A D", "SYS X Y", "SYS A B Q"].forEach((value, i) => { q(["radix-a", "radix-b", "radix-c", "radix-request"][i]).value = value; }); q("radix-page").value = "2"; q("radix-identity").checked = true; radix(); };
  attention(); radix(); owners(); compare();

  const scenes = {
    journey: { title: "Follow one request through an event trace", stages: [
      ["Prepare", "Receive text, tokenize it and retain request identity and sampling parameters.", "text + config → token_ids [T]"],
      ["Find reusable state", "Find resident compatible prefix state. A miss is ordinary work, not an error.", "token_ids + identity → references + suffix"],
      ["Run model work", "Schedule uncached positions, run layers, then sample. Runtime state and shared weights are separate.", "positions + W + KV/state → logits [Vocab]"],
      ["Return output", "Stream sampled tokens; feed tokens back for later decode and release active references on completion.", "logits + sampling params → token IDs → text"]
    ] },
    frameworks: { title: "One lifecycle, different internal organization", stages: [
      ["Ingress", "vLLM and SGLang are full runtimes; FlashStates inherits the frontend/runner path from a vLLM fork.", "request → prepared generation job"],
      ["Lookup", "A hash chain, radix index or complete recovery unit must still identify the same context.", "prefix identity → compatible cached work"],
      ["Run", "The scheduler chooses positions; the runner computes the model. Algorithm names do not specify a speed.", "slots + positions + weights → logits/state"],
      ["Recycle", "Active references are released; reusable state may remain. Shared dependencies require ownership accounting.", "finished requests → free or cached capacity"]
    ] },
    paging: { title: "From token position to the same numerical answer", stages: [
      ["Position", "With two tokens per page, position 2 belongs to logical page 1 at offset 0.", "t=2, B=2 → (logical=1, offset=0)"],
      ["Directory", "Look up physical block 2 from table [7,2]. Relocation changes this metadata, not token positions.", "block_table[1]=2 → physical slot (2,0)"],
      ["Attention", "Read the correct K/V rows. Normalize scores over all visible logical positions, across pages.", "q [1,2], K/V [T,2] → weights [T]"],
      ["Result", "Weighted values produce the head output. The live calculator above/below is the numerical truth.", "Σ a_t V_t → output [1,2]"]
    ] },
    radix: { title: "Inside a prefix-cache junction", stages: [
      ["Insert A", "Cache SYS A B C as one compressed path. Node values reference KV slots.", "[SYS A B C] → radix edge + KV refs"],
      ["Insert B", "SYS A D shares SYS A, so split the old edge into SYS A and B C; attach D.", "[SYS A] → {[B C], [D]}"],
      ["Insert C", "SYS X Y splits SYS A into SYS and A. The existing branches remain under A.", "[SYS] → {[A] → ..., [X Y]}"],
      ["Match", "SYS A B Q matches SYS A B. With page size 2, the toy can reuse SYS A and recomputes B Q.", "raw match 3 → aligned reuse 2 + suffix 2"]
    ] },
    hybrid: { title: "Inside a complete recovery unit", stages: [
      ["Identity", "A cached endpoint belongs to a precise processed prefix, model and configuration.", "identity + processed p=26"],
      ["Attention", "Every attention layer needs its required prefix KV references, including shared blocks.", "attention KV through p → owned references"],
      ["Recurrence", "Required recurrent/convolution/auxiliary buffers must describe the same endpoint. Newer is not interchangeable.", "h_26 + required auxiliary buffers"],
      ["Resume", "Validate every component. Recover at 26 only if complete; otherwise use an earlier valid point or recompute.", "complete unit at 26 + 6 new inputs → updated state"]
    ] },
    comparison: { title: "Make the comparison reproducible", stages: [
      ["Fix inputs", "Same model, hardware, precision, arrival trace, output target and compatible configurations.", "pinned versions + controlled workload"],
      ["Trace", "Separate queueing, lookup, restore, prefill, first output and later decoding.", "event timestamps + token counts"],
      ["Validate", "Check correctness and identical measurement scope. Record cold and warm runs separately.", "outputs + tolerances + repetitions"],
      ["Decide", "Choose by latency distributions, SLO throughput, memory and operations—not unsupported universal rankings.", "verified measurements → scoped decision"]
    ] }
  };
  function liveStages(name, fallback) {
    if (name === "paging") {
      const state = D.pagedAttention(+q("attention-count").value, +q("attention-query").value, +q("attention-layout").value);
      const last = state.rows[state.rows.length - 1];
      return [
        ["Position", `The last visible toy position is ${last.t}. With two slots per block it belongs to logical block ${last.logical}, offset ${last.offset}.`, `t=${last.t}, B=2 → (logical=${last.logical}, offset=${last.offset})`],
        ["Directory", `The current block table maps logical block ${last.logical} to physical block ${last.physical}. Relocation changes this metadata, not the token context.`, `table=[${state.table.join(",")}] → read physical ${last.physical}:${last.offset}`],
        ["Attention", `Use q=[${state.q.join(",")}]. Normalize the scores across all ${state.rows.length} visible positions. Hidden positions contribute no weight.`, `q [1,2], K/V [${state.rows.length},2] → weights [${state.rows.length}]`],
        ["Result", "This is the same output as the live attention arithmetic table. Moving physical pages must preserve it.", `o=[${state.output.map(f).join(", ")}]`]
      ];
    }
    if (name === "radix") {
      try {
        const sequences = ["radix-a", "radix-b", "radix-c"].map(id => D.parseTokens(q(id).value));
        const request = D.parseTokens(q("radix-request").value), size = +q("radix-page").value;
        const state = D.radix(sequences, request, size, q("radix-identity").checked);
        return [
          ["Insert A", `Cache [${sequences[0].join(" ")}]. Its token path references KV slots, not learned weights.`, `A: ${sequences[0].length} labels → first path`],
          ["Insert B", `Insert [${sequences[1].join(" ")}]. Shared initial labels keep one path; split an edge only at a divergence or new endpoint.`, `A + B → shared prefix structure`],
          ["Insert C", `Insert [${sequences[2].join(" ")}]. The current three insertions caused ${state.splits.length} compressed-edge splits.`, `3 cached sequences → ${state.splits.length} splits`],
          ["Match", `Request [${request.join(" ")}] has a raw prefix match of ${state.matched}. Identity and page size ${size} leave ${state.reused} eligible reused positions.`, `reuse=${state.reused} → compute suffix [${request.slice(state.reused).join(" ")}]`]
        ];
      } catch (error) {
        if (!(error instanceof RangeError)) throw error;
        return fallback.map(stage => [stage[0], `Input error: ${error.message}`, "Correct the radix input fields to resume this dry-run."]);
      }
    }
    return fallback;
  }
  const svgView = (label, height, content) => `<svg class="mechanism-svg" viewBox="0 0 900 ${height}" role="img" aria-label="${escape(label)}">${content}</svg>`;
  const stageGroup = (index, content) => `<g data-step="${index}">${content}</g>`;
  function drawScene(name, step) {
    if (name === "journey") {
      const actors = ["Client", "Frontend / cache", "Scheduler / runner", "Sampler / stream"];
      const exchanges = [[0, 1, "text + configuration"], [1, 2, "token IDs + cached references"],
        [2, 3, "positions run; logits ready"], [3, 0, "sampled token returned"]];
      return svgView("Request sequence: read events from top to bottom; spacing is not elapsed time", 350,
        actors.map((actor, i) => `<text x="${100 + i * 230}" y="32" text-anchor="middle">${actor}</text><path class="lifeline" d="M${100 + i * 230},48V310"/>`).join("") +
        exchanges.map(([from, to, label], i) => {
          const x1 = 100 + from * 230, x2 = 100 + to * 230, y = 90 + i * 65, direction = Math.sign(x2 - x1);
          return stageGroup(i, `<path class="signal" d="M${x1},${y}H${x2}m${-direction * 10},-6l${direction * 10},6l${-direction * 10},6"/><text x="${(x1 + x2) / 2}" y="${y - 12}" text-anchor="middle">${i + 1}. ${label}</text>`);
        }).join("") + '<text class="diagram-note" x="30" y="338">Decode repeats model work with the sampled token; cleanup follows completion.</text>');
    }
    if (name === "frameworks") {
      const rows = [
        ["vLLM", "API / tokenization", "Prefix-block keys", "Budget + kernels", "Block references"],
        ["SGLang", "API / LM program", "Radix-prefix index", "Budget + kernels", "Locks / eviction"],
        ["FlashStates", "Inherited vLLM path", "Complete recovery unit", "Restore + vLLM run", "State dependencies"]
      ];
      return `<table class="responsibility-matrix"><caption>Read down a column: the systems organize a shared responsibility differently.</caption><thead><tr><th>System</th>${["Ingress", "Lookup", "Run", "Recycle"].map((label, i) => `<th data-step="${i}">${label}</th>`).join("")}</tr></thead><tbody>${rows.map(row => `<tr><th>${row[0]}</th>${row.slice(1).map((cell, i) => `<td data-step="${i}">${cell}</td>`).join("")}</tr>`).join("")}</tbody></table><p class="diagram-note">Capabilities overlap. These are responsibilities, not an exclusive feature checklist or speed ranking.</p>`;
    }
    if (name === "paging") {
      const state = D.pagedAttention(+q("attention-count").value, +q("attention-query").value, +q("attention-layout").value);
      const blocks = [...state.table].sort((a, b) => a - b);
      return svgView("Live logical token tape, block directory, physical slots and weighted attention output", 390,
        '<text x="30" y="55">Logical order</text>' +
        stageGroup(0, state.rows.map(row => `<rect x="${230 + row.t * 130}" y="28" width="115" height="44" rx="4"/><text x="${287 + row.t * 130}" y="55" text-anchor="middle">t=${row.t}</text>`).join("")) +
        stageGroup(1, '<text x="30" y="127">Block directory</text>' + state.table.map((physical, logical) => {
          const x = 250 + logical * 300, destination = 250 + blocks.indexOf(physical) * 300;
          const route = `M${x + 80},140C${x + 80},${160 + logical * 35} ${destination + 80},${160 + logical * 35} ${destination + 80},225m-6,-8l6,8l6,-8`;
          return `<text x="${x + 80}" y="127" text-anchor="middle">${logical} → physical ${physical}</text>${logical ? `<path class="address-clearance" d="${route}"/>` : ""}<path class="address-link" d="${route}"/>`;
        }).join("")) +
        stageGroup(2, '<text x="30" y="254">Physical slots</text>' + blocks.map((physical, i) => {
          const x = 250 + i * 300;
          return `<text x="${x + 80}" y="305" text-anchor="middle">Block ${physical}</text>` + [0, 1].map(offset => {
            const row = state.rows.find(item => item.physical === physical && item.offset === offset);
            return `<rect x="${x + offset * 84}" y="233" width="80" height="48" rx="4" class="${row ? "" : "masked-slot"}"/><text x="${x + offset * 84 + 40}" y="253" text-anchor="middle">${physical}:${offset}</text><text x="${x + offset * 84 + 40}" y="271" text-anchor="middle">${row ? `t=${row.t}` : "masked"}</text>`;
          }).join("");
        }).join("")) +
        stageGroup(3, `<text x="30" y="345">One softmax over ${state.rows.length} visible positions → o = [${state.output.map(f).join(", ")}]</text>`) +
        '<text class="diagram-note" x="30" y="372">Arrows map blocks, not token order. Change the physical layout below: the answer stays fixed.</text>');
    }
    if (name === "radix") {
      try {
        const sequences = ["radix-a", "radix-b", "radix-c"].map(id => D.parseTokens(q(id).value));
        const request = D.parseTokens(q("radix-request").value);
        const state = D.radix(sequences.slice(0, Math.min(step + 1, 3)), request, +q("radix-page").value, q("radix-identity").checked);
        return `<div data-step="${step}"><p class="tree-step">${step < 3 ? `After inserting ${["A", "A + B", "A + B + C"][step]}` : `Match request [${escape(request.join(" "))}]`}</p>${treeSVG(state.tree)}<p class="diagram-note">${step < 3 ? "Advance to see the compressed edges split; edit the cached sequences below to change this actual tree." : `Raw match ${state.matched}; eligible reuse ${state.reused}; compute ${state.computed}. Orange dots mark cached endpoints, not extra KV copies.`}</p></div>`;
      } catch (error) {
        if (!(error instanceof RangeError)) throw error;
        return `<p class="error" role="alert">${escape(error.message)}</p>`;
      }
    }
    if (name === "hybrid") {
      const x = p => 220 + p * 19;
      return svgView("Hybrid recovery: KV and recurrent plus auxiliary state must align at processed endpoint 26", 330,
        stageGroup(0, '<text x="30" y="35">Same prefix identity + model/configuration</text>') +
        `<path class="endpoint-guide" d="M${x(26)},65V270"/><text x="${x(26)}" y="65" text-anchor="middle">p=26</text><text x="${x(32)}" y="65" text-anchor="middle">32</text>` +
        stageGroup(1, `<text x="30" y="125">Attention KV</text><path class="state-history" d="M220,120H${x(26)}"/><circle cx="${x(26)}" cy="120" r="7"/>`) +
        stageGroup(2, `<text x="30" y="195">Recurrent + auxiliary</text><path class="recurrent-updates" d="M220,190H${x(26)}"/><circle cx="${x(26)}" cy="190" r="7"/><text x="220" y="220">running updates; checkpoint saved at p=26</text>`) +
        stageGroup(3, `<path class="new-work" d="M${x(26)},260H${x(32)}"/><text x="${x(29)}" y="292" text-anchor="middle">6 new inputs</text>`) +
        '<text class="diagram-note" x="30" y="320">Illustrative endpoint, not a live checkpoint. KV alone cannot certify a valid hybrid resume.</text>');
    }
    return `<div class="benchmark-protocol">
      <div data-step="0"><h4>1 · Hold inputs fixed</h4><p>Model / precision / hardware / software revisions / arrival pattern / prompt and output lengths</p></div>
      <div data-step="1"><h4>2 · Record event boundaries</h4><ol class="measurement-trace"><li>Arrival</li><li>Queue</li><li>Lookup / restore</li><li>Prefill</li><li>First output</li><li>Decode</li></ol><p>TTFT: arrival → first output. Sequence order only; widths are not durations.</p></div>
      <div data-step="2"><h4>3 · Reject invalid comparisons</h4><ul><li>Check outputs and tolerances</li><li>Separate warm and cold runs</li><li>Repeat under the same load</li></ul></div>
      <div data-step="3"><h4>4 · Report a scoped result</h4><dl><dt>Latency</dt><dd>TTFT and inter-token distributions</dd><dt>Capacity</dt><dd>Throughput under a stated SLO</dd><dt>Cost</dt><dd>Memory, transfers and operations</dd></dl><p>No benchmark was executed by this walkthrough.</p></div>
    </div>`;
  }
  const grammars = { journey: "sequence-trace", frameworks: "responsibility-matrix", paging: "address-map", radix: "prefix-tree", hybrid: "endpoint-alignment", comparison: "measurement-protocol" };
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  document.querySelectorAll("[data-scene]").forEach(element => {
    const data = scenes[element.dataset.scene];
    let step = 0, playing = false, timer = null, visible = false;
    element.dataset.grammar = grammars[element.dataset.scene];
    element.innerHTML = `<div class="world-heading"><h3>${data.title}</h3><div class="world-actions"><button data-world="previous" aria-label="Previous step in ${escape(data.title)}">Previous</button><button data-world="next" aria-label="Next step in ${escape(data.title)}">Next</button><button data-world="play" aria-pressed="false">Play steps</button></div></div><ol class="mechanism-steps" aria-label="Walkthrough steps">${data.stages.map((stage, i) => `<li data-step="${i}">${escape(stage[0])}</li>`).join("")}</ol><p class="scroll-hint">On a narrow screen, swipe the diagram sideways, or focus it and use the arrow keys.</p><div class="world-scroll mechanism-view" tabindex="0" role="region" aria-label="${escape(data.title)}; horizontally scrollable when needed"></div><div class="world-caption" aria-live="polite"><p class="world-description"></p><p class="contract"></p></div><p class="world-note">Use Previous/Next to inspect the mechanism. Play advances the explanation, not a measured runtime trace. Paging and radix views use the live controls below.</p>`;
    const play = element.querySelector('[data-world="play"]');
    function update() {
      const stages = liveStages(element.dataset.scene, data.stages);
      element.querySelector(".mechanism-view").innerHTML = drawScene(element.dataset.scene, step);
      element.querySelectorAll("[data-step]").forEach(item => item.classList.toggle("active", +item.dataset.step === step));
      element.querySelectorAll(".mechanism-steps li").forEach(item => {
        if (+item.dataset.step === step) item.setAttribute("aria-current", "step");
        else item.removeAttribute("aria-current");
      });
      element.querySelector(".world-description").textContent = `${step + 1}/4 · ${stages[step][1]}`;
      element.querySelector(".contract").textContent = stages[step][2];
    }
    function synchronizeTimer() {
      if (timer !== null) { clearInterval(timer); timer = null; }
      if (playing && visible && !reduced.matches && !document.body.classList.contains("paused")) timer = setInterval(() => { step = (step + 1) % data.stages.length; update(); }, 2600);
    }
    element.querySelector('[data-world="previous"]').onclick = () => { step = (step + 3) % 4; update(); };
    element.querySelector('[data-world="next"]').onclick = () => { step = (step + 1) % 4; update(); };
    play.onclick = () => { playing = !playing; play.setAttribute("aria-pressed", String(playing)); play.textContent = playing ? "Stop steps" : "Play steps"; synchronizeTimer(); };
    new MutationObserver(synchronizeTimer).observe(document.body, { attributes: true, attributeFilter: ["class"] });
    new IntersectionObserver(entries => { visible = entries[0].isIntersecting; synchronizeTimer(); }).observe(element);
    reduced.addEventListener("change", synchronizeTimer);
    const liveInputs = element.dataset.scene === "paging" ? ["attention-count", "attention-query", "attention-layout"] : element.dataset.scene === "radix" ? ["radix-a", "radix-b", "radix-c", "radix-request", "radix-page", "radix-identity"] : [];
    liveInputs.forEach(id => q(id).addEventListener("input", update));
    if (element.dataset.scene === "paging") q("attention-reset").addEventListener("click", update);
    if (element.dataset.scene === "radix") q("radix-reset").addEventListener("click", update);
    update();
  });
})();
