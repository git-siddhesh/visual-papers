(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const fmt = number => Number(number.toFixed(4)).toString();
  let position = -1, score = 0.8;
  const setText = (id, value) => { $(id).textContent = value; };
  function badge(text, className = "position") {
    const node = document.createElement("span");
    node.className = className; node.textContent = text; return node;
  }
  function encoding() {
    const text = $("encoding").value, bytes = [...new TextEncoder().encode(text)];
    setText("encoding-result", `${JSON.stringify(text)} → [${bytes.join(", ")}] → ${bytes.length} byte position${bytes.length === 1 ? "" : "s"}`);
  }
  function renderReader() {
    const text = $("story-sequence").value, state = HNetBasics.reader(text, position, score);
    setText("table-byte2", `2 / ${text[2]}`);
    $("story-strip").replaceChildren();
    [...text].forEach((character, i) => {
      const cell = document.createElement("div");
      cell.className = `reading-cell${i <= position ? " seen" : ""}${i === position ? " now" : ""}`;
      const strong = document.createElement("strong"), caption = document.createElement("small");
      strong.textContent = i <= position ? character : "?";
      caption.textContent = i <= position ? `position ${i} · ID ${character.charCodeAt(0)}` : `position ${i} · unread`;
      cell.append(strong, caption); $("story-strip").append(cell);
    });
    $("story-back").disabled = position === -1;
    $("story-next").disabled = position === 3;
    $("outer-lane").replaceChildren(...Array.from({ length: position + 1 }, (_, i) => badge(String(i))));
    $("deep-lane").replaceChildren(...state.selected.map(i => badge(String(i))));
    if (position === -1) {
      setText("story-state", "Nothing read yet. Outer positions: 0. Deep updates: 0.");
      setText("story-action", "Read c first. Its position is always selected so the deeper path has an initial state.");
    } else {
      setText("story-state", `Seen prefix “${state.prefix}”. Outer positions: ${position + 1}. Deep updates: ${state.updates}. Latest coarse value: ${fmt(state.row.ema)}.`);
      setText("story-action", state.row.boundary
        ? `Position ${position} is selected. Send its contextual vector deeper; the hypothetical main output is ${state.row.value}. ${position === 0 ? "Start from a smoothed value of 2." : `Blend it with the previous smoothed value ${fmt(state.row.before)} to get ${fmt(state.row.ema)}.`}`
        : `Position ${position} is not selected. No deeper update. Reuse coarse value ${fmt(state.row.ema)}; current fine detail and the decoder still run.`);
    }
  }
  function renderScore() {
    for (const id of ["story-score", "mix-score"]) $(id).value = String(score);
    for (const id of ["story-score-value", "mix-score-value"]) setText(id, score.toFixed(2));
    const selected = score > 0.5, blend = HNetBasics.blend(score, 9);
    setText("gate-result", `Position 2: ${score.toFixed(2)} ${selected ? "> 0.50 → KEEP" : "≤ 0.50 → DO NOT KEEP"}. Selected indices: [${selected ? "0, 2" : "0"}]. ${selected ? "2" : "1"} deep update${selected ? "s" : ""} for 4 outer positions in the full toy.`);
    $("selection-map").replaceChildren();
    [1, 0.2, score, 0.1].forEach((p, i) => {
      const kept = i === 0 || p > 0.5, cell = document.createElement("div"), small = document.createElement("small");
      cell.className = `selection-cell${kept ? " kept" : ""}`;
      cell.textContent = `position ${i}`; small.textContent = `${p.toFixed(2)} · ${kept ? "keep" : "skip"}`;
      cell.append(small); $("selection-map").append(cell);
    });
    setText("new-contribution", selected ? `${fmt(score)} × 10 = ${fmt(score * 10)}` : "not consumed");
    setText("old-contribution", selected ? `${fmt(1 - score)} × 2 = ${fmt((1 - score) * 2)}` : "reuse 2");
    setText("mix-value", fmt(blend.value));
    $("new-share").style.width = `${selected ? score * 100 : 0}%`;
    $("old-share").style.width = `${selected ? (1 - score) * 100 : 100}%`;
    $("new-share").parentElement.setAttribute("aria-label", selected ? `${fmt(score * 100)} percent new weight; ${fmt((1 - score) * 100)} percent old weight` : "No new weight; reuse old state");
    setText("mix-explanation", selected
      ? `Selected: ${fmt(score * 100)}% new weight plus ${fmt((1 - score) * 100)}% old weight gives ${fmt(blend.value)}. This result is repeated at position 3.`
      : "Not selected: ignore hypothetical new output 10. Reuse 2 at positions 2 and 3. There is no selected-position blend.");
    setText("table-selected", selected ? "yes" : "no");
    setText("table-coarse2", fmt(blend.value)); setText("table-coarse3", fmt(blend.value));
    renderReader();
  }
  function renderHead() {
    const detail = Number($("detail-coordinate").value), result = HNetBasics.prediction(detail);
    setText("detail-coordinate-value", fmt(detail));
    setText("detail-vector", `[0, ${fmt(detail)}]`);
    setText("joined-vector", `[${result.joined.map(fmt).join(", ")}]`);
    $("head-bars").replaceChildren();
    result.probabilities.forEach((probability, i) => {
      const row = document.createElement("div"), label = badge(["A", "B", "C"][i], ""), track = document.createElement("div"), fill = document.createElement("div"), value = document.createElement("output");
      row.className = "head-row"; track.className = "head-track"; fill.className = "head-fill";
      fill.style.width = `${probability * 100}%`; value.textContent = `${(probability * 100).toFixed(2)}%`;
      track.append(fill); row.append(label, track, value); $("head-bars").append(row);
    });
    setText("head-explanation", `Toy logits [${result.logits.map(fmt).join(", ")}]. Probabilities sum to ${fmt(result.probabilities.reduce((a, b) => a + b, 0))}. Coarse [2, 1] has not changed.`);
  }
  let processStep = 0;
  const vectorText = vector => `[${vector.map(fmt).join(", ")}]`;
  function processTable(caption, headings, rows) {
    const wrap = document.createElement("div"), table = document.createElement("table");
    wrap.className = "process-scroll"; wrap.tabIndex = 0;
    wrap.setAttribute("role", "region"); wrap.setAttribute("aria-label", caption);
    table.className = "process-table";
    const title = document.createElement("caption"), head = document.createElement("thead"), body = document.createElement("tbody"), tr = document.createElement("tr");
    title.textContent = caption;
    headings.forEach(heading => { const th = document.createElement("th"); th.scope = "col"; th.textContent = heading; tr.append(th); });
    head.append(tr);
    rows.forEach(values => {
      const row = document.createElement("tr");
      values.forEach((value, i) => { const cell = document.createElement(i ? "td" : "th"); if (!i) cell.scope = "row"; cell.textContent = String(value); row.append(cell); });
      body.append(row);
    });
    table.append(title, head, body); wrap.append(table); $("process-panel").append(wrap);
  }
  function processParagraph(text, heading = false) {
    const node = document.createElement(heading ? "h3" : "p"); node.textContent = text; $("process-panel").append(node);
  }
  function attentionTable(stage, label) {
    processParagraph(`${label}: Q=K=V are the gathered vectors, d=2. A[j,k]=softmax(q[j]·k[k]/√2), only k≤j. Output[j]=Σ A[j,k]v[k]. No output projection, attention residual, MLP, positional encoding or norms are evaluated in this stand-in.`);
    processTable(`${label}: exact supplied Q/K/V rows`, ["Selected index j", "Stage input position", "Q = K = V"], stage.gathered.map((value, j) => [j, stage.selected[j], vectorText(value)]));
    processTable(`${label}: causal attention matrix`, ["Query j", ...stage.gathered.map((_, k) => `Key ${k}`), "Weighted value output"], stage.attention.map((row, j) => [j, ...stage.gathered.map((_, k) => k > j ? "MASKED · no future access" : `${fmt(row.scores[k])} → weight ${fmt(row.weights[k])}`), vectorText(row.output)]));
  }
  function renderProcess() {
    const stages = Number($("process-stages").value), source = $("process-source").value, computed = source !== "supplied";
    $("process-vector").disabled = computed;
    const trace = computed
      ? HNetCore.byteFixture(source, { mode: $("process-convention").value, kernelClamp: $("process-clamp").checked, stages })
      : HNetCore.forwardFixture($("process-vector").value, $("process-convention").value, $("process-clamp").checked, stages);
    const length = trace.bytes.length;
    setText("process-summary", `${computed ? "Computed" : "Supplied"} [1,${length},2] encoder states → gather [1,${trace.selected.length},2]${trace.child ? ` → inner gather [1,${trace.child.selected.length},2] → inner return [1,${trace.selected.length},2]` : " → causal attention"} → restore [1,${length},2] → illustrative logits [1,${length},256]. Selected original indices: [${trace.selected.join(", ")}].`);
    document.querySelectorAll("[data-process-step]").forEach(button => button.setAttribute("aria-pressed", String(Number(button.dataset.processStep) === processStep)));
    $("process-back").disabled = processStep === 0; $("process-next").disabled = processStep === 7;
    $("process-panel").replaceChildren();
    const labels = ["Supplied encoder states", "Compute adjacent routing scores", "Gather actual vectors, not future spans", "Process the shorter sequence", "Smooth the returned main vectors", "Repeat causally; STE is forward one", "Add current detail, then decode", "256-way scores and shifted next-byte loss"];
    processParagraph(`${processStep + 1} / ${labels[processStep]}`, true);
    if (processStep === 0 && computed) {
      processParagraph("The toy path is byte ID → chosen embedding → causal recurrence h[t] = 0.5·h[t−1] + E[byte t]. It replaces the real embedding table and Mamba encoder, but unlike the supplied vectors every state here is computed from bytes. The encoder chapter shows how a skipped byte changes a later state.");
      processTable("Computed encoder states", ["t / byte / ID", "Embedding E", "Previous state", "Encoder output h[t]"], trace.rows.map((_, t) => [`${t} / ${JSON.stringify(trace.text[t])} / ${trace.bytes[t]}`, vectorText(trace.embeddings[t]), t ? vectorText(trace.encoder[t - 1]) : "[0, 0]", vectorText(trace.encoder[t])]));
    } else if (processStep === 0) {
      processParagraph("The real path before this seam is byte lookup → causal Mamba encoder → RMSNorm. It is not executed by this fixture. These four chosen unit vectors let us calculate every subsequent operation without claiming learned outputs.");
      processTable("Numerical calculation starts at this seam", ["Original t / byte ID", "Embedding", "Encoder output"], trace.encoder.map((value, t) => [`${t} / ${[99, 97, 116, 33][t]}`, `E[${[99, 97, 116, 33][t]}] · not evaluated`, `${vectorText(value)} · supplied`]));
    } else if (processStep === 1 && computed) {
      const project = (matrix, vector) => matrix.map(row => row.reduce((sum, value, d) => sum + value * vector[d], 0));
      processParagraph("Projections are Wq = [[1, 0.5],[0, 1]] and Wk = I. Release: cos(Wq·h[t−1], Wk·h[t]). Paper Eq. 4: cos(Wq·h[t], Wk·h[t−1]). Because Wq is not the identity, the two orderings can give different scores. The immediately previous incoming vector participates even when it was skipped.");
      processTable("Router: scores computed from projected encoder states", ["t", "Release: Wq·h[t−1] / Wk·h[t]", "Release p / b", "Paper p / b", "Convention used → decision"], trace.routerTable.map((row, t) => [t, t ? `${vectorText(project(trace.Wq, row.previous))} / ${vectorText(project(trace.Wk, row.current))}` : "sequence start · forced", `${fmt(row.release.p)} / ${row.release.boundary ? 1 : 0}`, `${fmt(row.paper.p)} / ${row.paper.boundary ? 1 : 0}`, `${$("process-convention").value === "paper" ? "paper" : "release"} → ${trace.rows[t].boundary ? "retain" : "skip"}`]));
    } else if (processStep === 1) {
      processParagraph("For nonfirst t: p[t]=(1−cos(encoder[t−1],encoder[t]))/2. Identity projections make both source orderings coincide. The immediately previous incoming vector participates even when it was not selected.");
      processTable("Router: scores are calculated, not manually set", ["t", "Previous / current", "Cosine", "p", "Boundary b"], trace.rows.map((row, t) => [t, `${t ? vectorText(trace.encoder[t - 1]) : "sequence start"} / ${vectorText(trace.encoder[t])}`, t ? fmt(1 - 2 * row.p) : "not compared", fmt(row.p), row.boundary ? "1 · retain" : "0 · skip"]));
    } else if (processStep === 2) {
      processParagraph("The default downsampler gathers each boundary-marked contextual vector unchanged. It neither averages byte IDs nor pools a completed future chunk. The original index is retained as ancestry, not as a dictionary token.");
      processTable("Compressed input packets", ["Main input j", "Original position t", "Gathered vector"], trace.gathered.map((value, j) => [j, trace.selected[j], vectorText(value)]));
    } else if (processStep === 3) {
      if (!trace.child) attentionTable(trace, "One-stage main stand-in");
      else {
        const inner = trace.child;
        processParagraph("Two-stage fixture: E¹[j]=input[j]+1.5·input[j−1], with a zero previous input at j=0. This is a declared causal stand-in, not Mamba. Router¹ uses the same cosine rule. Wres¹=0.25I; D¹=diag(1,2). All stage-1 indices refer to the gathered stage-0 stream.");
        processTable("Inward: stage-local routing and byte ancestry", ["Inner position j / original ancestor", "Inner E¹ output", "p¹ / b¹", "Deep selected index"], inner.rows.map((row, j) => [`${j} / original ${trace.selected[j]}`, vectorText(inner.encoder[j]), `${fmt(row.p)} / ${row.boundary ? 1 : 0}`, row.boundary ? inner.selected.indexOf(j) : "not selected"]));
        attentionTable(inner, "Deepest main stand-in");
        processTable("Outward: run inner dechunk, skip and decoder before returning", ["Inner position", "Latest deep index", "Smoothed / repeated", "Inner residual", "Joined", "D¹=diag(1,2): returned M⁰"], inner.rows.map((row, j) => [j, row.chunk, vectorText(row.coarse), vectorText(row.residual), vectorText(row.joined), vectorText(row.decoded)]));
        processParagraph("Important: the next outer smoothing step consumes the final column, not the deepest attention output. This executes both return paths; changing depth changes actual downstream numbers, not just a length label.");
      }
    } else if (processStep === 4) {
      processParagraph("For each retained index j: smoothed[j]=P[j]·mainOutput[j]+(1−P[j])·previousSmoothed. Initial state is [0,0]. Update only at retained positions; apply the same P to both coordinates.");
      processTable("Selected-position EMA, before expansion", ["Selected j / original t", "Raw p / effective P", "Returned main vector", "Previous smoothed", "New smoothed"], trace.selected.map((t, j) => [`${j} / ${t}`, `${fmt(trace.rows[t].p)} / ${fmt(trace.rows[t].effective)}`, vectorText(trace.mainOutputs[j]), vectorText(t ? trace.rows[t - 1].coarse : [0, 0]), vectorText(trace.rows[t].coarse)]));
    } else if (processStep === 5) {
      processParagraph("Expansion index j(t)=cumulative sum of boundaries through t, minus 1. Repeat that selected smoothed vector. Confidence c is p on retained positions and 1−p otherwise. Multiplying by STE(c)=c+stop_gradient(1−c) does not attenuate the forward vector: STE(c)=1.");
      processTable("Original-resolution packets", ["Original t", "Expansion index j(t)", "Raw decision confidence c", "STE forward factor", "Coarse vector after STE"], trace.rows.map((row, t) => [t, row.chunk, fmt(row.confidence), 1, vectorText(row.coarse)]));
    } else if (processStep === 6) {
      processParagraph("Every original position receives its own residual, even if its coarse vector repeats. Here Wres=0.25I and D⁰=I; the real release uses a learned projection and Mamba decoder followed by RMSNorm. The skip is added before decoding.");
      processTable("Original-resolution merge and decode", ["t", "Repeated coarse", "0.25 × encoder[t]", "Joined", "Identity decoder output"], trace.rows.map((row, t) => [t, vectorText(row.coarse), vectorText(row.residual), vectorText(row.joined), vectorText(row.decoded)]));
    } else if (computed) {
      processParagraph("Tied toy head: logit[id] = decoded · E[char] for the seven characters in the toy table; the other 249 rows are zero. The softmax still includes all 256 logits. These are synthetic scores, not a trained byte predictor.");
      const best = row => trace.headIds.reduce((winner, id) => row.logits[id] > row.logits[winner] ? id : winner, trace.headIds[0]);
      processTable("Shift targets by one byte; exclude the last row with no target", ["Input position / byte", "Largest synthetic logit: ID / char", "True next target", "Target probability"], trace.rows.map((row, t) => [`${t} / ${JSON.stringify(trace.text[t])}`, `${best(row)} / ${JSON.stringify(String.fromCharCode(best(row)))}`, t < length - 1 ? `${trace.targets[t]} / ${JSON.stringify(trace.text[t + 1])}` : "not supplied", t < length - 1 ? `${fmt(100 * row.distribution[trace.targets[t]])}%` : "excluded from loss"]));
      processParagraph(`Fixture loss (natural-log units): prediction ${fmt(trace.predictionLoss)}; stage 0 F=${fmt(trace.ratio.F)}, G=${fmt(trace.ratio.G)}, ratio term=${fmt(trace.ratio.loss)}${trace.child ? `; stage 1 F=${fmt(trace.child.ratio.F)}, G=${fmt(trace.child.ratio.G)}, ratio term=${fmt(trace.child.ratio.loss)}` : ""}. With N=2 per stage and α=0.03, total=${fmt(trace.totalLoss)}. Evaluation only; the learning chapter differentiates a separate one-stage case.`);
      const details = document.createElement("details"), summary = document.createElement("summary"), pre = document.createElement("pre");
      summary.textContent = "Inspect all 256 logits and probabilities at every position (unrounded)";
      pre.className = "full-head-values";
      pre.textContent = JSON.stringify(trace.rows.map((row, t) => ({ position: t, logits: row.logits, probabilities: row.distribution })), null, 2);
      details.append(summary, pre); $("process-panel").append(details);
    } else {
      processParagraph("Declared head weights: row 116=[1,0], row 114=[0,1], row 33=[−1,−1]; all other 253 rows=[0,0]. No bias. logits=Whead·decoded, softmax includes all 256 rows—not a three-way renormalization. These are synthetic scores, not useful language predictions.");
      processTable("Shift targets by one byte; exclude last row with no supplied target", ["Input position / byte", "Logits for IDs 116 / 114 / 33", "True next target", "Target probability"], trace.rows.map((row, t) => [`${t} / ${"cat!"[t]}`, vectorText([row.logits[116], row.logits[114], row.logits[33]]), t < 3 ? `${trace.targets[t]} / ${"at!"[t]}` : "not supplied", t < 3 ? `${fmt(100 * row.distribution[trace.targets[t]])}%` : "excluded from loss"]));
      processParagraph(`Fixture loss (natural-log units): prediction ${fmt(trace.predictionLoss)}; stage 0 F=${fmt(trace.ratio.F)}, G=${fmt(trace.ratio.G)}, ratio term=${fmt(trace.ratio.loss)}${trace.child ? `; stage 1 F=${fmt(trace.child.ratio.F)}, G=${fmt(trace.child.ratio.G)}, ratio term=${fmt(trace.child.ratio.loss)}` : ""}. With N=2 per stage and α=0.03, total=${fmt(trace.totalLoss)}. Evaluation only: no backward pass or optimizer.`);
      const details = document.createElement("details"), summary = document.createElement("summary"), pre = document.createElement("pre");
      summary.textContent = "Inspect all 256 logits and probabilities at every position (unrounded)";
      pre.className = "full-head-values";
      pre.textContent = JSON.stringify(trace.rows.map((row, t) => ({ position: t, logits: row.logits, probabilities: row.distribution })), null, 2);
      details.append(summary, pre); $("process-panel").append(details);
    }
  }
  function resetProcess() {
    processStep = 0; $("process-vector").value = "selected"; $("process-convention").value = "code"; $("process-source").value = "supplied";
    $("process-clamp").checked = false; $("process-stages").value = "1"; renderProcess();
  }
  for (const id of ["process-vector", "process-convention", "process-clamp", "process-stages", "process-source"]) $(id).addEventListener("change", renderProcess);

  const fmt6 = number => Number(number.toFixed(6)).toString();
  function renderEncoder() {
    const text = $("encoder-text").value, toy = HNetCore.toyEncoder(text), select = $("encoder-position");
    if (select.options.length !== text.length) {
      select.replaceChildren(...[...text].map((_, t) => { const option = document.createElement("option"); option.value = String(t); option.textContent = String(t); return option; }));
    }
    const position = Math.min(Number(select.value || 0), text.length - 1); select.value = String(position);
    const trace = HNetCore.byteFixture(text), retained = trace.selected, retainedSet = new Set(retained);
    setText("encoder-summary", `Release convention keeps positions [${retained.join(", ")}]. The state at t=${position} is the sum of ${position + 1} byte contribution${position ? "s" : ""}, including ${[...Array(position + 1).keys()].filter(j => !retainedSet.has(j)).length} skipped byte${[...Array(position + 1).keys()].filter(j => !retainedSet.has(j)).length === 1 ? "" : "s"}.`);
    const panel = $("encoder-panel"); panel.replaceChildren();
    const table = (caption, headings, rows) => {
      const wrap = document.createElement("div"), tableNode = document.createElement("table"), title = document.createElement("caption"), head = document.createElement("thead"), body = document.createElement("tbody"), tr = document.createElement("tr");
      wrap.className = "process-scroll"; wrap.tabIndex = 0; wrap.setAttribute("role", "region"); wrap.setAttribute("aria-label", caption); tableNode.className = "process-table";
      title.textContent = caption; headings.forEach(heading => { const th = document.createElement("th"); th.scope = "col"; th.textContent = heading; tr.append(th); }); head.append(tr);
      rows.forEach(values => { const row = document.createElement("tr"); values.forEach((value, i) => { const cell = document.createElement(i ? "td" : "th"); if (!i) cell.scope = "row"; cell.textContent = String(value); row.append(cell); }); body.append(row); });
      tableNode.append(title, head, body); wrap.append(tableNode); return wrap;
    };
    panel.append(table("Embedding and causal recurrence", ["t / byte / ID", "E[byte]", "0.5 × previous state", "State h[t]"], toy.states.map((state, t) => [`${t} / ${JSON.stringify(text[t])} / ${toy.bytes[t]}`, vectorText(toy.embeddings[t]), t ? vectorText(toy.states[t - 1].map(value => 0.5 * value)) : "[0, 0]", vectorText(state)])));
    const skipped = toy.contributions[position].reduce((sum, vector, j) => retainedSet.has(j) ? sum : [sum[0] + vector[0], sum[1] + vector[1]], [0, 0]);
    panel.append(table(`Where h[${position}] came from`, ["Source byte j", "Decision at j", "Weight 0.5^(t−j)", "Contribution to h[t]"], [...toy.contributions[position].map((vector, j) => [`${j} / ${JSON.stringify(text[j])}`, retainedSet.has(j) ? "retained" : "skipped", fmt(0.5 ** (position - j)), vectorText(vector)]), ["Sum of all contributions", "", "", vectorText(toy.states[position])], ["Part from skipped bytes", "", "", vectorText(skipped)]]));
    const project = (matrix, vector) => matrix.map(row => row.reduce((sum, value, d) => sum + value * vector[d], 0));
    panel.append(table("Router scores from the same states (Wq = [[1,0.5],[0,1]], Wk = I)", ["t", "Release: Wq·h[t−1] / Wk·h[t]", "Release p / decision", "Paper p / decision"], trace.routerTable.map((row, t) => [t, t ? `${vectorText(project(trace.Wq, row.previous))} / ${vectorText(project(trace.Wk, row.current))}` : "sequence start · forced", `${fmt(row.release.p)} / ${row.release.boundary ? "retain" : "skip"}`, `${fmt(row.paper.p)} / ${row.paper.boundary ? "retain" : "skip"}`])));
    const cat = HNetCore.byteFixture("cat!"), cot = HNetCore.byteFixture("cot!");
    $("encoder-compare").replaceChildren(table("Change only byte 1: a → o", ["t", "cat! release p / decision", "cot! release p / decision", "State h[t], cat!", "State h[t], cot!"], cat.rows.map((row, t) => [t, `${fmt(row.p)} / ${row.boundary ? "retain" : "skip"}`, `${fmt(cot.rows[t].p)} / ${cot.rows[t].boundary ? "retain" : "skip"}`, vectorText(cat.encoder[t]), vectorText(cot.encoder[t])])));
  }
  function renderLearning() {
    const text = $("learning-text").value, phi = Number($("learning-phi").value), eta = Number($("learning-eta").value);
    setText("learning-phi-value", phi.toFixed(2)); setText("learning-eta-value", String(eta));
    const step = HNetCore.learningStep(text, { phi, eta });
    setText("learning-summary", `Loss ${fmt6(step.lossBefore)}. Gradient estimate ${fmt6(step.gradient)} = EMA path ${fmt6(step.emaPath)} + ratio path ${fmt6(step.ratioPath)} + STE surrogate ${fmt6(step.steTotal)}. Surrogate step: φ ${fmt6(phi)} → ${fmt6(step.nextPhi)}.`);
    const panel = $("learning-panel"); panel.replaceChildren();
    const section = (caption, headings, rows) => {
      const wrap = document.createElement("div"), table = document.createElement("table"), title = document.createElement("caption"), head = document.createElement("thead"), body = document.createElement("tbody"), tr = document.createElement("tr");
      wrap.className = "process-scroll"; wrap.tabIndex = 0; wrap.setAttribute("role", "region"); wrap.setAttribute("aria-label", caption); table.className = "process-table";
      title.textContent = caption; headings.forEach(heading => { const th = document.createElement("th"); th.scope = "col"; th.textContent = heading; tr.append(th); }); head.append(tr);
      rows.forEach(values => { const row = document.createElement("tr"); values.forEach((value, i) => { const cell = document.createElement(i ? "td" : "th"); if (!i) cell.scope = "row"; cell.textContent = String(value); row.append(cell); }); body.append(row); });
      table.append(title, head, body); wrap.append(table); panel.append(wrap);
    };
    section("A. Every position, retained or skipped, receives the straight-through signal (the forward gate is always 1)", ["t / byte", "Decision", "p / confidence c", "∂L/∂gate (finite diff / calculus)", "2b−1", "∂p/∂φ", "Surrogate term"], step.steTerms.map(term => [`${term.t} / ${JSON.stringify(text[term.t])}`, term.boundary ? "retain" : "skip", `${fmt6(step.base.probabilities[term.t])} / ${fmt6(term.confidence)}`, `${fmt6(term.gateDerivative)} / ${fmt6(term.gateAnalytic)}`, term.confidenceSign, fmt6(term.probabilityDerivative), fmt6(term.contribution)]));
    section("B. Split the gradient estimate by path", ["Path", "Value", "Kind"], [
      ["EMA: selected scores P change returned vectors", fmt6(step.emaPath), "Ordinary derivative with the hard mask held fixed"],
      ["Ratio loss: α × ∂L_ratio/∂φ through G", fmt6(step.ratioPath), "Ordinary derivative; F stays fixed"],
      ["STE: Σ (2b−1) × ∂L/∂gate × ∂p/∂φ", fmt6(step.steTotal), "Surrogate estimate; forward gate is 1"],
      ["Total estimate used for the first step", fmt6(step.gradient), "EMA + ratio + STE"],
      ["Ordinary-only comparison", fmt6(step.ordinaryGradient), "What a fixed-mask forward derivative can see"]
    ]);
    section("C. What one step does", ["Step", "New φ", "Loss recomputed after the step", "Loss with the old hard mask", "Hard mask"], [
      ["Surrogate total", fmt6(step.nextPhi), fmt6(step.lossAfter), fmt6(step.lossAfterFixedMask), step.maskChanged ? `changed: [${step.maskAfter.map(Number).join(", ")}]` : "unchanged"],
      ["Ordinary-only comparison", fmt6(step.ordinaryNextPhi), "not recomputed", fmt6(step.lossAfterOrdinaryFixedMask), "assumed fixed"]
    ]);
    const notes = [];
    if (step.maskChanged) notes.push("The hard selection changed after this step. Fixed-mask calculus cannot predict that jump; this is why the page reports a recomputed loss.");
    if (step.lossAfterFixedMask > step.lossBefore) notes.push("The surrogate step raised the immediate fixed-mask loss. That is allowed: STE is a biased estimator, not an exact derivative of the forward calculation.");
    else if (eta > 0) notes.push("The surrogate step lowered this local loss. That agreement is a property of this toy and step size, not a proof about real training.");
    notes.forEach(note => processParagraphInto(panel, note));
  }
  function processParagraphInto(parent, text) {
    const node = document.createElement("p"); node.className = "small"; node.textContent = text; parent.append(node);
  }
  function renderMetrics() {
    const nll = Number($("metric-nll").value), bytes = Number($("metric-bytes").value), tokens = Number($("metric-tokens").value);
    try {
      if (!Number.isFinite(tokens) || tokens <= 0) throw new Error("Tokens must be a positive number.");
      const bpb = HNetCore.bitsPerByte(nll, bytes);
      setText("metric-result", `BPB = ${fmt6(nll)} ÷ (${fmt6(bytes)} × ln 2) = ${fmt6(bpb)}. Per byte: ${fmt6(nll / bytes)} nats. Per token: ${fmt6(nll / tokens)} nats (${fmt6(bytes / tokens)} bytes per token). The same total likelihood gives these different loss units.`);
    } catch (error) { setText("metric-result", error.message); }
  }
  function resetLearningLab() { $("learning-text").value = "cat!"; $("learning-phi").value = "0"; $("learning-eta").value = "10"; renderLearning(); }
  $("encoder-text").addEventListener("change", () => { $("encoder-position").replaceChildren(); renderEncoder(); });
  $("encoder-position").addEventListener("change", renderEncoder);
  for (const id of ["learning-text", "learning-phi", "learning-eta"]) $(id).addEventListener("input", renderLearning);
  $("learning-reset").addEventListener("click", resetLearningLab);
  for (const id of ["metric-nll", "metric-bytes", "metric-tokens"]) $(id).addEventListener("input", renderMetrics);
  document.querySelectorAll("[data-process-step]").forEach(button => button.addEventListener("click", () => { processStep = Number(button.dataset.processStep); renderProcess(); }));
  $("process-back").addEventListener("click", () => { if (processStep > 0) processStep--; renderProcess(); });
  $("process-next").addEventListener("click", () => { if (processStep < 7) processStep++; renderProcess(); });
  $("process-reset").addEventListener("click", resetProcess);
  function updateScore(value) { score = Number(value); renderScore(); }
  $("encoding").addEventListener("change", encoding);
  $("story-sequence").addEventListener("change", renderReader);
  $("story-back").addEventListener("click", () => { if (position >= 0) position--; renderReader(); });
  $("story-next").addEventListener("click", () => { if (position < 3) position++; renderReader(); });
  $("story-reset").addEventListener("click", () => { position = -1; renderReader(); });
  for (const id of ["story-score", "mix-score"]) $(id).addEventListener("input", event => updateScore(event.target.value));
  document.querySelectorAll("[data-score]").forEach(button => button.addEventListener("click", () => updateScore(button.dataset.score)));
  $("detail-coordinate").addEventListener("input", renderHead);
  document.querySelectorAll(".answer-choice").forEach(button => button.addEventListener("click", () => {
    setText("answer-feedback", button.dataset.correct === "true"
      ? "Exactly. The deeper network waits, but the outer path still processes a and predicts the next byte."
      : "Not quite. Only the deeper update waits. The encoder, fine-detail path and decoder still work at position 1.");
  }));
  $("reset-all").addEventListener("click", () => {
    position = -1; score = 0.8; $("story-sequence").value = "cat!"; $("encoding").value = "cat!";
    $("detail-coordinate").value = "0"; setText("answer-feedback", ""); $("encoder-text").value = "cat!"; $("encoder-position").replaceChildren(); $("metric-nll").value = "4.2"; $("metric-bytes").value = "8"; $("metric-tokens").value = "2";
    encoding(); renderScore(); renderHead(); resetProcess(); renderEncoder(); resetLearningLab(); renderMetrics();
  });
  function openAnchor() {
    const id = decodeURIComponent(location.hash.slice(1));
    if (!id) return;
    const target = document.getElementById(id);
    if (!target) return;
    let node = target.parentElement;
    while (node) { if (node.tagName === "DETAILS") node.open = true; node = node.parentElement; }
    requestAnimationFrame(() => target.scrollIntoView({ block: "start" }));
  }
  window.addEventListener("hashchange", openAnchor);
  encoding(); renderScore(); renderHead(); renderProcess(); renderEncoder(); renderLearning(); renderMetrics(); openAnchor();
})();
