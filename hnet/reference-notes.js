(function () {
"use strict";
const $ = id => document.getElementById(id);
const fmt = number => Number(number.toFixed(6)).toString();
const states = (names, descriptions, values = []) => names.map((name, i) => ({ name, description: descriptions[i], value: values[i] || "" }));
  function basicsTrace() {
    return HNetBasics.reader($("basics-scenario").value, $("basics-ribbon").querySelectorAll(".byte.read").length - 1, Number($("basics-score").value));
  }
  function fullTrace() {
    if ($("full-traceError").textContent) return null;
    const probabilities = $("full-scores").value.trim().split(/[\s,]+/).map(Number);
    const values = $("full-values").value.trim().split(/[\s,]+/).map(Number);
    return HNetCore.reconstruct(probabilities, values, $("full-convention").value, $("full-clamp").checked);
  }
  function readerStates() {
    const trace = basicsTrace(), row = trace.row;
    return states(["Read", "Select", "Deep update", "Return"], [
      row ? `Byte ID ${trace.byte} is read at prefix "${trace.prefix}". The outer encoder has processed ${trace.prefix.length} byte positions.` : "No bytes read. Use the byte button below. Unread bytes are not sent to any stage.",
      row ? `The manually prepared score is ${row.p}. ${row.boundary ? "Gather the current contextual vector." : "Do not gather this position."} It is not a fixed dictionary token.` : "The first position will be selected; other positions use the released code's strict p > 0.5 rule.",
      row ? (row.boundary ? `This position updates the main path, using invented output ${row.value}.` : `The main network waits. The current byte is still processed by the outer encoder and decoder.`) : "The main path runs only when a selected contextual vector arrives.",
      row ? `Current scalar coarse value is ${fmt(row.ema)}. Add current fine detail and run the real decoder/head; those trained operations are not simulated by the reader.` : "Smoothing and repetition return to the original positions. Fine detail makes this more than a repeated prediction."
    ], [row ? `ID ${trace.byte}` : "unread", row ? `p=${row.p}` : "no score", `${trace.updates} updates`, row ? fmt(row.ema) : "no state"]);
  }
  const definitions = [
    { section: "basics-why", title: "Two roads, not skipped input", nodes: () => states(
      ["Every byte", "Select vectors", "Short deep path", "Every prediction"],
      ["The outer path still processes c, a, t and !. Four ASCII bytes make four original-resolution positions.",
        "In this manually prepared example, select positions 0 and 2. That choice is illustrative, not a trained word segmentation.",
        "The main network has two selected positions rather than four. This count alone is not a measured two-times latency improvement.",
        "A fine-detail path and causal decoder preserve next-byte prediction at each original position. Fewer inner positions do not mean fewer output positions."],
      ["4 bytes", "[0,2]", "2 positions", "4 positions"]) },
    { section: "basics-dictionary", title: "Open the architecture vocabulary", nodes: () => {
      const cards = [...$("basics-dictionary").querySelectorAll(".grid > article")];
      const names = ["Embedding", "Encoder", "Router + gather", "Main network", "Dechunker", "Decoder + head"];
      const values = ["learned table", "learned layers", "scores + gather", "learned layers", "smooth + repeat", "learned layers"];
      return cards.map((card, i) => ({ name: names[i], description: [...card.querySelectorAll("p")].map(p => p.textContent).join(" "), value: values[i] }));
    } },
    { section: "basics-reader", title: "Watch the same byte reach each path", nodes: readerStates, control: "reader" },
    { section: "basics-blend", title: "Open the smoothing workshop", control: "score", nodes: () => {
      const p = Number($("basics-score").value), result = HNetBasics.blend(p, 9);
      return states(["Previous", "New candidate", "Decision", "Latest coarse"], [
        "Hold the previous smoothed scalar 2. This workshop isolates a single coordinate, not a complete hidden vector.",
        "The hypothetical new main-network scalar is 10. It is consumed only if the current position is selected.",
        p > .5 ? `p = ${fmt(p)} is selected. Weights are ${fmt(p)} for new and ${fmt(1 - p)} for old.` : `p = ${fmt(p)} is not selected. No smoothing with the candidate occurs; hold the old value.`,
        result.selected ? `${fmt(p)} × 10 + ${fmt(1 - p)} × 2 = ${fmt(result.value)}. The conceptual toy omits the real kernel's coefficient clamp.` : "Result is 2. The expression 2 + 8p is not applied on this unselected branch."
      ], ["2", "10", p > .5 ? "keep" : "skip", fmt(result.value)]);
    } },
    { section: "basics-detail", title: "A fixed coarse vector can give changing scores", control: "detail", nodes: () => {
      const d = Number($("basics-detailValue").value), result = HNetBasics.prediction(d);
      return states(["Coarse", "Detail", "Add + identity", "Toy head"], [
        "The separate head toy holds coarse [2,1] fixed. This is not the scalar reader's current state.",
        `Projected detail is [0,${fmt(d)}]. Adjust it below or in the original article control.`,
        `The sum is [${result.joined.map(fmt).join(",")}]. An identity toy decoder leaves it unchanged. Actual H-Net uses a learned causal decoder.`,
        `Softmax gives A/B/C probabilities [${result.probabilities.map(p => fmt(p * 100) + "%").join(", ")}]. These are invented candidate IDs, not trained byte predictions.`
      ], ["[2,1]", `[0,${fmt(d)}]`, `[${result.joined.map(fmt)}]`, "3 scores"]);
    } },
    { section: "basics-nested", title: "Ride inward, then back outward", nodes: () => states(
      ["Outer", "First gather", "Deepest", "Inner return", "Outer return"],
      ["Start with six contextual positions e0 through e5.",
        "First router selects outer positions [0,2,4]. An inner encoder processes that three-position sequence.",
        "Second router selects two of the three inner outputs. The innermost network returns two vectors.",
        "Smooth and repeat two outputs to three positions. Add the three-position skip, then run the inner decoder.",
        "Smooth its three outputs and repeat to six positions. Add the six-position skip, run the outer decoder and score next bytes. Restored length is not lossless inversion."],
      ["6", "3", "2", "3", "6"]) },
    { section: "basics-learn", title: "Follow one fixed-selection learning step", control: "gradient", nodes: () => {
      const p = Number($("basics-score").value), target = Number($("basics-target").value), result = HNetBasics.blend(p, target);
      const proposed = result.selected ? p - .01 * result.derivative : null;
      return states(["Forward", "Toy error", "Derivative", "Proposed step"], [
        result.selected ? `Selected blend = 2 + 8p = ${fmt(result.value)}.` : "This position is unselected; the old value is held. There is no selected-position smoothing derivative here.",
        `Toy squared error against ${target} is ${fmt(result.loss)}. Real training uses next-byte cross-entropy plus ratio regularization.`,
        result.selected ? `Within the selected regime, 2 × (${fmt(result.value)} − ${target}) × 8 = ${fmt(result.derivative)}.` : "STE and ratio-loss paths are separate; this toy does not calculate them.",
        proposed !== null ? `p_new = ${fmt(proposed)}. ${proposed > .5 && proposed <= 1 ? "The original gradient-step control can apply it." : "Outside (0.5,1]; do not apply or silently clamp this fixed-selection step."}` : "Raise p above 0.5 to inspect a selected-position gradient. This is not training model weights."
      ], [fmt(result.value), fmt(result.loss), result.selected ? fmt(result.derivative) : "n/a", proposed === null ? "n/a" : fmt(proposed)]);
    } },
    { section: "basics-check", title: "Test the keep/skip mental model", nodes: () => states(
      ["Read", "Wait deeper", "Keep detail", "Predict"],
      ["An unselected byte still enters the encoder.",
        "Only its direct position in the deeper input stream is omitted.",
        "Current fine detail and the decoder's causal state can change.",
        "Next-byte scores do not have to repeat when coarse state is held. Open the original questions below for all explanations."],
      ["every byte", "selected only", "every byte", "256 scores"]), quiz: "skip" },
    { section: "full-idea", title: "From visible text to actual bytes", control: "bytes", nodes: () => {
      const text = $("full-byteText").value, bytes = new TextEncoder().encode(text), valid = bytes.length > 0 && bytes.length <= 64;
      return states(["Unicode text", "UTF-8", "Embedding", "Hierarchy"], [
        valid ? `"${text}" has ${[...text].length} code-point positions. That is not necessarily the grapheme count.` : $("full-byteError").textContent,
        valid ? `Actual byte IDs: [${[...bytes].join(", ")}]. This is encoding only, not routing.` : "The original inspector explicitly reports the invalid text; no byte sequence is displayed.",
        "Byte IDs index a learned embedding table. H-Net removes fixed subword segmentation, not integer input encoding.",
        "Learned contextual selection produces continuous inner vectors, not a new token vocabulary."
      ], [valid ? `${[...text].length} points` : "invalid", valid ? `${bytes.length} bytes` : "unavailable", "[256,D]", "contextual"]);
    } },
    { section: "full-architecture", title: "Visit each hierarchy resolution", control: "stages", nodes: () => {
      const two = $("full-stages").value === "2";
      return states(two ? ["Outer", "Stage 1", "Innermost", "Stage 1 return", "Outer return"] : ["Outer", "Innermost", "Outer return"],
        two ? ["E0 m4 handles every byte at width 1024.", "Gather to L1. E1 is T1m4 at width 1024; a second router selects L2.",
          "Append a shared learned 512-vector to width 1536, run T26, then slice the original 1024 coordinates.",
          "Dechunk1, add E1 skip and run D1 m4T1 at L1.",
          "Dechunk0, add E0 skip and run D0 m4 at L0. The output head scores 256 byte IDs. The full contract map remains below."]
          : ["E0 m4 handles every byte at width 1024.", "Gather L1, widen 1024 to 1536 with learned padding, run T22, slice back to 1024.", "Dechunk0, add E0 skip and run D0 m4. Return to byte-resolution scores. The exact contract map remains below."],
        two ? ["L0 · 1024", "L1 · 1024", "L2 · 1536", "L1 · 1024", "L0 · 1024"] : ["L0 · 1024", "L1 · 1536", "L0 · 1024"]);
    } },
    { section: "full-router", title: "Inspect the boundary at the angle you choose", control: "angle", nodes: () => {
      const degrees = Number($("full-angle").value), rad = degrees * Math.PI / 180;
      const result = HNetCore.route([1, 0], [Math.cos(rad), Math.sin(rad)], $("full-convention").value);
      return states(["Project", "Compare", "Score", "Gather?"], [
        "This two-dimensional example uses identity Wq/Wk. Arbitrary trained projections need not match the paper/code input-order swap.",
        `Angle ${degrees}° gives cosine ${fmt(result.cosine)} between the projected unit vectors.`,
        `p = (1 − ${fmt(result.cosine)}) / 2 = ${fmt(result.p)}. This confidence is not a proven calibrated semantic probability.`,
        `${$("full-convention").value === "code" ? "Code uses >" : "Paper uses ≥"} 0.5: ${result.boundary ? "selected" : "not selected"}. First-input forcing is separate from this neighbor-comparison toy.`
      ], ["Wq=Wk=I", `${degrees}°`, fmt(result.p), result.boundary ? "keep" : "skip"]);
    } },
    { section: "full-dryrun", title: "Unpack the editable trace", control: "trace", nodes: () => {
      const trace = fullTrace();
      if (!trace) return states(["Inputs", "Gather", "EMA", "Repeat"], [$("full-traceError").textContent, "Unavailable until inputs are valid.", "No plausible fallback value is shown.", "Correct the original input fields below."], ["invalid", "n/a", "n/a", "n/a"]);
      const row = trace.rows[Number($("full-position").value)];
      return states(["Inspect t", "Gather", "Selected EMA", "Causal repeat"], [
        `Position ${row.t} has p=${row.p}. ${row.boundary ? "Its output is consumed." : "Its candidate output is ignored by the coarse path."}`,
        `Selected indices are [${trace.selected.join(",")}]. Keep order; do not pool future input.`,
        row.boundary ? `Effective coefficient ${fmt(row.effective)} × ${row.value} + ${fmt(1 - row.effective)} × ${fmt(row.before)} = ${fmt(row.ema)}.` : `No selected update at t=${row.t}; hold ${fmt(row.ema)}.`,
        `At original position ${row.t}, repeat chunk ${row.chunk}: ${fmt(row.ema)}. The full table and editable input lists below are preserved.`
      ], [`t=${row.t}`, `${trace.retained} kept`, fmt(row.ema), fmt(row.ema)]);
    } },
    { section: "full-training", title: "Three distinct gradient routes", control: "ratio", nodes: () => {
      const trace = fullTrace();
      const ratio = trace ? HNetCore.ratioLoss(trace.rows.map(row => row.p), Number($("full-target").value), $("full-convention").value) : null;
      return states(["Smoothing", "STE gate", "Ratio loss"], [
        "For fixed selected positions, changing a selected score changes the EMA blend. This does not differentiate the changing gather indices.",
        "STE(c)=c+stopgradient(1−c). Forward gate is exactly 1; derivative with respect to confidence is 1. This is a surrogate, not an unbiased guarantee.",
        ratio ? `Current F=${fmt(ratio.F)}, G=${fmt(ratio.G)}, ratio loss=${fmt(ratio.loss)}. Fixed-mask derivative dL/dG=${fmt(ratio.dLdG)}. Target N does not force a stride.` : "Ratio example unavailable because the trace inputs are invalid. Correct them below."
      ], ["selected p", "forward = 1", ratio ? fmt(ratio.loss) : "unavailable"]);
    } },
    { section: "full-inference", title: "No roof can see an unread byte", control: "reader", nodes: readerStates },
    { section: "full-compute", title: "Shorten the inner sequence, not the caveats", control: "compute", nodes: () => {
      const length = Number($("full-length").value), r0 = Number($("full-ratio1").value), r1 = Number($("full-ratio2").value), stages = Number($("full-stages").value);
      const costs = HNetCore.costs(length, r0, r1, stages);
      return states(["Outer length", "Inner length", "Linear work", "Attention pairs"], [
        `${length} original bytes. Outer work, routing, width changes, masks, kernels and scheduling are excluded from this calculation.`,
        `With ${stages} stage(s), Linner ≈ ${fmt(costs.inner)}. Fractional positions describe an analytic expectation, not an actual packed trace.`,
        `Same-width position-wise inner work fraction ≈ ${fmt(costs.linearFraction)}. This is not an end-to-end speedup.`,
        `Same-width global attention interaction fraction ≈ ${fmt(costs.attentionFraction)}. This is not a measured latency, memory or throughput result.`
      ], [`${length}`, `≈${Number(costs.inner.toFixed(1))}`, `${fmt(costs.linearFraction * 100)}%`, `${fmt(costs.attentionFraction * 100)}%`]);
    } },
    { section: "full-evidence", title: "Compare the paper's numbers without changing their meaning", control: "evidence", nodes: host => {
      const scale = host.querySelector('[data-setting="scale"]').value, metric = host.querySelector('[data-setting="metric"]').value;
      const rows = [...$("full-evidence").querySelectorAll(".card table tbody tr")].filter(row => row.cells[0].textContent.startsWith(scale));
      const column = metric === "bpb" ? 3 : 4;
      return rows.map((row, i) => {
        const value = Number(row.cells[column].textContent), baseline = Number(rows[0].cells[column].textContent);
        return { name: i === 0 ? "Transformer" : `H-Net ${i} stage${i === 1 ? "" : "s"}`, value: fmt(value) + (metric === "bpb" ? " BPB" : "%"),
          description: `${scale} budget, historical paper-reported: ${row.cells[1].textContent}, ${row.cells[2].textContent} parameters. ${metric === "bpb" ? "Lower BPB is better." : "Higher seven-task average accuracy is better."} ${i ? `Absolute change from baseline: ${fmt(value - baseline)} ${metric === "bpb" ? "BPB" : "percentage points"}.` : "This is the tokenized baseline."} Training data/FLOP budgets are matched, not parameter counts. No local benchmark was run.${scale === "XL" && i === 2 && metric !== "bpb" ? " Printed values imply +2.7 points; the paper prose says 2.6." : ""}` };
      });
    } },
    { section: "full-questions", title: "Do not confuse positions with experts", nodes: () => states(
      ["H-Net", "MoE", "BLT", "Evidence"],
      ["Select contextual positions for deeper shared computation.",
        "Typically select experts for positions. A similar regularizer does not make H-Net an MoE.",
        "Entropy-based patching with an auxiliary predictor differs from H-Net's jointly trained contextual boundary scores.",
        "Mechanism comparison is not a new head-to-head benchmark. Keep the original questions, limitations and proposed real-checkpoint workflow below."],
      ["positions", "experts", "patching", "not a ranking"]), quiz: "experts" }
  ];

const notes = definitions.map(definition => {
  const details = document.createElement("details"), summary = document.createElement("summary"), list = document.createElement("ol");
  details.className = "retained-notes";
  const title = definition.section === "full-inference" ? "No prediction can see an unread byte" : definition.title;
  summary.textContent = "Additional worked notes: " + title;
  details.append(summary);
  if (definition.control === "evidence") {
    for (const [setting, choices] of [["scale", ["Large", "XL"]], ["metric", ["bpb", "accuracy"]]]) {
      const label = document.createElement("label"), select = document.createElement("select");
      label.textContent = setting === "scale" ? "Historical paper budget " : "Historical paper metric ";
      select.dataset.setting = setting;
      for (const choice of choices) { const option = document.createElement("option"); option.value = choice; option.textContent = choice; select.append(option); }
      label.append(select); details.append(label);
    }
  }
  details.append(list); $(definition.section).append(details);
  return { definition, details, list };
});
function refresh() {
  for (const { definition, details, list } of notes) {
    const items = definition.nodes(details).map(state => {
      const item = document.createElement("li"), strong = document.createElement("strong"), paragraph = document.createElement("p");
      strong.textContent = state.name + (state.value ? " · " + state.value : "");
      paragraph.textContent = state.description; item.append(strong, paragraph); return item;
    });
    list.replaceChildren(...items);
  }
}
for (const event of ["input", "change", "click"]) $("references").addEventListener(event, () => queueMicrotask(refresh));
refresh();
})();
