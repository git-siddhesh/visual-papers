"use strict";
const M = globalThis.LearningModels;
const host = document.querySelector("#lesson");
let current = "foundations";
let schedule = M.initialSchedule();
const links = {
  vllm: "https://arxiv.org/abs/2309.06180",
  prefix: "https://docs.vllm.ai/en/latest/design/prefix_caching/",
  scheduler: "https://github.com/vllm-project/vllm/blob/4dd68d139757b84757d126b7ca279e12d39e91e5/vllm/v1/core/sched/scheduler.py",
  sglang: "https://arxiv.org/abs/2312.07104",
  radix: "https://github.com/sgl-project/sglang/blob/5792cf6e5e11aebc62d41cf19828f615a8fa7e0a/python/sglang/srt/mem_cache/radix_cache.py",
  flash: "https://github.com/FutureMLS-Lab/FlashStates/tree/e2ea9a7864b41081a0147a3968e73bd5c6875a7d"
};
const escapeText = (text) => String(text).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const metric = (value, label) => `<div class="metric"><b>${value}</b><span>${label}</span></div>`;
const range = (id, label, min, max, value) => `<label for="${id}">${label}<output class="value" id="${id}-value">${value}</output></label><input id="${id}" type="range" min="${min}" max="${max}" value="${value}">`;
const check = (id, label, checked) => `<label><input id="${id}" type="checkbox" ${checked ? "checked" : ""}>${label}</label>`;
const source = (key, text) => `<a href="${links[key]}" target="_blank" rel="noopener noreferrer">${text}</a>`;
const tokens = (values, reused) => `<div class="tokens">${values.map((v, i) =>
  `<span class="token ${i < reused ? "hit" : "miss"}">${escapeText(v)}<small> [${i}]</small></span>`).join("")}</div>`;
function svg(content, height = 260) {
  return `<div class="diagram"><svg viewBox="0 0 820 ${height}" role="img" aria-label="Labeled data-flow teaching diagram"><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#65e8f5"/></marker></defs>${content}</svg></div>`;
}
function node(x, y, w, title, detail, color = "#65e8f5") {
  return `<rect x="${x}" y="${y}" width="${w}" height="76" rx="10" class="node" style="stroke:${color}"/><text x="${x + 16}" y="${y + 28}" font-size="16">${escapeText(title)}</text><text x="${x + 16}" y="${y + 53}" class="minor">${escapeText(detail)}</text>`;
}
const edge = (path) => `<path d="${path}" class="edge" marker-end="url(#arrow)"/>`;
function heading(kicker, title, explanation) {
  return `<p class="eyebrow">${kicker}</p><h2>${title}</h2><p class="lead">${explanation}</p>`;
}
function bind(update) {
  host.querySelectorAll("input,select").forEach((input) => input.addEventListener("input", () => {
    const value = document.getElementById(`${input.id}-value`);
    if (value) value.textContent = input.value;
    update();
  }));
  document.querySelector("#reset")?.addEventListener("click", () => render(current));
  update();
}
function foundations() {
  host.innerHTML = heading("START WITH THE REQUEST", "Generate a token. Keep the memory. Repeat.",
    "An inference server runs trained weights; it does not retrain the model for each request. Most serving work is coordinating compute and the growing memory of many requests.") +
    `<div class="intro-grid"><div class="card"><h3>1 / Prefill</h3><p>Process the prompt, often in chunks. Build attention keys and values (KV) for its tokens.</p></div><div class="card"><h3>2 / Decode</h3><p>Process newly available token positions using earlier KV. With ordinary decoding, each sequence advances roughly one token per iteration.</p></div><div class="card"><h3>3 / Reuse</h3><p>A matching cached prefix can skip repeated prefix computation. A hybrid model needs its recurrent state as well.</p></div></div>
    ${svg(node(24,60,205,"Request","token_ids: [B, T]") + edge("M229 98H301") +
      node(307,60,205,"Scheduler + model","hidden: [B, T, D]") + edge("M512 98H584") +
      node(590,60,205,"Next-token scores","logits: [B, V]") +
      `<text x="35" y="185" class="minor">B: batch   T: processed positions   D: hidden width   V: vocabulary</text><text x="35" y="216" class="minor">Weights stay resident when possible. Per-request KV/state evolves.</text>`,245)}
    <div class="grid" style="margin-top:20px"><section class="card controls"><h3>KV memory calculator</h3>
      ${range("layers","Layers",1,80,32)}${range("heads","KV heads",1,32,8)}${range("context","Cached tokens",128,16384,4096)}
      <p class="small">Fixed head dimension 128; 2 bytes/element. Dense full attention only. GQA uses KV-head count, not query-head count.</p><button id="reset">Reset lesson</button></section>
      <div class="stack"><section class="card" id="memory"></section><section class="card"><h3>Dry-run: iteration-level batching</h3>
      <p>A, B and C arrive at iterations 0, 1 and 2. Two active slots; four token-positions per iteration. Prefill visits consume at most two positions; decode visits consume one. This simple policy is not either engine's actual scheduler.</p>
      <div class="actions"><button id="step">Step iteration</button><button id="restart">Restart trace</button></div><div id="schedule" aria-live="polite"></div>
      <p class="sources">${source("scheduler","Source: vLLM token-budget scheduler")}. Prefill/decode are useful conceptual phases, not necessarily distinct queues.</p></section></div></div>`;
  const update = () => {
    const bytes = M.kvBytes(+document.querySelector("#layers").value, +document.querySelector("#heads").value,128,2,+document.querySelector("#context").value);
    document.querySelector("#memory").innerHTML = `<h3>What grows with the context?</h3><div class="metrics">${metric((bytes/2**20).toFixed(1),"MiB of ideal KV for one sequence")}</div><div class="equation">KV bytes = 2 × layers × KV_heads × head_dim × bytes/element × cached_tokens</div><p>The 2 is for keys and values. This excludes weights, activations, padding, metadata, quantization scales and recurrent state. More cached tokens save recomputation but consume memory.</p><p class="contract">Schematic per-layer K,V: [B, H_kv, T, d_head]</p>`;
  };
  document.querySelector("#step").onclick = () => { schedule = M.stepSchedule(schedule); drawSchedule(); };
  document.querySelector("#restart").onclick = () => { schedule = M.initialSchedule(); drawSchedule(); };
  bind(update); drawSchedule();
}
function drawSchedule() {
  const rows = [...schedule.active.map((r) => [r,"Active"]), ...schedule.waiting.map((r) => [r,"Waiting"]), ...schedule.completed.map((r) => [r,"Finished"])];
  document.querySelector("#schedule").innerHTML = `<p><strong>Iterations completed: ${schedule.tick}</strong> / token budget used last step: ${schedule.used || 0}/4</p><div class="scroll"><table><thead><tr><th>Request</th><th>Status</th><th>Prompt processed</th><th>Output steps</th></tr></thead><tbody>${rows.map(([r,status]) => `<tr><td>${r.id}</td><td>${status}</td><td>${r.prefilled}/${r.prompt}</td><td>${r.generated}/${r.output}</td></tr>`).join("")}</tbody></table></div><p>${schedule.events.join(" · ")}</p>`;
  document.querySelector("#step").disabled = schedule.completed.length === 3;
}
function vllm() {
  host.innerHTML = heading("vLLM / MEMORY INDIRECTION","Logically continuous. Physically scattered.",
    "Paged KV storage avoids requiring one large contiguous allocation per sequence. A block table tells attention where each logical block lives. The model still sees the same sequence.") +
    `<div class="grid"><section class="card controls"><h3>Explore the block table</h3>${range("length","Cached tokens",1,32,10)}${range("block","Tokens per block",1,8,4)}${range("token","Inspect token index",0,9,9)}<button id="reset">Reset lesson</button><p class="small">Zero-based token indices. One sequence, a toy 64-block pool, no sharing or eviction in this panel.</p></section><div class="stack"><section class="card" id="paging"></section><section class="card"><h3>Beyond the original paper</h3><p>vLLM also supports automatic prefix caching: documented full blocks are indexed by a chain of parent-prefix and token hashes, with extra identity information. Reusing an unrelated or differently configured prefix is not safe.</p><p>Iteration-level scheduling admits and retires requests between model steps. Chunked prefill, decoding and speculative tokens can share a token-budget abstraction.</p><p class="sources">${source("vllm","Original PagedAttention paper")} / ${source("prefix","Automatic prefix caching")} / ${source("scheduler","Scheduler snapshot")}</p><p class="small">Current vLLM uses multiple attention backends; this diagram is not a literal kernel layout.</p></section></div></div>`;
  bind(() => {
    const p = M.paging(+document.querySelector("#length").value,+document.querySelector("#block").value);
    const input = document.querySelector("#token");
    const old = +input.value;
    input.max = p.tokens - 1;
    if (old >= p.tokens) input.value = p.tokens - 1;
    document.querySelector("#token-value").textContent = input.value;
    const a = M.address(p,+input.value);
    const rectangles = p.table.map((physical,i) => {
      const x = 25 + (i % 6) * 132, y = 30 + Math.floor(i/6)*105;
      const used = Math.min(p.blockSize,p.tokens-i*p.blockSize);
      return `<rect x="${x}" y="${y}" width="118" height="85" rx="8" fill="#152238" stroke="${i===a.logical ? "#c3a2ff" : "#65e8f5"}" stroke-width="${i===a.logical ? 3 : 1}"/><text x="${x+10}" y="${y+24}" font-size="14">logical ${i} → P${physical}</text><text x="${x+10}" y="${y+49}" class="minor">${used}/${p.blockSize} slots used</text><text x="${x+10}" y="${y+70}" class="minor">tokens ${i*p.blockSize}–${i*p.blockSize+used-1}</text>`;
    }).join("");
    document.querySelector("#paging").innerHTML = `<h3>Block table → physical pool</h3><div class="metrics">${metric(p.count,"allocated blocks")}${metric(p.waste,"unused tail slots")}</div><p class="contract">block_table: [${p.table.join(", ")}] / context_len: ${p.tokens}</p>${svg(rectangles,Math.ceil(p.count/6)*105+35)}<p class="legend">P = physical block ID. Thicker outline = inspected block. Physical IDs are deliberately noncontiguous.</p><div class="equation">blocks = ceil(${p.tokens} / ${p.blockSize}) = ${p.count}\naddress(${input.value}) = table[floor(${input.value}/${p.blockSize})], offset ${input.value} mod ${p.blockSize}\n= physical block ${a.physical}, offset ${a.offset}</div><ol class="steps"><li>Divide the zero-based token index by block size to get logical block ${a.logical}.</li><li>Look up table[${a.logical}] to find physical block ${a.physical}.</li><li>Read offset ${a.offset}; attention uses this indirection to gather KV.</li></ol><p class="contract">Toy cache: [physical_blocks, K_or_V=2, block_size, H_kv, d_head]. Layout is illustrative, not the backend ABI.</p><p class="small">${old >= p.tokens ? "The inspected index moved to the new last token because the context shrank." : "Try moving the token index across a block boundary."}</p>`;
  });
}
function sglang() {
  host.innerHTML = heading("SGLANG / PREFIX INDEX","Reuse the shared path. Compute the new branch.",
    "RadixAttention indexes cached token prefixes in a compressed tree. A new request walks its matching path, reuses eligible KV slots, and computes the remaining suffix. The tree is an index, not the KV tensor itself.") +
    `<div class="grid"><section class="card controls"><h3>Two token-ID sequences</h3><label for="cached">Previously cached request</label><input id="cached" type="text" value="SYS : U 1 Q 1" maxlength="160" spellcheck="false"><label for="incoming">New request</label><input id="incoming" type="text" value="SYS : U 2 Q 2" maxlength="160" spellcheck="false">${range("page","Page size",1,4,1)}<button id="reset">Reset lesson</button><p class="small">Space-separated labels stand for token IDs, not real word tokenization. Maximum 16 labels per sequence. Exact prefix identity is required.</p></section><div class="stack"><section class="card" id="radix" aria-live="polite"></section><section class="card"><h3>What the server protects</h3><p>An active request holds references to its reusable path. Eligible unlocked leaves can be evicted to release KV slots. Shared ancestors remain while another cached branch still needs them.</p><p>SGLang also has pooled/paged KV memory and scheduling. vLLM also reuses prefixes. Radix indexing and block-hash indexing are different ways to locate reusable computation, not proof that only one engine can reuse it.</p><p class="sources">${source("sglang","Original SGLang paper")} / ${source("radix","Radix cache source snapshot")}</p></section></div></div>`;
  bind(() => {
    const cached = document.querySelector("#cached").value.trim().split(/\s+/).filter(Boolean);
    const incoming = document.querySelector("#incoming").value.trim().split(/\s+/).filter(Boolean);
    const output = document.querySelector("#radix");
    if (!cached.length || !incoming.length || cached.length>16 || incoming.length>16) {
      output.innerHTML = `<p class="error" role="alert">Enter 1–16 space-separated token labels in each sequence.</p>`; return;
    }
    const page = +document.querySelector("#page").value;
    const p = M.prefix(cached,incoming,page);
    output.innerHTML = `<h3>Exact match → eligible reuse</h3><p>Cached sequence</p>${tokens(cached,p.reused)}<p>New sequence</p>${tokens(incoming,p.reused)}<p class="legend">Green = reused positions. Amber = positions not reused. Labels compare exactly, including case.</p><div class="metrics">${metric(p.common,"matching token labels")}${metric(p.reused,"reused after page alignment")}${metric(p.computed,"new-request positions to compute")}</div>${svg(node(28,85,200,"Shared radix path",`${p.common} token labels match`) + edge("M228 123H280V55H330") + edge("M228 123H280V195H330") + node(336,17,450,"Cached branch",`${cached.length-p.common} labels after the shared path`,"#c3a2ff") + node(336,157,450,"Incoming branch",`${incoming.length-p.common} labels after the shared path`,"#ffd18a"),260)}<p class="small">Tree branches split at the exact token divergence. Page alignment separately limits how much KV this configuration can reuse.</p><div class="equation">reused = floor(common_prefix / page_size) × page_size\n= floor(${p.common}/${page}) × ${page} = ${p.reused}\ncompute = incoming_length − reused = ${incoming.length} − ${p.reused} = ${p.computed}</div><ol class="steps"><li>Compare tokens from the beginning until the first mismatch or sequence end.</li><li>Round the matching length down to a whole page.</li><li>Map the eligible prefix to stored KV slots and process ${p.computed} remaining positions.</li></ol><p class="contract">Input: token_ids [T]. Output: reused_slot_ids [${p.reused}], uncached_token_ids [${p.computed}]. Tree nodes store token paths and slot references, not learned weights.</p>`;
  });
}
function flashstates() {
  host.innerHTML = heading("FLASHSTATES / HYBRID RECOVERY","KV alone is not enough for a hybrid model.",
    "A hybrid model combines attention with recurrent layers. To resume at position p, it needs attention KV through p AND the recurrent/auxiliary state for that same prefix endpoint. A later recurrent state generally cannot be rolled backward.") +
    `<div class="grid"><section class="card controls"><h3>Build the next turn</h3>${range("end","Previous processed endpoint",8,64,26)}${range("added","Additional prompt tokens",1,16,6)}${range("grid","Baseline checkpoint grid",2,16,8)}${range("match","Unchanged prefix length",0,26,26)}
      ${check("kv","Local attention KV intact",true)}${check("checkpoint","Local recurrent state intact",true)}${check("host","Complete exact-end state available in host tier",false)}
      <button id="reset">Reset lesson</button><p class="small">Invented baseline: complete checkpoints at every grid boundary. Those earlier states stay resident. The component switches affect only the exact-end state. Host transfer time is not simulated.</p></section>
      <div class="stack"><section class="card" id="hybrid" aria-live="polite"></section><section class="card"><h3>Why two kinds of memory?</h3><div class="equation">Attention: y_t = softmax(q_t K_≤tᵀ / √d + causal_mask) V_≤t\nRecurrent abstraction: h_t = f(h_(t−1), x_t; W)</div><p>Attention reads stored keys and values. A recurrent layer updates its state from the previous state and current input. W denotes learned parameters; f depends on the selected architecture. This abstraction is not a Mamba-specific update equation.</p><h3>The system's other core ideas</h3><p><strong>Capture:</strong> preserve a complete state at the exact processed endpoint; source-specific in-chunk export has backend alignment constraints.</p><p><strong>Manage dependencies:</strong> prioritize whole recovery units, including checkpoints and the KV they need. Shared prefix KV should not be freed while another state still needs it.</p><p><strong>Optional host tier:</strong> the modified Mooncake store can retain complete states outside GPU memory. Restoring one costs transfer time; a bigger store cannot recover a checkpoint that was never captured.</p><p class="sources">${source("flash","Upstream FlashStates snapshot and release paper")}</p><p class="small">The paper's vLLM/SGLang comparisons concern particular versions and models. This panel intentionally uses a generic invented grid, not a live implementation comparison.</p></section></div></div>`;
  let priorEnd = 26;
  bind(() => {
    const end = +document.querySelector("#end").value;
    const matchInput = document.querySelector("#match");
    const followedEndpoint = +matchInput.value === priorEnd;
    matchInput.max = end;
    if (followedEndpoint) matchInput.value = end;
    if (+matchInput.value > end) matchInput.value = end;
    document.querySelector("#match-value").textContent = matchInput.value;
    priorEnd = end;
    const p = M.hybrid({end,added:+document.querySelector("#added").value,grid:+document.querySelector("#grid").value,match:+matchInput.value,kv:document.querySelector("#kv").checked,checkpoint:document.querySelector("#checkpoint").checked,host:document.querySelector("#host").checked});
    const line = (resume) => `<div class="bar" aria-hidden="true"><span class="reused" style="width:${resume/p.total*100}%"></span><span class="work" style="width:${(p.total-resume)/p.total*100}%"></span></div>`;
    const reason = p.exact ? (p.restored ? "Restore the complete exact-end state from host memory; transfer cost is additional." : "Both local components match. Resume at the exact endpoint.") : p.edited ? "The context was edited or shortened: the saved exact-end state no longer matches. Fall back to an earlier matching complete checkpoint." : "At least one exact-end component is missing. KV alone or recurrent state alone cannot recover this endpoint.";
    document.querySelector("#hybrid").innerHTML = `<h3>Two memories, one recovery point</h3>${svg(node(24,95,190,"Matching prefix",`positions [0, ${end})`) + edge("M214 133H255V61H286") + edge("M214 133H255V205H286") + node(292,23,230,"Attention layers","KV for the prefix") + node(292,167,230,"Recurrent layers","state + auxiliary buffers","#c3a2ff") + edge("M522 61H565V133H601") + edge("M522 205H565V133H601") + node(607,95,190,"Valid resume","same endpoint + model"),280)}
      <div class="metrics">${metric(p.baseline,"grid-baseline resume")}${metric(p.resume,"selected resume")}${metric(p.work,"positions to process")}</div>
      <p><strong>Grid baseline:</strong> ${p.baseline} reused + ${p.baselineWork} processed</p>${line(p.baseline)}
      <p><strong>Exact-end policy:</strong> ${p.resume} reused + ${p.work} processed</p>${line(p.resume)}<p class="legend">Green = reused; amber = processed. These are token counts, not a latency or speedup estimate.</p>
      <div class="equation">grid_candidate = floor(matching_prefix / grid) × grid = ${p.gridCandidate}\nusable_grid_resume = ${p.baseline}${p.gridCandidate !== p.baseline ? " (endpoint incomplete; use previous grid)" : ""}\nnext_prompt_length = previous_end + added_tokens = ${p.total}\nwork = next_prompt_length − valid_resume = ${p.total} − ${p.resume} = ${p.work}</div>
      <p><strong>${reason}</strong></p><ol class="steps"><li>Determine how much of the old prefix still matches (${matchInput.value} positions).</li><li>Check KV, recurrent state, auxiliary state and model identity at a candidate endpoint.</li><li>Resume at ${p.resume}, then process ${p.work} positions, including ${p.redundant} old positions again.</li></ol>
      <p class="contract">Recovery unit: {prefix identity, endpoint p, KV references, recurrent state, auxiliary buffers, model configuration}. New mutable state must be private or copy-on-write.</p><p class="small">The processed endpoint means positions actually consumed by the model, not necessarily every token already emitted to a user. This toy assumes the requested previous endpoint was materialized.</p>`;
  });
}
function render(name) {
  current = name;
  document.querySelectorAll("[data-lesson]").forEach((button) => {
    const selected = button.dataset.lesson === name;
    button.classList.toggle("selected",selected);
    if (selected) button.setAttribute("aria-current","page"); else button.removeAttribute("aria-current");
  });
  ({foundations,vllm,sglang,flashstates})[name]();
}
document.querySelectorAll("[data-lesson]").forEach((button) => button.onclick = () => render(button.dataset.lesson));
const motion = document.querySelector("#motion");
let paused = globalThis.matchMedia("(prefers-reduced-motion: reduce)").matches;
function setMotion() {
  document.body.classList.toggle("paused",paused);
  motion.setAttribute("aria-pressed",String(paused));
  motion.textContent = paused ? "Resume flow" : "Pause flow";
}
motion.onclick = () => { paused = !paused; setMotion(); };
setMotion();
render(current);
