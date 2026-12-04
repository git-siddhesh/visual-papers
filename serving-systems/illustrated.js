(function () {
  "use strict";
  const M = globalThis.LearningModels, D = globalThis.ServingDeep;
  const q = id => document.getElementById(id);
  const cached = ["Help", "me", "plan", "a", "trip"];
  const tape = (tokens, reused) => `<div class="token-tape">${tokens.map((t, i) => `<span class="piece ${i >= reused ? "new-piece" : ""}"><small>${i < reused ? "REUSE" : "PROCESS"}</small>${t}</span>`).join("")}</div>`;
  function paging() {
    const token = +q("story-token").value, layout = +q("story-layout").value;
    const model = M.paging(5, 2);
    if (layout) model.table = [3, 11, 5];
    const address = M.address(model, token);
    q("story-page-result").innerHTML = `<div class="address-route"><div class="address-stop"><small>1. Token position</small><b>${token}</b></div><span class="arrow" aria-hidden="true">→</span><div class="address-stop"><small>2. Logical block ⌊${token} ÷ 2⌋</small><b>${address.logical}</b></div><span class="arrow" aria-hidden="true">→</span><div class="address-stop"><small>3. Table lookup + offset</small><b>${address.physical}:${address.offset}</b></div></div><div class="block-ledger">${model.table.map((physical, logical) => `<div class="${logical === address.logical ? "selected-block" : ""}">logical ${logical} → physical ${physical}<div class="cell-row">${[0, 1].map(offset => { const i = logical * 2 + offset; return `<span class="${i === 5 ? "empty-cell" : ""}">${i === 5 ? "empty" : cached[i]}</span>`; }).join("")}</div></div>`).join("")}</div><p><strong>“${cached[token]}” is read from physical block ${address.physical}, offset ${address.offset}.</strong> ${token} = ${address.logical} × 2 + ${address.offset}. Five token positions use 3 blocks × 2 slots = 6 slots: exactly <strong>1 unused slot</strong>. Moving the blocks changes the address, not the stored key/value or attention answer.</p>`;
  }
  function prefix() {
    const mode = q("story-prefix-choice").value;
    const incoming = mode === "edit" ? ["Help", "me", "book", "a", "trip"] : mode === "middle" ? ["Please", "plan", "a", "trip"] : cached;
    const compatible = q("story-prefix-identity").checked;
    const result = D.radix([cached, ["Help", "me", "plan", "a", "meal"]], incoming, 2, compatible);
    q("story-prefix-result").innerHTML = `<p>Incoming token labels:</p>${tape(incoming, result.reused)}<p>Raw leading match: <strong>${result.matched}</strong> tokens. Eligible reuse: <strong>${result.reused}</strong>. Positions still to process: <strong>${result.computed}</strong>.</p><p>${!compatible ? "Identity changed: matching text does not authorize reusing another model/configuration's state." : mode === "middle" ? "“plan a trip” occurs later, but the first token already differs. A prefix is a match from the beginning, not an arbitrary phrase search." : `At 2 tokens per reusable block: ⌊${result.matched} ÷ 2⌋ × 2 = ${result.reused}. ${mode === "edit" ? "The tree branches after “me”; the changed suffix must be processed." : "The fifth token matches, but lies in an incomplete block under this deliberately conservative teaching policy."}`}</p>`;
  }
  function recovery() {
    const mode = q("story-state-choice").value;
    const local = mode === "complete", host = mode === "host", hasKV = local || mode === "mismatch";
    const result = M.hybrid({ end: 5, added: 2, grid: 2, match: 5, kv: hasKV, checkpoint: local, host });
    q("story-state-result").innerHTML = `<div class="state-pair"><span class="state-stamp ${hasKV || host ? "" : "incomplete"}">KV through 5 ${hasKV || host ? "✓" : "not captured"}</span><span class="state-stamp ${local || host ? "" : "incomplete"}">recurrent + auxiliary state ${local || host ? "at 5 ✓" : "only at 4"}</span></div><div class="recovery-track"><div class="tiny-label">PROCESSED TOKEN COUNT → resume after ${result.resume}</div><div class="timeline-cells">${Array.from({ length: 7 }, (_, i) => `<span class="${i >= 5 ? "fresh" : i >= result.resume ? "redo" : ""}">${i + 1}</span>`).join("")}</div></div><p><strong>Resume at endpoint ${result.resume}; process ${result.work} positions.</strong> ${result.redundant} old + 2 new = ${result.work}. The fallback has a complete checkpoint at 4 and needs 7 − 4 = 3 positions.</p><p>${host ? "The complete endpoint-5 unit was captured earlier and is now restored from host memory. Transfer costs are not simulated." : mode === "uncaptured" ? "Host memory cannot manufacture an endpoint-5 checkpoint that was never captured. Fall back to the complete endpoint-4 state and replay token 5." : local ? "Both pieces represent exactly the same processed endpoint. No old position needs replay." : "KV through 5 plus recurrent state at 4 is not a complete endpoint-5 recovery unit. Use the complete fallback at 4, not a mixture."}</p>`;
  }
  let schedule = M.initialSchedule(), history = [];
  function renderSchedule() {
    const rows = [...schedule.active, ...schedule.waiting, ...schedule.completed].sort((a, b) => a.id.localeCompare(b.id));
    q("story-schedule-result").innerHTML = `<p><strong>After tick ${schedule.tick}</strong> · ${schedule.active.length}/2 active slots · ${schedule.used || 0}/4 token budget used in the last tick.</p><div class="scroll"><table><caption>Toy scheduler ledger (ticks are not milliseconds)</caption><thead><tr><th>Request</th><th>Arrival</th><th>Prompt processed</th><th>Outputs</th><th>Status</th></tr></thead><tbody>${rows.map(r => `<tr><th>${r.id}</th><td>${r.arrival}</td><td>${r.prefilled}/${r.prompt}</td><td>${r.generated}/${r.output}</td><td>${schedule.completed.some(x => x.id === r.id) ? "done" : schedule.active.some(x => x.id === r.id) ? "active" : "waiting"}</td></tr>`).join("")}</tbody></table></div><ol class="schedule-log">${history.map(h => `<li>${h}</li>`).join("")}</ol>`;
    q("story-schedule-next").disabled = schedule.completed.length === 3;
  }
  function comparison() {
    const warm = q("story-compare-warm").checked;
    const reused = warm ? M.prefix(cached, cached, 2).reused : 0;
    q("story-compare-result").innerHTML = `<table><caption>Same attention-only request, output target and simplified full-block policy</caption><thead><tr><th>Teaching column</th><th>Reuse</th><th>Prompt work</th><th>Output target</th></tr></thead><tbody>${["vLLM", "SGLang"].map(name => `<tr><th>${name}</th><td>${reused}</td><td>${5 - reused}</td><td>2 tokens</td></tr>`).join("")}</tbody></table><p><strong>${warm ? "Warm: 4 reused + 1 processed = 5." : "Cold: 0 reused + 5 processed = 5."}</strong> Equal policy inputs give equal counts here. This model does not estimate transfer time, attention cost, decoding latency or engine speed. FlashStates is a hybrid-state extension scenario from step 5, not a third independent engine in this attention-only table.</p>`;
  }
  ["story-token", "story-layout"].forEach(id => q(id).addEventListener("input", paging));
  ["story-prefix-choice", "story-prefix-identity"].forEach(id => q(id).addEventListener("input", prefix));
  q("story-state-choice").addEventListener("input", recovery);
  q("story-compare-warm").addEventListener("input", comparison);
  q("story-page-reset").onclick = () => { q("story-token").value = "4"; q("story-layout").value = "0"; paging(); };
  q("story-prefix-reset").onclick = () => { q("story-prefix-choice").value = "same"; q("story-prefix-identity").checked = true; prefix(); };
  q("story-state-reset").onclick = () => { q("story-state-choice").value = "complete"; recovery(); };
  q("story-compare-reset").onclick = () => { q("story-compare-warm").checked = true; comparison(); };
  q("story-schedule-next").onclick = () => {
    schedule = M.stepSchedule(schedule);
    history.push(`Tick ${schedule.tick}: ${schedule.events.join("; ")}.`);
    renderSchedule();
  };
  q("story-schedule-reset").onclick = () => { schedule = M.initialSchedule(); history = []; renderSchedule(); };
  // Deep links stay valid even when their target is in a collapsed reference tier.
  function revealHash() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
    const target = document.getElementById(id);
    if (!target) return;
    let node = target.parentElement;
    while (node) { if (node.tagName === "DETAILS") node.open = true; node = node.parentElement; }
    requestAnimationFrame(() => target.scrollIntoView());
  }
  window.addEventListener("hashchange", revealHash);
  paging(); prefix(); recovery(); renderSchedule(); comparison();
  if (location.hash) revealHash();
})();
