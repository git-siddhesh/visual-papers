(function (root) {
  "use strict";
  function integer(value, name, min, max) {
    if (!Number.isInteger(value) || value < min || value > max) {
      throw new RangeError(`${name} must be an integer from ${min} to ${max}.`);
    }
    return value;
  }
  function paging(tokens, blockSize) {
    integer(tokens, "Tokens", 1, 64);
    integer(blockSize, "Block size", 1, 16);
    const order = Array.from({ length: 64 }, (_, i) => (i * 13 + 7) % 64);
    const count = Math.ceil(tokens / blockSize);
    return { tokens, blockSize, count, table: order.slice(0, count),
      allocated: count * blockSize, waste: count * blockSize - tokens };
  }
  function address(model, token) {
    integer(token, "Token index", 0, model.tokens - 1);
    const logical = Math.floor(token / model.blockSize);
    return { logical, physical: model.table[logical], offset: token % model.blockSize };
  }
  function prefix(cached, incoming, pageSize) {
    integer(pageSize, "Page size", 1, 16);
    let common = 0;
    while (common < Math.min(cached.length, incoming.length) &&
      cached[common] === incoming[common]) common++;
    const reused = Math.floor(common / pageSize) * pageSize;
    return { common, reused, computed: incoming.length - reused,
      shared: incoming.slice(0, reused), suffix: incoming.slice(reused) };
  }
  function hybrid({ end, added, grid, match, kv, checkpoint, host }) {
    integer(end, "Processed endpoint", 1, 128);
    integer(added, "New tokens", 1, 32);
    integer(grid, "Checkpoint grid", 1, 32);
    integer(match, "Matching prefix length", 0, end);
    const exactMatches = match === end;
    const localComplete = kv && checkpoint;
    const gridCandidate = Math.floor(match / grid) * grid;
    const baseline = gridCandidate === end && !localComplete ? Math.max(0, gridCandidate - grid) : gridCandidate;
    // The host toggle represents a complete, already captured state, not missing pieces.
    const exact = exactMatches && (localComplete || host);
    const resume = exact ? end : baseline;
    return { baseline, gridCandidate, resume, total: end + added,
      baselineWork: end + added - baseline, work: end + added - resume,
      redundant: end - resume, restored: exact && !localComplete && host,
      exact, edited: !exactMatches };
  }
  function kvBytes(layers, heads, dim, bytes, tokens) {
    [layers, heads, dim, bytes, tokens].forEach((v) => integer(v, "KV dimension", 1, 1000000));
    return 2 * layers * heads * dim * bytes * tokens;
  }
  function initialSchedule() {
    return { tick: 0, active: [], waiting: [
      { id: "A", arrival: 0, prompt: 4, output: 3, prefilled: 0, generated: 0 },
      { id: "B", arrival: 1, prompt: 2, output: 2, prefilled: 0, generated: 0 },
      { id: "C", arrival: 2, prompt: 3, output: 2, prefilled: 0, generated: 0 }
    ], completed: [], events: ["Ready. Step to admit request A."] };
  }
  function stepSchedule(state) {
    const next = JSON.parse(JSON.stringify(state));
    if (next.completed.length === 3) return next;
    next.events = [];
    while (next.active.length < 2) {
      const index = next.waiting.findIndex((r) => r.arrival <= next.tick);
      if (index < 0) break;
      const request = next.waiting.splice(index, 1)[0];
      next.active.push(request);
      next.events.push(`Admit ${request.id}`);
    }
    let budget = 4;
    // One bounded visit per request; this is a teaching policy, not an engine scheduler.
    next.active.forEach((request) => {
      if (!budget) return;
      if (request.prefilled < request.prompt) {
        const n = Math.min(request.prompt - request.prefilled, budget, 2);
        request.prefilled += n;
        budget -= n;
        next.events.push(`${request.id}: prefill ${n} tokens`);
      } else {
        request.generated++;
        budget--;
        next.events.push(`${request.id}: decode 1 token`);
      }
    });
    const finished = next.active.filter((r) => r.generated === r.output);
    next.active = next.active.filter((r) => r.generated < r.output);
    finished.forEach((r) => { next.completed.push(r); next.events.push(`Finish ${r.id}; release slot`); });
    next.used = 4 - budget;
    next.tick++;
    return next;
  }
  const api = { paging, address, prefix, hybrid, kvBytes, initialSchedule, stepSchedule };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.LearningModels = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
