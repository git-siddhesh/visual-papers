(function (root) {
  "use strict";
  const M = typeof module !== "undefined" && module.exports ? require("./models.js") : root.LearningModels;
  const requireValue = (condition, message) => { if (!condition) throw new RangeError(message); };
  function pagedAttention(count, queryAxis, layout) {
    requireValue(Number.isInteger(count) && count >= 1 && count <= 4, "Use 1–4 visible positions.");
    requireValue(queryAxis === 0 || queryAxis === 1, "Choose query axis 0 or 1.");
    requireValue(layout === 0 || layout === 1, "Choose physical layout 0 or 1.");
    const q = queryAxis === 0 ? [1, 0] : [0, 1], scale = Math.log(2) * Math.sqrt(2);
    const keys = [[scale, 0], [0, 0], [-scale, 0], [0, scale]];
    const values = [[1, 0], [0, 1], [2, 2], [4, 0]];
    const table = layout === 0 ? [7, 2] : [3, 11], pool = {};
    for (let t = 0; t < 4; t++) {
      const physical = table[Math.floor(t / 2)];
      if (!pool[physical]) pool[physical] = [];
      pool[physical][t % 2] = { key: keys[t], value: values[t] };
    }
    const rows = Array.from({ length: count }, (_, t) => {
      const logical = Math.floor(t / 2), physical = table[logical], offset = t % 2;
      const cell = pool[physical][offset], score = q.reduce((sum, v, i) => sum + v * cell.key[i], 0) / Math.sqrt(2);
      return { t, logical, physical, offset, ...cell, score };
    });
    const maximum = Math.max(...rows.map(row => row.score));
    const denominator = rows.reduce((sum, row) => sum + Math.exp(row.score - maximum), 0);
    rows.forEach(row => { row.weight = Math.exp(row.score - maximum) / denominator; });
    const output = [0, 1].map(i => rows.reduce((sum, row) => sum + row.weight * row.value[i], 0));
    return { q, table, pool, rows, output };
  }
  function parseTokens(text) {
    const tokens = text.trim().split(/\s+/).filter(Boolean);
    requireValue(tokens.length > 0 && tokens.length <= 12, "Enter 1–12 token labels per sequence.");
    requireValue(tokens.every(token => token.length <= 10), "Each token label must have at most 10 characters.");
    return tokens;
  }
  function radix(sequences, request, pageSize, identityMatches = true) {
    requireValue(sequences.length > 0 && sequences.length <= 3, "Use 1–3 cached sequences.");
    sequences.forEach(sequence => requireValue(sequence.length > 0, "Cached sequences must be nonempty."));
    requireValue(request.length > 0, "Request must be nonempty.");
    requireValue(Number.isInteger(pageSize) && pageSize >= 1 && pageSize <= 4, "Page size must be 1–4.");
    const rootNode = { tokens: [], children: [], terminal: false };
    const splits = [];
    for (const sequence of sequences) {
      let node = rootNode, remaining = sequence.slice();
      while (remaining.length) {
        let child = node.children.find(item => item.tokens[0] === remaining[0]);
        if (!child) { node.children.push({ tokens: remaining, children: [], terminal: true }); break; }
        let common = 0;
        while (common < Math.min(child.tokens.length, remaining.length) && child.tokens[common] === remaining[common]) common++;
        if (common < child.tokens.length) {
          const previous = { tokens: child.tokens.slice(common), children: child.children, terminal: child.terminal };
          splits.push({ before: child.tokens.slice(), shared: child.tokens.slice(0, common), oldSuffix: previous.tokens.slice() });
          child.tokens = child.tokens.slice(0, common);
          child.children = [previous]; child.terminal = false;
        }
        remaining = remaining.slice(common); node = child;
        if (!remaining.length) node.terminal = true;
      }
    }
    let node = rootNode, matched = 0;
    const visited = [];
    while (matched < request.length) {
      const child = node.children.find(item => item.tokens[0] === request[matched]);
      if (!child) break;
      let common = 0;
      while (common < child.tokens.length && matched + common < request.length && child.tokens[common] === request[matched + common]) common++;
      visited.push({ tokens: child.tokens, matched: common });
      matched += common;
      if (common < child.tokens.length) break;
      node = child;
    }
    const reused = identityMatches ? Math.floor(matched / pageSize) * pageSize : 0;
    return { tree: rootNode, splits, visited, matched, reused, computed: request.length - reused };
  }
  function workload({ cached, incoming, pageSize, hybrid, checkpoint, identityMatches, outputTokens }) {
    requireValue(Number.isInteger(outputTokens) && outputTokens >= 1 && outputTokens <= 32, "Output token count must be 1–32.");
    const raw = M.prefix(cached, incoming, pageSize), match = identityMatches ? raw.common : 0;
    const blockReuse = Math.floor(match / pageSize) * pageSize;
    // Both engine columns intentionally use the same simplified full-page teaching policy.
    const cacheReuse = hybrid && !checkpoint ? 0 : blockReuse;
    const exact = identityMatches && hybrid && checkpoint && match === cached.length ? cached.length : cacheReuse;
    return { matched: match, cacheReuse, exactReuse: exact, rows: [
      { name: "vLLM teaching policy", reused: cacheReuse, prefill: incoming.length - cacheReuse },
      { name: "SGLang teaching policy", reused: cacheReuse, prefill: incoming.length - cacheReuse },
      { name: "FlashStates extension scenario", reused: hybrid ? exact : cacheReuse, prefill: incoming.length - (hybrid ? exact : cacheReuse) }
    ].map(row => ({ ...row, prompt: incoming.length, outputTokens })) };
  }
  function ownership(releaseFirst, releaseSecond) {
    const units = [
      { id: "A", released: releaseFirst, blocks: [7, 20], checkpoint: "hA" },
      { id: "B", released: releaseSecond, blocks: [7, 33], checkpoint: "hB" }
    ];
    const refs = [7, 20, 33].map(id => ({ id, owners: units.filter(unit => !unit.released && unit.blocks.includes(id)).map(unit => unit.id) }));
    return { units, refs, freed: refs.filter(block => !block.owners.length).map(block => block.id), resident: refs.filter(block => block.owners.length).length };
  }
  const api = { pagedAttention, parseTokens, radix, workload, ownership };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.ServingDeep = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
