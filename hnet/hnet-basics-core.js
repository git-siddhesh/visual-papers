(function (root) {
  "use strict";
  const core = typeof module !== "undefined" && module.exports ? require("./hnet-core.js") : root.HNetCore;
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  function reader(text, position, boundaryScore) {
    check(text === "cat!" || text === "car!", "Choose one of the two teaching sequences.");
    check(Number.isInteger(position) && position >= -1 && position < text.length, "Position must be between -1 and 3.");
    check(Number.isFinite(boundaryScore) && boundaryScore >= 0 && boundaryScore <= 1, "Boundary score must lie in [0, 1].");
    if (position === -1) return { prefix: "", byte: null, selected: [], row: null, updates: 0 };
    const probabilities = [1, 0.2, boundaryScore, 0.1].slice(0, position + 1);
    const trace = core.reconstruct(probabilities, [2, 0, 10, 0].slice(0, position + 1), "code");
    return { prefix: text.slice(0, position + 1), byte: text.charCodeAt(position), selected: trace.selected, row: trace.rows[position], updates: trace.retained };
  }
  function blend(p, target) {
    check(Number.isFinite(p) && p >= 0 && p <= 1, "Boundary score must lie in [0, 1].");
    check(Number.isFinite(target) && target >= 0 && target <= 10, "Toy target must lie in [0, 10].");
    const selected = p > 0.5;
    const value = selected ? p * 10 + (1 - p) * 2 : 2;
    const loss = (value - target) ** 2;
    return { selected, value, loss, derivative: selected ? 2 * (value - target) * 8 : null };
  }
  function prediction(detail) {
    check(Number.isFinite(detail) && detail >= -2 && detail <= 2, "Detail coordinate must lie in [-2, 2].");
    const coarse = [2, 1], residual = [0, detail];
    const joined = [coarse[0] + residual[0], coarse[1] + residual[1]];
    const weights = [[1, 0], [0, 1], [-1, -1]];
    const logits = weights.map(w => w[0] * joined[0] + w[1] * joined[1]);
    const max = Math.max(...logits), exp = logits.map(x => Math.exp(x - max)), sum = exp.reduce((a, b) => a + b, 0);
    return { coarse, residual, joined, weights, logits, probabilities: exp.map(x => x / sum) };
  }
  const api = { reader, blend, prediction };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.HNetBasics = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
