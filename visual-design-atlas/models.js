(function (root) {
  "use strict";
  function quantize(value, bits) {
    if (!Number.isFinite(value) || value < 0 || value > 1 || !Number.isInteger(bits) || bits < 1 || bits > 6) throw new RangeError("Use x in [0,1] and 1–6 bits.");
    const levels = 2 ** bits - 1;
    return Math.round(value * levels) / levels;
  }
  function searchTrace(target) {
    if (!Number.isFinite(target)) throw new RangeError("Search target must be finite.");
    const values = [2, 5, 8, 12, 16, 23, 38], steps = [];
    let lo = 0, hi = values.length - 1;
    while (lo <= hi) {
      const mid = Math.floor((lo + hi) / 2);
      steps.push({ lo, hi, mid, found: values[mid] === target, message: `Compare ${values[mid]} with ${target}` });
      if (values[mid] === target) return { values, steps, result: mid };
      if (values[mid] < target) lo = mid + 1; else hi = mid - 1;
    }
    steps.push({ lo, hi, mid: null, found: false, message: `Empty interval: ${target} is absent` });
    return { values, steps, result: -1 };
  }
  function multiply(a, b) {
    if (!a.length || !b.length || !a[0].length || !b[0].length || a[0].length !== b.length ||
      a.some(row => row.length !== a[0].length || row.some(value => !Number.isFinite(value))) ||
      b.some(row => row.length !== b[0].length || row.some(value => !Number.isFinite(value)))) throw new RangeError("Use compatible finite rectangular matrices.");
    return a.map(row => b[0].map((_, j) => row.reduce((sum, value, k) => sum + value * b[k][j], 0)));
  }
  function phaseTrajectory(radius, count = 24) {
    if (!Number.isFinite(radius) || radius < .65 || radius > 1.02 || !Number.isInteger(count) || count < 0 || count > 40) throw new RangeError("Use r in [0.65,1.02] and 0–40 steps.");
    const angle = Math.PI / 10, c = Math.cos(angle), s = Math.sin(angle), states = [[1, 0]];
    for (let i = 0; i < count; i++) {
      const [x, y] = states[i];
      states.push([radius * (c * x - s * y), radius * (s * x + c * y)]);
    }
    return states;
  }
  const transitions = {
    idle: { submit: "queued" }, queued: { admit: "running" },
    running: { finish: "cached", fail: "failed" },
    cached: { reuse: "queued", evict: "idle" }, failed: { retry: "queued" }
  };
  function transition(state, event) {
    const next = transitions[state]?.[event];
    if (!next) throw new RangeError(`Event "${event}" is not legal from "${state}".`);
    return next;
  }
  function intervention(a, b, removeB) {
    if (![a, b].every(Number.isFinite)) throw new RangeError("Inputs must be finite.");
    return { baseline: 2 * a + 3 * b, changed: 2 * a + (removeB ? 0 : 3 * b), delta: removeB ? -3 * b : 0 };
  }
  function softmax(values) {
    if (!values.length || values.some(value => !Number.isFinite(value))) throw new RangeError("Scores must be nonempty and finite.");
    const max = Math.max(...values), e = values.map(value => Math.exp(value - max)), sum = e.reduce((a, b) => a + b, 0);
    return e.map(value => value / sum);
  }
  const api = { quantize, searchTrace, multiply, phaseTrajectory, transitions, transition, intervention, softmax };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.AtlasModels = api;
})(globalThis);
