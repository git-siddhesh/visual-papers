(function (root) {
  "use strict";
  function assert(condition, message) {
    if (!condition) throw new Error(message);
  }
  function route(previous, current, mode = "code") {
    assert(mode === "code" || mode === "paper", "Unknown routing convention.");
    assert(previous.length === current.length && previous.length > 0, "Vector dimensions must match.");
    assert([...previous, ...current].every(Number.isFinite), "Vectors must be finite.");
    const norm = v => Math.hypot(...v);
    const a = norm(previous), b = norm(current);
    assert(a > 0 && b > 0, "Cosine similarity needs nonzero vectors in this mathematical toy.");
    let cosine = previous.reduce((s, x, i) => s + x * current[i], 0) / (a * b);
    if (Math.abs(cosine) < 1e-12) cosine = 0;
    cosine = Math.max(-1, Math.min(1, cosine));
    const p = (1 - cosine) / 2;
    return { cosine, p, boundary: mode === "paper" ? p >= 0.5 : p > 0.5 };
  }
  // An optional boolean mask freezes the hard selection when a derivative is taken with that mask fixed.
  function reconstruct(probabilities, values, mode = "code", kernelClamp = false, mask = null) {
    assert(mode === "code" || mode === "paper", "Unknown routing convention.");
    assert(probabilities.length > 0 && probabilities.length === values.length, "One scalar value is required per position.");
    assert(probabilities[0] === 1, "The first position must have p = 1.");
    assert(probabilities.every(p => Number.isFinite(p) && p >= 0 && p <= 1), "Scores must lie in [0, 1].");
    assert(values.every(Number.isFinite), "Scalar values must be finite.");
    assert(mask === null || (mask.length === probabilities.length && mask[0] === true), "A fixed mask needs one decision per position and must keep position 0.");
    const selected = [], boundaries = [], rows = [];
    let ema = 0, chunk = -1;
    probabilities.forEach((p, t) => {
      const boundary = mask ? mask[t] : t === 0 || (mode === "paper" ? p >= 0.5 : p > 0.5);
      boundaries.push(boundary);
      const before = ema;
      let effective = 0;
      if (boundary) {
        effective = kernelClamp ? Math.max(1e-4, Math.min(1 - 1e-4, p)) : p;
        ema = effective * values[t] + (1 - effective) * ema;
        chunk++;
        selected.push(t);
      }
      rows.push({ t, p, boundary, chunk, before, effective, value: values[t], ema, confidence: boundary ? p : 1 - p });
    });
    return { selected, boundaries, rows, retained: selected.length, length: values.length };
  }
  function ratioLoss(probabilities, target, mode = "code", mask = null) {
    assert(Number.isFinite(target) && target > 1, "Compression target N must exceed 1.");
    const trace = reconstruct(probabilities, probabilities.map(() => 0), mode, false, mask);
    const F = trace.retained / probabilities.length;
    const G = probabilities.reduce((a, b) => a + b, 0) / probabilities.length;
    const loss = target / (target - 1) * ((target - 1) * F * G + (1 - F) * (1 - G));
    return { F, G, loss, dLdG: target / (target - 1) * (target * F - 1) };
  }
  function costs(length, firstRatio, secondRatio, stages) {
    assert([length, firstRatio, secondRatio].every(x => Number.isFinite(x) && x > 0), "Lengths and ratios must be positive.");
    assert(stages === 1 || stages === 2, "Choose one or two stages.");
    const inner = length / firstRatio / (stages === 2 ? secondRatio : 1);
    return { inner, linearFraction: inner / length, attentionFraction: (inner / length) ** 2 };
  }
  const softmax = logits => {
    const maximum = Math.max(...logits), exps = logits.map(value => Math.exp(value - maximum));
    const denominator = exps.reduce((sum, value) => sum + value, 0);
    return exps.map(value => value / denominator);
  };
  // Shared composed trace. `encoderStates` are supplied vectors or the toy encoder's computed states.
  function runFixture(encoderStates, cfg) {
    const { mode, kernelClamp, stages, router, innerRouter, head, targets, fixedMask = null, multipliers = null } = cfg;
    function stage(encoder, nested, inner = false) {
      const activeRouter = inner ? innerRouter : router;
      const mask = !inner && fixedMask ? fixedMask : null;
      const probabilities = encoder.map((vector, t) => t === 0 ? 1 : activeRouter(encoder[t - 1], vector).p);
      const decisions = reconstruct(probabilities, probabilities.map(() => 0), mode, false, mask);
      const selected = decisions.selected, gathered = selected.map(t => encoder[t]);
      const child = nested ? stage(gathered.map((vector, j) => vector.map((value, d) => value + (j ? 1.5 * gathered[j - 1][d] : 0))), false, true) : null;
      // One causal attention head with Q=K=V=I, not a released H-Net main network.
      const attention = child ? [] : gathered.map((query, j) => {
        const scores = gathered.slice(0, j + 1).map(key => query.reduce((sum, value, d) => sum + value * key[d], 0) / Math.sqrt(query.length));
        const weights = softmax(scores);
        const output = query.map((_, d) => weights.reduce((sum, weight, k) => sum + weight * gathered[k][d], 0));
        return { scores, weights, output };
      });
      const mainOutputs = child ? child.rows.map(row => row.decoded) : attention.map(row => row.output);
      const coordinates = [0, 1].map(d => reconstruct(probabilities, encoder.map((_, t) => {
        const j = selected.indexOf(t);
        return j < 0 ? 0 : mainOutputs[j][d];
      }), mode, kernelClamp, mask));
      const rows = encoder.map((vector, t) => {
        const decision = coordinates[0].rows[t], raw = coordinates.map(trace => trace.rows[t].ema);
        const gate = !inner && multipliers ? multipliers[t] : 1;
        const coarse = raw.map(value => value * gate);
        const residual = vector.map(value => 0.25 * value);
        const joined = coarse.map((value, d) => value + residual[d]);
        const decoded = joined.map((value, d) => value * (inner && d === 1 ? 2 : 1));
        return { ...decision, coarseBeforeGate: raw, gate, coarse, residual, joined, decoded };
      });
      return { encoder, probabilities, selected, gathered, child, attention, mainOutputs, rows, ratio: ratioLoss(probabilities, 2, mode, mask) };
    }
    const trace = stage(encoderStates, stages === 2);
    const rows = trace.rows.map(row => {
      const logits = Array(256).fill(0);
      for (const { id, weight } of head) logits[id] = weight.reduce((sum, w, d) => sum + w * row.decoded[d], 0);
      return { ...row, logits, distribution: softmax(logits) };
    });
    const predictionLoss = -targets.reduce((sum, target, t) => sum + Math.log(rows[t].distribution[target]), 0) / targets.length;
    const auxiliaryLoss = trace.ratio.loss + (trace.child ? trace.child.ratio.loss : 0);
    return { ...trace, rows, targets, predictionLoss, auxiliaryLoss, totalLoss: predictionLoss + 0.03 * auxiliaryLoss, headIds: head.map(row => row.id) };
  }
  function forwardFixture(variant = "selected", mode = "code", kernelClamp = false, stages = 1) {
    assert(["selected", "tie", "merge"].includes(variant), "Unknown encoder-vector fixture.");
    assert(mode === "code" || mode === "paper", "Unknown routing convention.");
    assert(stages === 1 || stages === 2, "Choose one or two fixture stages.");
    const third = { selected: [-0.8, 0.6], tie: [-0.6, 0.8], merge: [1, 0] }[variant];
    const identity = (previous, current) => route(previous, current, mode);
    const trace = runFixture([[1, 0], [0.8, 0.6], third, [-1, 0]], {
      mode, kernelClamp, stages, router: identity, innerRouter: identity, targets: [97, 116, 33],
      head: [{ id: 116, weight: [1, 0] }, { id: 114, weight: [0, 1] }, { id: 33, weight: [-1, -1] }]
    });
    return { ...trace, text: "cat!", bytes: [99, 97, 116, 33], source: "supplied" };
  }

  // --- Input-conditioned toy encoder and projected router (all numbers are declared teaching values). ---
  const TOY_EMBEDDINGS = { c: [-1.1, 0.2], a: [0, 1], o: [-1, -0.3], t: [0, -0.9], "!": [-1, 0.4], " ": [0.7, -0.1], r: [0.6, 0.4] };
  const TOY_DECAY = 0.5, TOY_WQ = [[1, 0.5], [0, 1]];
  const matVec = (matrix, vector) => matrix.map(row => row.reduce((sum, value, i) => sum + value * vector[i], 0));
  const rotation = phi => [[Math.cos(phi), -Math.sin(phi)], [Math.sin(phi), Math.cos(phi)]];
  function projectedRoute(previous, current, Wq, Wk, mode = "code") {
    assert(mode === "code" || mode === "paper", "Unknown routing convention.");
    // Public release: Wq(previous) with Wk(current). Paper Eq. 4: Wq(current) with Wk(previous).
    return mode === "paper" ? route(matVec(Wq, current), matVec(Wk, previous), mode) : route(matVec(Wq, previous), matVec(Wk, current), mode);
  }
  function toyEncoder(text) {
    assert(typeof text === "string" && text.length >= 1, "Enter at least one byte.");
    const characters = [...text];
    assert(characters.every(ch => Object.prototype.hasOwnProperty.call(TOY_EMBEDDINGS, ch)), `The toy table knows only: ${Object.keys(TOY_EMBEDDINGS).join(" ")}`);
    let state = [0, 0];
    const states = [], contributions = [];
    characters.forEach((ch, t) => {
      state = state.map((value, d) => TOY_DECAY * value + TOY_EMBEDDINGS[ch][d]);
      states.push(state);
      contributions.push(characters.slice(0, t + 1).map((source, j) => TOY_EMBEDDINGS[source].map(value => value * TOY_DECAY ** (t - j))));
    });
    return { text, bytes: characters.map(ch => ch.charCodeAt(0)), embeddings: characters.map(ch => TOY_EMBEDDINGS[ch]), states, contributions };
  }
  function routerTable(states, phi = 0) {
    assert(Number.isFinite(phi), "Router rotation must be finite.");
    const Wk = rotation(phi);
    return states.map((state, t) => {
      if (t === 0) return { t, forced: true, release: { p: 1, boundary: true }, paper: { p: 1, boundary: true } };
      const release = projectedRoute(states[t - 1], state, TOY_WQ, Wk, "code");
      const paper = projectedRoute(states[t - 1], state, TOY_WQ, Wk, "paper");
      return { t, forced: false, previous: states[t - 1], current: state, release, paper };
    });
  }
  function byteFixture(text, options = {}) {
    const { mode = "code", kernelClamp = false, stages = 1, phi = 0, fixedMask = null, multipliers = null } = options;
    assert(mode === "code" || mode === "paper", "Unknown routing convention.");
    assert(stages === 1 || stages === 2, "Choose one or two fixture stages.");
    assert(Number.isFinite(phi), "Router rotation must be finite.");
    const toy = toyEncoder(text);
    assert(toy.bytes.length >= 2, "The loss needs at least two bytes: one input and one next-byte target.");
    const Wk = rotation(phi), router = (previous, current) => projectedRoute(previous, current, TOY_WQ, Wk, mode);
    const head = Object.entries(TOY_EMBEDDINGS).map(([ch, weight]) => ({ id: ch.charCodeAt(0), weight }));
    const trace = runFixture(toy.states, { mode, kernelClamp, stages, router, innerRouter: router, head, targets: toy.bytes.slice(1), fixedMask, multipliers });
    return { ...trace, ...toy, source: "computed", phi, Wq: TOY_WQ, Wk, routerTable: routerTable(toy.states, phi) };
  }

  // One local derivative decomposition for the router rotation phi. Central differences provide
  // independent calculus for fixed-mask forward paths; the STE term is the declared surrogate.
  function learningStep(text, options = {}) {
    const { phi = 0, eta = 0.5, mode = "code", kernelClamp = false } = options;
    assert(Number.isFinite(phi) && Number.isFinite(eta) && eta >= 0, "Rotation and step size must be finite; step size cannot be negative.");
    const base = byteFixture(text, { mode, kernelClamp, stages: 1, phi });
    const n = base.bytes.length, mask = base.rows.map(row => row.boundary), epsilon = 1e-6;
    const fixed = (angle, multipliers = null) => byteFixture(text, { mode, kernelClamp, stages: 1, phi: angle, fixedMask: mask, multipliers });
    const ones = Array(n).fill(1);
    const central = f => (f(phi + epsilon) - f(phi - epsilon)) / (2 * epsilon);
    const emaPath = central(angle => fixed(angle).predictionLoss);
    const ratioPath = central(angle => 0.03 * fixed(angle).auxiliaryLoss);
    const probabilityDerivative = base.probabilities.map((_, t) => t === 0 ? 0 : central(angle => fixed(angle).probabilities[t]));
    const gateDerivative = base.probabilities.map((_, t) => {
      const up = ones.slice(), down = ones.slice();
      up[t] += epsilon; down[t] -= epsilon;
      return (fixed(phi, up).totalLoss - fixed(phi, down).totalLoss) / (2 * epsilon);
    });
    // Independent analytic dL/dgate_t = dot(dL/ddecoded_t, coarse_t) through softmax cross-entropy.
    const head = Object.entries(TOY_EMBEDDINGS).map(([ch, weight]) => ({ id: ch.charCodeAt(0), weight }));
    const gateAnalytic = base.rows.map((row, t) => {
      if (t >= n - 1) return 0;
      const gradient = [0, 0];
      for (const { id, weight } of head) weight.forEach((w, d) => { gradient[d] += (row.distribution[id] - (id === base.targets[t] ? 1 : 0)) * w / (n - 1); });
      return gradient[0] * row.coarse[0] + gradient[1] * row.coarse[1];
    });
    const steTerms = base.rows.map((row, t) => ({
      t, boundary: row.boundary, confidence: row.confidence, gateDerivative: gateDerivative[t], gateAnalytic: gateAnalytic[t],
      confidenceSign: row.boundary ? 1 : -1, probabilityDerivative: probabilityDerivative[t],
      contribution: gateDerivative[t] * (row.boundary ? 1 : -1) * probabilityDerivative[t]
    }));
    const steTotal = steTerms.reduce((sum, term) => sum + term.contribution, 0);
    const gradient = emaPath + ratioPath + steTotal;
    const nextPhi = phi - eta * gradient;
    const ordinaryGradient = emaPath + ratioPath, ordinaryNextPhi = phi - eta * ordinaryGradient;
    const after = byteFixture(text, { mode, kernelClamp, stages: 1, phi: nextPhi });
    return {
      base, mask, emaPath, ratioPath, steTerms, steTotal, gradient, nextPhi, eta,
      ordinaryGradient, ordinaryNextPhi, lossAfterOrdinaryFixedMask: fixed(ordinaryNextPhi).totalLoss,
      lossBefore: base.totalLoss, lossAfter: after.totalLoss,
      lossAfterFixedMask: fixed(nextPhi).totalLoss,
      maskAfter: after.rows.map(row => row.boundary), maskChanged: after.rows.some((row, t) => row.boundary !== mask[t])
    };
  }
  function bitsPerByte(totalNllNats, bytes) {
    assert(Number.isFinite(totalNllNats) && totalNllNats >= 0 && Number.isFinite(bytes) && bytes > 0, "NLL must be nonnegative and bytes positive.");
    return totalNllNats / (bytes * Math.LN2);
  }
  const api = { route, reconstruct, ratioLoss, costs, forwardFixture, byteFixture, toyEncoder, routerTable, learningStep, projectedRoute, bitsPerByte, TOY_EMBEDDINGS, TOY_WQ, TOY_DECAY };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.HNetCore = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
