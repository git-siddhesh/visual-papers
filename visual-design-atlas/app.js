(function () {
  "use strict";
  const M = globalThis.AtlasModels, catalog = globalThis.AtlasCatalog;
  const escape = value => String(value).replace(/[&<>"']/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
  const text = (x, y, value, cls = "") => `<text x="${x}" y="${y}" class="${cls}">${escape(value)}</text>`;
  const svg = (content, label) => `<svg viewBox="0 0 600 320" role="img" aria-label="${escape(label)}">${content}</svg>`;
  const line = (x1, y1, x2, y2, cls = "axis") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${cls}"/>`;
  const range = (id, label, min, max, value, step = 1) => `<label for="${id}">${label} <input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}"></label>`;
  const select = (id, label, values) => `<label for="${id}">${label} <select id="${id}">${values.map(([value, name]) => `<option value="${value}">${escape(name)}</option>`).join("")}</select></label>`;
  const button = (action, label) => `<button type="button" data-action="${action}">${label}</button>`;
  function fixture(root, controls, screenClass = "") {
    const screen = root.querySelector(".screen"), panel = root.querySelector(".controls"), readout = root.querySelector(".readout");
    screen.classList.add(...screenClass.split(" ").filter(Boolean));
    panel.innerHTML = controls;
    return { screen, panel, readout, q: id => panel.querySelector(`#${id}`) };
  }
  function bind(panel, update) { panel.querySelectorAll("input,select").forEach(control => control.addEventListener("input", update)); update(); }
  const setup = {};
  setup["parameter-lab"] = root => {
    const { screen, panel, q, readout } = fixture(root, range("quant-bits", "Bits", 1, 6, 3) + range("quant-x", "Input x", 0, 1, .58, .01));
    bind(panel, () => {
      const bits = +q("quant-bits").value, x = +q("quant-x").value, y = M.quantize(x, bits);
      const px = v => 65 + v * 460, py = v => 265 - v * 215;
      const path = Array.from({ length: 401 }, (_, i) => `${i ? "L" : "M"}${px(i / 400)},${py(M.quantize(i / 400, bits))}`).join("");
      screen.innerHTML = svg(`${[0, .25, .5, .75, 1].map(t => line(65, py(t), 525, py(t), "gridline") + text(30, py(t) + 5, t, "fine") + text(px(t) - 6, 287, t, "fine")).join("")}
        ${line(65, 265, 530, 265)}${line(65, 265, 65, 45)}<path d="M65 265L525 50" fill="none" stroke="#98a5b8" stroke-dasharray="5 5"/><path d="${path}" fill="none" stroke="#245aca" stroke-width="2.5"/>
        <line x1="${px(x)}" y1="${py(x)}" x2="${px(x)}" y2="${py(y)}" stroke="#b12f3e" stroke-width="5"/><circle cx="${px(x)}" cy="${py(y)}" r="6" fill="#9c3574"/>
        ${text(65, 29, "Endpoint-inclusive uniform quantization", "mono")}${text(360, 310, "x → input in [0,1]", "fine")}`, "A live quantization staircase, ideal identity line and marked quantization error");
      readout.textContent = `${2 ** bits} levels · Q(${x.toFixed(2)})=${y.toFixed(4)} · error=${(y - x).toFixed(4)}. Uniform quantization toy, not IEEE floating point.`;
    });
  };
  setup.equation = root => {
    const { screen, panel, q, readout } = fixture(root, range("dot-a", "First input", 0, 5, 2) + button("previous", "Previous") + button("next", "Next step"), "equation-screen");
    let stage = 0;
    screen.innerHTML = svg(`${text(35, 40, "a · b", "big")}<text data-equation="vectors" x="35" y="78" class="mono"></text>
      <g class="term" data-term="a">${text(0, 0, "", "big")}</g><g class="term" data-term="b">${text(0, 0, "", "big")}</g>
      <text data-equation="plus" x="294" y="159" class="big">+</text><text data-equation="result" x="230" y="240" class="big"></text>
      <text data-equation="stage" x="35" y="294" class="fine"></text>`, "Stable color-coded dot-product terms expand, evaluate and sum");
    function update() {
      const a = +q("dot-a").value, expanded = stage >= 2;
      screen.querySelector('[data-equation="vectors"]').textContent = `[${a}, 1] · [3, 4]`;
      const first = screen.querySelector('[data-term="a"]'), second = screen.querySelector('[data-term="b"]');
      first.style.transform = `translate(${stage === 0 ? 85 : 195}px,155px)`;
      second.style.transform = `translate(${stage === 0 ? 420 : 360}px,155px)`;
      first.querySelector("text").textContent = expanded ? 3 * a : `${a} × 3`;
      second.querySelector("text").textContent = expanded ? "4" : "1 × 4";
      first.querySelector("text").style.fill = "#83d7f0"; second.querySelector("text").style.fill = "#f3bbd5";
      screen.querySelector('[data-equation="plus"]').style.opacity = stage ? "1" : "0";
      screen.querySelector('[data-equation="result"]').textContent = stage === 3 ? `= ${3 * a + 4}` : "";
      screen.querySelector('[data-equation="stage"]').textContent = ["Identify the two matching component pairs.", "Expand into two products and one sum.", "Evaluate each product; preserve its identity.", "Add the products to obtain one scalar."][stage];
      panel.querySelector('[data-action="previous"]').disabled = stage === 0;
      panel.querySelector('[data-action="next"]').disabled = stage === 3;
      readout.textContent = `Step ${stage + 1}/4: ${a}×3 + 1×4 = ${3 * a} + 4 = ${3 * a + 4}. The colored groups are the same DOM objects at every step.`;
    }
    panel.querySelector('[data-action="previous"]').onclick = () => { stage--; update(); };
    panel.querySelector('[data-action="next"]').onclick = () => { stage++; update(); };
    bind(panel, update);
  };
  setup["linked-views"] = root => {
    const points = [[1, 1], [2, 4], [4, 2], [3, 3], [1, 4], [4, 4]];
    const { screen, panel, q, readout } = fixture(root, select("linked-token", "Select vector", points.map((_, i) => [i, String.fromCharCode(65 + i)])));
    bind(panel, () => {
      const chosen = +q("linked-token").value, [a, b] = points[chosen], label = String.fromCharCode(65 + chosen);
      screen.innerHTML = svg(`${text(35, 28, "Position in activation space", "fine")}${line(60, 260, 310, 260)}${line(60, 260, 60, 45)}
        ${[1, 2, 3, 4].map(t => text(55 + t * 52, 282, t, "fine") + text(34, 265 - t * 48, t, "fine")).join("")}
        ${points.map(([x, y], i) => `<circle cx="${60 + x * 52}" cy="${260 - y * 48}" r="${i === chosen ? 10 : 6}" fill="${i === chosen ? "#9c3574" : "#b9c9e6"}"/>${text(74 + x * 52, 264 - y * 48, String.fromCharCode(65 + i), "fine")}`).join("")}
        ${text(365, 60, `Vector ${label}`, "big")}${text(365, 95, "Linked channel values", "fine")}
        <rect x="365" y="128" width="${a * 43}" height="26" fill="#245aca"/><rect x="365" y="186" width="${b * 43}" height="26" fill="#9c3574"/>
        ${text(365, 118, `x = ${a}`, "fine")}${text(365, 176, `y = ${b}`, "fine")}${text(365, 250, `‖v‖ = ${Math.hypot(a, b).toFixed(3)}`, "mono")}`, "Selected toy vector linked between a scatter plot, channel bars and its numeric norm");
      readout.textContent = `Selected ${label}: [${a},${b}], norm ${Math.hypot(a, b).toFixed(3)}. Invented vectors, not model activations or causal evidence.`;
    });
  };
  setup.execution = root => {
    const { screen, panel, q, readout } = fixture(root, select("search-target", "Target", [[23, "23 (present)"], [12, "12 (present)"], [7, "7 (absent)"]]) + button("previous", "Back") + button("next", "Step"));
    let index = 0;
    function update() {
      const trace = M.searchTrace(+q("search-target").value);
      index = Math.min(index, trace.steps.length - 1);
      const state = trace.steps[index];
      screen.innerHTML = svg(`${text(30, 32, "Binary search: inspect the actual state", "mono")}
        ${trace.values.map((value, i) => `<rect x="${35 + i * 78}" y="83" width="65" height="55" rx="3" fill="${i === state.mid ? "#f5d77f" : i >= state.lo && i <= state.hi ? "#dce8ff" : "#edf0f4"}" stroke="#7285a2"/>${text(52 + i * 78, 118, value, "big")}${text(63 + i * 78, 160, i, "fine")}`).join("")}
        ${text(35, 207, `lo=${state.lo}  hi=${state.hi}  mid=${state.mid === null ? "—" : state.mid}`, "mono")}
        ${text(35, 244, state.message)}${text(35, 283, "Eliminated cells stay visible; uncertainty shrinks.", "fine")}`, "An inspectable binary search array with lo, hi, mid and the current comparison");
      panel.querySelector('[data-action="previous"]').disabled = index === 0;
      panel.querySelector('[data-action="next"]').disabled = index === trace.steps.length - 1;
      readout.textContent = `Snapshot ${index + 1}/${trace.steps.length}: ${state.message}${state.found ? " — found." : state.mid === null ? " — not found." : "."}`;
    }
    q("search-target").oninput = () => { index = 0; update(); };
    panel.querySelector('[data-action="previous"]').onclick = () => { index--; update(); };
    panel.querySelector('[data-action="next"]').onclick = () => { index++; update(); };
    update();
  };
  setup.timeline = root => {
    const { screen, panel, q, readout } = fixture(root, range("trace-time", "Trace cursor", 0, 7, 3, .25));
    const tasks = [
      { name: "A", arrival: 0, phases: [[0, 2, "prefill"], [2, 4, "decode"]] },
      { name: "B", arrival: 1, phases: [[2, 3, "prefill"], [3, 5, "decode"]] },
      { name: "C", arrival: 3, phases: [[4, 6, "prefill"], [6, 7, "decode"]] }
    ];
    bind(panel, () => {
      const t = +q("trace-time").value, x = v => 100 + 65 * v;
      screen.innerHTML = svg(`${text(30, 28, "An invented trace, not benchmark milliseconds", "fine")}
        ${Array.from({ length: 8 }, (_, i) => line(x(i), 45, x(i), 260, "gridline") + text(x(i) - 4, 285, i, "fine")).join("")}
        ${tasks.map((task, row) => {
          const y = 70 + row * 70;
          return text(35, y + 23, task.name, "big") +
            `<rect x="${x(task.arrival)}" y="${y}" width="${(task.phases[0][0] - task.arrival) * 65}" height="36" fill="#e1e4eb" stroke="#9aa7b8" stroke-dasharray="3 3"/>` +
            task.phases.map(([start, end, phase]) => `<rect x="${x(start)}" y="${y}" width="${(end - start) * 65 - 2}" height="36" fill="${phase === "prefill" ? "#245aca" : "#24774c"}"/><text x="${x(start) + 7}" y="${y + 23}" style="fill:white;font-size:12px">${phase}</text>`).join("");
        }).join("")}
        <line x1="${x(t)}" y1="45" x2="${x(t)}" y2="260" stroke="#9c3574" stroke-width="3"/>${text(200, 312, "Illustrative time units →", "fine")}`, "A scrubbed three-request swimlane showing queueing, prefill, decode and overlap");
      const active = tasks.filter(task => task.phases.some(([start, end]) => t >= start && t < end)).map(task => task.name);
      const waiting = tasks.filter(task => t >= task.arrival && t < task.phases[0][0]).map(task => task.name);
      readout.textContent = `t=${t}: active ${active.join(", ") || "none"}; waiting ${waiting.join(", ") || "none"}. Bar widths encode declared toy durations; no hardware was timed.`;
    });
  };
  setup["small-multiples"] = root => {
    const { screen, panel, q, readout } = fixture(root, range("compare-grain", "Reuse granularity", 1, 4, 2));
    bind(panel, () => {
      const grain = +q("compare-grain").value, matches = [0, 5, 2], reuse = matches.map(count => Math.floor(count / grain) * grain);
      screen.innerHTML = svg(`${text(30, 29, "Same six-position prompt. Same scale. Different prefix.", "fine")}
        ${["Cold", "Warm", "Edited"].map((name, row) => {
          const y = 70 + row * 77;
          return text(30, y + 26, name) + Array.from({ length: 6 }, (_, i) => `<rect x="${145 + i * 59}" y="${y}" width="51" height="40" fill="${i < reuse[row] ? "#24774c" : "#d9e3f5"}" stroke="${i < reuse[row] ? "#175537" : "#8fa2c2"}"/>${text(162 + i * 59, y + 26, i < reuse[row] ? "R" : "C")}`).join("") + text(517, y + 26, `${6 - reuse[row]} C`);
        }).join("")}${text(30, 310, "R = reused, C = computed; counts, not a speed ranking.", "fine")}`, "Three aligned six-token views comparing cold, warm and edited prefix reuse");
      screen.querySelectorAll("text").forEach(node => { if (node.textContent === "R") node.style.fill = "white"; });
      readout.textContent = `Granularity ${grain}: compute counts cold=${6 - reuse[0]}, warm=${6 - reuse[1]}, edited=${6 - reuse[2]}. Shared scales make the differences legible.`;
    });
  };
  setup["semantic-zoom"] = root => {
    const { screen, panel, readout } = fixture(root, button("up", "Zoom out") + button("down", "Open highlighted part"), "semantic-screen");
    let depth = 0;
    function update() {
      const groups = [
        [["Embedding", "[T,D]", 45, 80, 145, 130], ["Block", "[T,D] → [T,D]", 220, 65, 160, 160], ["Readout", "[T,Vocab]", 410, 80, 145, 130]],
        [["Attention", "Q,K,V → mixed state", 55, 75, 230, 150], ["MLP", "pointwise transform", 320, 95, 220, 110]],
        [["Q · Kᵀ", "[T,d] × [d,T]", 60, 80, 220, 70], ["softmax", "[T,T]", 60, 180, 220, 55], ["× V", "[T,T] × [T,d]", 325, 110, 220, 95]]
      ][depth];
      screen.innerHTML = svg(`${text(30, 31, ["Model", "Model / Block", "Model / Block / Attention"][depth], "mono")}
        <rect x="25" y="48" width="550" height="225" rx="2" class="blueprint"/>
        ${groups.map(([name, shape, x, y, w, h], i) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${i === (depth === 0 ? 1 : 0) ? "#ccddfb" : "#fff"}" stroke="#245aca" stroke-width="${i === (depth === 0 ? 1 : 0) ? 2.5 : 1}"/>${text(x + 13, y + 33, name)}${text(x + 13, y + 56, shape, "fine")}`).join("")}
        ${text(30, 304, "More detail appears; this is not just magnification.", "fine")}`, "A schematic architecture changing from model overview to block to attention internals");
      panel.querySelector('[data-action="up"]').disabled = depth === 0;
      panel.querySelector('[data-action="down"]').disabled = depth === 2;
      readout.textContent = ["Overview: which block matters?", "Block: attention and MLP have different roles.", "Attention: single-head schematic; causal masking/positions and projection details are omitted."][depth];
    }
    panel.querySelector('[data-action="up"]').onclick = () => { depth--; update(); };
    panel.querySelector('[data-action="down"]').onclick = () => { depth++; update(); };
    update();
  };
  setup.scrollytelling = root => {
    const { screen, panel, readout } = fixture(root, button("previous", "Previous") + button("next", "Next narrative step"));
    let step = 0;
    const scores = [1, 2, 0], weights = M.softmax(scores), values = [1, 2, 4], result = weights.reduce((sum, value, i) => sum + value * values[i], 0);
    const titles = ["Start with three scores", "Normalize them together", "Read the weighted values", "Produce one output"];
    screen.classList.add("story-wrap");
    screen.innerHTML = `<div class="story-screen" tabindex="0" role="region" aria-label="Scrollable four-step mini-story"><div class="story-figure"></div><div class="story-copy">${titles.map((title, i) => `<section class="story-step" data-step="${i}"><h3>${title}</h3><p>${["Toy scores [1,2,0]. These are invented, not the output of a loaded model.", "Softmax converts the three scores into a normalized weight vector.", "Multiply the weights by values [1,2,4] and add the contributions.", "One scalar summarizes this one-channel weighted mixture."][i]}</p></section>`).join("")}</div></div>`;
    const scroll = screen.querySelector(".story-screen"), figure = screen.querySelector(".story-figure");
    function update() {
      let visual = "";
      if (step <= 1) visual = (step === 0 ? scores : weights).map((value, i) => `<rect x="45" y="${58 + i * 74}" width="${step === 0 ? value * 85 + 2 : value * 270}" height="28" fill="${i === 1 ? "#9c3574" : "#245aca"}"/>${text(45, 46 + i * 74, `${String.fromCharCode(65 + i)}: ${value.toFixed(3)}`, "fine")}`).join("");
      if (step === 2) visual = weights.map((weight, i) => text(35, 80 + i * 70, `${weight.toFixed(3)} × ${values[i]} = ${(weight * values[i]).toFixed(3)}`, "mono")).join("");
      if (step === 3) visual = text(35, 110, "Σ aᵢvᵢ =", "big") + text(35, 180, result.toFixed(4), "big") + text(35, 250, "One result, three contributions.", "fine");
      figure.innerHTML = `<svg viewBox="0 0 320 320" role="img" aria-label="Narrative-linked attention arithmetic">${visual}</svg>`;
      screen.querySelectorAll(".story-step").forEach((el, i) => el.classList.toggle("active", i === step));
      panel.querySelector('[data-action="previous"]').disabled = step === 0;
      panel.querySelector('[data-action="next"]').disabled = step === 3;
      readout.textContent = `Step ${step + 1}/4: ${titles[step]}. Weighted output ${result.toFixed(4)}. Scroll is local and never hijacks page navigation.`;
    }
    function move(delta) {
      step = Math.max(0, Math.min(3, step + delta));
      const top = screen.querySelector(`[data-step="${step}"]`).offsetTop;
      scroll.scrollTop = Math.min(top, scroll.scrollHeight - scroll.clientHeight); update();
    }
    panel.querySelector('[data-action="previous"]').onclick = () => move(-1);
    panel.querySelector('[data-action="next"]').onclick = () => move(1);
    scroll.addEventListener("scroll", () => {
      const center = scroll.scrollTop + scroll.clientHeight / 2;
      screen.querySelectorAll(".story-step").forEach((section, i) => { if (section.offsetTop <= center) step = i; });
      update();
    }, { passive: true });
    update();
  };
  let stopPhase = () => {};
  setup["phase-space"] = root => {
    const { screen, panel, q, readout } = fixture(root, range("phase-r", "Damping r", .65, 1.02, .9, .01) + range("phase-t", "Step", 0, 24, 10) + button("play", "Play trajectory"), "phase-screen");
    let timer = null;
    const play = panel.querySelector('[data-action="play"]');
    play.setAttribute("aria-pressed", "false");
    stopPhase = () => { if (timer !== null) clearInterval(timer); timer = null; play.textContent = "Play trajectory"; play.setAttribute("aria-pressed", "false"); };
    function update() {
      const r = +q("phase-r").value, t = +q("phase-t").value, states = M.phaseTrajectory(r), [x, y] = states[t];
      const px = value => 300 + 72 * value, py = value => 160 - 72 * value;
      screen.innerHTML = svg(`${[-1, 0, 1].map(v => line(px(v), 20, px(v), 290, "gridline") + line(90, py(v), 510, py(v), "gridline")).join("")}
        <circle cx="300" cy="160" r="72" stroke="#42737b" fill="none" stroke-dasharray="3 5"/>
        <path d="${states.slice(0, t + 1).map(([a, b], i) => `${i ? "L" : "M"}${px(a)},${py(b)}`).join("")}" fill="none" stroke="#79dfbf" stroke-width="3"/>
        ${states.slice(0, t + 1).map(([a, b]) => `<circle cx="${px(a)}" cy="${py(b)}" r="2" fill="#79dfbf"/>`).join("")}
        <circle cx="${px(x)}" cy="${py(y)}" r="7" fill="#ffd47a"/>${text(25, 30, "uₜ₊₁ = r R(18°) uₜ", "mono")}${text(25, 307, "The curve is a computed state trajectory, not a network edge.", "fine")}`, "A discrete damped-rotation trajectory with current state and unit circle");
      readout.textContent = `t=${t}, r=${r.toFixed(2)}, u=[${x.toFixed(4)},${y.toFixed(4)}], norm=${Math.hypot(x, y).toFixed(4)} = r^t. ${r < 1 ? "Contracts." : r > 1 ? "Expands." : "Preserves radius."}`;
    }
    play.onclick = () => {
      if (timer !== null) { stopPhase(); return; }
      if (document.body.dataset.motion === "off") return;
      if (+q("phase-t").value === 24) q("phase-t").value = 0;
      play.textContent = "Stop trajectory"; play.setAttribute("aria-pressed", "true");
      timer = setInterval(() => { q("phase-t").value = +q("phase-t").value + 1; update(); if (+q("phase-t").value === 24) stopPhase(); }, 230);
    };
    bind(panel, update);
  };
  setup["state-machine"] = root => {
    const events = ["submit", "admit", "finish", "fail", "reuse", "evict", "retry"];
    const { screen, panel, readout } = fixture(root, events.map(event => button(event, event)).join(""));
    let state = "idle";
    function update() {
      const nodes = [["idle", 80, 80], ["queued", 290, 65], ["running", 500, 90], ["cached", 450, 245], ["failed", 160, 245]];
      const edges = [
        ["M115 78L255 68", 170, 52, "submit"], ["M325 68L465 85", 375, 53, "admit"],
        ["M500 125L460 210", 507, 180, "finish"], ["M467 110Q355 170 195 232", 300, 180, "fail"],
        ["M430 215Q340 180 300 100", 364, 148, "reuse"], ["M415 250Q60 305 60 114", 265, 303, "evict"],
        ["M160 210Q180 120 255 80", 145, 157, "retry"]
      ];
      screen.innerHTML = svg(`<defs><marker id="state-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="#8190a3"/></marker></defs>
        ${edges.map(([path, x, y, label]) => `<path d="${path}" stroke="#8190a3" fill="none" marker-end="url(#state-arrow)"/>${text(x, y, label, "fine")}`).join("")}
        ${nodes.map(([name, x, y]) => `<circle cx="${x}" cy="${y}" r="35" class="state-node ${name === state ? "state-active" : ""}"/><text x="${x}" y="${y + 5}" text-anchor="middle" style="font-size:13px">${name}</text>`).join("")}`, "A legal-event state machine for an invented request lifecycle");
      events.forEach(event => { panel.querySelector(`[data-action="${event}"]`).disabled = !M.transitions[state][event]; });
      readout.textContent = `Active state: ${state}. Legal events: ${Object.keys(M.transitions[state]).join(", ")}. This is an invented lifecycle, not an engine's actual state enum.`;
    }
    events.forEach(event => { panel.querySelector(`[data-action="${event}"]`).onclick = () => { state = M.transition(state, event); update(); }; });
    update();
  };
  setup["object-constancy"] = root => {
    const { screen, panel, readout } = fixture(root, button("toggle", "Change score vector"));
    let changed = false;
    const colors = ["#245aca", "#9c3574", "#087a89", "#805b09"];
    screen.innerHTML = svg(`${text(30, 30, "Synthetic normalized scores; identity stays fixed.", "fine")}
      ${["A", "B", "C", "D"].map((name, i) => `<g class="rank" data-rank="${name}">${text(35, 5, name, "big")}<rect x="95" y="-17" height="32" rx="2" fill="${colors[i]}"/><text data-value="${name}" y="5" class="mono"></text></g>`).join("")}`, "Four stable named bars reorder as their score vector changes");
    function update() {
      const values = changed ? [.1, .45, .2, .25] : [.4, .3, .2, .1], sorted = values.map((value, i) => ({ value, i })).sort((a, b) => b.value - a.value);
      sorted.forEach(({ value, i }, rank) => {
        const name = String.fromCharCode(65 + i), group = screen.querySelector(`[data-rank="${name}"]`);
        group.style.transform = `translateY(${78 + rank * 62}px)`;
        group.querySelector("rect").setAttribute("width", value * 780);
        group.querySelector("text[data-value]").setAttribute("x", 110 + value * 780);
        group.querySelector("text[data-value]").textContent = value.toFixed(2);
      });
      readout.textContent = `Order: ${sorted.map(({ i }) => String.fromCharCode(65 + i)).join(" > ")}. Stable entity keys A–D; no redraw or identity swaps.`;
    }
    panel.querySelector("button").onclick = () => { changed = !changed; update(); };
    update();
  };
  setup.counterfactual = root => {
    const { screen, panel, q, readout } = fixture(root, range("causal-a", "a", 0, 3, 2) + range("causal-b", "b", 0, 3, 1) + '<label><input id="remove-b" type="checkbox" checked>Remove b path</label>');
    bind(panel, () => {
      const a = +q("causal-a").value, b = +q("causal-b").value, remove = q("remove-b").checked, result = M.intervention(a, b, remove);
      screen.innerHTML = svg(`${text(30, 32, "One known toy system: y = 2a + 3b", "mono")}
        ${["Baseline", "Intervention"].map((label, i) => {
          const y = 82 + i * 98, activeB = i === 0 || !remove;
          return text(25, y + 23, label, "fine") + `<rect x="135" y="${y}" width="${2 * a * 25}" height="42" fill="#245aca"/>
            <rect x="${135 + 2 * a * 25}" y="${y}" width="${3 * b * 25}" height="42" fill="${activeB ? "#9c3574" : "#fff"}" stroke="#9c3574" stroke-dasharray="${activeB ? "0" : "5 4"}"/>
            ${text(140 + 2 * a * 25 + 3 * b * 25, y + 27, i === 0 ? result.baseline : result.changed, "big")}`;
        }).join("")}${text(30, 284, "Blue: 2a. Magenta: 3b. Dashed: removed, not silently rescaled.", "fine")}`, "Paired fixed-scale additive contributions before and after removing one path");
      readout.textContent = `a=${a}, b=${b}: baseline=${result.baseline}; intervention=${result.changed}; Δ=${result.delta}. Causal only for this explicitly defined toy, not a claim about a real LLM.`;
    });
  };
  setup["tensor-lens"] = root => {
    const a = [[1, 2, 3], [4, 5, 6]], b = [[1, 2], [0, 1], [2, 0]], c = M.multiply(a, b);
    const { screen, panel, q, readout } = fixture(root, select("tensor-cell", "Inspect C cell", [["0,0", "C[0,0]"], ["0,1", "C[0,1]"], ["1,0", "C[1,0]"], ["1,1", "C[1,1]"]]));
    bind(panel, () => {
      const [row, col] = q("tensor-cell").value.split(",").map(Number);
      function matrix(data, x, y, kind) {
        return data.map((values, i) => values.map((value, j) => `<g class="tensor-cell ${kind === "A" && i === row || kind === "B" && j === col ? "active" : ""} ${kind === "C" && i === row && j === col ? "selected" : ""}"><rect x="${x + j * 42}" y="${y + i * 42}" width="39" height="39"/>${text(x + j * 42 + 13, y + i * 42 + 26, value)}</g>`).join("")).join("");
      }
      screen.innerHTML = svg(`${text(35, 32, "A [2,3]", "mono")}${text(250, 32, "B [3,2]", "mono")}${text(450, 32, "C [2,2]", "mono")}
        ${matrix(a, 35, 78, "A")}${matrix(b, 250, 57, "B")}${matrix(c, 450, 78, "C")}
        ${text(193, 128, "×", "big")}${text(383, 128, "=", "big")}
        ${text(35, 245, `Row [${a[row].join(",")}] · column [${b.map(values => values[col]).join(",")}]`, "mono")}
        ${text(35, 284, `${a[row].map((value, k) => `${value}×${b[k][col]}`).join(" + ")} = ${c[row][col]}`, "big")}`, "Matrix multiplication with a selected result cell, its contributing row and column");
      readout.textContent = `C[${row},${col}]=${c[row][col]}. Contract [2,3] × [3,2] → [2,2]; highlighted values are the actual multiplication inputs.`;
    });
  };
  const gallery = document.getElementById("gallery");
  document.getElementById("jump").innerHTML = catalog.map(item => `<a href="#${item.id}">${escape(item.title)}</a>`).join("");
  catalog.forEach(item => {
    const root = document.createElement("article");
    root.id = item.id; root.className = "example";
    root.innerHTML = `<header><p class="kind">${escape(item.kind)}</p><h2>${escape(item.title)}</h2><p class="grammar">${escape(item.grammar)}</p></header>
      <div class="screen"></div><div class="controls"></div><div class="readout" aria-live="polite"></div>
      <div class="advice"><p><strong>Try:</strong> ${escape(item.example)}</p><p><strong>Use:</strong> ${escape(item.use)}</p><p><strong>Avoid:</strong> ${escape(item.avoid)}</p><p><strong>Build with:</strong> ${escape(item.stack)}</p>
      <p class="reference"><a href="${item.source}" target="_blank" rel="noopener noreferrer">${escape(item.sourceName)}</a> · <a href="README.md#${item.id}">Research note</a></p></div>`;
    gallery.append(root); setup[item.id](root);
  });
  const reduced = matchMedia("(prefers-reduced-motion: reduce)"), motion = document.getElementById("motion");
  let enabled = !reduced.matches;
  function setMotion() {
    document.body.dataset.motion = enabled ? "on" : "off";
    motion.textContent = `Motion: ${enabled ? "on" : reduced.matches ? "off (system)" : "off"}`; motion.setAttribute("aria-pressed", String(enabled));
    motion.disabled = reduced.matches;
    const play = document.querySelector('#phase-space [data-action="play"]');
    play.disabled = !enabled || reduced.matches;
    if (!enabled || reduced.matches) stopPhase();
  }
  motion.onclick = () => { enabled = !enabled && !reduced.matches; setMotion(); };
  reduced.addEventListener("change", () => { if (reduced.matches) enabled = false; setMotion(); });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stopPhase(); });
  setMotion();
})();
