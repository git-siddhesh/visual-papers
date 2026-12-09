/* ==========================================================================
   Visual Papers — Complete PDF-Style Mouse & PenTablet Web Annotator (v1.0)
   --------------------------------------------------------------------------
   Capabilities:
   1. Input Engine: Mouse + PenTablet Stylus (PointerEvents, 240Hz coalesced
      events, stylus pressure curves, barrel-eraser button, smart Auto-Pen).
   2. Text Tools: Multi-color WCAG-safe CSS Custom Highlights (::highlight),
      Solid Underline, Wavy Underline, Text Circle, Text Box, + Note / + Question
      anchored via W3C TextQuoteSelector + TextPositionSelector.
   3. Freehand & Vector Tools: Pressure Pen, Translucent Marker, Sketchy/Crisp
      Circle, Box, Arrow, Standalone Sticky Note (📝) & Question (❓) Pins,
      Stroke/Object Eraser, and full multi-step Undo / Redo.
   4. Reflow-Safe Element Anchoring: Normalized [0..1] ElementBoxSelector locks
      ink strokes, shapes & pins to semantic blocks across window resizes and
      Dark | Light | Minimal layout switches.
   5. Zero-Friction Persistence:
      - Instant debounced Auto-Save to IndexedDB + localStorage (survives reload)
      - Automatic public Cloud read from git-siddhesh/visual-papers/annotations/
      - 1-Click "☁ Save" & "↻ Load" + optional hands-free Auto-Sync via GitHub
        Contents CORS API (zero manual JSON export/import files).
   ========================================================================== */

(function () {
  "use strict";

  if (window.__VP_ANNOTATOR__) return;

  const GH_OWNER = "git-siddhesh";
  const GH_REPO = "visual-papers";
  const GH_BRANCH = "main";

  const IDB_NAME = "vp_annotator_db_v1";
  const IDB_STORE = "pages";
  const LS_DOC_PREFIX = "vp_annos_doc_v1::";
  const LS_META_PREFIX = "vp_annos_meta_v1::";
  const LS_TOKEN_KEY = "vp_gh_sync_token_v1";
  const LS_AUTOSYNC_KEY = "vp_gh_autosync_v1";
  const LS_VISIBLE_KEY = "vp_anno_visible_v1";
  const LS_STUDIO_OPEN_KEY = "vp_anno_studio_open_v1";
  const LS_AUTOPEN_KEY = "vp_anno_stylus_autopen_v1";

  const COLORS = {
    gold: {
      label: "Gold",
      swatch: "#eab308",
      light: "#b45309",
      dark: "#fbbf24",
      markerLight: "rgba(250, 204, 21, 0.36)",
      markerDark: "rgba(250, 204, 21, 0.34)"
    },
    mint: {
      label: "Mint",
      swatch: "#10b981",
      light: "#047857",
      dark: "#34d399",
      markerLight: "rgba(52, 211, 153, 0.34)",
      markerDark: "rgba(52, 211, 153, 0.32)"
    },
    sky: {
      label: "Sky",
      swatch: "#0ea5e9",
      light: "#0369a1",
      dark: "#38bdf8",
      markerLight: "rgba(56, 189, 248, 0.32)",
      markerDark: "rgba(56, 189, 248, 0.34)"
    },
    coral: {
      label: "Coral",
      swatch: "#f43f5e",
      light: "#be123c",
      dark: "#fb7185",
      markerLight: "rgba(251, 113, 133, 0.30)",
      markerDark: "rgba(251, 113, 133, 0.34)"
    },
    violet: {
      label: "Violet",
      swatch: "#8b5cf6",
      light: "#6d28d9",
      dark: "#a78bfa",
      markerLight: "rgba(167, 139, 250, 0.32)",
      markerDark: "rgba(167, 139, 250, 0.36)"
    },
    ink: {
      label: "Adaptive Ink",
      swatch: "#475569",
      light: "#0f172a",
      dark: "#f8fafc",
      markerLight: "rgba(100, 116, 139, 0.26)",
      markerDark: "rgba(148, 163, 184, 0.30)"
    }
  };

  const COLOR_KEYS = Object.keys(COLORS);
  const STROKE_SIZES = {
    S: { label: "S", pen: 2.2, marker: 14, shape: 2.0 },
    M: { label: "M", pen: 3.8, marker: 22, shape: 2.8 },
    L: { label: "L", pen: 6.5, marker: 32, shape: 4.0 }
  };

  const DRAW_TOOLS = new Set(["pen", "marker", "circle", "box", "arrow", "eraser", "note", "question"]);

  const rootEl = document.documentElement;
  const pageSlug = resolvePageSlug();
  const assetsBase = resolveAssetsBase();
  const annotationsRelUrl = assetsBase.replace(/assets\/$/, "annotations/") + pageSlug + ".json";

  let state = {
    items: [],
    deletedIds: new Set(),
    updatedAt: null,
    tool: "select", // select | highlight | underline | wavy | pen | marker | circle | box | arrow | note | question | eraser
    color: "gold",
    sizeKey: "M",
    visible: readBool(LS_VISIBLE_KEY, true),
    studioOpen: readBool(LS_STUDIO_OPEN_KEY, false),
    stylusAutoPen: readBool(LS_AUTOPEN_KEY, true),
    autoSync: readBool(LS_AUTOSYNC_KEY, false),
    drawerOpen: false,
    drawerTab: "all", // all | notes | questions
    undoStack: [],
    redoStack: [],
    remoteSha: null,
    syncState: "saved" // saved | saving | syncing | synced | error
  };

  // Resolved runtime caches
  const resolvedRanges = new Map(); // item.id -> Range
  const anchorElCache = new Map();  // selector -> Element

  // DOM Elements
  let svgLayer = null;
  let pinsLayer = null;
  let liveCanvas = null;
  let liveCtx = null;
  let launcherEl = null;
  let studioEl = null;
  let selPopEl = null;
  let cardPopEl = null;
  let drawerEl = null;
  let modalEl = null;
  let toastEl = null;

  let saveTimer = null;
  let autoSyncTimer = null;
  let renderRaf = null;
  let toastTimer = null;
  let pendingCloudSaveAfterToken = false;
  let pendingSelectionRange = null;
  let activeInspectId = null;
  let lastPopoverOpenTs = 0;

  const bc = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("vp_annotator_bc_v1") : null;

  /* ========================================================================
     1. Utilities & Slug / Path Resolution
     ======================================================================== */
  function resolveAssetsBase() {
    const scripts = document.querySelectorAll("script[src]");
    for (let i = 0; i < scripts.length; i++) {
      const src = scripts[i].getAttribute("src") || "";
      const idx = src.indexOf("assets/annotator.js");
      if (idx !== -1) return src.slice(0, idx) + "assets/";
      const idxLg = src.indexOf("assets/liquid-glass.js");
      if (idxLg !== -1) return src.slice(0, idxLg) + "assets/";
    }
    return rootEl.getAttribute("data-lg-root") === "true" ? "./assets/" : "../assets/";
  }

  function resolvePageSlug() {
    let p = (window.location.pathname || "/").replace(/\\/g, "/");
    p = p.replace(/^\/visual-papers(\/|$)/, "/");
    p = p.replace(/\/index\.html$/i, "");
    p = p.replace(/\.html$/i, "");
    p = p.replace(/^\/+|\/+$/g, "");
    if (!p) return "home";
    return p.replace(/\//g, "__").replace(/[^a-zA-Z0-9_-]/g, "-");
  }

  function uid() {
    return "va_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
  }

  function hashSeed(str) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function seededRand(seed) {
    let s = seed >>> 0 || 1;
    return function () {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function readBool(key, fallback) {
    try {
      const v = window.localStorage.getItem(key);
      if (v === "true") return true;
      if (v === "false") return false;
    } catch (_) {}
    return fallback;
  }

  function writeBool(key, val) {
    try {
      window.localStorage.setItem(key, val ? "true" : "false");
    } catch (_) {}
  }

  function isDarkTheme() {
    return rootEl.getAttribute("data-lg-mode") === "dark";
  }

  function strokeColorFor(colorKey) {
    const c = COLORS[colorKey] || COLORS.gold;
    return isDarkTheme() ? c.dark : c.light;
  }

  function markerColorFor(colorKey) {
    const c = COLORS[colorKey] || COLORS.gold;
    return isDarkTheme() ? c.markerDark : c.markerLight;
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg, ms = 2400) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.hidden = false;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.hidden = true;
    }, ms);
  }

  function isIgnoredAnnotatorNode(node) {
    const el = node && node.nodeType === 1 ? node : node && node.parentElement;
    if (!el || !el.closest) return false;
    return Boolean(
      el.closest(
        ".vp-anno-launcher, .vp-anno-studio, .vp-anno-sel-pop, .vp-anno-card-pop, .vp-anno-drawer, .vp-anno-modal, .vp-anno-pins-layer, .vp-anno-svg-layer, .vp-anno-toast, .lg-dock, .lg-back-btn, .lg-theme-pill, .lg-backdrop, script, style, noscript"
      )
    );
  }

  /* ========================================================================
     2. Undo / Redo Snapshot History
     ======================================================================== */
  function snapshotItems() {
    return JSON.stringify({
      items: state.items,
      deletedIds: Array.from(state.deletedIds)
    });
  }

  function pushUndo() {
    const snap = snapshotItems();
    if (state.undoStack.length && state.undoStack[state.undoStack.length - 1] === snap) return;
    state.undoStack.push(snap);
    if (state.undoStack.length > 50) state.undoStack.shift();
    state.redoStack.length = 0;
    updateToolbarStates();
  }

  function restoreSnapshot(snapStr) {
    try {
      const parsed = JSON.parse(snapStr);
      state.items = Array.isArray(parsed.items) ? parsed.items : [];
      state.deletedIds = new Set(Array.isArray(parsed.deletedIds) ? parsed.deletedIds : []);
      state.updatedAt = new Date().toISOString();
      resolveAllTextRanges();
      scheduleRender();
      scheduleLocalSave();
      updateToolbarStates();
    } catch (_) {}
  }

  function undo() {
    if (!state.undoStack.length) return;
    state.redoStack.push(snapshotItems());
    const prev = state.undoStack.pop();
    restoreSnapshot(prev);
    showToast("Undid last annotation");
  }

  function redo() {
    if (!state.redoStack.length) return;
    state.undoStack.push(snapshotItems());
    const next = state.redoStack.pop();
    restoreSnapshot(next);
    showToast("Redid annotation");
  }

  /* ========================================================================
     3. W3C TextQuoteSelector + TextPositionSelector Engine
     ======================================================================== */
  function collectTextMap(root) {
    const segs = [];
    let full = "";
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        if (!node.nodeValue) return NodeFilter.FILTER_REJECT;
        if (isIgnoredAnnotatorNode(node)) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    let n;
    while ((n = walker.nextNode())) {
      const len = n.nodeValue.length;
      if (len === 0) continue;
      segs.push({ node: n, start: full.length, end: full.length + len });
      full += n.nodeValue;
    }
    return { full, segs };
  }

  function findNearestStableIdContainer(node) {
    let el = node && node.nodeType === 1 ? node : node && node.parentElement;
    while (el && el !== document.body && el !== rootEl) {
      if (el.id && !el.id.startsWith("vp-") && !el.id.startsWith("lg-")) {
        return el;
      }
      el = el.parentElement;
    }
    return document.querySelector("main") || document.querySelector("article") || document.body;
  }

  function captureTextAnchor(range) {
    if (!range || range.collapsed) return null;
    const exact = range.toString();
    if (!exact || !exact.trim()) return null;

    let container = findNearestStableIdContainer(range.commonAncestorContainer);
    if (!container.contains(range.startContainer) || !container.contains(range.endContainer)) {
      container = document.body;
    }
    const containerId = container.id || "";
    const { full, segs } = collectTextMap(container);

    // Compute exact character offsets in container
    let startOffset = -1;
    let endOffset = -1;

    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      if (s.node === range.startContainer) {
        startOffset = s.start + range.startOffset;
      }
      if (s.node === range.endContainer) {
        endOffset = s.start + range.endOffset;
      }
    }

    // Fallback if range boundary was on an Element node rather than Text node
    if (startOffset < 0 || endOffset < 0) {
      try {
        const preRange = document.createRange();
        preRange.selectNodeContents(container);
        preRange.setEnd(range.startContainer, range.startOffset);
        const idx = full.indexOf(exact, Math.max(0, preRange.toString().length - 32));
        if (idx !== -1) {
          startOffset = idx;
          endOffset = idx + exact.length;
        }
      } catch (_) {}
    }

    if (startOffset < 0) {
      const idx = full.indexOf(exact);
      if (idx === -1) return null;
      startOffset = idx;
      endOffset = idx + exact.length;
    }

    const prefix = full.slice(Math.max(0, startOffset - 36), startOffset);
    const suffix = full.slice(endOffset, Math.min(full.length, endOffset + 36));

    return {
      anchorType: "text",
      containerId,
      exact,
      prefix,
      suffix,
      startOffset,
      endOffset
    };
  }

  function offsetsToRange(segs, start, end) {
    let startNode = null, startOff = 0, endNode = null, endOff = 0;
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      if (!startNode && start >= s.start && start <= s.end) {
        startNode = s.node;
        startOff = start - s.start;
      }
      if (end >= s.start && end <= s.end) {
        endNode = s.node;
        endOff = end - s.start;
        if (startNode) break;
      }
    }
    if (!startNode || !endNode) return null;
    try {
      const r = document.createRange();
      r.setStart(startNode, startOff);
      r.setEnd(endNode, endOff);
      return r;
    } catch (_) {
      return null;
    }
  }

  function resolveTextAnchor(anchor) {
    if (!anchor || !anchor.exact) return null;
    const roots = [];
    if (anchor.containerId) {
      const byId = document.getElementById(anchor.containerId);
      if (byId) roots.push(byId);
    }
    roots.push(document.body);

    for (let rIdx = 0; rIdx < roots.length; rIdx++) {
      const { full, segs } = collectTextMap(roots[rIdx]);
      if (!full) continue;

      // 1. Fast exact offset check
      if (
        typeof anchor.startOffset === "number" &&
        typeof anchor.endOffset === "number" &&
        full.slice(anchor.startOffset, anchor.endOffset) === anchor.exact
      ) {
        const fastRange = offsetsToRange(segs, anchor.startOffset, anchor.endOffset);
        if (fastRange) return fastRange;
      }

      // 2. Context-scored exact quote search
      let bestIdx = -1;
      let bestScore = -1;
      let searchFrom = 0;
      while (searchFrom <= full.length) {
        const idx = full.indexOf(anchor.exact, searchFrom);
        if (idx === -1) break;
        let score = 0;
        if (anchor.prefix) {
          const preActual = full.slice(Math.max(0, idx - anchor.prefix.length), idx);
          for (let k = 1; k <= Math.min(preActual.length, anchor.prefix.length); k++) {
            if (preActual[preActual.length - k] === anchor.prefix[anchor.prefix.length - k]) score += 2;
            else break;
          }
        }
        if (anchor.suffix) {
          const sufActual = full.slice(idx + anchor.exact.length, idx + anchor.exact.length + anchor.suffix.length);
          for (let k = 0; k < Math.min(sufActual.length, anchor.suffix.length); k++) {
            if (sufActual[k] === anchor.suffix[k]) score += 2;
            else break;
          }
        }
        if (typeof anchor.startOffset === "number") {
          score -= Math.min(25, Math.abs(idx - anchor.startOffset) / 200);
        }
        if (score > bestScore) {
          bestScore = score;
          bestIdx = idx;
        }
        searchFrom = idx + 1;
      }

      if (bestIdx !== -1) {
        const ctxRange = offsetsToRange(segs, bestIdx, bestIdx + anchor.exact.length);
        if (ctxRange) return ctxRange;
      }
    }
    return null;
  }

  function resolveAllTextRanges() {
    resolvedRanges.clear();
    for (let i = 0; i < state.items.length; i++) {
      const it = state.items[i];
      if (it.anchor && it.anchor.anchorType === "text") {
        const r = resolveTextAnchor(it.anchor);
        if (r) resolvedRanges.set(it.id, r);
      }
    }
  }

  function mergeLineClientRects(rectList) {
    const raw = [];
    for (let i = 0; i < rectList.length; i++) {
      const r = rectList[i];
      if (r.width > 0.5 && r.height > 0.5) {
        raw.push({ left: r.left, top: r.top, right: r.right, bottom: r.bottom });
      }
    }
    if (!raw.length) return [];
    raw.sort((a, b) => (Math.abs(a.top - b.top) > 6 ? a.top - b.top : a.left - b.left));
    const merged = [raw[0]];
    for (let i = 1; i < raw.length; i++) {
      const cur = raw[i];
      const prev = merged[merged.length - 1];
      const prevMidY = (prev.top + prev.bottom) * 0.5;
      const curMidY = (cur.top + cur.bottom) * 0.5;
      if (Math.abs(curMidY - prevMidY) <= 8 && cur.left <= prev.right + 14) {
        prev.left = Math.min(prev.left, cur.left);
        prev.top = Math.min(prev.top, cur.top);
        prev.right = Math.max(prev.right, cur.right);
        prev.bottom = Math.max(prev.bottom, cur.bottom);
      } else {
        merged.push(cur);
      }
    }
    return merged;
  }

  /* ========================================================================
     4. Semantic Block Anchor Engine (Reflow-Safe Ink, Shapes & Pins)
     ======================================================================== */
  const ANCHOR_BLOCK_SEL = [
    ".lab", ".story-lab", ".callout", ".panel", ".card", ".p-card",
    ".eq-box", ".official", ".official-figure", ".stat-card", ".glossary-card",
    ".summary-card", ".example", ".decision", "figure", "table", "pre",
    "blockquote", "p", "li", "h1", "h2", "h3", "h4", "section", "article", "main"
  ].join(",");

  function buildDeterministicSelector(el) {
    if (!el || el === document.body || el === rootEl) return "body";
    if (el.id && !el.id.startsWith("vp-") && !el.id.startsWith("lg-")) {
      return "#" + CSS.escape(el.id);
    }
    const parts = [];
    let cur = el;
    while (cur && cur !== document.body && cur !== rootEl) {
      if (cur.id && !cur.id.startsWith("vp-") && !cur.id.startsWith("lg-")) {
        parts.unshift("#" + CSS.escape(cur.id));
        break;
      }
      const tag = cur.tagName.toLowerCase();
      let nth = 1;
      let sib = cur.previousElementSibling;
      while (sib) {
        if (sib.tagName === cur.tagName && !isIgnoredAnnotatorNode(sib)) nth++;
        sib = sib.previousElementSibling;
      }
      parts.unshift(`${tag}:nth-of-type(${nth})`);
      cur = cur.parentElement;
    }
    return parts.length ? parts.join(" > ") : "body";
  }

  function resolveAnchorElement(selector) {
    if (!selector || selector === "body") return document.body;
    const cached = anchorElCache.get(selector);
    if (cached && cached.isConnected) return cached;
    try {
      const found = document.querySelector(selector);
      if (found) {
        anchorElCache.set(selector, found);
        return found;
      }
    } catch (_) {}
    return document.body;
  }

  function pickAnchorAtPoint(clientX, clientY) {
    const els = document.elementsFromPoint(clientX, clientY);
    for (let i = 0; i < els.length; i++) {
      const el = els[i];
      if (el === liveCanvas || isIgnoredAnnotatorNode(el)) continue;
      if (el === document.body || el === rootEl) continue;
      const block = el.closest ? el.closest(ANCHOR_BLOCK_SEL) : null;
      const candidate = block && !isIgnoredAnnotatorNode(block) ? block : el;
      const r = candidate.getBoundingClientRect();
      if (r.width >= 48 && r.height >= 16) {
        return {
          el: candidate,
          selector: buildDeterministicSelector(candidate),
          rect: r
        };
      }
    }
    const bodyRect = document.body.getBoundingClientRect();
    return {
      el: document.body,
      selector: "body",
      rect: {
        left: bodyRect.left,
        top: bodyRect.top,
        width: Math.max(320, document.documentElement.scrollWidth),
        height: Math.max(400, document.documentElement.scrollHeight)
      }
    };
  }

  function getAnchorDocBox(selector) {
    const el = resolveAnchorElement(selector);
    if (!el || el === document.body) {
      return {
        left: 0,
        top: 0,
        width: Math.max(320, document.documentElement.scrollWidth),
        height: Math.max(400, document.documentElement.scrollHeight)
      };
    }
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return null; // hidden inside closed <details> or inactive tab
    return {
      left: r.left + window.scrollX,
      top: r.top + window.scrollY,
      width: r.width,
      height: r.height
    };
  }

  /* ========================================================================
     5. Vector & Pressure-Sensitive Ink Path Generators
     ======================================================================== */
  function round4(n) {
    return Math.round(n * 10000) / 10000;
  }

  function simplifyPoints(pts, tolPx) {
    if (pts.length <= 3) return pts;
    const sqTol = tolPx * tolPx;
    const out = [pts[0]];
    let prev = pts[0];
    for (let i = 1; i < pts.length - 1; i++) {
      const dx = pts[i].x - prev.x;
      const dy = pts[i].y - prev.y;
      if (dx * dx + dy * dy >= sqTol) {
        out.push(pts[i]);
        prev = pts[i];
      }
    }
    out.push(pts[pts.length - 1]);
    return out;
  }

  function buildSmoothCenterlineSvgPath(docPts) {
    if (!docPts.length) return "";
    if (docPts.length === 1) {
      const p = docPts[0];
      return `M ${p.x.toFixed(1)} ${p.y.toFixed(1)} l 0.2 0.2`;
    }
    let d = `M ${docPts[0].x.toFixed(1)} ${docPts[0].y.toFixed(1)}`;
    for (let i = 1; i < docPts.length - 1; i++) {
      const mx = (docPts[i].x + docPts[i + 1].x) * 0.5;
      const my = (docPts[i].y + docPts[i + 1].y) * 0.5;
      d += ` Q ${docPts[i].x.toFixed(1)} ${docPts[i].y.toFixed(1)} ${mx.toFixed(1)} ${my.toFixed(1)}`;
    }
    const last = docPts[docPts.length - 1];
    d += ` L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
    return d;
  }

  function buildVariablePressurePolygonPath(docPts, baseWidth) {
    if (docPts.length < 3) return null;
    let minP = 1, maxP = 0;
    for (let i = 0; i < docPts.length; i++) {
      const p = docPts[i].p ?? 0.5;
      if (p < minP) minP = p;
      if (p > maxP) maxP = p;
    }
    // Only use variable-width outline when genuine PenTablet pressure variation exists
    if (maxP - minP < 0.07) return null;

    const leftSide = [];
    const rightSide = [];
    for (let i = 0; i < docPts.length; i++) {
      const cur = docPts[i];
      const prev = docPts[Math.max(0, i - 1)];
      const next = docPts[Math.min(docPts.length - 1, i + 1)];
      let tx = next.x - prev.x;
      let ty = next.y - prev.y;
      const len = Math.hypot(tx, ty) || 1;
      const nx = -ty / len;
      const ny = tx / len;
      const radius = Math.max(0.75, baseWidth * (0.28 + 0.62 * (cur.p ?? 0.5)));
      leftSide.push({ x: cur.x + nx * radius, y: cur.y + ny * radius });
      rightSide.push({ x: cur.x - nx * radius, y: cur.y - ny * radius });
    }

    let d = `M ${leftSide[0].x.toFixed(1)} ${leftSide[0].y.toFixed(1)}`;
    for (let i = 1; i < leftSide.length; i++) {
      d += ` L ${leftSide[i].x.toFixed(1)} ${leftSide[i].y.toFixed(1)}`;
    }
    for (let i = rightSide.length - 1; i >= 0; i--) {
      d += ` L ${rightSide[i].x.toFixed(1)} ${rightSide[i].y.toFixed(1)}`;
    }
    return d + " Z";
  }

  function buildSketchyRectPath(x, y, w, h, seed) {
    const rnd = seededRand(seed);
    const j = () => (rnd() - 0.5) * 2.6;
    const x2 = x + w, y2 = y + h;
    return [
      `M ${(x + j()).toFixed(1)} ${(y + j()).toFixed(1)}`,
      `Q ${(x + w * 0.5).toFixed(1)} ${(y + j()).toFixed(1)} ${(x2 + j()).toFixed(1)} ${(y + j()).toFixed(1)}`,
      `Q ${(x2 + j()).toFixed(1)} ${(y + h * 0.5).toFixed(1)} ${(x2 + j()).toFixed(1)} ${(y2 + j()).toFixed(1)}`,
      `Q ${(x + w * 0.5).toFixed(1)} ${(y2 + j()).toFixed(1)} ${(x + j()).toFixed(1)} ${(y2 + j()).toFixed(1)}`,
      `Q ${(x + j()).toFixed(1)} ${(y + h * 0.5).toFixed(1)} ${(x + j()).toFixed(1)} ${(y + j()).toFixed(1)}`
    ].join(" ");
  }

  function buildSketchyEllipsePath(cx, cy, rx, ry, seed) {
    const rnd = seededRand(seed);
    const steps = 14;
    let d = "";
    for (let i = 0; i <= steps + 1; i++) {
      const ang = (i / steps) * Math.PI * 2 - 0.35;
      const drx = rx * (1 + (rnd() - 0.5) * 0.045);
      const dry = ry * (1 + (rnd() - 0.5) * 0.055);
      const px = cx + Math.cos(ang) * drx;
      const py = cy + Math.sin(ang) * dry;
      d += (i === 0 ? "M " : " L ") + px.toFixed(1) + " " + py.toFixed(1);
    }
    return d;
  }

  function buildWavyLinePath(x1, x2, y) {
    const amp = 1.85;
    const step = 5.5;
    let d = `M ${x1.toFixed(1)} ${y.toFixed(1)}`;
    let up = true;
    for (let x = x1 + step; x <= x2; x += step) {
      const cx = x - step * 0.5;
      const cy = y + (up ? -amp : amp);
      d += ` Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)}`;
      up = !up;
    }
    return d;
  }

  function buildArrowPath(x1, y1, x2, y2) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const headLen = Math.min(16, Math.max(9, Math.hypot(x2 - x1, y2 - y1) * 0.24));
    const a1 = ang - Math.PI * 0.82;
    const a2 = ang + Math.PI * 0.82;
    const hx1 = x2 + Math.cos(a1) * headLen;
    const hy1 = y2 + Math.sin(a1) * headLen;
    const hx2 = x2 + Math.cos(a2) * headLen;
    const hy2 = y2 + Math.sin(a2) * headLen;
    return `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} M ${hx1.toFixed(1)} ${hy1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} L ${hx2.toFixed(1)} ${hy2.toFixed(1)}`;
  }

  /* ========================================================================
     6. Rendering Engine (CSS.highlights + Document SVG + Margin Pins)
     ======================================================================== */
  function scheduleRender() {
    if (renderRaf !== null) return;
    renderRaf = window.requestAnimationFrame(() => {
      renderRaf = null;
      renderAll();
    });
  }

  function clearCssHighlights() {
    if (!("highlights" in window.CSS)) return;
    COLOR_KEYS.forEach(c => {
      window.CSS.highlights.delete("vp-hl-" + c);
    });
  }

  function renderAll() {
    if (!svgLayer || !pinsLayer) return;

    rootEl.setAttribute("data-vp-anno-hidden", state.visible ? "false" : "true");

    // Reset SVG dimensions before measuring document so svgLayer never locks
    // scrollWidth or scrollHeight open after viewport shrink or theme reflow!
    svgLayer.setAttribute("width", "0");
    svgLayer.setAttribute("height", "0");
    const docW = document.documentElement.clientWidth;
    const docH = Math.max(document.documentElement.clientHeight, document.documentElement.scrollHeight);
    svgLayer.setAttribute("width", String(docW));
    svgLayer.setAttribute("height", String(docH));
    svgLayer.setAttribute("viewBox", `0 0 ${docW} ${docH}`);

    if (!state.visible) {
      clearCssHighlights();
      svgLayer.innerHTML = "";
      pinsLayer.innerHTML = "";
      updateLauncherCounts();
      return;
    }

    const supportsCssHl = "highlights" in window.CSS && typeof window.Highlight === "function";
    const hlBuckets = {};
    COLOR_KEYS.forEach(c => { hlBuckets[c] = []; });

    const svgParts = [];
    const pinFrag = document.createDocumentFragment();

    const scrollX = window.scrollX;
    const scrollY = window.scrollY;

    for (let i = 0; i < state.items.length; i++) {
      const it = state.items[i];
      const seed = hashSeed(it.id);
      const stroke = strokeColorFor(it.color || "gold");
      const markerCol = markerColorFor(it.color || "gold");
      const sz = STROKE_SIZES[it.sizeKey || "M"] || STROKE_SIZES.M;

      // A. Text-Anchored Annotations
      if (it.anchor && it.anchor.anchorType === "text") {
        let r = resolvedRanges.get(it.id);
        if (!r || !r.startContainer || !r.startContainer.isConnected) {
          r = resolveTextAnchor(it.anchor);
          if (r) resolvedRanges.set(it.id, r);
        }
        if (!r) continue;

        const styleKind = it.style || "highlight";
        if (styleKind === "highlight" && supportsCssHl) {
          const bucketKey = COLORS[it.color] && it.color !== "ink" ? it.color : "gold";
          hlBuckets[bucketKey].push(r);
        }

        const lineRects = mergeLineClientRects(r.getClientRects());
        if (!lineRects.length) continue;

        if (styleKind === "highlight" && !supportsCssHl) {
          lineRects.forEach(lr => {
            svgParts.push(
              `<rect data-anno-id="${it.id}" x="${(lr.left + scrollX - 1).toFixed(1)}" y="${(lr.top + scrollY).toFixed(1)}" width="${(lr.right - lr.left + 2).toFixed(1)}" height="${(lr.bottom - lr.top).toFixed(1)}" rx="3" fill="${markerCol}" />`
            );
          });
        } else if (styleKind === "underline") {
          lineRects.forEach(lr => {
            const y = lr.bottom + scrollY + 1.5;
            svgParts.push(
              `<line data-anno-id="${it.id}" x1="${(lr.left + scrollX).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(lr.right + scrollX).toFixed(1)}" y2="${y.toFixed(1)}" stroke="${stroke}" stroke-width="2.3" stroke-linecap="round" />`
            );
          });
        } else if (styleKind === "wavy") {
          lineRects.forEach(lr => {
            const d = buildWavyLinePath(lr.left + scrollX, lr.right + scrollX, lr.bottom + scrollY + 2);
            svgParts.push(
              `<path data-anno-id="${it.id}" d="${d}" fill="none" stroke="${stroke}" stroke-width="2" stroke-linecap="round" />`
            );
          });
        } else if (styleKind === "text-box") {
          lineRects.forEach((lr, idx) => {
            const d = buildSketchyRectPath(
              lr.left + scrollX - 3,
              lr.top + scrollY - 2,
              lr.right - lr.left + 6,
              lr.bottom - lr.top + 4,
              seed + idx
            );
            svgParts.push(
              `<path data-anno-id="${it.id}" d="${d}" fill="none" stroke="${stroke}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />`
            );
          });
        } else if (styleKind === "text-circle") {
          lineRects.forEach((lr, idx) => {
            const cx = (lr.left + lr.right) * 0.5 + scrollX;
            const cy = (lr.top + lr.bottom) * 0.5 + scrollY;
            const rx = (lr.right - lr.left) * 0.5 + 7;
            const ry = (lr.bottom - lr.top) * 0.5 + 5;
            const d = buildSketchyEllipsePath(cx, cy, rx, ry, seed + idx);
            svgParts.push(
              `<path data-anno-id="${it.id}" d="${d}" fill="none" stroke="${stroke}" stroke-width="2.2" stroke-linecap="round" />`
            );
          });
        }

        // Margin Badge Pin if Note or Question attached
        if ((it.note && it.note.trim()) || it.kind === "question") {
          const first = lineRects[0];
          const pin = createPinButton(
            it,
            Math.min(docW - 18, first.right + scrollX + 12),
            first.top + scrollY + 2
          );
          pinFrag.appendChild(pin);
        }
        continue;
      }

      // B. Spatial Block-Anchored Annotations (Pen, Marker, Shapes, Standalone Pins)
      if (it.anchor && it.anchor.anchorType === "element") {
        const box = getAnchorDocBox(it.anchor.selector);
        if (!box) continue;

        if (it.kind === "ink" || it.kind === "marker") {
          const pts = (it.points || []).map(pt => ({
            x: box.left + pt[0] * box.width,
            y: box.top + pt[1] * box.height,
            p: pt[2] !== undefined ? pt[2] : 0.5
          }));
          if (!pts.length) continue;

          if (it.kind === "marker") {
            const d = buildSmoothCenterlineSvgPath(pts);
            svgParts.push(
              `<path data-anno-id="${it.id}" d="${d}" fill="none" stroke="${markerCol}" stroke-width="${sz.marker}" stroke-linecap="round" stroke-linejoin="round" />`
            );
          } else {
            const polyD = buildVariablePressurePolygonPath(pts, sz.pen);
            if (polyD) {
              svgParts.push(`<path data-anno-id="${it.id}" d="${polyD}" fill="${stroke}" stroke="none" />`);
            } else {
              const d = buildSmoothCenterlineSvgPath(pts);
              svgParts.push(
                `<path data-anno-id="${it.id}" d="${d}" fill="none" stroke="${stroke}" stroke-width="${sz.pen}" stroke-linecap="round" stroke-linejoin="round" />`
              );
            }
          }
        } else if (it.kind === "shape") {
          const x1 = box.left + it.rx1 * box.width;
          const y1 = box.top + it.ry1 * box.height;
          const x2 = box.left + it.rx2 * box.width;
          const y2 = box.top + it.ry2 * box.height;
          const minX = Math.min(x1, x2), minY = Math.min(y1, y2);
          const w = Math.max(4, Math.abs(x2 - x1)), h = Math.max(4, Math.abs(y2 - y1));

          if (it.shape === "box") {
            const d = buildSketchyRectPath(minX, minY, w, h, seed);
            svgParts.push(
              `<path data-anno-id="${it.id}" d="${d}" fill="none" stroke="${stroke}" stroke-width="${sz.shape}" stroke-linecap="round" stroke-linejoin="round" />`
            );
          } else if (it.shape === "circle") {
            const d = buildSketchyEllipsePath(minX + w * 0.5, minY + h * 0.5, w * 0.5, h * 0.5, seed);
            svgParts.push(
              `<path data-anno-id="${it.id}" d="${d}" fill="none" stroke="${stroke}" stroke-width="${sz.shape}" stroke-linecap="round" />`
            );
          } else if (it.shape === "arrow") {
            const d = buildArrowPath(x1, y1, x2, y2);
            svgParts.push(
              `<path data-anno-id="${it.id}" d="${d}" fill="none" stroke="${stroke}" stroke-width="${sz.shape}" stroke-linecap="round" stroke-linejoin="round" />`
            );
          }

          if ((it.note && it.note.trim()) || it.isQuestion) {
            pinFrag.appendChild(createPinButton(it, minX + w + 8, minY));
          }
        } else if (it.kind === "pin") {
          const px = box.left + it.rx * box.width;
          const py = box.top + it.ry * box.height;
          pinFrag.appendChild(createPinButton(it, px, py));
        }
      }
    }

    if (supportsCssHl) {
      COLOR_KEYS.forEach(c => {
        const key = "vp-hl-" + c;
        if (hlBuckets[c] && hlBuckets[c].length) {
          window.CSS.highlights.set(key, new window.Highlight(...hlBuckets[c]));
        } else {
          window.CSS.highlights.delete(key);
        }
      });
    }

    svgLayer.innerHTML = svgParts.join("");
    pinsLayer.innerHTML = "";
    pinsLayer.appendChild(pinFrag);
    updateLauncherCounts();
    if (state.drawerOpen) renderDrawerList();
  }

  function createPinButton(item, docX, docY) {
    const isQ = item.kind === "question" || item.pinType === "question" || item.isQuestion;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "vp-anno-pin";
    btn.dataset.annoId = item.id;
    btn.dataset.kind = isQ ? "question" : "note";
    if (item.resolved) btn.dataset.resolved = "true";
    btn.style.left = `${docX.toFixed(1)}px`;
    btn.style.top = `${docY.toFixed(1)}px`;
    btn.textContent = isQ ? (item.resolved ? "✓?" : "?") : "📝";
    btn.title = (item.note || (isQ ? "Question to explore" : "Sticky note")).slice(0, 140);
    btn.addEventListener("click", e => {
      e.stopPropagation();
      openInspectorCard(item.id, e.clientX, e.clientY);
    });
    return btn;
  }

  /* ========================================================================
     7. Hit-Testing for Eraser & Clicking Existing Highlights
     ======================================================================== */
  function hitTestAnnotationAtViewport(clientX, clientY) {
    const docX = clientX + window.scrollX;
    const docY = clientY + window.scrollY;

    // 1. Check spatial strokes, shapes & pins first (topmost last)
    for (let i = state.items.length - 1; i >= 0; i--) {
      const it = state.items[i];
      if (!it.anchor || it.anchor.anchorType !== "element") continue;
      const box = getAnchorDocBox(it.anchor.selector);
      if (!box) continue;

      if (it.kind === "pin") {
        const px = box.left + it.rx * box.width;
        const py = box.top + it.ry * box.height;
        if (Math.hypot(docX - px, docY - py) <= 18) return it;
      } else if (it.kind === "ink" || it.kind === "marker") {
        const hitRadius = it.kind === "marker" ? 18 : 12;
        const pts = it.points || [];
        for (let k = 0; k < pts.length; k++) {
          const px = box.left + pts[k][0] * box.width;
          const py = box.top + pts[k][1] * box.height;
          if (Math.hypot(docX - px, docY - py) <= hitRadius) return it;
        }
      } else if (it.kind === "shape") {
        const x1 = box.left + it.rx1 * box.width;
        const y1 = box.top + it.ry1 * box.height;
        const x2 = box.left + it.rx2 * box.width;
        const y2 = box.top + it.ry2 * box.height;
        const minX = Math.min(x1, x2) - 10, maxX = Math.max(x1, x2) + 10;
        const minY = Math.min(y1, y2) - 10, maxY = Math.max(y1, y2) + 10;
        if (docX >= minX && docX <= maxX && docY >= minY && docY <= maxY) {
          if (it.shape === "arrow") {
            const dist = pointToSegmentDist(docX, docY, x1, y1, x2, y2);
            if (dist <= 12) return it;
          } else {
            const nearBorder =
              Math.abs(docX - Math.min(x1, x2)) <= 12 ||
              Math.abs(docX - Math.max(x1, x2)) <= 12 ||
              Math.abs(docY - Math.min(y1, y2)) <= 12 ||
              Math.abs(docY - Math.max(y1, y2)) <= 12;
            if (nearBorder) return it;
          }
        }
      }
    }

    // 2. Check text highlights / underlines
    for (let i = state.items.length - 1; i >= 0; i--) {
      const it = state.items[i];
      if (!it.anchor || it.anchor.anchorType !== "text") continue;
      const r = resolvedRanges.get(it.id);
      if (!r) continue;
      const rects = r.getClientRects();
      for (let k = 0; k < rects.length; k++) {
        const rc = rects[k];
        if (
          clientX >= rc.left - 3 &&
          clientX <= rc.right + 3 &&
          clientY >= rc.top - 3 &&
          clientY <= rc.bottom + 3
        ) {
          return it;
        }
      }
    }
    return null;
  }

  function pointToSegmentDist(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1, dy = y2 - y1;
    const lenSq = dx * dx + dy * dy;
    if (lenSq === 0) return Math.hypot(px - x1, py - y1);
    const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }

  function deleteItemById(id, recordUndo = true) {
    const idx = state.items.findIndex(x => x.id === id);
    if (idx === -1) return false;
    if (recordUndo) pushUndo();
    state.items.splice(idx, 1);
    state.deletedIds.add(id);
    resolvedRanges.delete(id);
    state.updatedAt = new Date().toISOString();
    scheduleRender();
    scheduleLocalSave();
    return true;
  }

  /* ========================================================================
     8. Live PointerEvent Engine (Mouse + 240Hz PenTablet Stylus + Auto-Pen)
     ======================================================================== */
  let activeSession = null;

  function resizeLiveCanvas() {
    if (!liveCanvas) return;
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const w = window.innerWidth;
    const h = window.innerHeight;
    if (liveCanvas.width !== Math.round(w * dpr) || liveCanvas.height !== Math.round(h * dpr)) {
      liveCanvas.width = Math.round(w * dpr);
      liveCanvas.height = Math.round(h * dpr);
      liveCtx = liveCanvas.getContext("2d");
      if (liveCtx) liveCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }

  function clearLiveCanvas() {
    if (!liveCtx || !liveCanvas) return;
    liveCtx.clearRect(0, 0, window.innerWidth, window.innerHeight);
  }

  function drawLivePreview() {
    if (!activeSession || !liveCtx) return;
    clearLiveCanvas();
    const { effectiveTool, rawPts } = activeSession;
    if (!rawPts.length) return;

    const stroke = strokeColorFor(state.color);
    const markerCol = markerColorFor(state.color);
    const sz = STROKE_SIZES[state.sizeKey] || STROKE_SIZES.M;

    liveCtx.save();
    liveCtx.lineCap = "round";
    liveCtx.lineJoin = "round";

    if (effectiveTool === "pen") {
      liveCtx.strokeStyle = stroke;
      for (let i = 1; i < rawPts.length; i++) {
        const a = rawPts[i - 1];
        const b = rawPts[i];
        const p = b.p ?? 0.5;
        liveCtx.lineWidth = activeSession.isPen
          ? Math.max(1.2, sz.pen * (0.55 + 0.9 * p))
          : sz.pen;
        liveCtx.beginPath();
        liveCtx.moveTo(a.x, a.y);
        liveCtx.lineTo(b.x, b.y);
        liveCtx.stroke();
      }
    } else if (effectiveTool === "marker") {
      liveCtx.strokeStyle = markerCol;
      liveCtx.lineWidth = sz.marker;
      liveCtx.beginPath();
      liveCtx.moveTo(rawPts[0].x, rawPts[0].y);
      for (let i = 1; i < rawPts.length; i++) {
        liveCtx.lineTo(rawPts[i].x, rawPts[i].y);
      }
      liveCtx.stroke();
    } else if (effectiveTool === "box" || effectiveTool === "circle" || effectiveTool === "arrow") {
      const p0 = rawPts[0];
      const p1 = rawPts[rawPts.length - 1];
      liveCtx.strokeStyle = stroke;
      liveCtx.lineWidth = sz.shape;
      liveCtx.setLineDash([5, 3]);
      if (effectiveTool === "box") {
        liveCtx.strokeRect(
          Math.min(p0.x, p1.x),
          Math.min(p0.y, p1.y),
          Math.abs(p1.x - p0.x),
          Math.abs(p1.y - p0.y)
        );
      } else if (effectiveTool === "circle") {
        liveCtx.beginPath();
        liveCtx.ellipse(
          (p0.x + p1.x) * 0.5,
          (p0.y + p1.y) * 0.5,
          Math.max(2, Math.abs(p1.x - p0.x) * 0.5),
          Math.max(2, Math.abs(p1.y - p0.y) * 0.5),
          0,
          0,
          Math.PI * 2
        );
        liveCtx.stroke();
      } else if (effectiveTool === "arrow") {
        const d = new Path2D(buildArrowPath(p0.x, p0.y, p1.x, p1.y));
        liveCtx.setLineDash([]);
        liveCtx.stroke(d);
      }
    }
    liveCtx.restore();
  }

  function startDrawingPointerSession(e, forcedTool) {
    if (e.button !== 0 && e.button !== 5 && !(e.buttons & 32)) return;
    resizeLiveCanvas();

    const isBarrelEraser = (e.buttons & 32) !== 0 || e.button === 5;
    const effectiveTool = isBarrelEraser ? "eraser" : (forcedTool || state.tool);

    if (effectiveTool === "note" || effectiveTool === "question") {
      e.preventDefault();
      const picked = pickAnchorAtPoint(e.clientX, e.clientY);
      const rx = round4((e.clientX - picked.rect.left) / Math.max(1, picked.rect.width));
      const ry = round4((e.clientY - picked.rect.top) / Math.max(1, picked.rect.height));
      pushUndo();
      const newPin = {
        id: uid(),
        kind: "pin",
        pinType: effectiveTool === "question" ? "question" : "note",
        isQuestion: effectiveTool === "question",
        resolved: false,
        color: state.color,
        note: "",
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        anchor: {
          anchorType: "element",
          selector: picked.selector
        },
        rx,
        ry
      };
      state.items.push(newPin);
      state.updatedAt = newPin.updatedAt;
      if (!state.visible) setVisibility(true);
      scheduleRender();
      scheduleLocalSave();
      openInspectorCard(newPin.id, e.clientX, e.clientY, true);
      return;
    }

    e.preventDefault();
    closePopovers();
    rootEl.setAttribute("data-vp-drawing-now", "true");

    const picked = pickAnchorAtPoint(e.clientX, e.clientY);
    const initPressure = e.pointerType === "pen" ? (e.pressure > 0 ? e.pressure : 0.5) : 0.5;

    activeSession = {
      pointerId: e.pointerId,
      isPen: e.pointerType === "pen",
      effectiveTool,
      anchorSelector: picked.selector,
      anchorRect: picked.rect,
      erasedAny: false,
      rawPts: [{ x: e.clientX, y: e.clientY, p: initPressure }]
    };

    try {
      liveCanvas.setPointerCapture(e.pointerId);
    } catch (_) {}

    if (effectiveTool === "eraser") {
      const hit = hitTestAnnotationAtViewport(e.clientX, e.clientY);
      if (hit) {
        if (!activeSession.erasedAny) {
          pushUndo();
          activeSession.erasedAny = true;
        }
        deleteItemById(hit.id, false);
      }
    } else {
      drawLivePreview();
    }
  }

  function moveDrawingPointerSession(e) {
    if (!activeSession || e.pointerId !== activeSession.pointerId) return;
    e.preventDefault();

    const events = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : [e];
    const list = events && events.length ? events : [e];

    for (let i = 0; i < list.length; i++) {
      const ev = list[i];
      if (activeSession.effectiveTool === "eraser") {
        const hit = hitTestAnnotationAtViewport(ev.clientX, ev.clientY);
        if (hit) {
          if (!activeSession.erasedAny) {
            pushUndo();
            activeSession.erasedAny = true;
          }
          deleteItemById(hit.id, false);
        }
      } else {
        const p = activeSession.isPen ? (ev.pressure > 0 ? ev.pressure : 0.5) : 0.5;
        const prev = activeSession.rawPts[activeSession.rawPts.length - 1];
        if (!prev || Math.hypot(ev.clientX - prev.x, ev.clientY - prev.y) >= 1.1) {
          activeSession.rawPts.push({ x: ev.clientX, y: ev.clientY, p });
        }
      }
    }

    if (activeSession.effectiveTool !== "eraser") {
      drawLivePreview();
    }
  }

  function endDrawingPointerSession(e) {
    if (!activeSession || e.pointerId !== activeSession.pointerId) return;
    const sess = activeSession;
    activeSession = null;
    rootEl.removeAttribute("data-vp-drawing-now");
    clearLiveCanvas();

    try {
      if (liveCanvas.hasPointerCapture(e.pointerId)) {
        liveCanvas.releasePointerCapture(e.pointerId);
      }
    } catch (_) {}

    if (sess.effectiveTool === "eraser") return;
    if (!sess.rawPts.length) return;

    // Re-read current anchor rect so any minor scroll is accounted for cleanly
    const el = resolveAnchorElement(sess.anchorSelector);
    const rect =
      el && el !== document.body
        ? el.getBoundingClientRect()
        : {
            left: -window.scrollX,
            top: -window.scrollY,
            width: Math.max(320, document.documentElement.scrollWidth),
            height: Math.max(400, document.documentElement.scrollHeight)
          };

    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);

    if (sess.effectiveTool === "pen" || sess.effectiveTool === "marker") {
      const simplified = simplifyPoints(sess.rawPts, sess.effectiveTool === "marker" ? 2.4 : 1.35);
      if (simplified.length === 1 && !sess.isPen) return; // ignore accidental stray mouse click
      const normPts = simplified.map(pt => [
        round4((pt.x - rect.left) / w),
        round4((pt.y - rect.top) / h),
        Math.round((pt.p ?? 0.5) * 100) / 100
      ]);

      pushUndo();
      const now = new Date().toISOString();
      state.items.push({
        id: uid(),
        kind: sess.effectiveTool === "marker" ? "marker" : "ink",
        color: state.color,
        sizeKey: state.sizeKey,
        createdAt: now,
        updatedAt: now,
        anchor: {
          anchorType: "element",
          selector: sess.anchorSelector
        },
        points: normPts
      });
      state.updatedAt = now;
      if (!state.visible) setVisibility(true);
      scheduleRender();
      scheduleLocalSave();
    } else if (
      sess.effectiveTool === "box" ||
      sess.effectiveTool === "circle" ||
      sess.effectiveTool === "arrow"
    ) {
      const p0 = sess.rawPts[0];
      const p1 = sess.rawPts[sess.rawPts.length - 1];
      if (Math.hypot(p1.x - p0.x, p1.y - p0.y) < 8) return;

      pushUndo();
      const now = new Date().toISOString();
      state.items.push({
        id: uid(),
        kind: "shape",
        shape: sess.effectiveTool,
        color: state.color,
        sizeKey: state.sizeKey,
        note: "",
        isQuestion: false,
        resolved: false,
        createdAt: now,
        updatedAt: now,
        anchor: {
          anchorType: "element",
          selector: sess.anchorSelector
        },
        rx1: round4((p0.x - rect.left) / w),
        ry1: round4((p0.y - rect.top) / h),
        rx2: round4((p1.x - rect.left) / w),
        ry2: round4((p1.y - rect.top) / h)
      });
      state.updatedAt = now;
      if (!state.visible) setVisibility(true);
      scheduleRender();
      scheduleLocalSave();
    }
  }

  /* ========================================================================
     9. Text Selection Handling & Quick-Highlight Actions
     ======================================================================== */
  function createTextAnnotationFromRange(range, styleKind, extra = {}) {
    const anchor = captureTextAnchor(range);
    if (!anchor) return null;

    pushUndo();
    const now = new Date().toISOString();
    const item = {
      id: uid(),
      kind: extra.kind || "text",
      style: styleKind || "highlight",
      color: extra.color || state.color,
      note: extra.note || "",
      resolved: false,
      createdAt: now,
      updatedAt: now,
      anchor
    };
    state.items.push(item);
    resolvedRanges.set(item.id, range.cloneRange());
    state.updatedAt = now;
    if (!state.visible) setVisibility(true);
    scheduleRender();
    scheduleLocalSave();
    return item;
  }

  function handleSelectionCheck() {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
      if (selPopEl) selPopEl.hidden = true;
      pendingSelectionRange = null;
      return;
    }

    const r = sel.getRangeAt(0);
    const txt = r.toString().trim();
    if (!txt || isIgnoredAnnotatorNode(r.commonAncestorContainer)) {
      if (selPopEl) selPopEl.hidden = true;
      pendingSelectionRange = null;
      return;
    }

    // If user is in dedicated instant-apply text tool (highlight / underline / wavy), apply immediately!
    if (
      state.studioOpen &&
      (state.tool === "highlight" || state.tool === "underline" || state.tool === "wavy")
    ) {
      const styleMap = { highlight: "highlight", underline: "underline", wavy: "wavy" };
      const cloned = r.cloneRange();
      sel.removeAllRanges();
      createTextAnnotationFromRange(cloned, styleMap[state.tool]);
      if (selPopEl) selPopEl.hidden = true;
      return;
    }

    // Otherwise show floating quick-selection bar right above selected text!
    pendingSelectionRange = r.cloneRange();
    const rect = r.getBoundingClientRect();
    if (!rect || (rect.width === 0 && rect.height === 0)) return;

    selPopEl.hidden = false;
    const popW = Math.min(420, window.innerWidth - 20);
    const popH = selPopEl.offsetHeight || 44;
    const clampedLeft = Math.max(
      10,
      Math.min(window.innerWidth - popW - 10, rect.left + rect.width * 0.5 - popW * 0.5)
    );
    let desiredTop = rect.top > 64 ? rect.top - popH - 10 : rect.bottom + 10;
    desiredTop = Math.max(58, Math.min(window.innerHeight - popH - 16, desiredTop));
    selPopEl.style.left = `${clampedLeft.toFixed(0)}px`;
    selPopEl.style.top = `${desiredTop.toFixed(0)}px`;
  }

  /* ========================================================================
     10. Persistence Layer: IndexedDB + localStorage + GitHub Cloud Sync
     ======================================================================== */
  let idbPromise = null;

  function openIdb() {
    if (idbPromise) return idbPromise;
    idbPromise = new Promise(resolve => {
      if (typeof indexedDB === "undefined") {
        resolve(null);
        return;
      }
      try {
        const req = indexedDB.open(IDB_NAME, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(IDB_STORE)) {
            db.createObjectStore(IDB_STORE, { keyPath: "slug" });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => resolve(null);
      } catch (_) {
        resolve(null);
      }
    });
    return idbPromise;
  }

  function serializeDoc() {
    return {
      version: 1,
      slug: pageSlug,
      updatedAt: state.updatedAt || new Date().toISOString(),
      items: state.items,
      deletedIds: Array.from(state.deletedIds)
    };
  }

  async function writeLocalDoc(doc) {
    // 1. Write compact metadata summary for cross-page hub counts
    try {
      const notesCnt = doc.items.filter(x => (x.note && x.note.trim()) || x.pinType === "note").length;
      const qOpenCnt = doc.items.filter(x => (x.kind === "question" || x.pinType === "question" || x.isQuestion) && !x.resolved).length;
      window.localStorage.setItem(
        LS_META_PREFIX + pageSlug,
        JSON.stringify({
          slug: pageSlug,
          total: doc.items.length,
          notes: notesCnt,
          openQuestions: qOpenCnt,
          updatedAt: doc.updatedAt
        })
      );
      const raw = JSON.stringify(doc);
      if (raw.length < 1800000) {
        window.localStorage.setItem(LS_DOC_PREFIX + pageSlug, raw);
      }
    } catch (_) {}

    // 2. Write full document (including rich PenTablet ink strokes) to IndexedDB
    const db = await openIdb();
    if (db) {
      await new Promise(resolve => {
        try {
          const tx = db.transaction(IDB_STORE, "readwrite");
          tx.objectStore(IDB_STORE).put(doc);
          tx.oncomplete = () => resolve(true);
          tx.onerror = () => resolve(false);
        } catch (_) {
          resolve(false);
        }
      });
    }
  }

  async function readLocalDoc() {
    const db = await openIdb();
    if (db) {
      const idbDoc = await new Promise(resolve => {
        try {
          const tx = db.transaction(IDB_STORE, "readonly");
          const req = tx.objectStore(IDB_STORE).get(pageSlug);
          req.onsuccess = () => resolve(req.result || null);
          req.onerror = () => resolve(null);
        } catch (_) {
          resolve(null);
        }
      });
      if (idbDoc && Array.isArray(idbDoc.items)) return idbDoc;
    }
    try {
      const raw = window.localStorage.getItem(LS_DOC_PREFIX + pageSlug);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && Array.isArray(parsed.items)) return parsed;
      }
    } catch (_) {}
    return null;
  }

  async function readAllLocalDocs() {
    const db = await openIdb();
    if (db) {
      const list = await new Promise(resolve => {
        try {
          const tx = db.transaction(IDB_STORE, "readonly");
          const req = tx.objectStore(IDB_STORE).getAll();
          req.onsuccess = () => resolve(Array.isArray(req.result) ? req.result : []);
          req.onerror = () => resolve([]);
        } catch (_) {
          resolve([]);
        }
      });
      if (list.length) return list;
    }
    const out = [];
    try {
      for (let i = 0; i < window.localStorage.length; i++) {
        const k = window.localStorage.key(i);
        if (k && k.startsWith(LS_DOC_PREFIX)) {
          const parsed = JSON.parse(window.localStorage.getItem(k) || "null");
          if (parsed && Array.isArray(parsed.items)) out.push(parsed);
        }
      }
    } catch (_) {}
    return out;
  }

  function slugToHref(slug) {
    const rootPrefix = assetsBase.replace(/assets\/$/, "");
    if (!slug || slug === "home") return rootPrefix || "./";
    if (slug.includes("__")) {
      return rootPrefix + slug.replace(/__/g, "/") + ".html";
    }
    return rootPrefix + slug + "/";
  }

  function mergeDocs(docA, docB) {
    const deleted = new Set([
      ...(docA && Array.isArray(docA.deletedIds) ? docA.deletedIds : []),
      ...(docB && Array.isArray(docB.deletedIds) ? docB.deletedIds : [])
    ]);
    const byId = new Map();
    const ingest = list => {
      if (!Array.isArray(list)) return;
      for (let i = 0; i < list.length; i++) {
        const it = list[i];
        if (!it || !it.id || deleted.has(it.id)) continue;
        const prev = byId.get(it.id);
        if (!prev) {
          byId.set(it.id, it);
        } else {
          const tPrev = Date.parse(prev.updatedAt || prev.createdAt || 0) || 0;
          const tCur = Date.parse(it.updatedAt || it.createdAt || 0) || 0;
          if (tCur >= tPrev) byId.set(it.id, it);
        }
      }
    };
    ingest(docA && docA.items);
    ingest(docB && docB.items);

    const items = Array.from(byId.values()).sort((a, b) => {
      const ta = Date.parse(a.createdAt || 0) || 0;
      const tb = Date.parse(b.createdAt || 0) || 0;
      return ta - tb;
    });

    const tA = docA && docA.updatedAt ? Date.parse(docA.updatedAt) || 0 : 0;
    const tB = docB && docB.updatedAt ? Date.parse(docB.updatedAt) || 0 : 0;

    return {
      version: 1,
      slug: pageSlug,
      updatedAt: tA >= tB ? (docA && docA.updatedAt) : (docB && docB.updatedAt),
      items,
      deletedIds: Array.from(deleted)
    };
  }

  function setSyncStatus(nextState, label) {
    state.syncState = nextState;
    const el = studioEl && studioEl.querySelector(".vp-sync-status");
    if (el) {
      el.dataset.state = nextState;
      el.textContent = label;
    }
  }

  function scheduleLocalSave() {
    setSyncStatus("saving", "● Auto-saving…");
    if (saveTimer) clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      const doc = serializeDoc();
      await writeLocalDoc(doc);
      if (bc) {
        try {
          bc.postMessage({ type: "doc-updated", slug: pageSlug, doc });
        } catch (_) {}
      }
      setSyncStatus("saved", "✓ Saved");
      if (state.autoSync && getStoredGhToken()) {
        if (autoSyncTimer) clearTimeout(autoSyncTimer);
        autoSyncTimer = setTimeout(() => {
          saveToCloud({ quiet: true });
        }, 2200);
      }
    }, 120);
  }

  function getStoredGhToken() {
    try {
      return (window.localStorage.getItem(LS_TOKEN_KEY) || "").trim();
    } catch (_) {
      return "";
    }
  }

  function encodeUtf8Base64(str) {
    const bytes = new TextEncoder().encode(str);
    let bin = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(bin);
  }

  function decodeUtf8Base64(b64) {
    const clean = String(b64 || "").replace(/\s+/g, "");
    const bin = atob(clean);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new TextDecoder().decode(bytes);
  }

  async function fetchCloudDoc(opts = {}) {
    const { forceApi = false } = opts;
    const token = getStoredGhToken();
    const isGitHubHost = /\.github\.io$/i.test(window.location.hostname || "");

    // 1. Live GitHub Contents API (instant uncached read on GitHub Pages or when token/forceApi used)
    if (isGitHubHost || forceApi || token) {
      try {
        const headers = { Accept: "application/vnd.github+json" };
        if (token) headers.Authorization = `Bearer ${token}`;

        // Directory listing avoids 404 console noise even on brand-new unseeded pages
        const dirResp = await fetch(
          `https://api.github.com/repos/${GH_OWNER}/${GH_REPO}/contents/annotations?ref=${GH_BRANCH}&_t=${Date.now()}`,
          { headers, cache: "no-store" }
        );
        if (dirResp.ok) {
          const entries = await dirResp.json();
          const targetName = `${pageSlug}.json`;
          const entry = Array.isArray(entries) ? entries.find(e => e && e.name === targetName) : null;
          if (!entry) {
            state.remoteSha = null;
            return { version: 1, slug: pageSlug, updatedAt: null, items: [], deletedIds: [] };
          }
          state.remoteSha = entry.sha || null;
          const fileResp = await fetch(
            `https://api.github.com/repos/${GH_OWNER}/${GH_REPO}/contents/annotations/${encodeURIComponent(targetName)}?ref=${GH_BRANCH}&_t=${Date.now()}`,
            { headers, cache: "no-store" }
          );
          if (fileResp.ok) {
            const fileMeta = await fileResp.json();
            state.remoteSha = fileMeta.sha || state.remoteSha;
            if (fileMeta.content) {
              const parsed = JSON.parse(decodeUtf8Base64(fileMeta.content));
              if (parsed && Array.isArray(parsed.items)) return parsed;
            }
          }
        }
      } catch (_) {
        // Fall back to relative static JSON below
      }
    }

    // 2. Relative static seed fallback (works offline & on local dev servers)
    try {
      const staticResp = await fetch(annotationsRelUrl, { cache: "no-cache" });
      if (staticResp.ok) {
        const parsed = await staticResp.json();
        if (parsed && Array.isArray(parsed.items)) return parsed;
      }
    } catch (_) {}

    return null;
  }

  async function loadFromCloud(opts = {}) {
    const { manual = false } = opts;
    if (manual) setSyncStatus("syncing", "↻ Loading…");
    const remoteDoc = await fetchCloudDoc({ forceApi: manual });
    if (!remoteDoc) {
      if (manual) {
        setSyncStatus("saved", "✓ Local ready");
        showToast("Loaded local annotations (cloud offline)");
      }
      return;
    }

    const merged = mergeDocs(serializeDoc(), remoteDoc);
    state.items = merged.items;
    state.deletedIds = new Set(merged.deletedIds);
    state.updatedAt = merged.updatedAt;
    await writeLocalDoc(merged);
    resolveAllTextRanges();
    scheduleRender();
    updateToolbarStates();

    if (manual) {
      setSyncStatus("synced", "☁ Loaded");
      showToast(`Synced ${state.items.length} annotation${state.items.length === 1 ? "" : "s"} from Cloud`);
    }
  }

  async function saveToCloud(opts = {}) {
    const { quiet = false } = opts;

    // Optional local dev bridge hook for Playwright / localhost testing
    if (typeof window.__VP_CLOUD_BRIDGE_SAVE__ === "function") {
      setSyncStatus("syncing", "☁ Syncing…");
      const doc = serializeDoc();
      await window.__VP_CLOUD_BRIDGE_SAVE__(pageSlug, doc);
      setSyncStatus("synced", "☁ Synced");
      if (!quiet) showToast("Saved annotations to Cloud");
      return true;
    }

    const token = getStoredGhToken();
    if (!token) {
      pendingCloudSaveAfterToken = true;
      openCloudSetupModal();
      return false;
    }

    setSyncStatus("syncing", "☁ Saving…");
    try {
      const headers = {
        Accept: "application/vnd.github+json",
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json"
      };

      // Fetch latest remote copy & sha first so concurrent sessions merge cleanly without 409 conflicts
      const remoteDoc = await fetchCloudDoc({ forceApi: true });
      const merged = remoteDoc ? mergeDocs(serializeDoc(), remoteDoc) : serializeDoc();
      merged.updatedAt = new Date().toISOString();

      const body = {
        message: `chore(annotations): sync ${pageSlug} (${merged.items.length} items)`,
        content: encodeUtf8Base64(JSON.stringify(merged, null, 2) + "\n"),
        branch: GH_BRANCH
      };
      if (state.remoteSha) body.sha = state.remoteSha;

      const putResp = await fetch(
        `https://api.github.com/repos/${GH_OWNER}/${GH_REPO}/contents/annotations/${encodeURIComponent(pageSlug + ".json")}`,
        {
          method: "PUT",
          headers,
          body: JSON.stringify(body)
        }
      );

      if (!putResp.ok) {
        if (putResp.status === 401 || putResp.status === 403) {
          setSyncStatus("error", "⚠ Auth needed");
          pendingCloudSaveAfterToken = true;
          openCloudSetupModal("Token expired or lacks Contents Read/Write permission on git-siddhesh/visual-papers.");
          return false;
        }
        throw new Error("HTTP " + putResp.status);
      }

      const resJson = await putResp.json();
      if (resJson && resJson.content && resJson.content.sha) {
        state.remoteSha = resJson.content.sha;
      }

      state.items = merged.items;
      state.deletedIds = new Set(merged.deletedIds);
      state.updatedAt = merged.updatedAt;
      await writeLocalDoc(merged);
      resolveAllTextRanges();
      scheduleRender();

      setSyncStatus("synced", "☁ Synced");
      if (!quiet) showToast("Saved & synced to Cloud (visible across all sessions)");
      return true;
    } catch (err) {
      setSyncStatus("error", "⚠ Sync retry");
      if (!quiet) showToast("Saved locally; Cloud sync failed (" + (err && err.message ? err.message : "network") + ")");
      return false;
    }
  }

  /* ========================================================================
     11. UI Construction: Launcher, Studio Bar, Popovers, Drawer & Cloud Modal
     ======================================================================== */
  function setTool(nextTool) {
    state.tool = nextTool;
    const drawActive = state.studioOpen && DRAW_TOOLS.has(nextTool);
    rootEl.setAttribute("data-vp-draw-active", drawActive ? "true" : "false");
    rootEl.setAttribute("data-vp-draw-tool", nextTool);
    updateToolbarStates();
  }

  function setVisibility(vis) {
    state.visible = Boolean(vis);
    writeBool(LS_VISIBLE_KEY, state.visible);
    scheduleRender();
    updateToolbarStates();
  }

  function toggleStudio(force) {
    state.studioOpen = typeof force === "boolean" ? force : !state.studioOpen;
    writeBool(LS_STUDIO_OPEN_KEY, state.studioOpen);
    if (studioEl) studioEl.hidden = !state.studioOpen;
    setTool(state.studioOpen ? state.tool : "select");
    updateToolbarStates();
  }

  function closePopovers() {
    if (selPopEl) selPopEl.hidden = true;
    if (cardPopEl) cardPopEl.hidden = true;
    activeInspectId = null;
  }

  function updateLauncherCounts() {
    if (!launcherEl) return;
    const total = state.items.length;
    const qOpen = state.items.filter(
      x => (x.kind === "question" || x.pinType === "question" || x.isQuestion) && !x.resolved
    ).length;

    const visCnt = launcherEl.querySelector('[data-role="vis-count"]');
    const noteCnt = launcherEl.querySelector('[data-role="drawer-count"]');
    if (visCnt) visCnt.textContent = String(total);
    if (noteCnt) noteCnt.textContent = qOpen > 0 ? `${total} · ${qOpen}?` : String(total);
  }

  function updateToolbarStates() {
    if (launcherEl) {
      const editBtn = launcherEl.querySelector('[data-action="toggle-studio"]');
      const visBtn = launcherEl.querySelector('[data-action="toggle-visible"]');
      const drwBtn = launcherEl.querySelector('[data-action="toggle-drawer"]');
      if (editBtn) editBtn.setAttribute("aria-pressed", String(state.studioOpen));
      if (visBtn) {
        visBtn.setAttribute("aria-pressed", String(state.visible));
        const iconSpan = visBtn.querySelector('[data-role="vis-icon"]');
        if (iconSpan) iconSpan.textContent = state.visible ? "👁" : "🚫";
      }
      if (drwBtn) drwBtn.setAttribute("aria-pressed", String(state.drawerOpen));
    }

    if (studioEl) {
      studioEl.querySelectorAll("[data-tool]").forEach(btn => {
        btn.setAttribute("aria-pressed", String(btn.dataset.tool === state.tool));
      });
      studioEl.querySelectorAll("[data-color]").forEach(btn => {
        btn.setAttribute("aria-pressed", String(btn.dataset.color === state.color));
      });
      studioEl.querySelectorAll("[data-size]").forEach(btn => {
        btn.setAttribute("aria-pressed", String(btn.dataset.size === state.sizeKey));
      });
      const autoPenBtn = studioEl.querySelector('[data-action="toggle-autopen"]');
      if (autoPenBtn) autoPenBtn.setAttribute("aria-pressed", String(state.stylusAutoPen));
      const undoBtn = studioEl.querySelector('[data-action="undo"]');
      const redoBtn = studioEl.querySelector('[data-action="redo"]');
      if (undoBtn) undoBtn.disabled = state.undoStack.length === 0;
      if (redoBtn) redoBtn.disabled = state.redoStack.length === 0;
    }

    updateLauncherCounts();
  }

  function openInspectorCard(itemId, clientX, clientY, focusInput = false) {
    const it = state.items.find(x => x.id === itemId);
    if (!it || !cardPopEl) return;
    activeInspectId = itemId;

    const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
    const quote = it.anchor && it.anchor.exact ? it.anchor.exact : "";

    cardPopEl.innerHTML = `
      <div class="vp-card-head">
        <span class="vp-card-title">${isQ ? "❓ Question to Explore" : "📝 Annotation & Note"}</span>
        <div style="display:inline-flex;gap:3px;align-items:center;">
          ${COLOR_KEYS.map(
            ck =>
              `<button type="button" class="vp-swatch-btn" data-card-color="${ck}" aria-label="${COLORS[ck].label}" aria-pressed="${it.color === ck}" style="background:${COLORS[ck].swatch};width:18px!important;height:18px!important;min-height:18px!important;"></button>`
          ).join("")}
        </div>
      </div>
      ${quote ? `<div class="vp-card-quote">${escapeHtml(quote.slice(0, 220))}</div>` : ""}
      ${
        it.anchor && it.anchor.anchorType === "text"
          ? `<div style="display:flex;gap:4px;margin-bottom:8px;flex-wrap:wrap;">
              ${[
                ["highlight", "🖍 Highlight"],
                ["underline", "U Line"],
                ["wavy", "〰 Wavy"],
                ["text-box", "▢ Box"],
                ["text-circle", "◯ Circle"]
              ]
                .map(
                  ([st, lbl]) =>
                    `<button type="button" class="vp-tool-btn" data-card-style="${st}" aria-pressed="${(it.style || "highlight") === st}">${lbl}</button>`
                )
                .join("")}
             </div>`
          : ""
      }
      <textarea class="vp-card-textarea" placeholder="${
        isQ
          ? "Write your question to explore, hypothesis, or answer…"
          : "Add a reading note, takeaway, or formula insight…"
      }">${escapeHtml(it.note || "")}</textarea>
      <div class="vp-card-actions">
        <div style="display:inline-flex;gap:5px;align-items:center;">
          <button type="button" class="vp-tool-btn" data-card-toggle-q="1" aria-pressed="${isQ}">❓ Question</button>
          ${
            isQ
              ? `<button type="button" class="vp-tool-btn" data-card-resolved="1" aria-pressed="${Boolean(it.resolved)}">${
                  it.resolved ? "✓ Answered" : "Mark Answered"
                }</button>`
              : ""
          }
        </div>
        <div style="display:inline-flex;gap:5px;align-items:center;">
          <button type="button" class="vp-tool-btn" data-card-delete="1" style="color:var(--vp-anno-danger)!important;">🗑 Delete</button>
          <button type="button" class="vp-cloud-btn is-primary" data-card-done="1">Done</button>
        </div>
      </div>
    `;

    cardPopEl.hidden = false;
    lastPopoverOpenTs = performance.now();
    const cardW = cardPopEl.offsetWidth || 350;
    const cardH = cardPopEl.offsetHeight || 250;
    const left = Math.max(12, Math.min(window.innerWidth - cardW - 12, clientX - cardW * 0.45));
    const top = Math.max(60, Math.min(window.innerHeight - cardH - 16, clientY + 14));
    cardPopEl.style.left = `${left.toFixed(0)}px`;
    cardPopEl.style.top = `${top.toFixed(0)}px`;

    const ta = cardPopEl.querySelector(".vp-card-textarea");
    if (ta) {
      ta.addEventListener("input", () => {
        it.note = ta.value;
        it.updatedAt = new Date().toISOString();
        state.updatedAt = it.updatedAt;
        scheduleRender();
        scheduleLocalSave();
      });
      if (focusInput) setTimeout(() => ta.focus(), 20);
    }

    cardPopEl.querySelectorAll("[data-card-color]").forEach(b => {
      b.addEventListener("click", () => {
        pushUndo();
        it.color = b.dataset.cardColor;
        it.updatedAt = new Date().toISOString();
        state.updatedAt = it.updatedAt;
        scheduleRender();
        scheduleLocalSave();
        openInspectorCard(itemId, clientX, clientY, false);
      });
    });

    cardPopEl.querySelectorAll("[data-card-style]").forEach(b => {
      b.addEventListener("click", () => {
        pushUndo();
        it.style = b.dataset.cardStyle;
        it.updatedAt = new Date().toISOString();
        state.updatedAt = it.updatedAt;
        scheduleRender();
        scheduleLocalSave();
        openInspectorCard(itemId, clientX, clientY, false);
      });
    });

    const qBtn = cardPopEl.querySelector("[data-card-toggle-q]");
    if (qBtn) {
      qBtn.addEventListener("click", () => {
        pushUndo();
        const nextQ = !isQ;
        if (it.anchor && it.anchor.anchorType === "text") {
          it.kind = nextQ ? "question" : "text";
        } else if (it.kind === "pin") {
          it.pinType = nextQ ? "question" : "note";
          it.isQuestion = nextQ;
        } else {
          it.isQuestion = nextQ;
        }
        it.updatedAt = new Date().toISOString();
        state.updatedAt = it.updatedAt;
        scheduleRender();
        scheduleLocalSave();
        openInspectorCard(itemId, clientX, clientY, false);
      });
    }

    const resBtn = cardPopEl.querySelector("[data-card-resolved]");
    if (resBtn) {
      resBtn.addEventListener("click", () => {
        pushUndo();
        it.resolved = !it.resolved;
        it.updatedAt = new Date().toISOString();
        state.updatedAt = it.updatedAt;
        scheduleRender();
        scheduleLocalSave();
        openInspectorCard(itemId, clientX, clientY, false);
      });
    }

    const delBtn = cardPopEl.querySelector("[data-card-delete]");
    if (delBtn) {
      delBtn.addEventListener("click", () => {
        deleteItemById(itemId, true);
        closePopovers();
        showToast("Deleted annotation");
      });
    }

    const doneBtn = cardPopEl.querySelector("[data-card-done]");
    if (doneBtn) {
      doneBtn.addEventListener("click", () => closePopovers());
    }
  }

  function jumpToItem(itemId) {
    const it = state.items.find(x => x.id === itemId);
    if (!it) return;
    if (!state.visible) setVisibility(true);

    let targetY = null;
    if (it.anchor && it.anchor.anchorType === "text") {
      const r = resolvedRanges.get(it.id) || resolveTextAnchor(it.anchor);
      if (r) {
        const rc = r.getBoundingClientRect();
        targetY = rc.top + window.scrollY - 120;
      }
    } else if (it.anchor && it.anchor.anchorType === "element") {
      const box = getAnchorDocBox(it.anchor.selector);
      if (box) {
        const ry = it.ry ?? it.ry1 ?? (it.points && it.points[0] ? it.points[0][1] : 0);
        targetY = box.top + ry * box.height - 120;
      }
    }

    if (targetY !== null) {
      window.scrollTo({ top: Math.max(0, targetY), behavior: "smooth" });
      setTimeout(() => {
        const svgTarget = svgLayer && svgLayer.querySelector(`[data-anno-id="${it.id}"]`);
        if (svgTarget) svgTarget.classList.add("vp-anno-flash");
        const pinTarget = pinsLayer && pinsLayer.querySelector(`[data-anno-id="${it.id}"]`);
        if (pinTarget) pinTarget.classList.add("vp-anno-flash");
      }, 320);
    }
  }

  async function renderDrawerList() {
    if (!drawerEl) return;
    const listEl = drawerEl.querySelector(".vp-drawer-list");
    if (!listEl) return;

    drawerEl.querySelectorAll(".vp-drawer-tab").forEach(t => {
      t.setAttribute("aria-selected", String(t.dataset.tab === state.drawerTab));
    });

    if (state.drawerTab === "hub") {
      const docs = await readAllLocalDocs();
      const crossItems = [];
      docs.forEach(d => {
        if (!d || !Array.isArray(d.items)) return;
        d.items.forEach(it => {
          crossItems.push({ slug: d.slug, it });
        });
      });
      if (!crossItems.length) {
        listEl.innerHTML = `<div class="vp-drawer-empty">No saved annotations across your papers yet.</div>`;
        return;
      }
      listEl.innerHTML = crossItems
        .map(({ slug, it }) => {
          const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
          const quote = it.anchor && it.anchor.exact ? it.anchor.exact : "";
          const href = slugToHref(slug);
          return `
            <div class="vp-drawer-item">
              <div class="vp-item-meta">
                <span class="vp-item-pill">${escapeHtml(slug)} &middot; ${isQ ? "❓ Question" : "📝 Mark"}</span>
                <a href="${escapeHtml(href)}" class="vp-cloud-btn" style="text-decoration:none!important;">Open &nearr;</a>
              </div>
              ${quote ? `<div class="vp-item-quote">${escapeHtml(quote.slice(0, 160))}</div>` : ""}
              ${it.note ? `<div class="vp-item-body">${escapeHtml(it.note)}</div>` : ""}
            </div>
          `;
        })
        .join("");
      return;
    }

    const filtered = state.items.filter(it => {
      const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
      const hasNote = Boolean(it.note && it.note.trim()) || it.pinType === "note";
      if (state.drawerTab === "questions") return isQ;
      if (state.drawerTab === "notes") return hasNote && !isQ;
      return true;
    });

    if (!filtered.length) {
      listEl.innerHTML = `<div class="vp-drawer-empty">
        No ${state.drawerTab === "questions" ? "questions" : state.drawerTab === "notes" ? "notes" : "annotations"} on this page yet.<br/>
        Select any text to highlight/underline, or click <strong>✎ Annotate</strong> to write &amp; sketch with your Mouse or PenTablet.
      </div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map(it => {
        const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
        const badge = isQ
          ? it.resolved
            ? "✓ Answered Question"
            : "❓ Open Question"
          : it.kind === "ink"
          ? "✒ Pen Ink"
          : it.kind === "marker"
          ? "🖌 Marker"
          : it.kind === "shape"
          ? `◯ ${it.shape}`
          : it.kind === "pin"
          ? "📝 Sticky Note"
          : `🖍 ${it.style || "Highlight"}`;
        const quote = it.anchor && it.anchor.exact ? it.anchor.exact : "";
        return `
          <div class="vp-drawer-item" data-item-id="${it.id}">
            <div class="vp-item-meta">
              <span class="vp-item-pill">
                <span style="width:8px;height:8px;border-radius:50%;background:${(COLORS[it.color] || COLORS.gold).swatch};display:inline-block;"></span>
                ${escapeHtml(badge)}
              </span>
              <div style="display:inline-flex;gap:4px;">
                <button type="button" class="vp-tool-btn" data-drawer-jump="${it.id}">Jump</button>
                <button type="button" class="vp-tool-btn" data-drawer-edit="${it.id}">Edit</button>
                <button type="button" class="vp-tool-btn" data-drawer-del="${it.id}" aria-label="Delete">🗑</button>
              </div>
            </div>
            ${quote ? `<div class="vp-item-quote">${escapeHtml(quote.slice(0, 180))}</div>` : ""}
            ${it.note ? `<div class="vp-item-body">${escapeHtml(it.note)}</div>` : ""}
          </div>
        `;
      })
      .join("");

    listEl.querySelectorAll("[data-drawer-jump]").forEach(b => {
      b.addEventListener("click", () => jumpToItem(b.dataset.drawerJump));
    });
    listEl.querySelectorAll("[data-drawer-edit]").forEach(b => {
      b.addEventListener("click", e => {
        jumpToItem(b.dataset.drawerEdit);
        openInspectorCard(b.dataset.drawerEdit, Math.min(window.innerWidth - 380, e.clientX), 120, true);
      });
    });
    listEl.querySelectorAll("[data-drawer-del]").forEach(b => {
      b.addEventListener("click", () => deleteItemById(b.dataset.drawerDel, true));
    });
  }

  function openCloudSetupModal(errMsg = "") {
    if (!modalEl) return;
    const existingToken = getStoredGhToken();
    modalEl.innerHTML = `
      <div class="vp-modal-box" role="dialog" aria-modal="true" aria-labelledby="vp-cloud-title">
        <h3 id="vp-cloud-title">☁ Cross-Session Cloud Sync</h3>
        <p>
          Annotations auto-save instantly in this browser. To make <strong>☁ Save</strong> &amp; <strong>Auto-Sync</strong> write directly to
          <code>${GH_OWNER}/${GH_REPO}/annotations/${pageSlug}.json</code> across all devices (no export/import files):
        </p>
        <ol>
          <li>Open <a href="https://github.com/settings/personal-access-tokens/new" target="_blank" rel="noopener">GitHub Fine-Grained Token</a> (one-time setup).</li>
          <li>Select repository <strong>${GH_OWNER}/${GH_REPO}</strong> &rarr; Permissions &rarr; <strong>Contents: Read and write</strong>.</li>
          <li>Paste token below (stored strictly in this browser's <code>localStorage</code>, never in code).</li>
        </ol>
        ${errMsg ? `<p style="color:var(--vp-anno-danger);font-weight:650;">${escapeHtml(errMsg)}</p>` : ""}
        <input type="password" class="vp-modal-input" placeholder="github_pat_..." value="${escapeHtml(existingToken)}" autocomplete="off" />
        <label class="vp-modal-toggle">
          <input type="checkbox" data-modal-autosync="1" ${state.autoSync ? "checked" : ""} />
          <span>Auto-Sync to Cloud automatically after each edit</span>
        </label>
        <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <button type="button" class="vp-cloud-btn" data-modal-clear="1">Disconnect Key</button>
          <div style="display:inline-flex;gap:6px;">
            <button type="button" class="vp-cloud-btn" data-modal-cancel="1">Close</button>
            <button type="button" class="vp-cloud-btn is-primary" data-modal-save="1">Save &amp; Sync Now</button>
          </div>
        </div>
      </div>
    `;
    modalEl.hidden = false;

    const input = modalEl.querySelector(".vp-modal-input");
    const autoChk = modalEl.querySelector("[data-modal-autosync]");

    modalEl.querySelector("[data-modal-cancel]").addEventListener("click", () => {
      modalEl.hidden = true;
      pendingCloudSaveAfterToken = false;
    });

    modalEl.querySelector("[data-modal-clear]").addEventListener("click", () => {
      try {
        window.localStorage.removeItem(LS_TOKEN_KEY);
      } catch (_) {}
      input.value = "";
      showToast("Disconnected Cloud write key (local auto-save remains active)");
    });

    modalEl.querySelector("[data-modal-save]").addEventListener("click", async () => {
      const val = (input.value || "").trim();
      state.autoSync = Boolean(autoChk && autoChk.checked);
      writeBool(LS_AUTOSYNC_KEY, state.autoSync);
      if (!val) {
        modalEl.hidden = true;
        return;
      }
      try {
        window.localStorage.setItem(LS_TOKEN_KEY, val);
      } catch (_) {}
      modalEl.hidden = true;
      if (pendingCloudSaveAfterToken || state.autoSync) {
        pendingCloudSaveAfterToken = false;
        await saveToCloud({ quiet: false });
      } else {
        showToast("Cloud sync connected!");
      }
    });
  }

  function injectUi() {
    // 1. Document SVG Layer & Pins Layer
    svgLayer = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svgLayer.setAttribute("class", "vp-anno-svg-layer");
    svgLayer.setAttribute("aria-hidden", "true");
    document.body.appendChild(svgLayer);

    pinsLayer = document.createElement("div");
    pinsLayer.className = "vp-anno-pins-layer";
    document.body.appendChild(pinsLayer);

    // 2. Live 240Hz Viewport Ink Canvas
    liveCanvas = document.createElement("canvas");
    liveCanvas.className = "vp-live-ink-canvas";
    liveCanvas.setAttribute("aria-hidden", "true");
    document.body.appendChild(liveCanvas);
    resizeLiveCanvas();

    // 3. Bottom-Left Compact Launcher
    launcherEl = document.createElement("aside");
    launcherEl.className = "vp-anno-launcher";
    launcherEl.setAttribute("aria-label", "Annotation controls");
    launcherEl.innerHTML = `
      <button type="button" class="vp-launch-btn" data-action="toggle-studio" aria-pressed="false" title="Open PDF-style Mouse & PenTablet Annotator (Alt+A)">
        <span>✎</span><span>Annotate</span>
      </button>
      <button type="button" class="vp-launch-btn" data-action="toggle-visible" aria-pressed="true" title="Show / Hide all annotations">
        <span data-role="vis-icon">👁</span><span class="vp-badge-cnt" data-role="vis-count">0</span>
      </button>
      <button type="button" class="vp-launch-btn" data-action="toggle-drawer" aria-pressed="false" title="Open Notes & Questions Notebook">
        <span>📓</span><span>Notes</span><span class="vp-badge-cnt" data-role="drawer-count">0</span>
      </button>
    `;
    document.body.appendChild(launcherEl);

    // 4. Full PDF-Annotator Studio Bar
    studioEl = document.createElement("aside");
    studioEl.className = "vp-anno-studio";
    studioEl.setAttribute("aria-label", "PDF Annotator Studio");
    studioEl.hidden = !state.studioOpen;
    studioEl.innerHTML = `
      <span class="vp-studio-grip" title="Drag toolbar anywhere">⋮⋮</span>
      <div class="vp-studio-group" role="group" aria-label="Drawing & reading tools">
        <button type="button" class="vp-tool-btn" data-tool="select" title="Read & Select Text (Mouse scrolls/selects; PenTablet auto-writes if Stylus Pen enabled)">↖ <span class="vp-tool-lbl">Read</span></button>
        <button type="button" class="vp-tool-btn" data-tool="highlight" title="Instant Text Highlighter">🖍 <span class="vp-tool-lbl">Highlight</span></button>
        <button type="button" class="vp-tool-btn" data-tool="underline" title="Instant Text Underline"><u>U</u> <span class="vp-tool-lbl">Line</span></button>
        <button type="button" class="vp-tool-btn" data-tool="wavy" title="Instant Squiggly Underline">〰 <span class="vp-tool-lbl">Wavy</span></button>
        <button type="button" class="vp-tool-btn" data-tool="pen" title="Freehand Pen / PenTablet Ink (pressure-sensitive)">✒ <span class="vp-tool-lbl">Pen</span></button>
        <button type="button" class="vp-tool-btn" data-tool="marker" title="Freehand Area Marker / Diagram Highlighter">🖌 <span class="vp-tool-lbl">Marker</span></button>
        <button type="button" class="vp-tool-btn" data-tool="circle" title="Draw Circle / Ellipse">◯ <span class="vp-tool-lbl">Circle</span></button>
        <button type="button" class="vp-tool-btn" data-tool="box" title="Draw Box / Callout Rectangle">▢ <span class="vp-tool-lbl">Box</span></button>
        <button type="button" class="vp-tool-btn" data-tool="arrow" title="Draw Pointer Arrow">↗ <span class="vp-tool-lbl">Arrow</span></button>
        <button type="button" class="vp-tool-btn" data-tool="note" title="Drop a Sticky Note Pin (📝)">📝 <span class="vp-tool-lbl">Note</span></button>
        <button type="button" class="vp-tool-btn" data-tool="question" title="Drop a Question to Explore Pin (❓)">❓ <span class="vp-tool-lbl">Ask</span></button>
        <button type="button" class="vp-tool-btn" data-tool="eraser" title="Stroke & Highlight Eraser">⌫ <span class="vp-tool-lbl">Erase</span></button>
      </div>
      <div class="vp-studio-group" role="group" aria-label="Colors & stroke width">
        ${COLOR_KEYS.map(
          ck =>
            `<button type="button" class="vp-swatch-btn" data-color="${ck}" aria-label="${COLORS[ck].label}" title="${COLORS[ck].label}" style="background:${COLORS[ck].swatch};"></button>`
        ).join("")}
        <button type="button" class="vp-tool-btn" data-size="S" title="Thin stroke">S</button>
        <button type="button" class="vp-tool-btn" data-size="M" title="Medium stroke">M</button>
        <button type="button" class="vp-tool-btn" data-size="L" title="Bold stroke">L</button>
        <button type="button" class="vp-tool-btn" data-action="toggle-autopen" title="Smart PenTablet Mode: Stylus draws ink automatically even while Mouse stays in Read mode">🖊 <span class="vp-tool-lbl">Auto-Pen</span></button>
      </div>
      <div class="vp-studio-group" role="group" aria-label="History & Cloud Persistence">
        <button type="button" class="vp-tool-btn" data-action="undo" title="Undo (Ctrl+Z)">↶</button>
        <button type="button" class="vp-tool-btn" data-action="redo" title="Redo (Ctrl+Y)">↷</button>
        <span class="vp-sync-status" data-state="saved">✓ Saved</span>
        <button type="button" class="vp-cloud-btn is-primary" data-action="cloud-save" title="Save & publish annotations to Cloud across sessions">☁ Save</button>
        <button type="button" class="vp-cloud-btn" data-action="cloud-load" title="Pull latest annotations from Cloud">↻ Load</button>
        <button type="button" class="vp-tool-btn" data-action="cloud-settings" aria-label="Cloud sync settings" title="Configure hands-free Cloud Auto-Sync">⚙</button>
      </div>
    `;
    document.body.appendChild(studioEl);

    // 5. Floating Selection Quick-Action Popover
    selPopEl = document.createElement("div");
    selPopEl.className = "vp-anno-sel-pop";
    selPopEl.hidden = true;
    selPopEl.innerHTML = `
      ${COLOR_KEYS.filter(k => k !== "ink")
        .map(
          ck =>
            `<button type="button" class="vp-swatch-btn" data-sel-hl="${ck}" aria-label="Highlight ${COLORS[ck].label}" title="Highlight ${COLORS[ck].label}" style="background:${COLORS[ck].swatch};"></button>`
        )
        .join("")}
      <button type="button" class="vp-tool-btn" data-sel-style="underline" title="Solid Underline"><u>U</u></button>
      <button type="button" class="vp-tool-btn" data-sel-style="wavy" title="Wavy Underline">〰</button>
      <button type="button" class="vp-tool-btn" data-sel-style="text-circle" title="Circle Text">◯</button>
      <button type="button" class="vp-tool-btn" data-sel-style="text-box" title="Box Text">▢</button>
      <button type="button" class="vp-tool-btn" data-sel-note="note" title="Highlight + Attach Note">+ 📝</button>
      <button type="button" class="vp-tool-btn" data-sel-note="question" title="Highlight + Add Question to Explore">+ ❓</button>
    `;
    document.body.appendChild(selPopEl);

    // 6. Inspector Card Popover
    cardPopEl = document.createElement("div");
    cardPopEl.className = "vp-anno-card-pop";
    cardPopEl.hidden = true;
    document.body.appendChild(cardPopEl);

    // 7. Side Notebook & Open Questions Drawer
    drawerEl = document.createElement("aside");
    drawerEl.className = "vp-anno-drawer";
    drawerEl.setAttribute("aria-label", "Page Annotations & Open Questions");
    drawerEl.hidden = true;
    drawerEl.innerHTML = `
      <div class="vp-drawer-header">
        <h2 class="vp-drawer-title">📓 Notes &amp; Questions</h2>
        <div style="display:inline-flex;gap:5px;align-items:center;">
          <button type="button" class="vp-cloud-btn is-primary" data-drawer-save="1">☁ Save</button>
          <button type="button" class="vp-cloud-btn" data-drawer-load="1">↻ Load</button>
          <button type="button" class="vp-tool-btn" data-drawer-close="1" aria-label="Close drawer">✕</button>
        </div>
      </div>
      <div class="vp-drawer-tabs" role="tablist">
        <button type="button" class="vp-drawer-tab" role="tab" data-tab="all" aria-selected="true">All</button>
        <button type="button" class="vp-drawer-tab" role="tab" data-tab="notes" aria-selected="false">📝 Notes</button>
        <button type="button" class="vp-drawer-tab" role="tab" data-tab="questions" aria-selected="false">❓ Ask</button>
        <button type="button" class="vp-drawer-tab" role="tab" data-tab="hub" aria-selected="false">🌐 All Papers</button>
      </div>
      <div class="vp-drawer-toolbar">
        <button type="button" class="vp-cloud-btn" data-drawer-add-note="1">+ Page Note</button>
        <button type="button" class="vp-cloud-btn" data-drawer-add-q="1">+ Open Question</button>
        <button type="button" class="vp-cloud-btn" data-drawer-copy-md="1" title="Copy Notes & Open Questions to clipboard">📋 Copy Summary</button>
      </div>
      <div class="vp-drawer-list"></div>
    `;
    document.body.appendChild(drawerEl);

    // 8. Cloud Sync Setup Modal & Toast
    modalEl = document.createElement("div");
    modalEl.className = "vp-anno-modal";
    modalEl.hidden = true;
    document.body.appendChild(modalEl);

    toastEl = document.createElement("div");
    toastEl.className = "vp-anno-toast";
    toastEl.setAttribute("role", "status");
    toastEl.hidden = true;
    document.body.appendChild(toastEl);

    bindUiEvents();
    updateToolbarStates();
  }

  function bindUiEvents() {
    // Launcher buttons
    launcherEl.querySelector('[data-action="toggle-studio"]').addEventListener("click", () => toggleStudio());
    launcherEl.querySelector('[data-action="toggle-visible"]').addEventListener("click", () => setVisibility(!state.visible));
    launcherEl.querySelector('[data-action="toggle-drawer"]').addEventListener("click", () => {
      state.drawerOpen = !state.drawerOpen;
      drawerEl.hidden = !state.drawerOpen;
      if (state.drawerOpen) renderDrawerList();
      updateToolbarStates();
    });

    // Studio buttons
    studioEl.querySelectorAll("[data-tool]").forEach(btn => {
      btn.addEventListener("click", () => setTool(btn.dataset.tool));
    });
    studioEl.querySelectorAll("[data-color]").forEach(btn => {
      btn.addEventListener("click", () => {
        state.color = btn.dataset.color;
        updateToolbarStates();
      });
    });
    studioEl.querySelectorAll("[data-size]").forEach(btn => {
      btn.addEventListener("click", () => {
        state.sizeKey = btn.dataset.size;
        updateToolbarStates();
      });
    });
    studioEl.querySelector('[data-action="toggle-autopen"]').addEventListener("click", () => {
      state.stylusAutoPen = !state.stylusAutoPen;
      writeBool(LS_AUTOPEN_KEY, state.stylusAutoPen);
      updateToolbarStates();
      showToast(state.stylusAutoPen ? "Smart Stylus Auto-Pen ON" : "Smart Stylus Auto-Pen OFF");
    });
    studioEl.querySelector('[data-action="undo"]').addEventListener("click", undo);
    studioEl.querySelector('[data-action="redo"]').addEventListener("click", redo);
    studioEl.querySelector('[data-action="cloud-save"]').addEventListener("click", () => saveToCloud({ quiet: false }));
    studioEl.querySelector('[data-action="cloud-load"]').addEventListener("click", () => loadFromCloud({ manual: true }));
    studioEl.querySelector('[data-action="cloud-settings"]').addEventListener("click", () => openCloudSetupModal());

    // Draggable Studio Grip
    const grip = studioEl.querySelector(".vp-studio-grip");
    let dragOffset = null;
    grip.addEventListener("pointerdown", e => {
      e.preventDefault();
      const r = studioEl.getBoundingClientRect();
      dragOffset = { id: e.pointerId, dx: e.clientX - r.left, dy: e.clientY - r.top };
      grip.setPointerCapture(e.pointerId);
    });
    grip.addEventListener("pointermove", e => {
      if (!dragOffset || e.pointerId !== dragOffset.id) return;
      const x = Math.max(8, Math.min(window.innerWidth - studioEl.offsetWidth - 8, e.clientX - dragOffset.dx));
      const y = Math.max(54, Math.min(window.innerHeight - studioEl.offsetHeight - 8, e.clientY - dragOffset.dy));
      studioEl.style.left = `${x}px`;
      studioEl.style.top = `${y}px`;
      studioEl.style.bottom = "auto";
      studioEl.style.transform = "none";
    });
    grip.addEventListener("pointerup", () => { dragOffset = null; });

    // Selection Quick Bar actions
    selPopEl.addEventListener("pointerdown", e => e.preventDefault()); // preserve browser selection
    selPopEl.querySelectorAll("[data-sel-hl]").forEach(btn => {
      btn.addEventListener("click", () => {
        if (!pendingSelectionRange) return;
        state.color = btn.dataset.selHl;
        createTextAnnotationFromRange(pendingSelectionRange, "highlight", { color: state.color });
        window.getSelection().removeAllRanges();
        selPopEl.hidden = true;
        updateToolbarStates();
      });
    });
    selPopEl.querySelectorAll("[data-sel-style]").forEach(btn => {
      btn.addEventListener("click", () => {
        if (!pendingSelectionRange) return;
        const c = state.color === "ink" ? "gold" : state.color;
        createTextAnnotationFromRange(pendingSelectionRange, btn.dataset.selStyle, { color: c });
        window.getSelection().removeAllRanges();
        selPopEl.hidden = true;
      });
    });
    selPopEl.querySelectorAll("[data-sel-note]").forEach(btn => {
      btn.addEventListener("click", e => {
        if (!pendingSelectionRange) return;
        const isQ = btn.dataset.selNote === "question";
        const c = state.color === "ink" ? "gold" : state.color;
        const created = createTextAnnotationFromRange(pendingSelectionRange, "highlight", {
          color: c,
          kind: isQ ? "question" : "text"
        });
        window.getSelection().removeAllRanges();
        selPopEl.hidden = true;
        if (created) openInspectorCard(created.id, e.clientX, e.clientY, true);
      });
    });

    // Drawer controls
    drawerEl.querySelector("[data-drawer-close]").addEventListener("click", () => {
      state.drawerOpen = false;
      drawerEl.hidden = true;
      updateToolbarStates();
    });
    drawerEl.querySelector("[data-drawer-save]").addEventListener("click", () => saveToCloud({ quiet: false }));
    drawerEl.querySelector("[data-drawer-load]").addEventListener("click", () => loadFromCloud({ manual: true }));
    drawerEl.querySelectorAll(".vp-drawer-tab").forEach(t => {
      t.addEventListener("click", () => {
        state.drawerTab = t.dataset.tab;
        renderDrawerList();
      });
    });
    drawerEl.querySelector("[data-drawer-add-note]").addEventListener("click", () => {
      const picked = pickAnchorAtPoint(window.innerWidth * 0.5, Math.min(220, window.innerHeight * 0.3));
      pushUndo();
      const now = new Date().toISOString();
      const item = {
        id: uid(),
        kind: "pin",
        pinType: "note",
        isQuestion: false,
        resolved: false,
        color: state.color,
        note: "",
        createdAt: now,
        updatedAt: now,
        anchor: { anchorType: "element", selector: picked.selector },
        rx: 0.94,
        ry: 0.12
      };
      state.items.push(item);
      state.updatedAt = now;
      scheduleRender();
      scheduleLocalSave();
      openInspectorCard(item.id, window.innerWidth - 400, 140, true);
    });
    drawerEl.querySelector("[data-drawer-add-q]").addEventListener("click", () => {
      const picked = pickAnchorAtPoint(window.innerWidth * 0.5, Math.min(240, window.innerHeight * 0.35));
      pushUndo();
      const now = new Date().toISOString();
      const item = {
        id: uid(),
        kind: "pin",
        pinType: "question",
        isQuestion: true,
        resolved: false,
        color: "gold",
        note: "",
        createdAt: now,
        updatedAt: now,
        anchor: { anchorType: "element", selector: picked.selector },
        rx: 0.94,
        ry: 0.22
      };
      state.items.push(item);
      state.updatedAt = now;
      scheduleRender();
      scheduleLocalSave();
      openInspectorCard(item.id, window.innerWidth - 400, 160, true);
    });
    drawerEl.querySelector("[data-drawer-copy-md]").addEventListener("click", async () => {
      const lines = [`# Annotations & Open Questions — ${document.title}`, ""];
      state.items.forEach(it => {
        const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
        const quote = it.anchor && it.anchor.exact ? `> "${it.anchor.exact.trim()}"\n` : "";
        if (isQ) {
          lines.push(`- [${it.resolved ? "x" : " "}] **Question:** ${it.note || "(unwritten)"}`);
          if (quote) lines.push("  " + quote.trim());
        } else if ((it.note && it.note.trim()) || quote) {
          lines.push(`- **Note (${it.style || it.kind}):** ${it.note || ""}`);
          if (quote) lines.push("  " + quote.trim());
        }
      });
      try {
        await navigator.clipboard.writeText(lines.join("\n"));
        showToast("Copied Markdown summary to clipboard!");
      } catch (_) {
        showToast("Clipboard unavailable in this context");
      }
    });

    // Live Drawing Canvas Pointer Events
    liveCanvas.addEventListener("pointerdown", e => startDrawingPointerSession(e, null));
    liveCanvas.addEventListener("pointermove", moveDrawingPointerSession);
    liveCanvas.addEventListener("pointerup", endDrawingPointerSession);
    liveCanvas.addEventListener("pointercancel", endDrawingPointerSession);
    liveCanvas.addEventListener("click", e => e.stopPropagation());

    // Smart PenTablet Auto-Ink when in Read/Select mode (stylus writes directly while mouse scrolls/clicks!)
    window.addEventListener(
      "pointerdown",
      e => {
        if (e.pointerType !== "pen") return;
        if (!state.stylusAutoPen) return;
        if (DRAW_TOOLS.has(state.tool) && state.studioOpen) return; // handled by liveCanvas directly
        if (isIgnoredAnnotatorNode(e.target)) return;
        const interactiveTarget =
          e.target && e.target.closest
            ? e.target.closest("button, a, input, select, textarea, summary, label")
            : null;
        if (interactiveTarget) return;
        startDrawingPointerSession(e, "pen");
      },
      { capture: true }
    );
    window.addEventListener("pointermove", e => {
      if (activeSession && e.pointerId === activeSession.pointerId && e.target !== liveCanvas) {
        moveDrawingPointerSession(e);
      }
    });
    window.addEventListener("pointerup", e => {
      if (activeSession && e.pointerId === activeSession.pointerId && e.target !== liveCanvas) {
        endDrawingPointerSession(e);
      }
    });

    // Text selection detection & clicking existing highlights
    document.addEventListener("pointerup", e => {
      if (activeSession) return;
      if (isIgnoredAnnotatorNode(e.target)) return;
      setTimeout(handleSelectionCheck, 15);
    });

    document.addEventListener("click", e => {
      if (activeSession) return;
      if (performance.now() - lastPopoverOpenTs < 250) return;
      if (isIgnoredAnnotatorNode(e.target)) return;
      const sel = window.getSelection();
      if (sel && !sel.isCollapsed) return;

      closePopovers();

      // Clicking an existing text highlight / underline opens its inspector card when Studio is open
      if (state.studioOpen && (state.tool === "select" || state.tool === "highlight" || state.tool === "underline" || state.tool === "wavy")) {
        const hit = hitTestAnnotationAtViewport(e.clientX, e.clientY);
        if (hit && hit.anchor && hit.anchor.anchorType === "text") {
          openInspectorCard(hit.id, e.clientX, e.clientY, false);
        }
      }
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", e => {
      const tag = e.target && e.target.tagName;
      const editingText = tag === "INPUT" || tag === "TEXTAREA" || (e.target && e.target.isContentEditable);
      if (e.altKey && (e.key === "a" || e.key === "A")) {
        e.preventDefault();
        toggleStudio();
        return;
      }
      if (editingText) return;
      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && (e.key === "z" || e.key === "Z")) {
        if (state.studioOpen && state.undoStack.length) {
          e.preventDefault();
          undo();
        }
      } else if (
        (e.ctrlKey || e.metaKey) &&
        (e.key === "y" || e.key === "Y" || (e.shiftKey && (e.key === "z" || e.key === "Z")))
      ) {
        if (state.studioOpen && state.redoStack.length) {
          e.preventDefault();
          redo();
        }
      } else if (e.key === "Escape") {
        closePopovers();
        if (modalEl && !modalEl.hidden) modalEl.hidden = true;
      }
    });

    // Reflow & Theme-Switch Re-projection Listeners
    window.addEventListener("resize", () => {
      resizeLiveCanvas();
      scheduleRender();
    });
    window.addEventListener("lg:themechange", () => {
      scheduleRender();
    });
    document.addEventListener("toggle", () => {
      scheduleRender();
    }, true);

    if ("ResizeObserver" in window) {
      const ro = new ResizeObserver(() => scheduleRender());
      ro.observe(document.body);
    }

    // Cross-tab instant sync
    if (bc) {
      bc.onmessage = ev => {
        const msg = ev && ev.data;
        if (msg && msg.type === "doc-updated" && msg.slug === pageSlug && msg.doc) {
          state.items = msg.doc.items || [];
          state.deletedIds = new Set(msg.doc.deletedIds || []);
          state.updatedAt = msg.doc.updatedAt;
          resolveAllTextRanges();
          scheduleRender();
        }
      };
    }
  }

  /* ========================================================================
     12. Boot Sequence & Public Programmatic API
     ======================================================================== */
  async function boot() {
    injectUi();
    setTool(state.studioOpen ? state.tool : "select");

    // 1. Instant local restore (0ms network wait on reload)
    const localDoc = await readLocalDoc();
    if (localDoc) {
      state.items = localDoc.items || [];
      state.deletedIds = new Set(localDoc.deletedIds || []);
      state.updatedAt = localDoc.updatedAt || null;
      resolveAllTextRanges();
      renderAll();
    }

    // 2. Background Cloud merge (public annotations/<slug>.json + GitHub API)
    loadFromCloud({ manual: false });
  }

  window.__VP_ANNOTATOR__ = {
    getSlug: () => pageSlug,
    getState: () => ({
      slug: pageSlug,
      count: state.items.length,
      visible: state.visible,
      studioOpen: state.studioOpen,
      tool: state.tool,
      color: state.color,
      syncState: state.syncState,
      items: state.items.slice()
    }),
    setTool,
    setColor: c => {
      if (COLORS[c]) {
        state.color = c;
        updateToolbarStates();
      }
    },
    toggleStudio,
    setVisibility,
    saveToCloud,
    loadFromCloud,
    undo,
    redo
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    boot();
  }
})();
