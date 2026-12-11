/* ==========================================================================
   Visual Papers — Complete PDF-Style Mouse & PenTablet Web Annotator (v2.0)
   --------------------------------------------------------------------------
   1. Dual-Mode Eraser (Stroke-wise + True Geometric Area Splitter) &
      Continuous Varying Size Slider + Live Cursor Ring (Pen, Marker, Eraser).
   2. Microsoft Edge-Style Marker Auto-Detect Text ("🧲 Text Snap" ON/OFF).
   3. Smart Diagram Detection with Draw Pen ("✨ Auto-Shape"):
      Hand-drawn Line -> Line; Shaft+Hook or Line+Chevron -> Arrow;
      Closed loop -> Circle, Ellipse, or Box (Rectangle) + "Keep Raw Ink".
   4. Rich Text Box ("T Text"): Character-level non-uniform Bold, Italic,
      Underline, 5 distinct Fonts, arbitrary per-char Font Size & Color.
   5. Always-Clickable Collapsible Note & Question Snippet Cards +
      Global "Expand All / Collapse All" toggle.
   6. Multi-Object Selection (Rect Marquee + Freehand Lasso): Move, Scale,
      Recolor, Font, Resize, Cut, Copy, Paste, Duplicate & Delete.
   7. Extras: Fading Neon Laser Pointer ("☄ Laser"), Voice Dictation ("🎤"),
      Active-Recall Study Flashcards ("🃏 Study"), Auto-Save + Cloud Sync.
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
  const LS_CLIPBOARD_KEY = "vp_annos_clipboard_v2";
  const LS_SIZES_KEY = "vp_anno_sizes_v2";
  const LS_TOKEN_KEY = "vp_gh_sync_token_v1";
  const LS_AUTOSYNC_KEY = "vp_gh_autosync_v1";
  const LS_VISIBLE_KEY = "vp_anno_visible_v1";
  const LS_STUDIO_OPEN_KEY = "vp_anno_studio_open_v1";
  const LS_AUTOPEN_KEY = "vp_anno_stylus_autopen_v1";
  const LS_ERASER_MODE_KEY = "vp_anno_eraser_mode_v2";
  const LS_MARKER_SNAP_KEY = "vp_anno_marker_snap_v2";
  const LS_PEN_AUTOSHAPE_KEY = "vp_anno_pen_autoshape_v2";

  const COLORS = {
    gold: { label: "Gold", swatch: "#eab308", light: "#b45309", dark: "#fbbf24", markerLight: "rgba(250, 204, 21, 0.38)", markerDark: "rgba(250, 204, 21, 0.35)" },
    mint: { label: "Mint", swatch: "#10b981", light: "#047857", dark: "#34d399", markerLight: "rgba(52, 211, 153, 0.36)", markerDark: "rgba(52, 211, 153, 0.34)" },
    sky: { label: "Sky", swatch: "#0ea5e9", light: "#0369a1", dark: "#38bdf8", markerLight: "rgba(56, 189, 248, 0.34)", markerDark: "rgba(56, 189, 248, 0.36)" },
    coral: { label: "Coral", swatch: "#f43f5e", light: "#be123c", dark: "#fb7185", markerLight: "rgba(251, 113, 133, 0.32)", markerDark: "rgba(251, 113, 133, 0.36)" },
    violet: { label: "Violet", swatch: "#8b5cf6", light: "#6d28d9", dark: "#a78bfa", markerLight: "rgba(167, 139, 250, 0.34)", markerDark: "rgba(167, 139, 250, 0.38)" },
    ink: { label: "Adaptive Ink", swatch: "#475569", light: "#0f172a", dark: "#f8fafc", markerLight: "rgba(100, 116, 139, 0.28)", markerDark: "rgba(148, 163, 184, 0.32)" }
  };
  const COLOR_KEYS = Object.keys(COLORS);

  const FONTS = {
    sans: { label: "Sans Clean", stack: '"Inter", "Segoe UI", system-ui, sans-serif' },
    serif: { label: "Editorial Serif", stack: 'Georgia, "Cambria", "Times New Roman", serif' },
    mono: { label: "Code Mono", stack: '"Cascadia Code", "JetBrains Mono", Consolas, monospace' },
    hand: { label: "Handwritten", stack: '"Segoe Print", "Bradley Hand", "Comic Sans MS", cursive' },
    display: { label: "Poster Bold", stack: 'Impact, "Arial Black", "Trebuchet MS", sans-serif' }
  };
  const FONT_KEYS = Object.keys(FONTS);

  const LEGACY_SIZES = {
    S: { pen: 2.2, marker: 14, shape: 2.0 },
    M: { pen: 3.8, marker: 22, shape: 2.8 },
    L: { pen: 6.5, marker: 32, shape: 4.0 }
  };

  const SIZE_RANGES = {
    pen: { min: 1, max: 24, step: 0.5, def: 3.5 },
    marker: { min: 8, max: 64, step: 1, def: 22 },
    eraser: { min: 6, max: 84, step: 2, def: 28 },
    shape: { min: 1.5, max: 14, step: 0.5, def: 2.8 }
  };

  const DRAW_TOOLS = new Set([
    "marquee", "lasso", "pen", "marker", "textbox",
    "circle", "box", "arrow", "line", "note", "question", "eraser", "laser"
  ]);

  const rootEl = document.documentElement;
  const pageSlug = resolvePageSlug();
  const assetsBase = resolveAssetsBase();
  const annotationsRelUrl = assetsBase.replace(/assets\/$/, "annotations/") + pageSlug + ".json";

  function clampNum(v, lo, hi, fallback) {
    const n = Number(v);
    return Number.isFinite(n) ? Math.max(lo, Math.min(hi, n)) : fallback;
  }

  function loadSavedSizes() {
    const def = { pen: 3.5, marker: 22, eraser: 28, shape: 2.8 };
    try {
      const parsed = JSON.parse(window.localStorage.getItem(LS_SIZES_KEY) || "null");
      if (parsed && typeof parsed === "object") {
        return {
          pen: clampNum(parsed.pen, 1, 24, 3.5),
          marker: clampNum(parsed.marker, 8, 64, 22),
          eraser: clampNum(parsed.eraser, 6, 84, 28),
          shape: clampNum(parsed.shape, 1.5, 14, 2.8)
        };
      }
    } catch (_) {}
    return def;
  }

  let state = {
    items: [],
    deletedIds: new Set(),
    updatedAt: null,
    tool: "select",
    color: "gold",
    sizes: loadSavedSizes(),
    eraserMode: readStr(LS_ERASER_MODE_KEY, "stroke"),
    markerSnapText: readBool(LS_MARKER_SNAP_KEY, true),
    penAutoShape: readBool(LS_PEN_AUTOSHAPE_KEY, true),
    visible: readBool(LS_VISIBLE_KEY, true),
    studioOpen: readBool(LS_STUDIO_OPEN_KEY, false),
    stylusAutoPen: readBool(LS_AUTOPEN_KEY, true),
    autoSync: readBool(LS_AUTOSYNC_KEY, false),
    allNotesCollapsed: false,
    selectedIds: new Set(),
    activeTextBoxId: null,
    drawerOpen: false,
    drawerTab: "all",
    studyIdx: 0,
    studyFlipped: false,
    undoStack: [],
    redoStack: [],
    remoteSha: null,
    syncState: "saved"
  };

  const resolvedRanges = new Map();
  const anchorElCache = new Map();
  const laserTrails = [];
  let laserRaf = null;
  let savedRichRange = null;

  let svgLayer = null;
  let objectsLayer = null;
  let brushCursorEl = null;
  let liveCanvas = null;
  let liveCtx = null;
  let launcherEl = null;
  let studioEl = null;
  let selPopEl = null;
  let cardPopEl = null;
  let richBarEl = null;
  let selObjBarEl = null;
  let drawerEl = null;
  let modalEl = null;
  let toastEl = null;

  let saveTimer = null;
  let autoSyncTimer = null;
  let renderRaf = null;
  let toastTimer = null;
  let pendingCloudSaveAfterToken = false;
  let pendingSelectionRange = null;
  let lastPopoverOpenTs = 0;

  const bc = typeof BroadcastChannel !== "undefined" ? new BroadcastChannel("vp_annotator_bc_v1") : null;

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

  function readStr(key, fallback) {
    try {
      const v = window.localStorage.getItem(key);
      if (v) return v;
    } catch (_) {}
    return fallback;
  }

  function writeBool(key, val) {
    try { window.localStorage.setItem(key, val ? "true" : "false"); } catch (_) {}
  }

  function writeStr(key, val) {
    try { window.localStorage.setItem(key, String(val)); } catch (_) {}
  }

  function saveSizes() {
    try { window.localStorage.setItem(LS_SIZES_KEY, JSON.stringify(state.sizes)); } catch (_) {}
  }

  function isDarkTheme() {
    return rootEl.getAttribute("data-lg-mode") === "dark";
  }

  function strokeColorFor(colorKey) {
    if (colorKey && colorKey.startsWith("#")) return colorKey;
    const c = COLORS[colorKey] || COLORS.gold;
    return isDarkTheme() ? c.dark : c.light;
  }

  function markerColorFor(colorKey) {
    const c = COLORS[colorKey] || COLORS.gold;
    return isDarkTheme() ? c.markerDark : c.markerLight;
  }

  function getActiveSizeBucket(toolName) {
    const t = toolName || state.tool;
    if (t === "marker") return "marker";
    if (t === "eraser") return "eraser";
    if (t === "circle" || t === "box" || t === "arrow" || t === "line") return "shape";
    return "pen";
  }

  function itemStrokeWidth(it) {
    if (typeof it.strokeWidth === "number" && it.strokeWidth > 0) return it.strokeWidth;
    const leg = LEGACY_SIZES[it.sizeKey || "M"] || LEGACY_SIZES.M;
    if (it.kind === "marker") return leg.marker;
    if (it.kind === "shape") return leg.shape;
    return leg.pen;
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  const ALLOWED_RICH_TAGS = new Set(["SPAN", "B", "STRONG", "I", "EM", "U", "S", "STRIKE", "BR", "DIV", "P"]);
  const ALLOWED_STYLE_PROPS = new Set([
    "font-family", "font-size", "font-weight", "font-style",
    "text-decoration", "text-decoration-line", "color", "background-color"
  ]);

  function sanitizeRichHtml(rawHtml) {
    const tpl = document.createElement("template");
    tpl.innerHTML = String(rawHtml || "");
    function cleanNode(node) {
      const children = Array.from(node.childNodes);
      for (const ch of children) {
        if (ch.nodeType === 3) continue;
        if (ch.nodeType !== 1) { ch.remove(); continue; }
        if (!ALLOWED_RICH_TAGS.has(ch.tagName)) {
          cleanNode(ch);
          while (ch.firstChild) node.insertBefore(ch.firstChild, ch);
          ch.remove();
          continue;
        }
        const rawStyle = ch.getAttribute("style") || "";
        Array.from(ch.attributes).forEach(a => ch.removeAttribute(a.name));
        if (rawStyle) {
          const safeRules = [];
          rawStyle.split(";").forEach(pair => {
            const idx = pair.indexOf(":");
            if (idx === -1) return;
            const prop = pair.slice(0, idx).trim().toLowerCase();
            const val = pair.slice(idx + 1).trim();
            if (!ALLOWED_STYLE_PROPS.has(prop)) return;
            if (/url\s*\(|expression|javascript:/i.test(val)) return;
            safeRules.push(`${prop}: ${val}`);
          });
          if (safeRules.length) ch.setAttribute("style", safeRules.join("; "));
        }
        cleanNode(ch);
      }
    }
    cleanNode(tpl.content);
    return tpl.innerHTML;
  }

  function plainTextFromHtml(html) {
    const d = document.createElement("div");
    d.innerHTML = sanitizeRichHtml(html || "");
    return (d.textContent || "").trim();
  }

  function showToast(msg, ms = 2600, actionLabel = null, actionCb = null) {
    if (!toastEl) return;
    toastEl.innerHTML = "";
    const span = document.createElement("span");
    span.textContent = msg;
    toastEl.appendChild(span);
    if (actionLabel && typeof actionCb === "function") {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "vp-cloud-btn is-primary";
      btn.style.padding = "2px 8px";
      btn.style.minHeight = "22px";
      btn.textContent = actionLabel;
      btn.addEventListener("click", () => {
        toastEl.hidden = true;
        actionCb();
      });
      toastEl.appendChild(btn);
    }
    toastEl.hidden = false;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toastEl.hidden = true; }, ms);
  }

  function startVoiceDictation(onTranscript) {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      showToast("Voice dictation is not supported in this browser");
      return;
    }
    try {
      const rec = new SR();
      rec.lang = "en-US";
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      showToast("🎤 Listening… speak your note or question", 5000);
      rec.onresult = ev => {
        const text = ev.results && ev.results[0] && ev.results[0][0] ? ev.results[0][0].transcript : "";
        if (text) {
          onTranscript(text);
          showToast("✓ Transcribed voice note");
        }
      };
      rec.onerror = () => showToast("Voice dictation stopped");
      rec.start();
    } catch (_) {
      showToast("Microphone permission unavailable");
    }
  }

  function isIgnoredAnnotatorNode(node) {
    const el = node && node.nodeType === 1 ? node : node && node.parentElement;
    if (!el || !el.closest) return false;
    return Boolean(
      el.closest(
        ".vp-anno-launcher, .vp-anno-studio, .vp-anno-sel-pop, .vp-anno-card-pop, .vp-rich-toolbar, .vp-sel-obj-bar, .vp-anno-drawer, .vp-anno-modal, .vp-anno-objects-layer, .vp-anno-svg-layer, .vp-brush-cursor, .vp-anno-toast, .lg-dock, .lg-back-btn, .lg-theme-pill, .lg-backdrop, script, style, noscript"
      )
    );
  }

  function snapshotItems() {
    return JSON.stringify({ items: state.items, deletedIds: Array.from(state.deletedIds) });
  }

  function pushUndo() {
    const snap = snapshotItems();
    if (state.undoStack.length && state.undoStack[state.undoStack.length - 1] === snap) return;
    state.undoStack.push(snap);
    if (state.undoStack.length > 60) state.undoStack.shift();
    state.redoStack.length = 0;
    updateToolbarStates();
  }

  function restoreSnapshot(snapStr) {
    try {
      const parsed = JSON.parse(snapStr);
      state.items = Array.isArray(parsed.items) ? parsed.items : [];
      state.deletedIds = new Set(Array.isArray(parsed.deletedIds) ? parsed.deletedIds : []);
      state.selectedIds.clear();
      state.activeTextBoxId = null;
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
    restoreSnapshot(state.undoStack.pop());
    showToast("Undid last action");
  }

  function redo() {
    if (!state.redoStack.length) return;
    state.undoStack.push(snapshotItems());
    restoreSnapshot(state.redoStack.pop());
    showToast("Redid action");
  }

  /* ========================================================================
     Text Anchors & Edge-Style Auto-Detect Text Snap
     ======================================================================== */
  function collectTextMap(root) {
    const segs = [];
    let full = "";
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        if (!node.nodeValue || isIgnoredAnnotatorNode(node)) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }
    });
    let n;
    while ((n = walker.nextNode())) {
      const len = n.nodeValue.length;
      if (!len) continue;
      segs.push({ node: n, start: full.length, end: full.length + len });
      full += n.nodeValue;
    }
    return { full, segs };
  }

  function findNearestStableIdContainer(node) {
    let el = node && node.nodeType === 1 ? node : node && node.parentElement;
    while (el && el !== document.body && el !== rootEl) {
      if (el.id && !el.id.startsWith("vp-") && !el.id.startsWith("lg-")) return el;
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

    let startOffset = -1, endOffset = -1;
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      if (s.node === range.startContainer) startOffset = s.start + range.startOffset;
      if (s.node === range.endContainer) endOffset = s.start + range.endOffset;
    }

    if (startOffset < 0 || endOffset < 0) {
      try {
        const preRange = document.createRange();
        preRange.selectNodeContents(container);
        preRange.setEnd(range.startContainer, range.startOffset);
        const idx = full.indexOf(exact, Math.max(0, preRange.toString().length - 32));
        if (idx !== -1) { startOffset = idx; endOffset = idx + exact.length; }
      } catch (_) {}
    }
    if (startOffset < 0) {
      const idx = full.indexOf(exact);
      if (idx === -1) return null;
      startOffset = idx;
      endOffset = idx + exact.length;
    }

    return {
      anchorType: "text",
      containerId,
      exact,
      prefix: full.slice(Math.max(0, startOffset - 36), startOffset),
      suffix: full.slice(endOffset, Math.min(full.length, endOffset + 36)),
      startOffset,
      endOffset
    };
  }

  function offsetsToRange(segs, start, end) {
    let startNode = null, startOff = 0, endNode = null, endOff = 0;
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      if (!startNode && start >= s.start && start <= s.end) {
        startNode = s.node; startOff = start - s.start;
      }
      if (end >= s.start && end <= s.end) {
        endNode = s.node; endOff = end - s.start;
        if (startNode) break;
      }
    }
    if (!startNode || !endNode) return null;
    try {
      const r = document.createRange();
      r.setStart(startNode, startOff);
      r.setEnd(endNode, endOff);
      return r;
    } catch (_) { return null; }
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
      if (
        typeof anchor.startOffset === "number" &&
        typeof anchor.endOffset === "number" &&
        full.slice(anchor.startOffset, anchor.endOffset) === anchor.exact
      ) {
        const fastRange = offsetsToRange(segs, anchor.startOffset, anchor.endOffset);
        if (fastRange) return fastRange;
      }
      let bestIdx = -1, bestScore = -1, searchFrom = 0;
      while (searchFrom <= full.length) {
        const idx = full.indexOf(anchor.exact, searchFrom);
        if (idx === -1) break;
        let score = 0;
        if (anchor.prefix) {
          const pre = full.slice(Math.max(0, idx - anchor.prefix.length), idx);
          for (let k = 1; k <= Math.min(pre.length, anchor.prefix.length); k++) {
            if (pre[pre.length - k] === anchor.prefix[anchor.prefix.length - k]) score += 2;
            else break;
          }
        }
        if (anchor.suffix) {
          const suf = full.slice(idx + anchor.exact.length, idx + anchor.exact.length + anchor.suffix.length);
          for (let k = 0; k < Math.min(suf.length, anchor.suffix.length); k++) {
            if (suf[k] === anchor.suffix[k]) score += 2;
            else break;
          }
        }
        if (typeof anchor.startOffset === "number") score -= Math.min(25, Math.abs(idx - anchor.startOffset) / 200);
        if (score > bestScore) { bestScore = score; bestIdx = idx; }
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
      if (r.width > 0.5 && r.height > 0.5) raw.push({ left: r.left, top: r.top, right: r.right, bottom: r.bottom });
    }
    if (!raw.length) return [];
    raw.sort((a, b) => (Math.abs(a.top - b.top) > 6 ? a.top - b.top : a.left - b.left));
    const merged = [raw[0]];
    for (let i = 1; i < raw.length; i++) {
      const cur = raw[i], prev = merged[merged.length - 1];
      if (Math.abs((cur.top + cur.bottom) * 0.5 - (prev.top + prev.bottom) * 0.5) <= 8 && cur.left <= prev.right + 14) {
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

  function caretFromViewportPoint(clientX, clientY) {
    const prevDisplay = liveCanvas ? liveCanvas.style.display : "";
    if (liveCanvas) liveCanvas.style.display = "none";
    try {
      const topEl = document.elementFromPoint(clientX, clientY);
      if (!topEl || isIgnoredAnnotatorNode(topEl)) return null;
      if (topEl.closest && topEl.closest("canvas, svg, img, video, button, input, select, textarea")) return null;

      let node = null, offset = 0;
      if (typeof document.caretPositionFromPoint === "function") {
        const pos = document.caretPositionFromPoint(clientX, clientY);
        if (pos && pos.offsetNode) { node = pos.offsetNode; offset = pos.offset; }
      } else if (typeof document.caretRangeFromPoint === "function") {
        const r = document.caretRangeFromPoint(clientX, clientY);
        if (r && r.startContainer) { node = r.startContainer; offset = r.startOffset; }
      }
      if (!node || node.nodeType !== 3 || isIgnoredAnnotatorNode(node)) return null;

      const probe = document.createRange();
      const len = node.nodeValue.length;
      probe.setStart(node, Math.max(0, Math.min(len, offset)));
      probe.setEnd(node, Math.max(0, Math.min(len, offset + (offset < len ? 1 : 0))));
      const rc = probe.getBoundingClientRect();
      if (rc && rc.height > 0) {
        if (clientY < rc.top - 26 || clientY > rc.bottom + 26 || clientX < rc.left - 56 || clientX > rc.right + 56) {
          return null;
        }
      }
      return { node, offset };
    } catch (_) {
      return null;
    } finally {
      if (liveCanvas) liveCanvas.style.display = prevDisplay;
    }
  }

  function buildRangeBetweenCarets(cA, cB) {
    if (!cA || !cB) return null;
    try {
      const rA = document.createRange(); rA.setStart(cA.node, cA.offset); rA.collapse(true);
      const rB = document.createRange(); rB.setStart(cB.node, cB.offset); rB.collapse(true);
      const out = document.createRange();
      if (rA.compareBoundaryPoints(Range.START_TO_START, rB) <= 0) {
        out.setStart(cA.node, cA.offset); out.setEnd(cB.node, cB.offset);
      } else {
        out.setStart(cB.node, cB.offset); out.setEnd(cA.node, cA.offset);
      }
      if (out.toString().trim().length < 2) return null;
      return out;
    } catch (_) { return null; }
  }

  /* ========================================================================
     Semantic Block Anchors, Diagram Shape Recognizer & Dual Area Eraser
     ======================================================================== */
  const ANCHOR_BLOCK_SEL = [
    ".lab", ".story-lab", ".callout", ".panel", ".card", ".p-card",
    ".eq-box", ".official", ".official-figure", ".stat-card", ".glossary-card",
    ".summary-card", ".example", ".decision", "figure", "table", "pre",
    "blockquote", "p", "li", "h1", "h2", "h3", "h4", "section", "article", "main"
  ].join(",");

  function buildDeterministicSelector(el) {
    if (!el || el === document.body || el === rootEl) return "body";
    if (el.id && !el.id.startsWith("vp-") && !el.id.startsWith("lg-")) return "#" + CSS.escape(el.id);
    const parts = [];
    let cur = el;
    while (cur && cur !== document.body && cur !== rootEl) {
      if (cur.id && !cur.id.startsWith("vp-") && !cur.id.startsWith("lg-")) {
        parts.unshift("#" + CSS.escape(cur.id));
        break;
      }
      const tag = cur.tagName.toLowerCase();
      let nth = 1, sib = cur.previousElementSibling;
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
      if (found) { anchorElCache.set(selector, found); return found; }
    } catch (_) {}
    return document.body;
  }

  function pickAnchorAtPoint(clientX, clientY) {
    const els = document.elementsFromPoint(clientX, clientY);
    for (let i = 0; i < els.length; i++) {
      const el = els[i];
      if (el === liveCanvas || isIgnoredAnnotatorNode(el) || el === document.body || el === rootEl) continue;
      const block = el.closest ? el.closest(ANCHOR_BLOCK_SEL) : null;
      const candidate = block && !isIgnoredAnnotatorNode(block) ? block : el;
      const r = candidate.getBoundingClientRect();
      if (r.width >= 48 && r.height >= 16) {
        return { el: candidate, selector: buildDeterministicSelector(candidate), rect: r };
      }
    }
    const bodyRect = document.body.getBoundingClientRect();
    return {
      el: document.body,
      selector: "body",
      rect: {
        left: bodyRect.left,
        top: bodyRect.top,
        width: Math.max(320, document.documentElement.clientWidth),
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
        width: Math.max(320, document.documentElement.clientWidth),
        height: Math.max(400, document.documentElement.scrollHeight)
      };
    }
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return null;
    return { left: r.left + window.scrollX, top: r.top + window.scrollY, width: r.width, height: r.height };
  }

  function round4(n) { return Math.round(n * 10000) / 10000; }

  function pointToSegmentDist(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1, dy = y2 - y1;
    const lenSq = dx * dx + dy * dy;
    if (lenSq === 0) return Math.hypot(px - x1, py - y1);
    const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }

  function pointInPolygon(px, py, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
      if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi) inside = !inside;
    }
    return inside;
  }

  function simplifyPoints(pts, tolPx) {
    if (pts.length <= 3) return pts;
    const sqTol = tolPx * tolPx, out = [pts[0]];
    let prev = pts[0];
    for (let i = 1; i < pts.length - 1; i++) {
      const dx = pts[i].x - prev.x, dy = pts[i].y - prev.y;
      if (dx * dx + dy * dy >= sqTol) { out.push(pts[i]); prev = pts[i]; }
    }
    out.push(pts[pts.length - 1]);
    return out;
  }

  function rdpSimplify(pts, eps) {
    if (pts.length <= 2) return pts.slice();
    let maxD = 0, idx = 0;
    const first = pts[0], last = pts[pts.length - 1];
    for (let i = 1; i < pts.length - 1; i++) {
      const d = pointToSegmentDist(pts[i].x, pts[i].y, first.x, first.y, last.x, last.y);
      if (d > maxD) { maxD = d; idx = i; }
    }
    if (maxD > eps) {
      const left = rdpSimplify(pts.slice(0, idx + 1), eps);
      const right = rdpSimplify(pts.slice(idx), eps);
      return left.slice(0, -1).concat(right);
    }
    return [first, last];
  }

  function recognizeDiagramShape(pts) {
    if (!pts || pts.length < 5) return null;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, pathLen = 0;
    const cumLen = [0];
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
      if (i > 0) {
        pathLen += Math.hypot(p.x - pts[i - 1].x, p.y - pts[i - 1].y);
        cumLen.push(pathLen);
      }
    }
    const W = maxX - minX, H = maxY - minY, diag = Math.hypot(W, H);
    if (pathLen < 26 || diag < 20) return null;

    const p0 = pts[0], pEnd = pts[pts.length - 1];
    const endDist = Math.hypot(pEnd.x - p0.x, pEnd.y - p0.y);

    // 1. Two-Stroke V-Chevron Arrowhead near an existing Line endpoint
    const rdpSmall = rdpSimplify(pts, Math.max(4, diag * 0.09));
    if (rdpSmall.length === 3 && pathLen < 150 && endDist > 10) {
      const [v0, vApex, v2] = rdpSmall;
      const leg1 = Math.hypot(vApex.x - v0.x, vApex.y - v0.y);
      const leg2 = Math.hypot(v2.x - vApex.x, v2.y - vApex.y);
      if (leg1 >= 7 && leg2 >= 7 && leg1 / leg2 >= 0.28 && leg1 / leg2 <= 3.6) {
        const cosAng = ((v0.x - vApex.x) * (v2.x - vApex.x) + (v0.y - vApex.y) * (v2.y - vApex.y)) / (leg1 * leg2);
        if (cosAng >= -0.35 && cosAng <= 0.88) {
          const apexDocX = vApex.x + window.scrollX, apexDocY = vApex.y + window.scrollY;
          for (let i = state.items.length - 1; i >= 0; i--) {
            const it = state.items[i];
            if (it.kind === "shape" && it.shape === "line" && it.anchor && it.anchor.anchorType === "element") {
              const box = getAnchorDocBox(it.anchor.selector);
              if (!box) continue;
              const lx1 = box.left + it.rx1 * box.width, ly1 = box.top + it.ry1 * box.height;
              const lx2 = box.left + it.rx2 * box.width, ly2 = box.top + it.ry2 * box.height;
              if (Math.hypot(apexDocX - lx2, apexDocY - ly2) <= 30) {
                return { kind: "upgrade-line-to-arrow", targetId: it.id, flip: false };
              }
              if (Math.hypot(apexDocX - lx1, apexDocY - ly1) <= 30) {
                return { kind: "upgrade-line-to-arrow", targetId: it.id, flip: true };
              }
            }
          }
        }
      }
    }

    // 2. Single-Stroke Arrow (straight shaft + tip hook)
    let kPeak = 0, dPeak = 0;
    for (let i = Math.floor(pts.length * 0.55); i < pts.length; i++) {
      const d = Math.hypot(pts[i].x - p0.x, pts[i].y - p0.y);
      if (d > dPeak) { dPeak = d; kPeak = i; }
    }
    const shaftLen = cumLen[kPeak], tailLen = pathLen - shaftLen;
    if (dPeak >= 30 && shaftLen > 0 && dPeak / shaftLen >= 0.90 && tailLen >= 7 && tailLen <= dPeak * 0.52) {
      const pTip = pts[kPeak];
      const tailDist = Math.hypot(pEnd.x - pTip.x, pEnd.y - pTip.y);
      if (tailDist >= 6) {
        const dot = ((pTip.x - p0.x) * (pEnd.x - pTip.x) + (pTip.y - p0.y) * (pEnd.y - pTip.y)) / (dPeak * tailDist);
        if (dot < -0.18) {
          return { kind: "shape", shape: "arrow", label: "Arrow", x1: p0.x, y1: p0.y, x2: pTip.x, y2: pTip.y };
        }
      }
    }

    // 3. Straight Line
    if (endDist / pathLen >= 0.91) {
      let maxDev = 0;
      for (let i = 1; i < pts.length - 1; i++) {
        maxDev = Math.max(maxDev, pointToSegmentDist(pts[i].x, pts[i].y, p0.x, p0.y, pEnd.x, pEnd.y));
      }
      if (maxDev <= Math.max(7.5, endDist * 0.075)) {
        let x2 = pEnd.x, y2 = pEnd.y;
        const dx = x2 - p0.x, dy = y2 - p0.y;
        if (Math.abs(dy) <= Math.abs(dx) * 0.08) y2 = p0.y;
        else if (Math.abs(dx) <= Math.abs(dy) * 0.08) x2 = p0.x;
        return { kind: "shape", shape: "line", label: "Line", x1: p0.x, y1: p0.y, x2, y2 };
      }
    }

    // 4. Closed Loop -> Box (Rectangle), Circle, or Ellipse
    const isClosed = endDist <= Math.max(38, pathLen * 0.28);
    if (isClosed && W >= 22 && H >= 22 && pathLen >= 1.75 * diag && pathLen <= 4.7 * diag) {
      let area2 = 0, axisAlignedLen = 0;
      for (let i = 0; i < pts.length; i++) {
        const a = pts[i], b = pts[(i + 1) % pts.length];
        area2 += a.x * b.y - b.x * a.y;
        if (i < pts.length - 1) {
          const segDx = Math.abs(b.x - a.x), segDy = Math.abs(b.y - a.y);
          const segL = Math.hypot(segDx, segDy);
          if (segL > 0.5 && (segDy <= segDx * 0.36 || segDx <= segDy * 0.36)) axisAlignedLen += segL;
        }
      }
      const fillRatio = (Math.abs(area2) * 0.5) / Math.max(1, W * H);
      const axisFrac = axisAlignedLen / Math.max(1, pathLen);

      const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5;
      const rx = Math.max(4, W * 0.5), ry = Math.max(4, H * 0.5);
      let sqErr = 0;
      for (let i = 0; i < pts.length; i++) {
        const nr = Math.hypot((pts[i].x - cx) / rx, (pts[i].y - cy) / ry);
        sqErr += (nr - 1) * (nr - 1);
      }
      const ellipseRms = Math.sqrt(sqErr / pts.length);

      const rdp = rdpSimplify(pts, Math.max(5.5, diag * 0.068));
      let sharpCorners = 0;
      for (let i = 1; i < rdp.length - 1; i++) {
        const a = rdp[i - 1], b = rdp[i], c = rdp[i + 1];
        const l1 = Math.hypot(b.x - a.x, b.y - a.y), l2 = Math.hypot(c.x - b.x, c.y - b.y);
        if (l1 < 8 || l2 < 8) continue;
        const dot = ((b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y)) / (l1 * l2);
        const turnDeg = (Math.acos(Math.max(-1, Math.min(1, dot))) * 180) / Math.PI;
        if (turnDeg >= 48 && turnDeg <= 135) sharpCorners++;
      }

      if (
        (sharpCorners >= 3 && sharpCorners <= 6 && fillRatio >= 0.71 && axisFrac >= 0.48) ||
        (fillRatio >= 0.82 && axisFrac >= 0.58 && ellipseRms > 0.115)
      ) {
        return { kind: "shape", shape: "box", crisp: true, label: "Box", x1: minX, y1: minY, x2: maxX, y2: maxY };
      }

      if (ellipseRms <= 0.21 && fillRatio >= 0.54 && fillRatio <= 0.91) {
        const aspect = W / H;
        if (aspect >= 0.82 && aspect <= 1.22) {
          const r = (W + H) * 0.25;
          return { kind: "shape", shape: "circle", crisp: true, label: "Circle", x1: cx - r, y1: cy - r, x2: cx + r, y2: cy + r };
        }
        return { kind: "shape", shape: "circle", crisp: true, label: "Ellipse", x1: minX, y1: minY, x2: maxX, y2: maxY };
      }
    }
    return null;
  }

  function tessellateShapeToDocPoints(it, box) {
    const x1 = box.left + it.rx1 * box.width, y1 = box.top + it.ry1 * box.height;
    const x2 = box.left + it.rx2 * box.width, y2 = box.top + it.ry2 * box.height;
    const minX = Math.min(x1, x2), maxX = Math.max(x1, x2), minY = Math.min(y1, y2), maxY = Math.max(y1, y2);
    const pts = [];
    const addSeg = (ax, ay, bx, by) => {
      const steps = Math.max(2, Math.ceil(Math.hypot(bx - ax, by - ay) / 4));
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        pts.push({ x: ax + (bx - ax) * t, y: ay + (by - ay) * t, p: 0.5 });
      }
    };
    if (it.shape === "line" || it.shape === "arrow") addSeg(x1, y1, x2, y2);
    else if (it.shape === "box") {
      addSeg(minX, minY, maxX, minY); addSeg(maxX, minY, maxX, maxY);
      addSeg(maxX, maxY, minX, maxY); addSeg(minX, maxY, minX, minY);
    } else if (it.shape === "circle") {
      const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5;
      const rx = Math.max(2, (maxX - minX) * 0.5), ry = Math.max(2, (maxY - minY) * 0.5);
      const steps = Math.max(36, Math.ceil((Math.PI * (rx + ry)) / 4));
      for (let i = 0; i <= steps; i++) {
        const ang = (i / steps) * Math.PI * 2;
        pts.push({ x: cx + Math.cos(ang) * rx, y: cy + Math.sin(ang) * ry, p: 0.5 });
      }
    }
    return pts;
  }

  function applyAreaEraseSweep(docAx, docAy, docBx, docBy, radiusPx, onFirstMutate) {
    let mutated = false;
    const nextItems = [];
    const stepMax = Math.max(2.2, radiusPx * 0.35);
    const minEx = Math.min(docAx, docBx) - radiusPx - 24, maxEx = Math.max(docAx, docBx) + radiusPx + 24;
    const minEy = Math.min(docAy, docBy) - radiusPx - 24, maxEy = Math.max(docAy, docBy) + radiusPx + 24;
    const insideEraser = (x, y) => pointToSegmentDist(x, y, docAx, docAy, docBx, docBy) <= radiusPx;

    const findBoundary = (ox, oy, op, ix, iy, ip) => {
      let lo = 0, hi = 1;
      for (let k = 0; k < 6; k++) {
        const mid = (lo + hi) * 0.5;
        if (insideEraser(ox + (ix - ox) * mid, oy + (iy - oy) * mid)) hi = mid;
        else lo = mid;
      }
      return { x: ox + (ix - ox) * lo, y: oy + (iy - oy) * lo, p: op + (ip - op) * lo };
    };

    for (let idx = 0; idx < state.items.length; idx++) {
      const it = state.items[idx];
      if (!it.anchor || it.anchor.anchorType !== "element" || (it.kind !== "ink" && it.kind !== "marker" && it.kind !== "shape")) {
        nextItems.push(it);
        continue;
      }
      const box = getAnchorDocBox(it.anchor.selector);
      if (!box) { nextItems.push(it); continue; }

      let docPts = null;
      if (it.kind === "shape") {
        const sx1 = box.left + it.rx1 * box.width, sy1 = box.top + it.ry1 * box.height;
        const sx2 = box.left + it.rx2 * box.width, sy2 = box.top + it.ry2 * box.height;
        if (Math.max(sx1, sx2) < minEx || Math.min(sx1, sx2) > maxEx || Math.max(sy1, sy2) < minEy || Math.min(sy1, sy2) > maxEy) {
          nextItems.push(it); continue;
        }
        const cand = tessellateShapeToDocPoints(it, box);
        if (!cand.some(pt => insideEraser(pt.x, pt.y))) { nextItems.push(it); continue; }
        docPts = cand;
      } else {
        const raw = it.points || [];
        if (!raw.length) continue;
        let sMinX = Infinity, sMaxX = -Infinity, sMinY = Infinity, sMaxY = -Infinity;
        docPts = new Array(raw.length);
        for (let i = 0; i < raw.length; i++) {
          const x = box.left + raw[i][0] * box.width, y = box.top + raw[i][1] * box.height;
          if (x < sMinX) sMinX = x; if (x > sMaxX) sMaxX = x;
          if (y < sMinY) sMinY = y; if (y > sMaxY) sMaxY = y;
          docPts[i] = { x, y, p: raw[i][2] !== undefined ? raw[i][2] : 0.5 };
        }
        if (sMaxX < minEx || sMinX > maxEx || sMaxY < minEy || sMinY > maxEy) { nextItems.push(it); continue; }
      }

      const dense = [docPts[0]];
      for (let i = 1; i < docPts.length; i++) {
        const a = docPts[i - 1], b = docPts[i], d = Math.hypot(b.x - a.x, b.y - a.y);
        if (d > stepMax) {
          const n = Math.ceil(d / stepMax);
          for (let s = 1; s < n; s++) {
            const t = s / n;
            dense.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, p: a.p + (b.p - a.p) * t });
          }
        }
        dense.push(b);
      }

      const flags = dense.map(pt => insideEraser(pt.x, pt.y));
      if (!flags.some(Boolean)) { nextItems.push(it); continue; }

      if (!mutated) { if (typeof onFirstMutate === "function") onFirstMutate(); mutated = true; }
      state.deletedIds.add(it.id);

      const runs = [];
      let curRun = [];
      for (let i = 0; i < dense.length; i++) {
        const pt = dense[i], er = flags[i];
        if (!er) {
          if (i > 0 && flags[i - 1]) curRun.push(findBoundary(pt.x, pt.y, pt.p, dense[i - 1].x, dense[i - 1].y, dense[i - 1].p));
          curRun.push(pt);
        } else if (i > 0 && !flags[i - 1]) {
          curRun.push(findBoundary(dense[i - 1].x, dense[i - 1].y, dense[i - 1].p, pt.x, pt.y, pt.p));
          if (curRun.length >= 2) runs.push(curRun);
          curRun = [];
        }
      }
      if (curRun.length >= 2) runs.push(curRun);

      const bw = Math.max(1, box.width), bh = Math.max(1, box.height);
      const now = new Date().toISOString(), sw = itemStrokeWidth(it);
      for (let rIdx = 0; rIdx < runs.length; rIdx++) {
        const simplified = simplifyPoints(runs[rIdx], it.kind === "marker" ? 2.0 : 1.1);
        if (simplified.length < 2) continue;
        let runLen = 0;
        for (let k = 1; k < simplified.length; k++) runLen += Math.hypot(simplified[k].x - simplified[k - 1].x, simplified[k].y - simplified[k - 1].y);
        if (runLen < 2.2) continue;
        nextItems.push({
          id: uid(),
          kind: it.kind === "marker" ? "marker" : "ink",
          color: it.color || "gold",
          strokeWidth: sw,
          createdAt: it.createdAt || now,
          updatedAt: now,
          anchor: { anchorType: "element", selector: it.anchor.selector },
          points: simplified.map(pt => [
            round4((pt.x - box.left) / bw),
            round4((pt.y - box.top) / bh),
            Math.round((pt.p ?? 0.5) * 100) / 100
          ])
        });
      }
    }

    if (mutated) {
      state.items = nextItems;
      state.updatedAt = new Date().toISOString();
      scheduleRender();
      scheduleLocalSave();
    }
    return mutated;
  }

  /* ========================================================================
     SVG Path Builders, Object Geometry & Rich Text Character Styler
     ======================================================================== */
  function buildSmoothCenterlineSvgPath(docPts) {
    if (!docPts.length) return "";
    if (docPts.length === 1) return `M ${docPts[0].x.toFixed(1)} ${docPts[0].y.toFixed(1)} l 0.2 0.2`;
    let d = `M ${docPts[0].x.toFixed(1)} ${docPts[0].y.toFixed(1)}`;
    for (let i = 1; i < docPts.length - 1; i++) {
      d += ` Q ${docPts[i].x.toFixed(1)} ${docPts[i].y.toFixed(1)} ${((docPts[i].x + docPts[i + 1].x) * 0.5).toFixed(1)} ${((docPts[i].y + docPts[i + 1].y) * 0.5).toFixed(1)}`;
    }
    const last = docPts[docPts.length - 1];
    return d + ` L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
  }

  function buildVariablePressurePolygonPath(docPts, baseWidth) {
    if (docPts.length < 3) return null;
    let minP = 1, maxP = 0;
    for (let i = 0; i < docPts.length; i++) {
      const p = docPts[i].p ?? 0.5;
      if (p < minP) minP = p; if (p > maxP) maxP = p;
    }
    if (maxP - minP < 0.07) return null;
    const leftSide = [], rightSide = [];
    for (let i = 0; i < docPts.length; i++) {
      const cur = docPts[i], prev = docPts[Math.max(0, i - 1)], next = docPts[Math.min(docPts.length - 1, i + 1)];
      const tx = next.x - prev.x, ty = next.y - prev.y, len = Math.hypot(tx, ty) || 1;
      const nx = -ty / len, ny = tx / len;
      const radius = Math.max(0.65, baseWidth * (0.28 + 0.64 * (cur.p ?? 0.5)));
      leftSide.push({ x: cur.x + nx * radius, y: cur.y + ny * radius });
      rightSide.push({ x: cur.x - nx * radius, y: cur.y - ny * radius });
    }
    let d = `M ${leftSide[0].x.toFixed(1)} ${leftSide[0].y.toFixed(1)}`;
    for (let i = 1; i < leftSide.length; i++) d += ` L ${leftSide[i].x.toFixed(1)} ${leftSide[i].y.toFixed(1)}`;
    for (let i = rightSide.length - 1; i >= 0; i--) d += ` L ${rightSide[i].x.toFixed(1)} ${rightSide[i].y.toFixed(1)}`;
    return d + " Z";
  }

  function buildSketchyRectPath(x, y, w, h, seed) {
    const rnd = seededRand(seed), j = () => (rnd() - 0.5) * 2.2;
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
    const rnd = seededRand(seed), steps = 16;
    let d = "";
    for (let i = 0; i <= steps + 1; i++) {
      const ang = (i / steps) * Math.PI * 2 - 0.35;
      const drx = rx * (1 + (rnd() - 0.5) * 0.038), dry = ry * (1 + (rnd() - 0.5) * 0.045);
      d += (i === 0 ? "M " : " L ") + (cx + Math.cos(ang) * drx).toFixed(1) + " " + (cy + Math.sin(ang) * dry).toFixed(1);
    }
    return d;
  }

  function buildWavyLinePath(x1, x2, y) {
    const amp = 1.85, step = 5.5;
    let d = `M ${x1.toFixed(1)} ${y.toFixed(1)}`, up = true;
    for (let x = x1 + step; x <= x2; x += step) {
      d += ` Q ${(x - step * 0.5).toFixed(1)} ${(y + (up ? -amp : amp)).toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)}`;
      up = !up;
    }
    return d;
  }

  function buildArrowPath(x1, y1, x2, y2) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const headLen = Math.min(18, Math.max(9.5, Math.hypot(x2 - x1, y2 - y1) * 0.22));
    const a1 = ang - Math.PI * 0.82, a2 = ang + Math.PI * 0.82;
    return `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} M ${(x2 + Math.cos(a1) * headLen).toFixed(1)} ${(y2 + Math.sin(a1) * headLen).toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} L ${(x2 + Math.cos(a2) * headLen).toFixed(1)} ${(y2 + Math.sin(a2) * headLen).toFixed(1)}`;
  }

  function getItemDocGeometry(it) {
    if (!it || !it.anchor) return null;
    if (it.anchor.anchorType === "text") {
      const r = resolvedRanges.get(it.id) || resolveTextAnchor(it.anchor);
      if (!r) return null;
      const rc = r.getBoundingClientRect();
      if (!rc || (!rc.width && !rc.height)) return null;
      const minX = rc.left + window.scrollX, minY = rc.top + window.scrollY;
      const maxX = rc.right + window.scrollX, maxY = rc.bottom + window.scrollY;
      return {
        minX, minY, maxX, maxY,
        samples: [{ x: (minX + maxX) * 0.5, y: (minY + maxY) * 0.5 }, { x: minX, y: minY }, { x: maxX, y: maxY }]
      };
    }
    if (it.anchor.anchorType === "element") {
      const box = getAnchorDocBox(it.anchor.selector);
      if (!box) return null;
      if (it.kind === "ink" || it.kind === "marker") {
        const pts = it.points || [];
        if (!pts.length) return null;
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        const samples = [], step = Math.max(1, Math.floor(pts.length / 12));
        for (let i = 0; i < pts.length; i++) {
          const x = box.left + pts[i][0] * box.width, y = box.top + pts[i][1] * box.height;
          if (x < minX) minX = x; if (x > maxX) maxX = x;
          if (y < minY) minY = y; if (y > maxY) maxY = y;
          if (i % step === 0 || i === pts.length - 1) samples.push({ x, y });
        }
        return { minX, minY, maxX, maxY, samples };
      }
      if (it.kind === "shape") {
        const x1 = box.left + it.rx1 * box.width, y1 = box.top + it.ry1 * box.height;
        const x2 = box.left + it.rx2 * box.width, y2 = box.top + it.ry2 * box.height;
        const minX = Math.min(x1, x2), maxX = Math.max(x1, x2), minY = Math.min(y1, y2), maxY = Math.max(y1, y2);
        return {
          minX, minY, maxX, maxY,
          samples: [{ x: x1, y: y1 }, { x: x2, y: y2 }, { x: (x1 + x2) * 0.5, y: (y1 + y2) * 0.5 }, { x: minX, y: maxY }, { x: maxX, y: minY }]
        };
      }
      if (it.kind === "pin" || it.kind === "textbox") {
        const px = box.left + it.rx * box.width, py = box.top + it.ry * box.height;
        const el = objectsLayer && objectsLayer.querySelector(`[data-anno-id="${it.id}"]`);
        const w = el ? el.offsetWidth || (it.widthPx || 160) : (it.widthPx || 160);
        const h = el ? el.offsetHeight || 34 : 34;
        return {
          minX: px, minY: py, maxX: px + w, maxY: py + h,
          samples: [{ x: px + w * 0.5, y: py + h * 0.5 }, { x: px + 8, y: py + 8 }, { x: px + w - 8, y: py + h - 8 }]
        };
      }
    }
    return null;
  }

  function getSelectionDocBounds() {
    if (!state.selectedIds.size) return null;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, count = 0;
    for (let i = 0; i < state.items.length; i++) {
      const it = state.items[i];
      if (!state.selectedIds.has(it.id)) continue;
      const g = getItemDocGeometry(it);
      if (!g) continue;
      if (g.minX < minX) minX = g.minX;
      if (g.minY < minY) minY = g.minY;
      if (g.maxX > maxX) maxX = g.maxX;
      if (g.maxY > maxY) maxY = g.maxY;
      count++;
    }
    return count ? { minX: minX - 6, minY: minY - 6, maxX: maxX + 6, maxY: maxY + 6, count } : null;
  }

  function saveCurrentRichSelection(editorEl) {
    const sel = window.getSelection();
    if (!sel || sel.rangeCount === 0) return;
    const r = sel.getRangeAt(0);
    if (editorEl && editorEl.contains(r.commonAncestorContainer)) {
      savedRichRange = r.cloneRange();
    }
  }

  function restoreRichSelection(editorEl) {
    if (!editorEl) return null;
    editorEl.focus({ preventScroll: true });
    const sel = window.getSelection();
    if (savedRichRange && editorEl.contains(savedRichRange.commonAncestorContainer)) {
      sel.removeAllRanges();
      sel.addRange(savedRichRange);
      return savedRichRange;
    }
    if (sel && sel.rangeCount > 0 && editorEl.contains(sel.getRangeAt(0).commonAncestorContainer)) {
      return sel.getRangeAt(0);
    }
    return null;
  }

  function applyCharLevelStyle(editorEl, propName, propValue) {
    const r = restoreRichSelection(editorEl);
    if (!r) return;
    if (r.collapsed) {
      const span = document.createElement("span");
      span.style.setProperty(propName, propValue);
      span.textContent = "\u200B";
      r.insertNode(span);
      const nr = document.createRange();
      nr.setStart(span.firstChild, 1);
      nr.collapse(true);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(nr);
      savedRichRange = nr.cloneRange();
      return;
    }
    const frag = r.extractContents();
    frag.querySelectorAll("span").forEach(sp => {
      sp.style.removeProperty(propName);
      if (!sp.getAttribute("style")) {
        while (sp.firstChild) sp.parentNode.insertBefore(sp.firstChild, sp);
        sp.remove();
      }
    });
    const wrapper = document.createElement("span");
    wrapper.style.setProperty(propName, propValue);
    wrapper.appendChild(frag);
    r.insertNode(wrapper);

    const newRange = document.createRange();
    newRange.selectNodeContents(wrapper);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(newRange);
    savedRichRange = newRange.cloneRange();
  }

  function stepCharLevelFontSize(editorEl, deltaPx) {
    const r = restoreRichSelection(editorEl);
    if (!r) return 16;
    let basePx = 16;
    const startEl = r.startContainer.nodeType === 1 ? r.startContainer : r.startContainer.parentElement;
    if (startEl) {
      const comp = parseFloat(window.getComputedStyle(startEl).fontSize);
      if (Number.isFinite(comp)) basePx = comp;
    }
    const nextPx = clampNum(Math.round(basePx + deltaPx), 10, 64, 16);
    applyCharLevelStyle(editorEl, "font-size", `${nextPx}px`);
    return nextPx;
  }

  /* ========================================================================
     Rendering Engine (CSS.highlights + SVG Layer + Focus-Safe DOM Reconciler)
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
    COLOR_KEYS.forEach(c => window.CSS.highlights.delete("vp-hl-" + c));
  }

  function renderAll() {
    if (!svgLayer || !objectsLayer) return;

    rootEl.setAttribute("data-vp-anno-hidden", state.visible ? "false" : "true");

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
      objectsLayer.innerHTML = "";
      if (selObjBarEl) selObjBarEl.hidden = true;
      if (richBarEl) richBarEl.hidden = true;
      updateLauncherCounts();
      return;
    }

    const supportsCssHl = "highlights" in window.CSS && typeof window.Highlight === "function";
    const hlBuckets = {};
    COLOR_KEYS.forEach(c => { hlBuckets[c] = []; });

    const svgParts = [];
    const desiredDomObjects = []; // { id, type: "note"|"textbox", docX, docY, item }
    const scrollX = window.scrollX, scrollY = window.scrollY;

    for (let i = 0; i < state.items.length; i++) {
      const it = state.items[i];
      const seed = hashSeed(it.id);
      const stroke = strokeColorFor(it.color || "gold");
      const markerCol = markerColorFor(it.color || "gold");
      const sw = itemStrokeWidth(it);
      const selAttr = state.selectedIds.has(it.id) ? ' data-selected="true"' : "";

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

        if (styleKind === "highlight" && (!supportsCssHl || state.selectedIds.has(it.id))) {
          lineRects.forEach(lr => {
            svgParts.push(
              `<rect data-anno-id="${it.id}"${selAttr} x="${(lr.left + scrollX - 1).toFixed(1)}" y="${(lr.top + scrollY).toFixed(1)}" width="${(lr.right - lr.left + 2).toFixed(1)}" height="${(lr.bottom - lr.top).toFixed(1)}" rx="3" fill="${supportsCssHl ? "none" : markerCol}" stroke="${state.selectedIds.has(it.id) ? stroke : "none"}" stroke-dasharray="4 3" />`
            );
          });
        } else if (styleKind === "underline") {
          lineRects.forEach(lr => {
            const y = lr.bottom + scrollY + 1.5;
            svgParts.push(
              `<line data-anno-id="${it.id}"${selAttr} x1="${(lr.left + scrollX).toFixed(1)}" y1="${y.toFixed(1)}" x2="${(lr.right + scrollX).toFixed(1)}" y2="${y.toFixed(1)}" stroke="${stroke}" stroke-width="2.4" stroke-linecap="round" />`
            );
          });
        } else if (styleKind === "wavy") {
          lineRects.forEach(lr => {
            const d = buildWavyLinePath(lr.left + scrollX, lr.right + scrollX, lr.bottom + scrollY + 2);
            svgParts.push(
              `<path data-anno-id="${it.id}"${selAttr} d="${d}" fill="none" stroke="${stroke}" stroke-width="2" stroke-linecap="round" />`
            );
          });
        } else if (styleKind === "text-box") {
          lineRects.forEach((lr, idx) => {
            const d = buildSketchyRectPath(lr.left + scrollX - 3, lr.top + scrollY - 2, lr.right - lr.left + 6, lr.bottom - lr.top + 4, seed + idx);
            svgParts.push(`<path data-anno-id="${it.id}"${selAttr} d="${d}" fill="none" stroke="${stroke}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />`);
          });
        } else if (styleKind === "text-circle") {
          lineRects.forEach((lr, idx) => {
            const d = buildSketchyEllipsePath((lr.left + lr.right) * 0.5 + scrollX, (lr.top + lr.bottom) * 0.5 + scrollY, (lr.right - lr.left) * 0.5 + 7, (lr.bottom - lr.top) * 0.5 + 5, seed + idx);
            svgParts.push(`<path data-anno-id="${it.id}"${selAttr} d="${d}" fill="none" stroke="${stroke}" stroke-width="2.2" stroke-linecap="round" />`);
          });
        }

        if ((it.note && it.note.trim()) || it.kind === "question" || it.hasNoteCard) {
          const first = lineRects[0];
          const dx = typeof it.cardOffsetX === "number" ? it.cardOffsetX : 0;
          const dy = typeof it.cardOffsetY === "number" ? it.cardOffsetY : 0;
          desiredDomObjects.push({
            id: it.id,
            type: "note",
            docX: Math.max(8, Math.min(docW - 190, first.right + scrollX + 10 + dx)),
            docY: Math.max(54, first.top + scrollY - 4 + dy),
            item: it
          });
        }
        continue;
      }

      // B. Spatial Block-Anchored Annotations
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
            svgParts.push(`<path data-anno-id="${it.id}"${selAttr} d="${d}" fill="none" stroke="${markerCol}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" />`);
          } else {
            const polyD = buildVariablePressurePolygonPath(pts, sw);
            if (polyD) {
              svgParts.push(`<path data-anno-id="${it.id}"${selAttr} d="${polyD}" fill="${stroke}" stroke="none" />`);
            } else {
              const d = buildSmoothCenterlineSvgPath(pts);
              svgParts.push(`<path data-anno-id="${it.id}"${selAttr} d="${d}" fill="none" stroke="${stroke}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" />`);
            }
          }
        } else if (it.kind === "shape") {
          const x1 = box.left + it.rx1 * box.width, y1 = box.top + it.ry1 * box.height;
          const x2 = box.left + it.rx2 * box.width, y2 = box.top + it.ry2 * box.height;
          const minX = Math.min(x1, x2), minY = Math.min(y1, y2);
          const w = Math.max(4, Math.abs(x2 - x1)), h = Math.max(4, Math.abs(y2 - y1));

          if (it.shape === "line") {
            svgParts.push(`<line data-anno-id="${it.id}"${selAttr} x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="${sw}" stroke-linecap="round" />`);
          } else if (it.shape === "arrow") {
            const d = buildArrowPath(x1, y1, x2, y2);
            svgParts.push(`<path data-anno-id="${it.id}"${selAttr} d="${d}" fill="none" stroke="${stroke}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" />`);
          } else if (it.shape === "box") {
            if (it.crisp) {
              svgParts.push(`<rect data-anno-id="${it.id}"${selAttr} x="${minX.toFixed(1)}" y="${minY.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="4" fill="none" stroke="${stroke}" stroke-width="${sw}" />`);
            } else {
              const d = buildSketchyRectPath(minX, minY, w, h, seed);
              svgParts.push(`<path data-anno-id="${it.id}"${selAttr} d="${d}" fill="none" stroke="${stroke}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" />`);
            }
          } else if (it.shape === "circle") {
            if (it.crisp) {
              svgParts.push(`<ellipse data-anno-id="${it.id}"${selAttr} cx="${(minX + w * 0.5).toFixed(1)}" cy="${(minY + h * 0.5).toFixed(1)}" rx="${(w * 0.5).toFixed(1)}" ry="${(h * 0.5).toFixed(1)}" fill="none" stroke="${stroke}" stroke-width="${sw}" />`);
            } else {
              const d = buildSketchyEllipsePath(minX + w * 0.5, minY + h * 0.5, w * 0.5, h * 0.5, seed);
              svgParts.push(`<path data-anno-id="${it.id}"${selAttr} d="${d}" fill="none" stroke="${stroke}" stroke-width="${sw}" stroke-linecap="round" />`);
            }
          }

          if ((it.note && it.note.trim()) || it.isQuestion || it.hasNoteCard) {
            desiredDomObjects.push({
              id: it.id,
              type: "note",
              docX: Math.min(docW - 190, minX + w + 8),
              docY: minY,
              item: it
            });
          }
        } else if (it.kind === "pin") {
          desiredDomObjects.push({
            id: it.id,
            type: "note",
            docX: Math.max(8, Math.min(docW - 180, box.left + it.rx * box.width)),
            docY: Math.max(54, box.top + it.ry * box.height),
            item: it
          });
        } else if (it.kind === "textbox") {
          desiredDomObjects.push({
            id: it.id,
            type: "textbox",
            docX: Math.max(6, Math.min(docW - 120, box.left + it.rx * box.width)),
            docY: Math.max(50, box.top + it.ry * box.height),
            item: it
          });
        }
      }
    }

    if (supportsCssHl) {
      COLOR_KEYS.forEach(c => {
        const key = "vp-hl-" + c;
        if (hlBuckets[c] && hlBuckets[c].length) window.CSS.highlights.set(key, new window.Highlight(...hlBuckets[c]));
        else window.CSS.highlights.delete(key);
      });
    }

    svgLayer.innerHTML = svgParts.join("");
    reconcileDomObjectsLayer(desiredDomObjects);
    syncSelectionUi();
    updateLauncherCounts();
    if (state.drawerOpen) renderDrawerList();
  }

  // Focus-preserving DOM reconciler for Collapsible Note Snippet Cards & Rich Text Boxes
  function reconcileDomObjectsLayer(desiredList) {
    if (!objectsLayer) return;
    const keepIds = new Set(desiredList.map(d => d.id));

    Array.from(objectsLayer.querySelectorAll("[data-anno-id]")).forEach(el => {
      if (!keepIds.has(el.dataset.annoId)) el.remove();
    });

    for (let i = 0; i < desiredList.length; i++) {
      const desc = desiredList[i];
      let el = objectsLayer.querySelector(`[data-anno-id="${desc.id}"]`);
      if (desc.type === "note") {
        if (!el || !el.classList.contains("vp-note-chip")) {
          if (el) el.remove();
          el = createNoteChipElement(desc.item);
          objectsLayer.appendChild(el);
        }
        updateNoteChipElement(el, desc.item, desc.docX, desc.docY);
      } else if (desc.type === "textbox") {
        if (!el || !el.classList.contains("vp-textbox-wrap")) {
          if (el) el.remove();
          el = createTextBoxElement(desc.item);
          objectsLayer.appendChild(el);
        }
        updateTextBoxElement(el, desc.item, desc.docX, desc.docY);
      }
    }
  }

  function createNoteChipElement(item) {
    const wrap = document.createElement("div");
    wrap.className = "vp-note-chip";
    wrap.dataset.annoId = item.id;
    wrap.innerHTML = `
      <div class="vp-note-chip-bar">
        <span class="vp-note-drag" title="Drag note anywhere">⋮⋮</span>
        <span class="vp-note-badge">📝</span>
        <span class="vp-note-snippet"></span>
        <button type="button" class="vp-note-mini-btn" data-note-toggle="1" title="Expand / Collapse">▾</button>
        <button type="button" class="vp-note-mini-btn is-del" data-note-del="1" title="Delete note">🗑</button>
      </div>
      <div class="vp-note-body-wrap">
        <textarea class="vp-note-textarea" placeholder="Write your note or question…"></textarea>
        <div class="vp-note-foot">
          <div style="display:inline-flex;gap:3px;align-items:center;">
            ${COLOR_KEYS.filter(k => k !== "ink").map(ck =>
              `<button type="button" class="vp-swatch-btn" data-note-color="${ck}" aria-label="${COLORS[ck].label}" style="background:${COLORS[ck].swatch};width:16px!important;height:16px!important;min-height:16px!important;"></button>`
            ).join("")}
            <button type="button" class="vp-note-mini-btn" data-note-mic="1" title="Voice Dictation">🎤</button>
          </div>
          <div style="display:inline-flex;gap:4px;align-items:center;">
            <button type="button" class="vp-note-mini-btn" data-note-q="1" title="Toggle Question">❓</button>
            <button type="button" class="vp-note-mini-btn" data-note-ans="1" title="Mark Answered">✓</button>
            <button type="button" class="vp-note-mini-btn" data-note-collapse="1">Collapse ▴</button>
          </div>
        </div>
      </div>
    `;

    const id = item.id;
    const getIt = () => state.items.find(x => x.id === id);

    // Click anywhere on header bar (except drag grip or delete) toggles expand/collapse!
    wrap.querySelector(".vp-note-chip-bar").addEventListener("click", e => {
      e.stopPropagation();
      if (e.target.closest("[data-note-del]") || e.target.closest(".vp-note-drag")) return;
      const it = getIt();
      if (!it) return;
      it.expanded = !Boolean(it.expanded);
      it.updatedAt = new Date().toISOString();
      scheduleRender();
      scheduleLocalSave();
      if (it.expanded) {
        setTimeout(() => {
          const ta = wrap.querySelector(".vp-note-textarea");
          if (ta) ta.focus({ preventScroll: true });
        }, 20);
      }
    });

    wrap.querySelector("[data-note-del]").addEventListener("click", e => {
      e.stopPropagation();
      const it = getIt();
      if (!it) return;
      if (it.anchor && it.anchor.anchorType === "text" && it.kind !== "question") {
        // If attached to a text highlight, ask or clear note/delete mark cleanly
        deleteItemById(id, true);
      } else {
        deleteItemById(id, true);
      }
      showToast("Deleted note");
    });

    wrap.querySelector("[data-note-collapse]").addEventListener("click", e => {
      e.stopPropagation();
      const it = getIt();
      if (!it) return;
      it.expanded = false;
      scheduleRender();
      scheduleLocalSave();
    });

    const ta = wrap.querySelector(".vp-note-textarea");
    ta.addEventListener("click", e => e.stopPropagation());
    ta.addEventListener("input", () => {
      const it = getIt();
      if (!it) return;
      it.note = ta.value;
      it.updatedAt = new Date().toISOString();
      state.updatedAt = it.updatedAt;
      const snip = wrap.querySelector(".vp-note-snippet");
      if (snip) snip.textContent = formatSnippetText(it);
      scheduleLocalSave();
      if (state.drawerOpen) renderDrawerList();
    });

    wrap.querySelector("[data-note-mic]").addEventListener("click", e => {
      e.stopPropagation();
      startVoiceDictation(spoken => {
        const it = getIt();
        if (!it) return;
        it.note = (it.note ? it.note + " " : "") + spoken;
        ta.value = it.note;
        it.updatedAt = new Date().toISOString();
        scheduleRender();
        scheduleLocalSave();
      });
    });

    wrap.querySelectorAll("[data-note-color]").forEach(b => {
      b.addEventListener("click", e => {
        e.stopPropagation();
        const it = getIt();
        if (!it) return;
        pushUndo();
        it.color = b.dataset.noteColor;
        it.updatedAt = new Date().toISOString();
        scheduleRender();
        scheduleLocalSave();
      });
    });

    wrap.querySelector("[data-note-q]").addEventListener("click", e => {
      e.stopPropagation();
      const it = getIt();
      if (!it) return;
      pushUndo();
      const wasQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
      const nextQ = !wasQ;
      if (it.anchor && it.anchor.anchorType === "text") it.kind = nextQ ? "question" : "text";
      else if (it.kind === "pin") { it.pinType = nextQ ? "question" : "note"; it.isQuestion = nextQ; }
      else it.isQuestion = nextQ;
      it.updatedAt = new Date().toISOString();
      scheduleRender();
      scheduleLocalSave();
    });

    wrap.querySelector("[data-note-ans]").addEventListener("click", e => {
      e.stopPropagation();
      const it = getIt();
      if (!it) return;
      pushUndo();
      it.resolved = !it.resolved;
      it.updatedAt = new Date().toISOString();
      scheduleRender();
      scheduleLocalSave();
    });

    // Drag grip to reposition note card anywhere!
    const dragGrip = wrap.querySelector(".vp-note-drag");
    let dragState = null;
    dragGrip.addEventListener("pointerdown", e => {
      e.preventDefault();
      e.stopPropagation();
      const it = getIt();
      if (!it) return;
      pushUndo();
      dragState = {
        pid: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        origLeft: parseFloat(wrap.style.left) || 0,
        origTop: parseFloat(wrap.style.top) || 0
      };
      dragGrip.setPointerCapture(e.pointerId);
    });
    dragGrip.addEventListener("pointermove", e => {
      if (!dragState || e.pointerId !== dragState.pid) return;
      const nx = dragState.origLeft + (e.clientX - dragState.startX);
      const ny = dragState.origTop + (e.clientY - dragState.startY);
      wrap.style.left = `${nx.toFixed(1)}px`;
      wrap.style.top = `${ny.toFixed(1)}px`;
    });
    dragGrip.addEventListener("pointerup", e => {
      if (!dragState || e.pointerId !== dragState.pid) return;
      const dx = e.clientX - dragState.startX, dy = e.clientY - dragState.startY;
      dragState = null;
      const it = getIt();
      if (!it) return;
      if (it.anchor && it.anchor.anchorType === "element" && it.kind === "pin") {
        const picked = pickAnchorAtPoint(e.clientX, e.clientY);
        const newDocX = parseFloat(wrap.style.left) || 0;
        const newDocY = parseFloat(wrap.style.top) || 0;
        const pLeft = picked.rect.left + window.scrollX, pTop = picked.rect.top + window.scrollY;
        it.anchor.selector = picked.selector;
        it.rx = round4((newDocX - pLeft) / Math.max(1, picked.rect.width));
        it.ry = round4((newDocY - pTop) / Math.max(1, picked.rect.height));
      } else {
        it.cardOffsetX = (it.cardOffsetX || 0) + dx;
        it.cardOffsetY = (it.cardOffsetY || 0) + dy;
      }
      it.updatedAt = new Date().toISOString();
      scheduleRender();
      scheduleLocalSave();
    });

    return wrap;
  }

  function formatSnippetText(it) {
    const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
    const raw = (it.note || "").trim().replace(/\s+/g, " ");
    if (!raw) return isQ ? "Question (click to write)…" : "Note (click to write)…";
    return raw.length > 34 ? raw.slice(0, 34) + "…" : raw;
  }

  function updateNoteChipElement(el, item, docX, docY) {
    const isQ = item.kind === "question" || item.pinType === "question" || item.isQuestion;
    const isExp = Boolean(item.expanded);
    el.dataset.kind = isQ ? "question" : "note";
    el.dataset.resolved = item.resolved ? "true" : "false";
    el.dataset.expanded = isExp ? "true" : "false";
    el.dataset.selected = state.selectedIds.has(item.id) ? "true" : "false";
    el.style.borderColor = strokeColorFor(item.color || "gold");

    const badge = el.querySelector(".vp-note-badge");
    if (badge) badge.textContent = isQ ? (item.resolved ? "✓?" : "?") : "📝";
    const snip = el.querySelector(".vp-note-snippet");
    if (snip) snip.textContent = formatSnippetText(item);
    const tog = el.querySelector("[data-note-toggle]");
    if (tog) tog.textContent = isExp ? "▴" : "▾";

    const docW = document.documentElement.clientWidth;
    const chipW = Math.min(docW - 12, el.offsetWidth || (isExp ? 268 : 220));
    const clampedX = Math.max(6, Math.min(docW - chipW - 6, docX));
    el.style.left = `${clampedX.toFixed(1)}px`;
    el.style.top = `${docY.toFixed(1)}px`;

    const ta = el.querySelector(".vp-note-textarea");
    if (ta && document.activeElement !== ta && ta.value !== (item.note || "")) {
      ta.value = item.note || "";
    }
    const ansBtn = el.querySelector("[data-note-ans]");
    if (ansBtn) ansBtn.style.display = isQ ? "inline-flex" : "none";
  }

  function createTextBoxElement(item) {
    const wrap = document.createElement("div");
    wrap.className = "vp-textbox-wrap";
    wrap.dataset.annoId = item.id;
    wrap.innerHTML = `
      <div class="vp-textbox-chrome">
        <span class="vp-note-drag" title="Drag text box">⋮⋮ Text</span>
        <div style="display:inline-flex;gap:3px;align-items:center;">
          <button type="button" class="vp-note-mini-btn" data-tb-mic="1" title="Voice Dictation">🎤</button>
          <button type="button" class="vp-note-mini-btn is-del" data-tb-del="1" title="Delete text box">🗑</button>
        </div>
      </div>
      <div class="vp-textbox-editor" contenteditable="true" spellcheck="true" data-placeholder="Type rich text… (select any letters to mix fonts, sizes & colors)"></div>
      <span class="vp-textbox-resize" title="Drag to resize width"></span>
    `;

    const id = item.id;
    const getIt = () => state.items.find(x => x.id === id);
    const editor = wrap.querySelector(".vp-textbox-editor");

    editor.innerHTML = sanitizeRichHtml(item.html || "");

    const activateThisBox = () => {
      state.activeTextBoxId = id;
      wrap.classList.add("is-editing");
      positionRichToolbarFor(wrap);
    };

    editor.addEventListener("focus", activateThisBox);
    editor.addEventListener("click", e => {
      e.stopPropagation();
      activateThisBox();
      saveCurrentRichSelection(editor);
    });
    editor.addEventListener("keyup", () => saveCurrentRichSelection(editor));
    editor.addEventListener("mouseup", () => saveCurrentRichSelection(editor));
    editor.addEventListener("input", () => {
      const it = getIt();
      if (!it) return;
      it.html = sanitizeRichHtml(editor.innerHTML);
      it.note = plainTextFromHtml(it.html);
      it.updatedAt = new Date().toISOString();
      state.updatedAt = it.updatedAt;
      saveCurrentRichSelection(editor);
      scheduleLocalSave();
      if (state.drawerOpen) renderDrawerList();
    });

    wrap.querySelector("[data-tb-del]").addEventListener("click", e => {
      e.stopPropagation();
      if (state.activeTextBoxId === id) {
        state.activeTextBoxId = null;
        if (richBarEl) richBarEl.hidden = true;
      }
      deleteItemById(id, true);
      showToast("Deleted text box");
    });

    wrap.querySelector("[data-tb-mic]").addEventListener("click", e => {
      e.stopPropagation();
      startVoiceDictation(spoken => {
        const it = getIt();
        if (!it) return;
        editor.focus();
        document.execCommand("insertText", false, (editor.textContent ? " " : "") + spoken);
        it.html = sanitizeRichHtml(editor.innerHTML);
        it.note = plainTextFromHtml(it.html);
        scheduleLocalSave();
      });
    });

    // Drag grip
    const grip = wrap.querySelector(".vp-note-drag");
    let dragSt = null;
    grip.addEventListener("pointerdown", e => {
      e.preventDefault();
      e.stopPropagation();
      pushUndo();
      dragSt = {
        pid: e.pointerId,
        sx: e.clientX,
        sy: e.clientY,
        ox: parseFloat(wrap.style.left) || 0,
        oy: parseFloat(wrap.style.top) || 0
      };
      grip.setPointerCapture(e.pointerId);
    });
    grip.addEventListener("pointermove", e => {
      if (!dragSt || e.pointerId !== dragSt.pid) return;
      wrap.style.left = `${(dragSt.ox + e.clientX - dragSt.sx).toFixed(1)}px`;
      wrap.style.top = `${(dragSt.oy + e.clientY - dragSt.sy).toFixed(1)}px`;
      if (state.activeTextBoxId === id) positionRichToolbarFor(wrap);
    });
    grip.addEventListener("pointerup", e => {
      if (!dragSt || e.pointerId !== dragSt.pid) return;
      dragSt = null;
      const it = getIt();
      if (!it) return;
      const picked = pickAnchorAtPoint(e.clientX, e.clientY);
      const newDocX = parseFloat(wrap.style.left) || 0, newDocY = parseFloat(wrap.style.top) || 0;
      it.anchor.selector = picked.selector;
      it.rx = round4((newDocX - (picked.rect.left + window.scrollX)) / Math.max(1, picked.rect.width));
      it.ry = round4((newDocY - (picked.rect.top + window.scrollY)) / Math.max(1, picked.rect.height));
      it.updatedAt = new Date().toISOString();
      scheduleRender();
      scheduleLocalSave();
    });

    // Corner width resize handle
    const resizer = wrap.querySelector(".vp-textbox-resize");
    let resSt = null;
    resizer.addEventListener("pointerdown", e => {
      e.preventDefault();
      e.stopPropagation();
      pushUndo();
      resSt = { pid: e.pointerId, sx: e.clientX, ow: wrap.offsetWidth || 240 };
      resizer.setPointerCapture(e.pointerId);
    });
    resizer.addEventListener("pointermove", e => {
      if (!resSt || e.pointerId !== resSt.pid) return;
      const nw = clampNum(resSt.ow + (e.clientX - resSt.sx), 110, Math.min(720, window.innerWidth - 24), 240);
      wrap.style.width = `${nw}px`;
    });
    resizer.addEventListener("pointerup", e => {
      if (!resSt || e.pointerId !== resSt.pid) return;
      resSt = null;
      const it = getIt();
      if (!it) return;
      it.widthPx = wrap.offsetWidth || 240;
      it.updatedAt = new Date().toISOString();
      scheduleLocalSave();
    });

    return wrap;
  }

  function updateTextBoxElement(el, item, docX, docY) {
    const docW = document.documentElement.clientWidth;
    const effW = Math.min(item.widthPx || 260, Math.max(120, docW - 16));
    const clampedX = Math.max(6, Math.min(docW - effW - 6, docX));
    el.style.width = `${effW}px`;
    el.style.left = `${clampedX.toFixed(1)}px`;
    el.style.top = `${docY.toFixed(1)}px`;
    el.dataset.bg = item.bgStyle || "glass";
    el.dataset.selected = state.selectedIds.has(item.id) ? "true" : "false";
    el.classList.toggle("is-editing", state.activeTextBoxId === item.id);

    const editor = el.querySelector(".vp-textbox-editor");
    if (editor) {
      editor.style.fontFamily = (FONTS[item.defaultFont || "sans"] || FONTS.sans).stack;
      if (document.activeElement !== editor && state.activeTextBoxId !== item.id) {
        const clean = sanitizeRichHtml(item.html || "");
        if (editor.innerHTML !== clean) editor.innerHTML = clean;
      }
    }
  }

  function positionRichToolbarFor(boxEl) {
    if (!richBarEl || !boxEl) return;
    richBarEl.hidden = false;
    const rc = boxEl.getBoundingClientRect();
    const bw = richBarEl.offsetWidth || 520;
    const bh = richBarEl.offsetHeight || 44;
    const left = clampNum(rc.left, 8, Math.max(8, window.innerWidth - bw - 8), 8);
    let top = rc.top > bh + 64 ? rc.top - bh - 8 : rc.bottom + 8;
    top = clampNum(top, 56, Math.max(56, window.innerHeight - bh - 12), 56);
    richBarEl.style.left = `${left.toFixed(0)}px`;
    richBarEl.style.top = `${top.toFixed(0)}px`;
  }

  /* ========================================================================
     Multi-Object Selection Bounding Frame, Move, Scale & Clipboard Actions
     ======================================================================== */
  function syncSelectionUi() {
    if (!objectsLayer || !selObjBarEl) return;
    let selBox = objectsLayer.querySelector(".vp-selection-box");
    const bounds = getSelectionDocBounds();
    if (!bounds || !state.visible) {
      if (selBox) selBox.remove();
      selObjBarEl.hidden = true;
      return;
    }

    if (!selBox) {
      selBox = buildInteractiveSelectionBox();
      objectsLayer.appendChild(selBox);
    }
    const w = Math.max(16, bounds.maxX - bounds.minX);
    const h = Math.max(16, bounds.maxY - bounds.minY);
    selBox.style.left = `${bounds.minX.toFixed(1)}px`;
    selBox.style.top = `${bounds.minY.toFixed(1)}px`;
    selBox.style.width = `${w.toFixed(1)}px`;
    selBox.style.height = `${h.toFixed(1)}px`;

    // Position floating Multi-Select Action Bar right above selection frame
    selObjBarEl.hidden = false;
    const cntLbl = selObjBarEl.querySelector('[data-role="sel-count"]');
    if (cntLbl) cntLbl.textContent = `${state.selectedIds.size} selected`;

    const barW = selObjBarEl.offsetWidth || 480;
    const barH = selObjBarEl.offsetHeight || 42;
    const viewLeft = bounds.minX - window.scrollX;
    const viewTop = bounds.minY - window.scrollY;
    const viewBottom = bounds.maxY - window.scrollY;
    const left = clampNum(viewLeft + w * 0.5 - barW * 0.5, 8, Math.max(8, window.innerWidth - barW - 8), 8);
    let top = viewTop > barH + 64 ? viewTop - barH - 10 : viewBottom + 10;
    top = clampNum(top, 56, Math.max(56, window.innerHeight - barH - 14), 56);
    selObjBarEl.style.left = `${left.toFixed(0)}px`;
    selObjBarEl.style.top = `${top.toFixed(0)}px`;
  }

  function translateItemDoc(it, dxDoc, dyDoc) {
    if (!it || !it.anchor || it.anchor.anchorType !== "element") return;
    const box = getAnchorDocBox(it.anchor.selector);
    if (!box) return;
    const dRx = dxDoc / Math.max(1, box.width);
    const dRy = dyDoc / Math.max(1, box.height);
    if (it.kind === "ink" || it.kind === "marker") {
      it.points = (it.points || []).map(pt => [round4(pt[0] + dRx), round4(pt[1] + dRy), pt[2] ?? 0.5]);
    } else if (it.kind === "shape") {
      it.rx1 = round4(it.rx1 + dRx); it.ry1 = round4(it.ry1 + dRy);
      it.rx2 = round4(it.rx2 + dRx); it.ry2 = round4(it.ry2 + dRy);
    } else if (it.kind === "pin" || it.kind === "textbox") {
      it.rx = round4(it.rx + dRx); it.ry = round4(it.ry + dRy);
    }
    it.updatedAt = new Date().toISOString();
  }

  function scaleSelectedItemsDoc(originDocX, originDocY, scaleX, scaleY) {
    for (let i = 0; i < state.items.length; i++) {
      const it = state.items[i];
      if (!state.selectedIds.has(it.id) || !it.anchor || it.anchor.anchorType !== "element") continue;
      const box = getAnchorDocBox(it.anchor.selector);
      if (!box) continue;
      const bw = Math.max(1, box.width), bh = Math.max(1, box.height);
      const mapPt = (rx, ry) => {
        const gx = box.left + rx * bw, gy = box.top + ry * bh;
        const nx = originDocX + (gx - originDocX) * scaleX;
        const ny = originDocY + (gy - originDocY) * scaleY;
        return [round4((nx - box.left) / bw), round4((ny - box.top) / bh)];
      };
      if (it.kind === "ink" || it.kind === "marker") {
        it.points = (it.points || []).map(pt => {
          const [nrx, nry] = mapPt(pt[0], pt[1]);
          return [nrx, nry, pt[2] ?? 0.5];
        });
      } else if (it.kind === "shape") {
        [it.rx1, it.ry1] = mapPt(it.rx1, it.ry1);
        [it.rx2, it.ry2] = mapPt(it.rx2, it.ry2);
      } else if (it.kind === "pin" || it.kind === "textbox") {
        [it.rx, it.ry] = mapPt(it.rx, it.ry);
        if (it.kind === "textbox") {
          it.widthPx = clampNum(Math.round((it.widthPx || 240) * scaleX), 110, 720, 240);
        }
      }
      it.updatedAt = new Date().toISOString();
    }
  }

  function buildInteractiveSelectionBox() {
    const boxEl = document.createElement("div");
    boxEl.className = "vp-selection-box";
    const handle = document.createElement("span");
    handle.className = "vp-sel-handle";
    handle.title = "Drag to scale selected objects";
    boxEl.appendChild(handle);

    let moveDrag = null;
    boxEl.addEventListener("pointerdown", e => {
      if (e.target === handle) return;
      e.preventDefault();
      e.stopPropagation();
      pushUndo();
      moveDrag = { pid: e.pointerId, lx: e.clientX, ly: e.clientY };
      boxEl.setPointerCapture(e.pointerId);
    });
    boxEl.addEventListener("pointermove", e => {
      if (!moveDrag || e.pointerId !== moveDrag.pid) return;
      const dx = e.clientX - moveDrag.lx, dy = e.clientY - moveDrag.ly;
      moveDrag.lx = e.clientX; moveDrag.ly = e.clientY;
      state.items.forEach(it => {
        if (state.selectedIds.has(it.id)) translateItemDoc(it, dx, dy);
      });
      scheduleRender();
    });
    boxEl.addEventListener("pointerup", e => {
      if (!moveDrag || e.pointerId !== moveDrag.pid) return;
      moveDrag = null;
      state.updatedAt = new Date().toISOString();
      scheduleLocalSave();
    });

    let scaleDrag = null;
    handle.addEventListener("pointerdown", e => {
      e.preventDefault();
      e.stopPropagation();
      const b = getSelectionDocBounds();
      if (!b) return;
      pushUndo();
      scaleDrag = {
        pid: e.pointerId,
        ox: b.minX,
        oy: b.minY,
        ow: Math.max(20, b.maxX - b.minX),
        oh: Math.max(20, b.maxY - b.minY),
        sx: e.clientX,
        sy: e.clientY,
        baseSnap: JSON.parse(JSON.stringify(state.items))
      };
      handle.setPointerCapture(e.pointerId);
    });
    handle.addEventListener("pointermove", e => {
      if (!scaleDrag || e.pointerId !== scaleDrag.pid) return;
      state.items = JSON.parse(JSON.stringify(scaleDrag.baseSnap));
      const sx = clampNum((scaleDrag.ow + (e.clientX - scaleDrag.sx)) / scaleDrag.ow, 0.25, 4.0, 1);
      const sy = clampNum((scaleDrag.oh + (e.clientY - scaleDrag.sy)) / scaleDrag.oh, 0.25, 4.0, 1);
      scaleSelectedItemsDoc(scaleDrag.ox, scaleDrag.oy, sx, sy);
      scheduleRender();
    });
    handle.addEventListener("pointerup", e => {
      if (!scaleDrag || e.pointerId !== scaleDrag.pid) return;
      scaleDrag = null;
      state.updatedAt = new Date().toISOString();
      scheduleLocalSave();
    });

    return boxEl;
  }

  function copySelectedToClipboard(cut = false) {
    const chosen = state.items.filter(it => state.selectedIds.has(it.id));
    if (!chosen.length) return;
    try {
      window.localStorage.setItem(LS_CLIPBOARD_KEY, JSON.stringify(chosen));
    } catch (_) {}
    if (cut) {
      pushUndo();
      chosen.forEach(it => state.deletedIds.add(it.id));
      state.items = state.items.filter(it => !state.selectedIds.has(it.id));
      state.selectedIds.clear();
      state.updatedAt = new Date().toISOString();
      scheduleRender();
      scheduleLocalSave();
      showToast(`Cut ${chosen.length} object${chosen.length === 1 ? "" : "s"}`);
    } else {
      showToast(`Copied ${chosen.length} object${chosen.length === 1 ? "" : "s"}`);
    }
  }

  function pasteFromClipboard(offsetPx = 22) {
    let list = null;
    try {
      list = JSON.parse(window.localStorage.getItem(LS_CLIPBOARD_KEY) || "null");
    } catch (_) {}
    if (!Array.isArray(list) || !list.length) {
      showToast("Clipboard is empty");
      return;
    }
    pushUndo();
    state.selectedIds.clear();
    const now = new Date().toISOString();
    list.forEach(orig => {
      const clone = JSON.parse(JSON.stringify(orig));
      clone.id = uid();
      clone.createdAt = now;
      clone.updatedAt = now;
      if (clone.anchor && clone.anchor.anchorType === "element") {
        // Re-anchor to current page if pasted on a different page and selector missing
        if (clone.anchor.selector !== "body" && !document.querySelector(clone.anchor.selector)) {
          const picked = pickAnchorAtPoint(window.innerWidth * 0.5, window.innerHeight * 0.4);
          clone.anchor.selector = picked.selector;
        }
        translateItemDoc(clone, offsetPx, offsetPx);
      }
      state.items.push(clone);
      state.selectedIds.add(clone.id);
    });
    state.updatedAt = now;
    resolveAllTextRanges();
    scheduleRender();
    scheduleLocalSave();
    showToast(`Pasted ${list.length} object${list.length === 1 ? "" : "s"}`);
  }

  function duplicateSelected() {
    if (!state.selectedIds.size) return;
    copySelectedToClipboard(false);
    pasteFromClipboard(20);
  }

  function deleteSelected() {
    if (!state.selectedIds.size) return;
    const cnt = state.selectedIds.size;
    pushUndo();
    state.items = state.items.filter(it => {
      if (state.selectedIds.has(it.id)) {
        state.deletedIds.add(it.id);
        resolvedRanges.delete(it.id);
        return false;
      }
      return true;
    });
    state.selectedIds.clear();
    state.updatedAt = new Date().toISOString();
    scheduleRender();
    scheduleLocalSave();
    showToast(`Deleted ${cnt} selected object${cnt === 1 ? "" : "s"}`);
  }

  function deleteItemById(id, recordUndo = true) {
    const idx = state.items.findIndex(x => x.id === id);
    if (idx === -1) return false;
    if (recordUndo) pushUndo();
    state.items.splice(idx, 1);
    state.deletedIds.add(id);
    state.selectedIds.delete(id);
    resolvedRanges.delete(id);
    state.updatedAt = new Date().toISOString();
    scheduleRender();
    scheduleLocalSave();
    return true;
  }

  /* ========================================================================
     Hit-Testing & Live Pointer Engine (PenTablet, Edge Snap, Lasso, Laser)
     ======================================================================== */
  function hitTestAnnotationAtViewport(clientX, clientY, extraRadius = 0) {
    const docX = clientX + window.scrollX, docY = clientY + window.scrollY;

    for (let i = state.items.length - 1; i >= 0; i--) {
      const it = state.items[i];
      if (!it.anchor || it.anchor.anchorType !== "element") continue;
      const box = getAnchorDocBox(it.anchor.selector);
      if (!box) continue;

      if (it.kind === "pin" || it.kind === "textbox") {
        const g = getItemDocGeometry(it);
        if (g && docX >= g.minX - extraRadius && docX <= g.maxX + extraRadius && docY >= g.minY - extraRadius && docY <= g.maxY + extraRadius) {
          return it;
        }
      } else if (it.kind === "ink" || it.kind === "marker") {
        const hitR = Math.max(10, itemStrokeWidth(it) * 0.6) + extraRadius;
        const pts = it.points || [];
        for (let k = 0; k < pts.length; k++) {
          const px = box.left + pts[k][0] * box.width, py = box.top + pts[k][1] * box.height;
          if (Math.hypot(docX - px, docY - py) <= hitR) return it;
          if (k > 0) {
            const ppx = box.left + pts[k - 1][0] * box.width, ppy = box.top + pts[k - 1][1] * box.height;
            if (pointToSegmentDist(docX, docY, ppx, ppy, px, py) <= hitR) return it;
          }
        }
      } else if (it.kind === "shape") {
        const x1 = box.left + it.rx1 * box.width, y1 = box.top + it.ry1 * box.height;
        const x2 = box.left + it.rx2 * box.width, y2 = box.top + it.ry2 * box.height;
        const tol = Math.max(10, itemStrokeWidth(it)) + extraRadius;
        const minX = Math.min(x1, x2) - tol, maxX = Math.max(x1, x2) + tol;
        const minY = Math.min(y1, y2) - tol, maxY = Math.max(y1, y2) + tol;
        if (docX >= minX && docX <= maxX && docY >= minY && docY <= maxY) {
          if (it.shape === "arrow" || it.shape === "line") {
            if (pointToSegmentDist(docX, docY, x1, y1, x2, y2) <= tol) return it;
          } else if (it.shape === "circle") {
            const cx = (x1 + x2) * 0.5, cy = (y1 + y2) * 0.5;
            const rx = Math.max(4, Math.abs(x2 - x1) * 0.5), ry = Math.max(4, Math.abs(y2 - y1) * 0.5);
            const normD = Math.hypot((docX - cx) / rx, (docY - cy) / ry);
            if (Math.abs(normD - 1) * Math.min(rx, ry) <= tol) return it;
          } else {
            const nearBorder =
              Math.abs(docX - Math.min(x1, x2)) <= tol || Math.abs(docX - Math.max(x1, x2)) <= tol ||
              Math.abs(docY - Math.min(y1, y2)) <= tol || Math.abs(docY - Math.max(y1, y2)) <= tol;
            if (nearBorder) return it;
          }
        }
      }
    }

    for (let i = state.items.length - 1; i >= 0; i--) {
      const it = state.items[i];
      if (!it.anchor || it.anchor.anchorType !== "text") continue;
      const r = resolvedRanges.get(it.id);
      if (!r) continue;
      const rects = r.getClientRects();
      for (let k = 0; k < rects.length; k++) {
        const rc = rects[k];
        if (
          clientX >= rc.left - 3 - extraRadius && clientX <= rc.right + 3 + extraRadius &&
          clientY >= rc.top - 3 - extraRadius && clientY <= rc.bottom + 3 + extraRadius
        ) {
          return it;
        }
      }
    }
    return null;
  }

  let activeSession = null;

  function resizeLiveCanvas() {
    if (!liveCanvas) return;
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const w = window.innerWidth, h = window.innerHeight;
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

  function stepLaserLoop() {
    const now = performance.now();
    for (let i = laserTrails.length - 1; i >= 0; i--) {
      laserTrails[i].pts = laserTrails[i].pts.filter(p => now - p.t < 1550);
      if (!laserTrails[i].pts.length) laserTrails.splice(i, 1);
    }
    drawLivePreview();
    if (laserTrails.length) {
      laserRaf = window.requestAnimationFrame(stepLaserLoop);
    } else {
      laserRaf = null;
      if (!activeSession) clearLiveCanvas();
    }
  }

  function updateBrushCursor(clientX, clientY) {
    if (!brushCursorEl) return;
    const showFor = state.studioOpen && (state.tool === "eraser" || state.tool === "pen" || state.tool === "marker");
    if (!showFor || clientY < 0 || clientX < 0) {
      brushCursorEl.hidden = true;
      return;
    }
    const bucket = getActiveSizeBucket(state.tool);
    const diam = Math.max(4, state.sizes[bucket] || 12);
    brushCursorEl.hidden = false;
    brushCursorEl.dataset.mode = state.tool;
    brushCursorEl.style.width = `${diam}px`;
    brushCursorEl.style.height = `${diam}px`;
    brushCursorEl.style.left = `${clientX}px`;
    brushCursorEl.style.top = `${clientY}px`;
  }

  function drawLivePreview() {
    if (!liveCtx) return;
    clearLiveCanvas();

    // 1. Render fading Laser Pointer trails
    const now = performance.now();
    for (let tIdx = 0; tIdx < laserTrails.length; tIdx++) {
      const tr = laserTrails[tIdx];
      if (tr.pts.length < 2) continue;
      liveCtx.save();
      liveCtx.lineCap = "round";
      liveCtx.lineJoin = "round";
      for (let i = 1; i < tr.pts.length; i++) {
        const a = tr.pts[i - 1], b = tr.pts[i];
        const age = Math.max(0, 1 - (now - b.t) / 1550);
        liveCtx.strokeStyle = `rgba(244, 63, 94, ${(age * 0.42).toFixed(2)})`;
        liveCtx.lineWidth = 11 * age + 2;
        liveCtx.beginPath(); liveCtx.moveTo(a.x, a.y); liveCtx.lineTo(b.x, b.y); liveCtx.stroke();
        liveCtx.strokeStyle = `rgba(255, 241, 242, ${(age * 0.95).toFixed(2)})`;
        liveCtx.lineWidth = 3.2 * age + 0.8;
        liveCtx.beginPath(); liveCtx.moveTo(a.x, a.y); liveCtx.lineTo(b.x, b.y); liveCtx.stroke();
      }
      liveCtx.restore();
    }

    if (!activeSession) return;
    const { effectiveTool, rawPts, liveSnapRange } = activeSession;
    if (!rawPts.length) return;

    const stroke = strokeColorFor(state.color);
    const markerCol = markerColorFor(state.color);

    liveCtx.save();
    liveCtx.lineCap = "round";
    liveCtx.lineJoin = "round";

    if (effectiveTool === "pen") {
      // If hold-snapped already, preview the clean snapped shape!
      if (activeSession.holdSnappedShape) {
        const sh = activeSession.holdSnappedShape;
        liveCtx.strokeStyle = stroke;
        liveCtx.lineWidth = state.sizes.pen;
        drawPreviewShapeOnCtx(liveCtx, sh.shape, sh.x1, sh.y1, sh.x2, sh.y2);
      } else {
        liveCtx.strokeStyle = stroke;
        for (let i = 1; i < rawPts.length; i++) {
          const a = rawPts[i - 1], b = rawPts[i];
          const p = b.p ?? 0.5;
          liveCtx.lineWidth = activeSession.isPen ? Math.max(1.0, state.sizes.pen * (0.55 + 0.9 * p)) : state.sizes.pen;
          liveCtx.beginPath(); liveCtx.moveTo(a.x, a.y); liveCtx.lineTo(b.x, b.y); liveCtx.stroke();
        }
      }
    } else if (effectiveTool === "marker") {
      if (liveSnapRange) {
        const rects = mergeLineClientRects(liveSnapRange.getClientRects());
        liveCtx.fillStyle = markerCol;
        rects.forEach(rc => {
          liveCtx.fillRect(rc.left - 1, rc.top, rc.right - rc.left + 2, rc.bottom - rc.top);
        });
      } else {
        liveCtx.strokeStyle = markerCol;
        liveCtx.lineWidth = state.sizes.marker;
        liveCtx.beginPath();
        liveCtx.moveTo(rawPts[0].x, rawPts[0].y);
        for (let i = 1; i < rawPts.length; i++) liveCtx.lineTo(rawPts[i].x, rawPts[i].y);
        liveCtx.stroke();
      }
    } else if (effectiveTool === "box" || effectiveTool === "circle" || effectiveTool === "arrow" || effectiveTool === "line") {
      const p0 = rawPts[0], p1 = rawPts[rawPts.length - 1];
      liveCtx.strokeStyle = stroke;
      liveCtx.lineWidth = state.sizes.shape;
      drawPreviewShapeOnCtx(liveCtx, effectiveTool, p0.x, p0.y, p1.x, p1.y);
    } else if (effectiveTool === "marquee") {
      const p0 = rawPts[0], p1 = rawPts[rawPts.length - 1];
      const x = Math.min(p0.x, p1.x), y = Math.min(p0.y, p1.y);
      const w = Math.abs(p1.x - p0.x), h = Math.abs(p1.y - p0.y);
      liveCtx.fillStyle = "rgba(56, 189, 248, 0.12)";
      liveCtx.strokeStyle = "#0284c7";
      liveCtx.lineWidth = 1.8;
      liveCtx.setLineDash([5, 4]);
      liveCtx.fillRect(x, y, w, h);
      liveCtx.strokeRect(x, y, w, h);
    } else if (effectiveTool === "lasso" && rawPts.length >= 2) {
      liveCtx.fillStyle = "rgba(56, 189, 248, 0.12)";
      liveCtx.strokeStyle = "#0284c7";
      liveCtx.lineWidth = 1.8;
      liveCtx.setLineDash([5, 4]);
      liveCtx.beginPath();
      liveCtx.moveTo(rawPts[0].x, rawPts[0].y);
      for (let i = 1; i < rawPts.length; i++) liveCtx.lineTo(rawPts[i].x, rawPts[i].y);
      liveCtx.closePath();
      liveCtx.fill();
      liveCtx.stroke();
    }
    liveCtx.restore();
  }

  function drawPreviewShapeOnCtx(ctx, shapeKind, x1, y1, x2, y2) {
    if (shapeKind === "box") {
      ctx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
    } else if (shapeKind === "circle") {
      ctx.beginPath();
      ctx.ellipse((x1 + x2) * 0.5, (y1 + y2) * 0.5, Math.max(2, Math.abs(x2 - x1) * 0.5), Math.max(2, Math.abs(y2 - y1) * 0.5), 0, 0, Math.PI * 2);
      ctx.stroke();
    } else if (shapeKind === "line") {
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    } else if (shapeKind === "arrow") {
      ctx.stroke(new Path2D(buildArrowPath(x1, y1, x2, y2)));
    }
  }

  function startDrawingPointerSession(e, forcedTool) {
    if (e.button !== 0 && e.button !== 5 && !(e.buttons & 32)) return;
    resizeLiveCanvas();
    updateBrushCursor(e.clientX, e.clientY);

    const isBarrelEraser = (e.buttons & 32) !== 0 || e.button === 5;
    const effectiveTool = isBarrelEraser ? "eraser" : (forcedTool || state.tool);

    // Clear active rich text toolbar if clicking outside textboxes
    if (state.activeTextBoxId) {
      state.activeTextBoxId = null;
      if (richBarEl) richBarEl.hidden = true;
      scheduleRender();
    }

    // Instant Spawn Tools: Sticky Note, Question, or Rich Text Box
    if (effectiveTool === "note" || effectiveTool === "question" || effectiveTool === "textbox") {
      e.preventDefault();
      const picked = pickAnchorAtPoint(e.clientX, e.clientY);
      const rx = round4((e.clientX - picked.rect.left) / Math.max(1, picked.rect.width));
      const ry = round4((e.clientY - picked.rect.top) / Math.max(1, picked.rect.height));
      pushUndo();
      const now = new Date().toISOString();

      if (effectiveTool === "textbox") {
        const tb = {
          id: uid(),
          kind: "textbox",
          color: state.color,
          bgStyle: "glass",
          defaultFont: "sans",
          widthPx: 260,
          html: "",
          note: "",
          createdAt: now,
          updatedAt: now,
          anchor: { anchorType: "element", selector: picked.selector },
          rx,
          ry
        };
        state.items.push(tb);
        state.activeTextBoxId = tb.id;
        state.updatedAt = now;
        if (!state.visible) setVisibility(true);
        renderAll();
        scheduleLocalSave();
        const createdEl = objectsLayer && objectsLayer.querySelector(`[data-anno-id="${tb.id}"] .vp-textbox-editor`);
        if (createdEl) {
          createdEl.focus({ preventScroll: true });
          positionRichToolbarFor(createdEl.closest(".vp-textbox-wrap"));
        }
        return;
      }

      const newPin = {
        id: uid(),
        kind: "pin",
        pinType: effectiveTool === "question" ? "question" : "note",
        isQuestion: effectiveTool === "question",
        resolved: false,
        expanded: true,
        color: state.color,
        note: "",
        createdAt: now,
        updatedAt: now,
        anchor: { anchorType: "element", selector: picked.selector },
        rx,
        ry
      };
      state.items.push(newPin);
      state.updatedAt = now;
      if (!state.visible) setVisibility(true);
      renderAll();
      scheduleLocalSave();
      const ta = objectsLayer && objectsLayer.querySelector(`[data-anno-id="${newPin.id}"] .vp-note-textarea`);
      if (ta) setTimeout(() => ta.focus({ preventScroll: true }), 20);
      return;
    }

    e.preventDefault();
    closePopovers();
    rootEl.setAttribute("data-vp-drawing-now", "true");

    const picked = pickAnchorAtPoint(e.clientX, e.clientY);
    const initPressure = e.pointerType === "pen" ? (e.pressure > 0 ? e.pressure : 0.5) : 0.5;
    const startCaret = effectiveTool === "marker" && state.markerSnapText
      ? caretFromViewportPoint(e.clientX, e.clientY)
      : null;

    let laserTrail = null;
    if (effectiveTool === "laser") {
      laserTrail = { pts: [{ x: e.clientX, y: e.clientY, t: performance.now() }] };
      laserTrails.push(laserTrail);
      if (!laserRaf) laserRaf = window.requestAnimationFrame(stepLaserLoop);
    }

    activeSession = {
      pointerId: e.pointerId,
      isPen: e.pointerType === "pen",
      shiftKey: Boolean(e.shiftKey),
      effectiveTool,
      anchorSelector: picked.selector,
      erasedAny: false,
      startCaret,
      liveSnapRange: null,
      laserTrail,
      holdTimer: null,
      holdSnappedShape: null,
      rawPts: [{ x: e.clientX, y: e.clientY, p: initPressure }]
    };

    try { liveCanvas.setPointerCapture(e.pointerId); } catch (_) {}

    if (effectiveTool === "eraser") {
      const rPx = Math.max(3, state.sizes.eraser * 0.5);
      if (state.eraserMode === "area") {
        const docX = e.clientX + window.scrollX, docY = e.clientY + window.scrollY;
        applyAreaEraseSweep(docX, docY, docX + 0.1, docY + 0.1, rPx, () => {
          if (!activeSession.erasedAny) { pushUndo(); activeSession.erasedAny = true; }
        });
      } else {
        const hit = hitTestAnnotationAtViewport(e.clientX, e.clientY, rPx);
        if (hit) {
          if (!activeSession.erasedAny) { pushUndo(); activeSession.erasedAny = true; }
          deleteItemById(hit.id, false);
        }
      }
    } else {
      drawLivePreview();
    }
  }

  function moveDrawingPointerSession(e) {
    updateBrushCursor(e.clientX, e.clientY);
    if (!activeSession || e.pointerId !== activeSession.pointerId) return;
    e.preventDefault();

    const events = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : [e];
    const list = events && events.length ? events : [e];
    const rPx = Math.max(3, state.sizes.eraser * 0.5);

    for (let i = 0; i < list.length; i++) {
      const ev = list[i];
      const prevPt = activeSession.rawPts[activeSession.rawPts.length - 1];

      if (activeSession.effectiveTool === "eraser") {
        if (state.eraserMode === "area") {
          const ax = prevPt.x + window.scrollX, ay = prevPt.y + window.scrollY;
          const bx = ev.clientX + window.scrollX, by = ev.clientY + window.scrollY;
          applyAreaEraseSweep(ax, ay, bx, by, rPx, () => {
            if (!activeSession.erasedAny) { pushUndo(); activeSession.erasedAny = true; }
          });
        } else {
          const hit = hitTestAnnotationAtViewport(ev.clientX, ev.clientY, rPx);
          if (hit) {
            if (!activeSession.erasedAny) { pushUndo(); activeSession.erasedAny = true; }
            deleteItemById(hit.id, false);
          }
        }
        activeSession.rawPts.push({ x: ev.clientX, y: ev.clientY, p: 0.5 });
      } else if (activeSession.effectiveTool === "laser" && activeSession.laserTrail) {
        activeSession.laserTrail.pts.push({ x: ev.clientX, y: ev.clientY, t: performance.now() });
      } else {
        const p = activeSession.isPen ? (ev.pressure > 0 ? ev.pressure : 0.5) : 0.5;
        if (!prevPt || Math.hypot(ev.clientX - prevPt.x, ev.clientY - prevPt.y) >= 1.1) {
          activeSession.rawPts.push({ x: ev.clientX, y: ev.clientY, p });
          activeSession.holdSnappedShape = null;
        }
      }
    }

    // Edge-Style Live Text Auto-Detection for Marker
    if (activeSession.effectiveTool === "marker" && state.markerSnapText) {
      if (!activeSession.startCaret) {
        activeSession.startCaret = caretFromViewportPoint(e.clientX, e.clientY);
      } else {
        const curCaret = caretFromViewportPoint(e.clientX, e.clientY);
        if (curCaret) {
          const candRange = buildRangeBetweenCarets(activeSession.startCaret, curCaret);
          if (candRange) activeSession.liveSnapRange = candRange;
        }
      }
    }

    // GoodNotes-style Hold-to-Snap timer (380ms pause snaps freehand Pen to geometric shape even if Auto-Shape is off!)
    if (activeSession.effectiveTool === "pen") {
      if (activeSession.holdTimer) clearTimeout(activeSession.holdTimer);
      const sessRef = activeSession;
      activeSession.holdTimer = setTimeout(() => {
        if (activeSession !== sessRef) return;
        const detected = recognizeDiagramShape(sessRef.rawPts);
        if (detected && detected.kind === "shape") {
          sessRef.holdSnappedShape = detected;
          drawLivePreview();
        }
      }, 380);
    }

    if (activeSession.effectiveTool !== "eraser" && activeSession.effectiveTool !== "laser") {
      drawLivePreview();
    }
  }

  function endDrawingPointerSession(e) {
    if (!activeSession || e.pointerId !== activeSession.pointerId) return;
    const sess = activeSession;
    if (sess.holdTimer) clearTimeout(sess.holdTimer);
    activeSession = null;
    rootEl.removeAttribute("data-vp-drawing-now");
    if (!laserTrails.length) clearLiveCanvas();

    try {
      if (liveCanvas.hasPointerCapture(e.pointerId)) liveCanvas.releasePointerCapture(e.pointerId);
    } catch (_) {}

    if (sess.effectiveTool === "eraser" || sess.effectiveTool === "laser" || !sess.rawPts.length) return;

    // 1. Multi-Object Selection Tools (Rectangle Marquee & Freehand Lasso)
    if (sess.effectiveTool === "marquee" || sess.effectiveTool === "lasso") {
      const p0 = sess.rawPts[0], p1 = sess.rawPts[sess.rawPts.length - 1];
      let totalPathLen = 0;
      for (let i = 1; i < sess.rawPts.length; i++) {
        totalPathLen += Math.hypot(sess.rawPts[i].x - sess.rawPts[i - 1].x, sess.rawPts[i].y - sess.rawPts[i - 1].y);
      }
      if (!sess.shiftKey) state.selectedIds.clear();

      if (totalPathLen < 8) {
        const hit = hitTestAnnotationAtViewport(p1.x, p1.y, 6);
        if (hit) {
          if (sess.shiftKey && state.selectedIds.has(hit.id)) state.selectedIds.delete(hit.id);
          else state.selectedIds.add(hit.id);
        }
      } else if (sess.effectiveTool === "marquee") {
        const minX = Math.min(p0.x, p1.x) + window.scrollX, maxX = Math.max(p0.x, p1.x) + window.scrollX;
        const minY = Math.min(p0.y, p1.y) + window.scrollY, maxY = Math.max(p0.y, p1.y) + window.scrollY;
        state.items.forEach(it => {
          const g = getItemDocGeometry(it);
          if (!g) return;
          const intersects = !(g.maxX < minX || g.minX > maxX || g.maxY < minY || g.minY > maxY);
          if (intersects) state.selectedIds.add(it.id);
        });
      } else {
        const polyDoc = sess.rawPts.map(pt => ({ x: pt.x + window.scrollX, y: pt.y + window.scrollY }));
        state.items.forEach(it => {
          const g = getItemDocGeometry(it);
          if (!g) return;
          if (g.samples.some(s => pointInPolygon(s.x, s.y, polyDoc))) {
            state.selectedIds.add(it.id);
          }
        });
      }
      scheduleRender();
      return;
    }

    // 2. Edge-Style Marker Snap-to-Text Commit
    if (sess.effectiveTool === "marker" && state.markerSnapText && sess.liveSnapRange) {
      const col = state.color === "ink" ? "gold" : state.color;
      createTextAnnotationFromRange(sess.liveSnapRange, "highlight", { color: col });
      showToast("🧲 Snapped Marker to text");
      return;
    }

    const el = resolveAnchorElement(sess.anchorSelector);
    const rect =
      el && el !== document.body
        ? el.getBoundingClientRect()
        : {
            left: -window.scrollX,
            top: -window.scrollY,
            width: Math.max(320, document.documentElement.clientWidth),
            height: Math.max(400, document.documentElement.scrollHeight)
          };
    const w = Math.max(1, rect.width), h = Math.max(1, rect.height);
    const now = new Date().toISOString();

    // 3. Pen with Smart Diagram Shape Detection ("✨ Auto-Shape" or Hold-to-Snap)
    if (sess.effectiveTool === "pen") {
      const simplified = simplifyPoints(sess.rawPts, 1.3);
      if (simplified.length === 1 && !sess.isPen) return;

      const rawNormPts = simplified.map(pt => [
        round4((pt.x - rect.left) / w),
        round4((pt.y - rect.top) / h),
        Math.round((pt.p ?? 0.5) * 100) / 100
      ]);

      const detected = sess.holdSnappedShape || (state.penAutoShape ? recognizeDiagramShape(sess.rawPts) : null);

      if (detected && detected.kind === "upgrade-line-to-arrow") {
        const target = state.items.find(x => x.id === detected.targetId);
        if (target) {
          pushUndo();
          const prevSnap = snapshotItems();
          if (detected.flip) {
            const tx = target.rx1, ty = target.ry1;
            target.rx1 = target.rx2; target.ry1 = target.ry2;
            target.rx2 = tx; target.ry2 = ty;
          }
          target.shape = "arrow";
          target.updatedAt = now;
          state.updatedAt = now;
          scheduleRender();
          scheduleLocalSave();
          showToast("✨ Converted Line + Tip to Arrow", 3600, "Keep Raw Ink", () => {
            restoreSnapshot(prevSnap);
            state.items.push({
              id: uid(), kind: "ink", color: state.color, strokeWidth: state.sizes.pen,
              createdAt: now, updatedAt: now, anchor: { anchorType: "element", selector: sess.anchorSelector },
              points: rawNormPts
            });
            scheduleRender(); scheduleLocalSave();
          });
          return;
        }
      }

      if (detected && detected.kind === "shape") {
        pushUndo();
        const shapeId = uid();
        state.items.push({
          id: shapeId,
          kind: "shape",
          shape: detected.shape,
          crisp: true,
          color: state.color,
          strokeWidth: state.sizes.pen,
          note: "",
          isQuestion: false,
          resolved: false,
          createdAt: now,
          updatedAt: now,
          anchor: { anchorType: "element", selector: sess.anchorSelector },
          rx1: round4((detected.x1 - rect.left) / w),
          ry1: round4((detected.y1 - rect.top) / h),
          rx2: round4((detected.x2 - rect.left) / w),
          ry2: round4((detected.y2 - rect.top) / h)
        });
        state.updatedAt = now;
        if (!state.visible) setVisibility(true);
        scheduleRender();
        scheduleLocalSave();
        showToast(`✨ Snapped to ${detected.label || detected.shape}`, 3600, "Keep Raw Ink", () => {
          const idx = state.items.findIndex(x => x.id === shapeId);
          if (idx !== -1) {
            state.items.splice(idx, 1, {
              id: shapeId, kind: "ink", color: state.color, strokeWidth: state.sizes.pen,
              createdAt: now, updatedAt: new Date().toISOString(),
              anchor: { anchorType: "element", selector: sess.anchorSelector },
              points: rawNormPts
            });
            scheduleRender();
            scheduleLocalSave();
          }
        });
        return;
      }

      pushUndo();
      state.items.push({
        id: uid(),
        kind: "ink",
        color: state.color,
        strokeWidth: state.sizes.pen,
        createdAt: now,
        updatedAt: now,
        anchor: { anchorType: "element", selector: sess.anchorSelector },
        points: rawNormPts
      });
      state.updatedAt = now;
      if (!state.visible) setVisibility(true);
      scheduleRender();
      scheduleLocalSave();
      return;
    }

    // 4. Freehand Marker (when Snap-to-Text was OFF or drawn over diagram/canvas)
    if (sess.effectiveTool === "marker") {
      const simplified = simplifyPoints(sess.rawPts, 2.2);
      if (simplified.length === 1 && !sess.isPen) return;
      pushUndo();
      state.items.push({
        id: uid(),
        kind: "marker",
        color: state.color,
        strokeWidth: state.sizes.marker,
        createdAt: now,
        updatedAt: now,
        anchor: { anchorType: "element", selector: sess.anchorSelector },
        points: simplified.map(pt => [round4((pt.x - rect.left) / w), round4((pt.y - rect.top) / h), 0.5])
      });
      state.updatedAt = now;
      if (!state.visible) setVisibility(true);
      scheduleRender();
      scheduleLocalSave();
      return;
    }

    // 5. Explicit Geometric Shapes (Circle, Box, Arrow, Line)
    if (
      sess.effectiveTool === "box" || sess.effectiveTool === "circle" ||
      sess.effectiveTool === "arrow" || sess.effectiveTool === "line"
    ) {
      const p0 = sess.rawPts[0], p1 = sess.rawPts[sess.rawPts.length - 1];
      if (Math.hypot(p1.x - p0.x, p1.y - p0.y) < 7) return;
      pushUndo();
      state.items.push({
        id: uid(),
        kind: "shape",
        shape: sess.effectiveTool,
        crisp: true,
        color: state.color,
        strokeWidth: state.sizes.shape,
        note: "",
        isQuestion: false,
        resolved: false,
        createdAt: now,
        updatedAt: now,
        anchor: { anchorType: "element", selector: sess.anchorSelector },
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
     Text Selection Quick-Highlight & Persistence (IndexedDB + Cloud Sync)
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
      hasNoteCard: Boolean(extra.hasNoteCard || extra.kind === "question"),
      expanded: Boolean(extra.expanded),
      resolved: false,
      createdAt: now,
      updatedAt: now,
      anchor
    };
    state.items.push(item);
    resolvedRanges.set(item.id, range.cloneRange());
    state.updatedAt = now;
    if (!state.visible) setVisibility(true);
    renderAll();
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

    pendingSelectionRange = r.cloneRange();
    const rect = r.getBoundingClientRect();
    if (!rect || (!rect.width && !rect.height)) return;

    selPopEl.hidden = false;
    const popW = Math.min(440, window.innerWidth - 20);
    const popH = selPopEl.offsetHeight || 44;
    const clampedLeft = Math.max(10, Math.min(window.innerWidth - popW - 10, rect.left + rect.width * 0.5 - popW * 0.5));
    let desiredTop = rect.top > 64 ? rect.top - popH - 10 : rect.bottom + 10;
    desiredTop = Math.max(58, Math.min(window.innerHeight - popH - 16, desiredTop));
    selPopEl.style.left = `${clampedLeft.toFixed(0)}px`;
    selPopEl.style.top = `${desiredTop.toFixed(0)}px`;
  }

  let idbPromise = null;
  function openIdb() {
    if (idbPromise) return idbPromise;
    idbPromise = new Promise(resolve => {
      if (typeof indexedDB === "undefined") { resolve(null); return; }
      try {
        const req = indexedDB.open(IDB_NAME, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(IDB_STORE)) db.createObjectStore(IDB_STORE, { keyPath: "slug" });
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => resolve(null);
      } catch (_) { resolve(null); }
    });
    return idbPromise;
  }

  function serializeDoc() {
    return {
      version: 2,
      slug: pageSlug,
      updatedAt: state.updatedAt || new Date().toISOString(),
      items: state.items,
      deletedIds: Array.from(state.deletedIds)
    };
  }

  async function writeLocalDoc(doc) {
    try {
      const notesCnt = doc.items.filter(x => (x.note && x.note.trim()) || x.pinType === "note" || x.kind === "textbox").length;
      const qOpenCnt = doc.items.filter(x => (x.kind === "question" || x.pinType === "question" || x.isQuestion) && !x.resolved).length;
      window.localStorage.setItem(
        LS_META_PREFIX + pageSlug,
        JSON.stringify({ slug: pageSlug, total: doc.items.length, notes: notesCnt, openQuestions: qOpenCnt, updatedAt: doc.updatedAt })
      );
      const raw = JSON.stringify(doc);
      if (raw.length < 1800000) window.localStorage.setItem(LS_DOC_PREFIX + pageSlug, raw);
    } catch (_) {}

    const db = await openIdb();
    if (db) {
      await new Promise(resolve => {
        try {
          const tx = db.transaction(IDB_STORE, "readwrite");
          tx.objectStore(IDB_STORE).put(doc);
          tx.oncomplete = () => resolve(true);
          tx.onerror = () => resolve(false);
        } catch (_) { resolve(false); }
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
        } catch (_) { resolve(null); }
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
        } catch (_) { resolve([]); }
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
    if (slug.includes("__")) return rootPrefix + slug.replace(/__/g, "/") + ".html";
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
        if (!prev) byId.set(it.id, it);
        else {
          const tPrev = Date.parse(prev.updatedAt || prev.createdAt || 0) || 0;
          const tCur = Date.parse(it.updatedAt || it.createdAt || 0) || 0;
          if (tCur >= tPrev) byId.set(it.id, it);
        }
      }
    };
    ingest(docA && docA.items);
    ingest(docB && docB.items);

    const items = Array.from(byId.values()).sort((a, b) => (Date.parse(a.createdAt || 0) || 0) - (Date.parse(b.createdAt || 0) || 0));
    const tA = docA && docA.updatedAt ? Date.parse(docA.updatedAt) || 0 : 0;
    const tB = docB && docB.updatedAt ? Date.parse(docB.updatedAt) || 0 : 0;
    return {
      version: 2,
      slug: pageSlug,
      updatedAt: tA >= tB ? (docA && docA.updatedAt) : (docB && docB.updatedAt),
      items,
      deletedIds: Array.from(deleted)
    };
  }

  function setSyncStatus(nextState, label) {
    state.syncState = nextState;
    const el = studioEl && studioEl.querySelector(".vp-sync-status");
    if (el) { el.dataset.state = nextState; el.textContent = label; }
  }

  function scheduleLocalSave() {
    setSyncStatus("saving", "● Saving…");
    if (saveTimer) clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      const doc = serializeDoc();
      await writeLocalDoc(doc);
      if (bc) {
        try { bc.postMessage({ type: "doc-updated", slug: pageSlug, doc }); } catch (_) {}
      }
      setSyncStatus("saved", "✓ Saved");
      if (state.autoSync && getStoredGhToken()) {
        if (autoSyncTimer) clearTimeout(autoSyncTimer);
        autoSyncTimer = setTimeout(() => { saveToCloud({ quiet: true }); }, 2200);
      }
    }, 120);
  }

  function getStoredGhToken() {
    try { return (window.localStorage.getItem(LS_TOKEN_KEY) || "").trim(); } catch (_) { return ""; }
  }

  function encodeUtf8Base64(str) {
    const bytes = new TextEncoder().encode(str);
    let bin = "";
    for (let i = 0; i < bytes.length; i += 0x8000) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    }
    return btoa(bin);
  }

  function decodeUtf8Base64(b64) {
    const bin = atob(String(b64 || "").replace(/\s+/g, ""));
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new TextDecoder().decode(bytes);
  }

  async function fetchCloudDoc(opts = {}) {
    const { forceApi = false } = opts;
    const token = getStoredGhToken();
    const isGitHubHost = /\.github\.io$/i.test(window.location.hostname || "");

    if (isGitHubHost || forceApi || token) {
      try {
        const headers = { Accept: "application/vnd.github+json" };
        if (token) headers.Authorization = `Bearer ${token}`;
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
            return { version: 2, slug: pageSlug, updatedAt: null, items: [], deletedIds: [] };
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
      } catch (_) {}
    }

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
      if (manual) { setSyncStatus("saved", "✓ Local ready"); showToast("Loaded local annotations"); }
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
    if (typeof window.__VP_CLOUD_BRIDGE_SAVE__ === "function") {
      setSyncStatus("syncing", "☁ Syncing…");
      await window.__VP_CLOUD_BRIDGE_SAVE__(pageSlug, serializeDoc());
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
      const headers = { Accept: "application/vnd.github+json", Authorization: `Bearer ${token}`, "Content-Type": "application/json" };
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
        { method: "PUT", headers, body: JSON.stringify(body) }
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
      if (resJson && resJson.content && resJson.content.sha) state.remoteSha = resJson.content.sha;
      state.items = merged.items;
      state.deletedIds = new Set(merged.deletedIds);
      state.updatedAt = merged.updatedAt;
      await writeLocalDoc(merged);
      resolveAllTextRanges();
      scheduleRender();
      setSyncStatus("synced", "☁ Synced");
      if (!quiet) showToast("Saved & synced to Cloud across sessions");
      return true;
    } catch (err) {
      setSyncStatus("error", "⚠ Sync retry");
      if (!quiet) showToast("Saved locally; Cloud sync failed (" + (err && err.message ? err.message : "network") + ")");
      return false;
    }
  }

  /* ========================================================================
     UI Controls, Toolbars, Collapse/Expand All, Study Flashcards & Boot
     ======================================================================== */
  function setTool(nextTool) {
    state.tool = nextTool;
    if (nextTool !== "marquee" && nextTool !== "lasso") {
      state.selectedIds.clear();
    }
    const drawActive = state.studioOpen && DRAW_TOOLS.has(nextTool);
    rootEl.setAttribute("data-vp-draw-active", drawActive ? "true" : "false");
    rootEl.setAttribute("data-vp-draw-tool", nextTool);
    if (brushCursorEl && !["eraser", "pen", "marker"].includes(nextTool)) {
      brushCursorEl.hidden = true;
    }
    scheduleRender();
    updateToolbarStates();
  }

  function setVisibility(vis) {
    state.visible = Boolean(vis);
    writeBool(LS_VISIBLE_KEY, state.visible);
    scheduleRender();
    updateToolbarStates();
  }

  function toggleAllNotesCollapsed(forceCollapse) {
    const nextCollapse = typeof forceCollapse === "boolean" ? forceCollapse : !state.allNotesCollapsed;
    state.allNotesCollapsed = nextCollapse;
    let changed = 0;
    state.items.forEach(it => {
      const hasCard = it.kind === "pin" || it.kind === "question" || it.isQuestion || (it.note && it.note.trim()) || it.hasNoteCard;
      if (hasCard && it.kind !== "textbox") {
        it.expanded = !nextCollapse;
        changed++;
      }
    });
    scheduleRender();
    scheduleLocalSave();
    updateToolbarStates();
    showToast(nextCollapse ? `Collapsed ${changed} note/question cards` : `Expanded ${changed} note/question cards`);
  }

  function toggleStudio(force) {
    state.studioOpen = typeof force === "boolean" ? force : !state.studioOpen;
    writeBool(LS_STUDIO_OPEN_KEY, state.studioOpen);
    if (studioEl) studioEl.hidden = !state.studioOpen;
    if (!state.studioOpen && brushCursorEl) brushCursorEl.hidden = true;
    setTool(state.studioOpen ? state.tool : "select");
    updateToolbarStates();
  }

  function closePopovers() {
    if (selPopEl) selPopEl.hidden = true;
    if (cardPopEl) cardPopEl.hidden = true;
  }

  function updateLauncherCounts() {
    if (!launcherEl) return;
    const total = state.items.length;
    const qOpen = state.items.filter(x => (x.kind === "question" || x.pinType === "question" || x.isQuestion) && !x.resolved).length;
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
        const ic = visBtn.querySelector('[data-role="vis-icon"]');
        if (ic) ic.textContent = state.visible ? "👁" : "🚫";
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

      // Dynamic Continuous Size Slider sync
      const bucket = getActiveSizeBucket(state.tool);
      const cfg = SIZE_RANGES[bucket] || SIZE_RANGES.pen;
      const slider = studioEl.querySelector(".vp-size-slider");
      const valLbl = studioEl.querySelector(".vp-size-val");
      if (slider) {
        slider.min = String(cfg.min);
        slider.max = String(cfg.max);
        slider.step = String(cfg.step);
        slider.value = String(state.sizes[bucket]);
      }
      if (valLbl) valLbl.textContent = `${state.sizes[bucket]}px`;

      // Contextual Sub-Option Pills (Pen Auto-Shape, Marker Text-Snap, Eraser Stroke/Area)
      const penSub = studioEl.querySelector('[data-subbar="pen"]');
      const markerSub = studioEl.querySelector('[data-subbar="marker"]');
      const eraserSub = studioEl.querySelector('[data-subbar="eraser"]');
      if (penSub) penSub.hidden = state.tool !== "pen";
      if (markerSub) markerSub.hidden = state.tool !== "marker";
      if (eraserSub) eraserSub.hidden = state.tool !== "eraser";

      const autoShapeBtn = studioEl.querySelector('[data-action="toggle-autoshape"]');
      if (autoShapeBtn) autoShapeBtn.setAttribute("aria-pressed", String(state.penAutoShape));
      const snapTextBtn = studioEl.querySelector('[data-action="toggle-markersnap"]');
      if (snapTextBtn) snapTextBtn.setAttribute("aria-pressed", String(state.markerSnapText));
      studioEl.querySelectorAll("[data-eraser-mode]").forEach(b => {
        b.setAttribute("aria-pressed", String(b.dataset.eraserMode === state.eraserMode));
      });

      const autoPenBtn = studioEl.querySelector('[data-action="toggle-autopen"]');
      if (autoPenBtn) autoPenBtn.setAttribute("aria-pressed", String(state.stylusAutoPen));
      const colAllBtn = studioEl.querySelector('[data-action="toggle-collapse-notes"]');
      if (colAllBtn) colAllBtn.textContent = state.allNotesCollapsed ? "▾ Expand Notes" : "▸ Collapse Notes";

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

    const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
    const quote = it.anchor && it.anchor.exact ? it.anchor.exact : "";

    cardPopEl.innerHTML = `
      <div class="vp-card-head">
        <span class="vp-card-title">${isQ ? "❓ Question to Explore" : "📝 Highlight & Note"}</span>
        <div style="display:inline-flex;gap:3px;align-items:center;">
          ${COLOR_KEYS.map(ck =>
            `<button type="button" class="vp-swatch-btn" data-card-color="${ck}" aria-label="${COLORS[ck].label}" aria-pressed="${it.color === ck}" style="background:${COLORS[ck].swatch};width:18px!important;height:18px!important;min-height:18px!important;"></button>`
          ).join("")}
        </div>
      </div>
      ${quote ? `<div class="vp-card-quote">${escapeHtml(quote.slice(0, 220))}</div>` : ""}
      ${
        it.anchor && it.anchor.anchorType === "text"
          ? `<div style="display:flex;gap:4px;margin-bottom:8px;flex-wrap:wrap;">
              ${[["highlight", "🖍 Highlight"], ["underline", "U Line"], ["wavy", "〰 Wavy"], ["text-box", "▢ Box"], ["text-circle", "◯ Circle"]]
                .map(([st, lbl]) => `<button type="button" class="vp-tool-btn" data-card-style="${st}" aria-pressed="${(it.style || "highlight") === st}">${lbl}</button>`)
                .join("")}
             </div>`
          : ""
      }
      <textarea class="vp-card-textarea" placeholder="${isQ ? "Write your question to explore or answer…" : "Add a reading note or formula insight…"}">${escapeHtml(it.note || "")}</textarea>
      <div class="vp-card-actions">
        <div style="display:inline-flex;gap:4px;align-items:center;">
          <button type="button" class="vp-tool-btn" data-card-toggle-q="1" aria-pressed="${isQ}">❓ Question</button>
          <button type="button" class="vp-tool-btn" data-card-mic="1" title="Voice Dictation">🎤</button>
          ${isQ ? `<button type="button" class="vp-tool-btn" data-card-resolved="1" aria-pressed="${Boolean(it.resolved)}">${it.resolved ? "✓ Answered" : "Mark Answered"}</button>` : ""}
        </div>
        <div style="display:inline-flex;gap:5px;align-items:center;">
          <button type="button" class="vp-tool-btn" data-card-delete="1" style="color:var(--vp-anno-danger)!important;">🗑 Delete</button>
          <button type="button" class="vp-cloud-btn is-primary" data-card-done="1">Done</button>
        </div>
      </div>
    `;

    cardPopEl.hidden = false;
    lastPopoverOpenTs = performance.now();
    const cardW = cardPopEl.offsetWidth || 350, cardH = cardPopEl.offsetHeight || 250;
    cardPopEl.style.left = `${Math.max(12, Math.min(window.innerWidth - cardW - 12, clientX - cardW * 0.45)).toFixed(0)}px`;
    cardPopEl.style.top = `${Math.max(60, Math.min(window.innerHeight - cardH - 16, clientY + 14)).toFixed(0)}px`;

    const ta = cardPopEl.querySelector(".vp-card-textarea");
    if (ta) {
      ta.addEventListener("input", () => {
        it.note = ta.value;
        if (ta.value.trim()) it.hasNoteCard = true;
        it.updatedAt = new Date().toISOString();
        state.updatedAt = it.updatedAt;
        scheduleRender();
        scheduleLocalSave();
      });
      if (focusInput) setTimeout(() => ta.focus(), 20);
    }

    cardPopEl.querySelector("[data-card-mic]").addEventListener("click", () => {
      startVoiceDictation(spoken => {
        it.note = (it.note ? it.note + " " : "") + spoken;
        it.hasNoteCard = true;
        ta.value = it.note;
        it.updatedAt = new Date().toISOString();
        scheduleRender();
        scheduleLocalSave();
      });
    });

    cardPopEl.querySelectorAll("[data-card-color]").forEach(b => {
      b.addEventListener("click", () => {
        pushUndo(); it.color = b.dataset.cardColor; it.updatedAt = new Date().toISOString();
        scheduleRender(); scheduleLocalSave(); openInspectorCard(itemId, clientX, clientY, false);
      });
    });
    cardPopEl.querySelectorAll("[data-card-style]").forEach(b => {
      b.addEventListener("click", () => {
        pushUndo(); it.style = b.dataset.cardStyle; it.updatedAt = new Date().toISOString();
        scheduleRender(); scheduleLocalSave(); openInspectorCard(itemId, clientX, clientY, false);
      });
    });
    cardPopEl.querySelector("[data-card-toggle-q]").addEventListener("click", () => {
      pushUndo();
      const nextQ = !isQ;
      if (it.anchor && it.anchor.anchorType === "text") it.kind = nextQ ? "question" : "text";
      else if (it.kind === "pin") { it.pinType = nextQ ? "question" : "note"; it.isQuestion = nextQ; }
      else it.isQuestion = nextQ;
      it.hasNoteCard = true;
      it.updatedAt = new Date().toISOString();
      scheduleRender(); scheduleLocalSave(); openInspectorCard(itemId, clientX, clientY, false);
    });
    const resBtn = cardPopEl.querySelector("[data-card-resolved]");
    if (resBtn) {
      resBtn.addEventListener("click", () => {
        pushUndo(); it.resolved = !it.resolved; it.updatedAt = new Date().toISOString();
        scheduleRender(); scheduleLocalSave(); openInspectorCard(itemId, clientX, clientY, false);
      });
    }
    cardPopEl.querySelector("[data-card-delete]").addEventListener("click", () => {
      deleteItemById(itemId, true); closePopovers(); showToast("Deleted annotation");
    });
    cardPopEl.querySelector("[data-card-done]").addEventListener("click", () => closePopovers());
  }

  function jumpToItem(itemId) {
    const it = state.items.find(x => x.id === itemId);
    if (!it) return;
    if (!state.visible) setVisibility(true);
    const g = getItemDocGeometry(it);
    if (g) {
      window.scrollTo({ top: Math.max(0, g.minY - 120), behavior: "smooth" });
      setTimeout(() => {
        const svgTarget = svgLayer && svgLayer.querySelector(`[data-anno-id="${it.id}"]`);
        if (svgTarget) svgTarget.classList.add("vp-anno-flash");
        const objTarget = objectsLayer && objectsLayer.querySelector(`[data-anno-id="${it.id}"]`);
        if (objTarget) objTarget.classList.add("vp-anno-flash");
      }, 300);
    }
  }

  async function renderDrawerList() {
    if (!drawerEl) return;
    const listEl = drawerEl.querySelector(".vp-drawer-list");
    if (!listEl) return;

    drawerEl.querySelectorAll(".vp-drawer-tab").forEach(t => {
      t.setAttribute("aria-selected", String(t.dataset.tab === state.drawerTab));
    });

    // Active-Recall Study Flashcard Deck
    if (state.drawerTab === "study") {
      const studyPool = state.items.filter(it => {
        const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
        const hasQuoteAndNote = it.anchor && it.anchor.exact && it.note && it.note.trim();
        return isQ || hasQuoteAndNote;
      });
      if (!studyPool.length) {
        listEl.innerHTML = `<div class="vp-drawer-empty">
          Add a <strong>❓ Question</strong> or attach a <strong>📝 Note</strong> to any highlighted passage to generate your interactive Active-Recall Study Flashcards!
        </div>`;
        return;
      }
      if (state.studyIdx >= studyPool.length) state.studyIdx = 0;
      const card = studyPool[state.studyIdx];
      const promptTxt = card.anchor && card.anchor.exact ? `"${card.anchor.exact.trim()}"` : (card.note || "Open Question");
      const backTxt = card.anchor && card.anchor.exact ? (card.note || "(Write your takeaway/answer in Edit)") : (card.resolved ? "✓ Marked Mastered" : "Explore & write answer on card");

      listEl.innerHTML = `
        <div class="vp-flashcard">
          <div class="vp-item-meta">
            <span class="vp-item-pill">🃏 Card ${state.studyIdx + 1} of ${studyPool.length}</span>
            <span>${card.resolved ? "✓ Mastered" : "● Open"}</span>
          </div>
          <div class="vp-flashcard-q">${escapeHtml(promptTxt)}</div>
          ${state.studyFlipped ? `<div class="vp-flashcard-a">${escapeHtml(backTxt)}</div>` : ""}
          <div style="display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap;margin-top:4px;">
            <button type="button" class="vp-cloud-btn" data-study-prev="1">&larr; Prev</button>
            <button type="button" class="vp-cloud-btn is-primary" data-study-flip="1">${state.studyFlipped ? "Hide Back" : "Flip Card ↻"}</button>
            <button type="button" class="vp-cloud-btn" data-study-master="1">${card.resolved ? "Unmark" : "✓ Mastered"}</button>
            <button type="button" class="vp-cloud-btn" data-study-jump="1">Jump</button>
            <button type="button" class="vp-cloud-btn" data-study-next="1">Next &rarr;</button>
          </div>
        </div>
      `;
      listEl.querySelector("[data-study-prev]").addEventListener("click", () => {
        state.studyIdx = (state.studyIdx - 1 + studyPool.length) % studyPool.length;
        state.studyFlipped = false; renderDrawerList();
      });
      listEl.querySelector("[data-study-next]").addEventListener("click", () => {
        state.studyIdx = (state.studyIdx + 1) % studyPool.length;
        state.studyFlipped = false; renderDrawerList();
      });
      listEl.querySelector("[data-study-flip]").addEventListener("click", () => {
        state.studyFlipped = !state.studyFlipped; renderDrawerList();
      });
      listEl.querySelector("[data-study-master]").addEventListener("click", () => {
        card.resolved = !card.resolved; card.updatedAt = new Date().toISOString();
        scheduleRender(); scheduleLocalSave();
      });
      listEl.querySelector("[data-study-jump]").addEventListener("click", () => jumpToItem(card.id));
      return;
    }

    // Cross-Paper Hub Tab
    if (state.drawerTab === "hub") {
      const docs = await readAllLocalDocs();
      const crossItems = [];
      docs.forEach(d => {
        if (!d || !Array.isArray(d.items)) return;
        d.items.forEach(it => crossItems.push({ slug: d.slug, it }));
      });
      if (!crossItems.length) {
        listEl.innerHTML = `<div class="vp-drawer-empty">No saved annotations across your papers yet.</div>`;
        return;
      }
      listEl.innerHTML = crossItems.map(({ slug, it }) => {
        const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
        const quote = it.anchor && it.anchor.exact ? it.anchor.exact : "";
        return `
          <div class="vp-drawer-item">
            <div class="vp-item-meta">
              <span class="vp-item-pill">${escapeHtml(slug)} &middot; ${isQ ? "❓ Question" : "📝 Mark"}</span>
              <a href="${escapeHtml(slugToHref(slug))}" class="vp-cloud-btn" style="text-decoration:none!important;">Open &nearr;</a>
            </div>
            ${quote ? `<div class="vp-item-quote">${escapeHtml(quote.slice(0, 160))}</div>` : ""}
            ${it.note ? `<div class="vp-item-body">${escapeHtml(it.note)}</div>` : ""}
          </div>
        `;
      }).join("");
      return;
    }

    const filtered = state.items.filter(it => {
      const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
      const hasNote = Boolean(it.note && it.note.trim()) || it.pinType === "note" || it.kind === "textbox";
      if (state.drawerTab === "questions") return isQ;
      if (state.drawerTab === "notes") return hasNote && !isQ;
      return true;
    });

    if (!filtered.length) {
      listEl.innerHTML = `<div class="vp-drawer-empty">
        No ${state.drawerTab === "questions" ? "questions" : state.drawerTab === "notes" ? "notes" : "annotations"} on this page yet.
      </div>`;
      return;
    }

    listEl.innerHTML = filtered.map(it => {
      const isQ = it.kind === "question" || it.pinType === "question" || it.isQuestion;
      const badge = isQ
        ? (it.resolved ? "✓ Answered Question" : "❓ Open Question")
        : it.kind === "textbox" ? "T Rich Text Box"
        : it.kind === "ink" ? "✒ Pen Ink"
        : it.kind === "marker" ? "🖌 Marker"
        : it.kind === "shape" ? `◯ ${it.shape}`
        : it.kind === "pin" ? "📝 Sticky Note"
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
              <button type="button" class="vp-tool-btn" data-drawer-edit="${it.id}">Open</button>
              <button type="button" class="vp-tool-btn" data-drawer-del="${it.id}" aria-label="Delete">🗑</button>
            </div>
          </div>
          ${quote ? `<div class="vp-item-quote">${escapeHtml(quote.slice(0, 180))}</div>` : ""}
          ${it.note ? `<div class="vp-item-body">${escapeHtml(it.note)}</div>` : ""}
        </div>
      `;
    }).join("");

    listEl.querySelectorAll("[data-drawer-jump]").forEach(b => b.addEventListener("click", () => jumpToItem(b.dataset.drawerJump)));
    listEl.querySelectorAll("[data-drawer-edit]").forEach(b => b.addEventListener("click", e => {
      const id = b.dataset.drawerEdit;
      const it = state.items.find(x => x.id === id);
      jumpToItem(id);
      if (it && (it.kind === "pin" || it.hasNoteCard || it.kind === "question")) {
        it.expanded = true;
        scheduleRender();
      } else if (it && it.kind === "textbox") {
        state.activeTextBoxId = id;
        scheduleRender();
      } else {
        openInspectorCard(id, Math.min(window.innerWidth - 380, e.clientX), 120, true);
      }
    }));
    listEl.querySelectorAll("[data-drawer-del]").forEach(b => b.addEventListener("click", () => deleteItemById(b.dataset.drawerDel, true)));
  }

  function openCloudSetupModal(errMsg = "") {
    if (!modalEl) return;
    const existingToken = getStoredGhToken();
    modalEl.innerHTML = `
      <div class="vp-modal-box" role="dialog" aria-modal="true" aria-labelledby="vp-cloud-title">
        <h3 id="vp-cloud-title">☁ Cross-Session Cloud Sync</h3>
        <p>
          Annotations auto-save instantly in this browser. To make <strong>☁ Save</strong> &amp; <strong>Auto-Sync</strong> write directly to
          <code>${GH_OWNER}/${GH_REPO}/annotations/${pageSlug}.json</code> across all devices:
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
    modalEl.querySelector("[data-modal-cancel]").addEventListener("click", () => { modalEl.hidden = true; pendingCloudSaveAfterToken = false; });
    modalEl.querySelector("[data-modal-clear]").addEventListener("click", () => {
      try { window.localStorage.removeItem(LS_TOKEN_KEY); } catch (_) {}
      input.value = "";
      showToast("Disconnected Cloud write key");
    });
    modalEl.querySelector("[data-modal-save]").addEventListener("click", async () => {
      const val = (input.value || "").trim();
      state.autoSync = Boolean(autoChk && autoChk.checked);
      writeBool(LS_AUTOSYNC_KEY, state.autoSync);
      if (!val) { modalEl.hidden = true; return; }
      try { window.localStorage.setItem(LS_TOKEN_KEY, val); } catch (_) {}
      modalEl.hidden = true;
      if (pendingCloudSaveAfterToken || state.autoSync) {
        pendingCloudSaveAfterToken = false;
        await saveToCloud({ quiet: false });
      } else showToast("Cloud sync connected!");
    });
  }

  function injectUi() {
    svgLayer = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svgLayer.setAttribute("class", "vp-anno-svg-layer");
    svgLayer.setAttribute("aria-hidden", "true");
    document.body.appendChild(svgLayer);

    objectsLayer = document.createElement("div");
    objectsLayer.className = "vp-anno-objects-layer";
    document.body.appendChild(objectsLayer);

    brushCursorEl = document.createElement("div");
    brushCursorEl.className = "vp-brush-cursor";
    brushCursorEl.hidden = true;
    document.body.appendChild(brushCursorEl);

    liveCanvas = document.createElement("canvas");
    liveCanvas.className = "vp-live-ink-canvas";
    liveCanvas.setAttribute("aria-hidden", "true");
    document.body.appendChild(liveCanvas);
    resizeLiveCanvas();

    // Bottom-Left Compact Launcher
    launcherEl = document.createElement("aside");
    launcherEl.className = "vp-anno-launcher";
    launcherEl.setAttribute("aria-label", "Annotation controls");
    launcherEl.innerHTML = `
      <button type="button" class="vp-launch-btn" data-action="toggle-studio" aria-pressed="false" title="Open PDF-Style Annotator Studio (Alt+A)">
        <span>✎</span><span>Annotate</span>
      </button>
      <button type="button" class="vp-launch-btn" data-action="toggle-visible" aria-pressed="true" title="Show / Hide all annotations">
        <span data-role="vis-icon">👁</span><span class="vp-badge-cnt" data-role="vis-count">0</span>
      </button>
      <button type="button" class="vp-launch-btn" data-action="toggle-drawer" aria-pressed="false" title="Open Notes, Questions & Study Cards">
        <span>📓</span><span>Notes</span><span class="vp-badge-cnt" data-role="drawer-count">0</span>
      </button>
    `;
    document.body.appendChild(launcherEl);

    // Full PDF Annotator v2.0 Studio Bar
    studioEl = document.createElement("aside");
    studioEl.className = "vp-anno-studio";
    studioEl.setAttribute("aria-label", "PDF Annotator Studio");
    studioEl.hidden = !state.studioOpen;
    studioEl.innerHTML = `
      <span class="vp-studio-grip" title="Drag Studio toolbar anywhere">⋮⋮</span>
      <div class="vp-studio-group" role="group" aria-label="Primary annotation tools">
        <button type="button" class="vp-tool-btn" data-tool="select" title="Read & Select Text (R)">↖ <span class="vp-tool-lbl">Read</span></button>
        <button type="button" class="vp-tool-btn" data-tool="marquee" title="Rectangle Multi-Object Select (V)">⬚ <span class="vp-tool-lbl">Select</span></button>
        <button type="button" class="vp-tool-btn" data-tool="lasso" title="Freehand Lasso Multi-Object Select (G)">➰ <span class="vp-tool-lbl">Lasso</span></button>
        <button type="button" class="vp-tool-btn" data-tool="highlight" title="Instant Text Highlighter (H)">🖍 <span class="vp-tool-lbl">Highlight</span></button>
        <button type="button" class="vp-tool-btn" data-tool="pen" title="Draw Pen with Diagram Detection & Stylus Pressure (P)">✒ <span class="vp-tool-lbl">Pen</span></button>
        <button type="button" class="vp-tool-btn" data-tool="marker" title="Marker with Edge-Style Auto-Detect Text (M)">🖌 <span class="vp-tool-lbl">Marker</span></button>
        <button type="button" class="vp-tool-btn" data-tool="textbox" title="Add Rich Text Box with Per-Char Fonts, Sizes & Colors (T)"><b>T</b> <span class="vp-tool-lbl">Text</span></button>
        <button type="button" class="vp-tool-btn" data-tool="circle" title="Draw Circle / Ellipse (C)">◯ <span class="vp-tool-lbl">Circle</span></button>
        <button type="button" class="vp-tool-btn" data-tool="box" title="Draw Box / Rectangle (B)">▢ <span class="vp-tool-lbl">Box</span></button>
        <button type="button" class="vp-tool-btn" data-tool="arrow" title="Draw Pointer Arrow (A)">↗ <span class="vp-tool-lbl">Arrow</span></button>
        <button type="button" class="vp-tool-btn" data-tool="note" title="Drop Collapsible Sticky Note Card (N)">📝 <span class="vp-tool-lbl">Note</span></button>
        <button type="button" class="vp-tool-btn" data-tool="question" title="Drop Collapsible Question Card (Q)">❓ <span class="vp-tool-lbl">Ask</span></button>
        <button type="button" class="vp-tool-btn" data-tool="eraser" title="Stroke & Area Eraser with Varying Size (E)">⌫ <span class="vp-tool-lbl">Erase</span></button>
        <button type="button" class="vp-tool-btn" data-tool="laser" title="Fading Neon Laser Pointer (L)">☄ <span class="vp-tool-lbl">Laser</span></button>
      </div>
      <div class="vp-subopt-bar" data-subbar="pen" hidden>
        <button type="button" class="vp-tool-btn" data-action="toggle-autoshape" title="Diagram Detection: Hand-drawn lines, arrows, circles & boxes snap to clean vector shapes">✨ Auto-Shape</button>
      </div>
      <div class="vp-subopt-bar" data-subbar="marker" hidden>
        <button type="button" class="vp-tool-btn" data-action="toggle-markersnap" title="Microsoft Edge-Style Auto-Detect Text: Snaps marker strokes over prose to crisp text highlights">🧲 Text Snap</button>
      </div>
      <div class="vp-subopt-bar" data-subbar="eraser" hidden>
        <button type="button" class="vp-tool-btn" data-eraser-mode="stroke" title="Erase entire stroke or object touched">Stroke</button>
        <button type="button" class="vp-tool-btn" data-eraser-mode="area" title="True Area Eraser: Carves & splits strokes cleanly inside eraser circle">Area</button>
      </div>
      <div class="vp-studio-group" role="group" aria-label="Colors & continuous brush size">
        ${COLOR_KEYS.map(ck =>
          `<button type="button" class="vp-swatch-btn" data-color="${ck}" aria-label="${COLORS[ck].label}" title="${COLORS[ck].label}" style="background:${COLORS[ck].swatch};"></button>`
        ).join("")}
        <div class="vp-size-wrap" title="Continuous size slider for Pen, Marker, Eraser & Shapes ([ / ] keys)">
          <input type="range" class="vp-size-slider" min="1" max="24" step="0.5" value="3.5" aria-label="Brush or Eraser Size" />
          <span class="vp-size-val">3.5px</span>
        </div>
        <button type="button" class="vp-tool-btn" data-action="toggle-autopen" title="Smart Stylus Auto-Pen: PenTablet writes ink directly while Mouse scrolls/selects">🖊 <span class="vp-tool-lbl">Auto-Pen</span></button>
        <button type="button" class="vp-tool-btn" data-action="toggle-collapse-notes" title="Collapse or Expand all Note & Question cards on the page">▸ Collapse Notes</button>
      </div>
      <div class="vp-studio-group" role="group" aria-label="History & Cloud Sync">
        <button type="button" class="vp-tool-btn" data-action="undo" title="Undo (Ctrl+Z)">↶</button>
        <button type="button" class="vp-tool-btn" data-action="redo" title="Redo (Ctrl+Y)">↷</button>
        <span class="vp-sync-status" data-state="saved">✓ Saved</span>
        <button type="button" class="vp-cloud-btn is-primary" data-action="cloud-save" title="Save & publish annotations to Cloud">☁ Save</button>
        <button type="button" class="vp-cloud-btn" data-action="cloud-load" title="Pull latest annotations from Cloud">↻ Load</button>
        <button type="button" class="vp-tool-btn" data-action="cloud-settings" aria-label="Cloud sync settings" title="Cloud Sync Settings">⚙</button>
      </div>
    `;
    document.body.appendChild(studioEl);

    // Rich-Text Character-Level Formatting Toolbar (.vp-rich-toolbar)
    richBarEl = document.createElement("div");
    richBarEl.className = "vp-rich-toolbar";
    richBarEl.hidden = true;
    richBarEl.innerHTML = `
      <button type="button" class="vp-tool-btn" data-rich-cmd="bold" title="Bold selected characters (Ctrl+B)"><b>B</b></button>
      <button type="button" class="vp-tool-btn" data-rich-cmd="italic" title="Italic selected characters (Ctrl+I)"><i>I</i></button>
      <button type="button" class="vp-tool-btn" data-rich-cmd="underline" title="Underline selected characters (Ctrl+U)"><u>U</u></button>
      <button type="button" class="vp-tool-btn" data-rich-cmd="strikeThrough" title="Strikethrough"><s>S</s></button>
      <select class="vp-rich-select" data-rich-font="1" aria-label="Character Font Family" title="Apply Font Family to selected characters">
        ${FONT_KEYS.map(fk => `<option value="${fk}">${FONTS[fk].label}</option>`).join("")}
      </select>
      <select class="vp-rich-select" data-rich-size="1" aria-label="Character Font Size" title="Apply Font Size to selected characters">
        ${[11, 13, 15, 16, 18, 22, 26, 32, 40, 50].map(px => `<option value="${px}" ${px === 16 ? "selected" : ""}>${px}px</option>`).join("")}
      </select>
      <button type="button" class="vp-tool-btn" data-rich-step="-2" title="Shrink selected characters">A&minus;</button>
      <button type="button" class="vp-tool-btn" data-rich-step="3" title="Grow selected characters">A+</button>
      ${COLOR_KEYS.map(ck =>
        `<button type="button" class="vp-swatch-btn" data-rich-color="${ck}" aria-label="${COLORS[ck].label}" style="background:${COLORS[ck].swatch};width:18px!important;height:18px!important;min-height:18px!important;"></button>`
      ).join("")}
      <input type="color" class="vp-color-input" data-rich-hex="1" value="#ef4444" title="Custom RGB Character Color" />
      <select class="vp-rich-select" data-rich-bg="1" aria-label="Text Box Background Style" title="Text Box Card Style">
        <option value="glass">Glass Box</option>
        <option value="clear">Transparent</option>
        <option value="sticky">Sticky Note</option>
        <option value="callout">Dashed Callout</option>
      </select>
      <button type="button" class="vp-tool-btn" data-rich-close="1" title="Done formatting">✕</button>
    `;
    document.body.appendChild(richBarEl);

    // Multi-Object Selection Action Bar (.vp-sel-obj-bar)
    selObjBarEl = document.createElement("div");
    selObjBarEl.className = "vp-sel-obj-bar";
    selObjBarEl.hidden = true;
    selObjBarEl.innerHTML = `
      <span class="vp-item-pill" data-role="sel-count">0 selected</span>
      ${COLOR_KEYS.map(ck =>
        `<button type="button" class="vp-swatch-btn" data-selobj-color="${ck}" aria-label="Recolor ${COLORS[ck].label}" style="background:${COLORS[ck].swatch};width:18px!important;height:18px!important;min-height:18px!important;"></button>`
      ).join("")}
      <select class="vp-rich-select" data-selobj-font="1" aria-label="Batch Font for selected Text Boxes" title="Change Font on selected Text Boxes">
        <option value="">Font…</option>
        ${FONT_KEYS.map(fk => `<option value="${fk}">${FONTS[fk].label}</option>`).join("")}
      </select>
      <button type="button" class="vp-tool-btn" data-selobj-scale="0.85" title="Decrease stroke/font size">&minus;</button>
      <button type="button" class="vp-tool-btn" data-selobj-scale="1.18" title="Increase stroke/font size">+</button>
      <button type="button" class="vp-tool-btn" data-selobj-act="dup" title="Duplicate (Ctrl+D)">⧉ Dup</button>
      <button type="button" class="vp-tool-btn" data-selobj-act="cut" title="Cut (Ctrl+X)">✂ Cut</button>
      <button type="button" class="vp-tool-btn" data-selobj-act="copy" title="Copy (Ctrl+C)">📋 Copy</button>
      <button type="button" class="vp-tool-btn" data-selobj-act="paste" title="Paste (Ctrl+V)">📥 Paste</button>
      <button type="button" class="vp-tool-btn" data-selobj-act="del" style="color:var(--vp-anno-danger)!important;" title="Delete (Del)">🗑 Delete</button>
    `;
    document.body.appendChild(selObjBarEl);

    // Floating Text-Selection Quick Popover
    selPopEl = document.createElement("div");
    selPopEl.className = "vp-anno-sel-pop";
    selPopEl.hidden = true;
    selPopEl.innerHTML = `
      ${COLOR_KEYS.filter(k => k !== "ink").map(ck =>
        `<button type="button" class="vp-swatch-btn" data-sel-hl="${ck}" aria-label="Highlight ${COLORS[ck].label}" title="Highlight ${COLORS[ck].label}" style="background:${COLORS[ck].swatch};"></button>`
      ).join("")}
      <button type="button" class="vp-tool-btn" data-sel-style="underline" title="Solid Underline"><u>U</u></button>
      <button type="button" class="vp-tool-btn" data-sel-style="wavy" title="Wavy Underline">〰</button>
      <button type="button" class="vp-tool-btn" data-sel-style="text-circle" title="Circle Text">◯</button>
      <button type="button" class="vp-tool-btn" data-sel-style="text-box" title="Box Text">▢</button>
      <button type="button" class="vp-tool-btn" data-sel-note="note" title="Highlight + Inline Note Card">+ 📝</button>
      <button type="button" class="vp-tool-btn" data-sel-note="question" title="Highlight + Question Card">+ ❓</button>
    `;
    document.body.appendChild(selPopEl);

    cardPopEl = document.createElement("div");
    cardPopEl.className = "vp-anno-card-pop";
    cardPopEl.hidden = true;
    document.body.appendChild(cardPopEl);

    // Side Notebook, Open Questions & Study Flashcards Drawer
    drawerEl = document.createElement("aside");
    drawerEl.className = "vp-anno-drawer";
    drawerEl.setAttribute("aria-label", "Page Annotations, Questions & Study Cards");
    drawerEl.hidden = true;
    drawerEl.innerHTML = `
      <div class="vp-drawer-header">
        <h2 class="vp-drawer-title">📓 Notes &amp; Study</h2>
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
        <button type="button" class="vp-drawer-tab" role="tab" data-tab="study" aria-selected="false">🃏 Study</button>
        <button type="button" class="vp-drawer-tab" role="tab" data-tab="hub" aria-selected="false">🌐 Hub</button>
      </div>
      <div class="vp-drawer-toolbar">
        <button type="button" class="vp-cloud-btn" data-drawer-add-note="1">+ Note</button>
        <button type="button" class="vp-cloud-btn" data-drawer-add-q="1">+ Question</button>
        <button type="button" class="vp-cloud-btn" data-drawer-collapse-all="1">Collapse/Expand</button>
        <button type="button" class="vp-cloud-btn" data-drawer-copy-md="1">📋 Copy MD</button>
      </div>
      <div class="vp-drawer-list"></div>
    `;
    document.body.appendChild(drawerEl);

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

  function getActiveEditorEl() {
    if (!state.activeTextBoxId || !objectsLayer) return null;
    return objectsLayer.querySelector(`[data-anno-id="${state.activeTextBoxId}"] .vp-textbox-editor`);
  }

  function syncActiveEditorModel() {
    if (!state.activeTextBoxId) return;
    const editor = getActiveEditorEl();
    const it = state.items.find(x => x.id === state.activeTextBoxId);
    if (!editor || !it) return;
    it.html = sanitizeRichHtml(editor.innerHTML);
    it.note = plainTextFromHtml(it.html);
    it.updatedAt = new Date().toISOString();
    state.updatedAt = it.updatedAt;
    scheduleLocalSave();
  }

  function bindUiEvents() {
    launcherEl.querySelector('[data-action="toggle-studio"]').addEventListener("click", () => toggleStudio());
    launcherEl.querySelector('[data-action="toggle-visible"]').addEventListener("click", () => setVisibility(!state.visible));
    launcherEl.querySelector('[data-action="toggle-drawer"]').addEventListener("click", () => {
      state.drawerOpen = !state.drawerOpen;
      drawerEl.hidden = !state.drawerOpen;
      if (state.drawerOpen) renderDrawerList();
      updateToolbarStates();
    });

    studioEl.querySelectorAll("[data-tool]").forEach(btn => {
      btn.addEventListener("click", () => setTool(btn.dataset.tool));
    });
    studioEl.querySelectorAll("[data-color]").forEach(btn => {
      btn.addEventListener("click", () => {
        state.color = btn.dataset.color;
        updateToolbarStates();
      });
    });

    const sizeSlider = studioEl.querySelector(".vp-size-slider");
    sizeSlider.addEventListener("input", () => {
      const bucket = getActiveSizeBucket(state.tool);
      state.sizes[bucket] = Number(sizeSlider.value);
      saveSizes();
      updateToolbarStates();
    });

    studioEl.querySelector('[data-action="toggle-autoshape"]').addEventListener("click", () => {
      state.penAutoShape = !state.penAutoShape;
      writeBool(LS_PEN_AUTOSHAPE_KEY, state.penAutoShape);
      updateToolbarStates();
      showToast(state.penAutoShape ? "✨ Diagram Auto-Shape ON" : "Diagram Auto-Shape OFF (hold pen 380ms to snap)");
    });
    studioEl.querySelector('[data-action="toggle-markersnap"]').addEventListener("click", () => {
      state.markerSnapText = !state.markerSnapText;
      writeBool(LS_MARKER_SNAP_KEY, state.markerSnapText);
      updateToolbarStates();
      showToast(state.markerSnapText ? "🧲 Marker Auto-Detect Text ON" : "Marker Freehand Ink Mode");
    });
    studioEl.querySelectorAll("[data-eraser-mode]").forEach(b => {
      b.addEventListener("click", () => {
        state.eraserMode = b.dataset.eraserMode;
        writeStr(LS_ERASER_MODE_KEY, state.eraserMode);
        updateToolbarStates();
        showToast(state.eraserMode === "area" ? "✂ Area Eraser (splits strokes cleanly)" : "⌫ Whole-Stroke Eraser");
      });
    });

    studioEl.querySelector('[data-action="toggle-autopen"]').addEventListener("click", () => {
      state.stylusAutoPen = !state.stylusAutoPen;
      writeBool(LS_AUTOPEN_KEY, state.stylusAutoPen);
      updateToolbarStates();
      showToast(state.stylusAutoPen ? "🖊 Smart Stylus Auto-Pen ON" : "Smart Stylus Auto-Pen OFF");
    });
    studioEl.querySelector('[data-action="toggle-collapse-notes"]').addEventListener("click", () => toggleAllNotesCollapsed());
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
      studioEl.style.left = `${clampNum(e.clientX - dragOffset.dx, 8, window.innerWidth - studioEl.offsetWidth - 8, 8)}px`;
      studioEl.style.top = `${clampNum(e.clientY - dragOffset.dy, 54, window.innerHeight - studioEl.offsetHeight - 8, 54)}px`;
      studioEl.style.bottom = "auto";
      studioEl.style.transform = "none";
    });
    grip.addEventListener("pointerup", () => { dragOffset = null; });

    // Rich-Text Character Formatting Bar Events
    richBarEl.addEventListener("pointerdown", e => {
      // Keep selection alive when clicking buttons, while allowing <select> and <input type="color"> native popups
      if (e.target.tagName !== "SELECT" && e.target.tagName !== "INPUT") {
        e.preventDefault();
      }
    });
    richBarEl.querySelectorAll("[data-rich-cmd]").forEach(btn => {
      btn.addEventListener("click", () => {
        const ed = getActiveEditorEl();
        if (!ed) return;
        restoreRichSelection(ed);
        document.execCommand(btn.dataset.richCmd, false, null);
        saveCurrentRichSelection(ed);
        syncActiveEditorModel();
      });
    });
    richBarEl.querySelector("[data-rich-font]").addEventListener("change", e => {
      const ed = getActiveEditorEl();
      if (!ed) return;
      const fk = e.target.value;
      const stack = (FONTS[fk] || FONTS.sans).stack;
      const r = restoreRichSelection(ed);
      if (r && !r.collapsed) {
        applyCharLevelStyle(ed, "font-family", stack);
      } else {
        const it = state.items.find(x => x.id === state.activeTextBoxId);
        if (it) { it.defaultFont = fk; ed.style.fontFamily = stack; }
        applyCharLevelStyle(ed, "font-family", stack);
      }
      syncActiveEditorModel();
    });
    richBarEl.querySelector("[data-rich-size]").addEventListener("change", e => {
      const ed = getActiveEditorEl();
      if (!ed) return;
      applyCharLevelStyle(ed, "font-size", `${Number(e.target.value)}px`);
      syncActiveEditorModel();
    });
    richBarEl.querySelectorAll("[data-rich-step]").forEach(btn => {
      btn.addEventListener("click", () => {
        const ed = getActiveEditorEl();
        if (!ed) return;
        const nextPx = stepCharLevelFontSize(ed, Number(btn.dataset.richStep));
        const selEl = richBarEl.querySelector("[data-rich-size]");
        if (selEl) selEl.value = String(nextPx);
        syncActiveEditorModel();
      });
    });
    richBarEl.querySelectorAll("[data-rich-color]").forEach(btn => {
      btn.addEventListener("click", () => {
        const ed = getActiveEditorEl();
        if (!ed) return;
        applyCharLevelStyle(ed, "color", strokeColorFor(btn.dataset.richColor));
        syncActiveEditorModel();
      });
    });
    richBarEl.querySelector("[data-rich-hex]").addEventListener("input", e => {
      const ed = getActiveEditorEl();
      if (!ed) return;
      applyCharLevelStyle(ed, "color", e.target.value);
      syncActiveEditorModel();
    });
    richBarEl.querySelector("[data-rich-bg]").addEventListener("change", e => {
      const it = state.items.find(x => x.id === state.activeTextBoxId);
      if (!it) return;
      it.bgStyle = e.target.value === "clear" ? "clear" : e.target.value;
      scheduleRender();
      scheduleLocalSave();
    });
    richBarEl.querySelector("[data-rich-close]").addEventListener("click", () => {
      state.activeTextBoxId = null;
      richBarEl.hidden = true;
      scheduleRender();
    });

    // Multi-Object Selection Action Bar Events
    selObjBarEl.querySelectorAll("[data-selobj-color]").forEach(btn => {
      btn.addEventListener("click", () => {
        if (!state.selectedIds.size) return;
        pushUndo();
        const ck = btn.dataset.selobjColor;
        state.items.forEach(it => {
          if (!state.selectedIds.has(it.id)) return;
          it.color = ck;
          if (it.kind === "textbox") {
            it.html = `<span style="color: ${strokeColorFor(ck)}">${sanitizeRichHtml(it.html || "")}</span>`;
          }
          it.updatedAt = new Date().toISOString();
        });
        scheduleRender();
        scheduleLocalSave();
      });
    });
    selObjBarEl.querySelector("[data-selobj-font]").addEventListener("change", e => {
      const fk = e.target.value;
      if (!fk || !state.selectedIds.size) return;
      pushUndo();
      state.items.forEach(it => {
        if (state.selectedIds.has(it.id) && it.kind === "textbox") {
          it.defaultFont = fk;
          it.html = `<span style="font-family: ${escapeHtml((FONTS[fk] || FONTS.sans).stack)}">${sanitizeRichHtml(it.html || "")}</span>`;
          it.updatedAt = new Date().toISOString();
        }
      });
      e.target.value = "";
      scheduleRender();
      scheduleLocalSave();
    });
    selObjBarEl.querySelectorAll("[data-selobj-scale]").forEach(btn => {
      btn.addEventListener("click", () => {
        if (!state.selectedIds.size) return;
        pushUndo();
        const factor = Number(btn.dataset.selobjScale);
        state.items.forEach(it => {
          if (!state.selectedIds.has(it.id)) return;
          if (it.kind === "ink" || it.kind === "marker" || it.kind === "shape") {
            it.strokeWidth = clampNum(Math.round(itemStrokeWidth(it) * factor * 10) / 10, 1, 72, 3.5);
          } else if (it.kind === "textbox") {
            it.widthPx = clampNum(Math.round((it.widthPx || 240) * factor), 110, 720, 240);
          }
          it.updatedAt = new Date().toISOString();
        });
        scheduleRender();
        scheduleLocalSave();
      });
    });
    selObjBarEl.querySelectorAll("[data-selobj-act]").forEach(btn => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.selobjAct;
        if (act === "dup") duplicateSelected();
        else if (act === "cut") copySelectedToClipboard(true);
        else if (act === "copy") copySelectedToClipboard(false);
        else if (act === "paste") pasteFromClipboard(22);
        else if (act === "del") deleteSelected();
      });
    });

    // Floating Text Selection Quick Bar
    selPopEl.addEventListener("pointerdown", e => e.preventDefault());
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
      btn.addEventListener("click", () => {
        if (!pendingSelectionRange) return;
        const isQ = btn.dataset.selNote === "question";
        const c = state.color === "ink" ? "gold" : state.color;
        const created = createTextAnnotationFromRange(pendingSelectionRange, "highlight", {
          color: c,
          kind: isQ ? "question" : "text",
          hasNoteCard: true,
          expanded: true
        });
        window.getSelection().removeAllRanges();
        selPopEl.hidden = true;
        if (created) {
          setTimeout(() => {
            const ta = objectsLayer && objectsLayer.querySelector(`[data-anno-id="${created.id}"] .vp-note-textarea`);
            if (ta) ta.focus({ preventScroll: true });
          }, 25);
        }
      });
    });

    // Drawer Events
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
    drawerEl.querySelector("[data-drawer-collapse-all]").addEventListener("click", () => toggleAllNotesCollapsed());
    drawerEl.querySelector("[data-drawer-add-note]").addEventListener("click", () => {
      const picked = pickAnchorAtPoint(window.innerWidth * 0.5, Math.min(220, window.innerHeight * 0.3));
      pushUndo();
      const now = new Date().toISOString();
      const item = {
        id: uid(), kind: "pin", pinType: "note", isQuestion: false, resolved: false, expanded: true,
        color: state.color, note: "", createdAt: now, updatedAt: now,
        anchor: { anchorType: "element", selector: picked.selector }, rx: 0.72, ry: 0.12
      };
      state.items.push(item);
      state.updatedAt = now;
      renderAll();
      scheduleLocalSave();
      const ta = objectsLayer && objectsLayer.querySelector(`[data-anno-id="${item.id}"] .vp-note-textarea`);
      if (ta) ta.focus({ preventScroll: true });
    });
    drawerEl.querySelector("[data-drawer-add-q]").addEventListener("click", () => {
      const picked = pickAnchorAtPoint(window.innerWidth * 0.5, Math.min(240, window.innerHeight * 0.35));
      pushUndo();
      const now = new Date().toISOString();
      const item = {
        id: uid(), kind: "pin", pinType: "question", isQuestion: true, resolved: false, expanded: true,
        color: "gold", note: "", createdAt: now, updatedAt: now,
        anchor: { anchorType: "element", selector: picked.selector }, rx: 0.72, ry: 0.22
      };
      state.items.push(item);
      state.updatedAt = now;
      renderAll();
      scheduleLocalSave();
      const ta = objectsLayer && objectsLayer.querySelector(`[data-anno-id="${item.id}"] .vp-note-textarea`);
      if (ta) ta.focus({ preventScroll: true });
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

    // Live Canvas Pointer Events
    liveCanvas.addEventListener("pointerdown", e => startDrawingPointerSession(e, null));
    liveCanvas.addEventListener("pointermove", moveDrawingPointerSession);
    liveCanvas.addEventListener("pointerup", endDrawingPointerSession);
    liveCanvas.addEventListener("pointercancel", endDrawingPointerSession);
    liveCanvas.addEventListener("pointerleave", () => { if (brushCursorEl && !activeSession) brushCursorEl.hidden = true; });
    liveCanvas.addEventListener("click", e => e.stopPropagation());

    // Smart PenTablet Auto-Ink in Read Mode
    window.addEventListener(
      "pointerdown",
      e => {
        if (e.pointerType !== "pen" || !state.stylusAutoPen) return;
        if (DRAW_TOOLS.has(state.tool) && state.studioOpen) return;
        if (isIgnoredAnnotatorNode(e.target)) return;
        const interactiveTarget = e.target && e.target.closest
          ? e.target.closest("button, a, input, select, textarea, summary, label, [contenteditable]")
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

    document.addEventListener("pointerup", e => {
      if (activeSession || isIgnoredAnnotatorNode(e.target)) return;
      setTimeout(handleSelectionCheck, 15);
    });

    document.addEventListener("click", e => {
      if (activeSession || performance.now() - lastPopoverOpenTs < 250) return;
      if (isIgnoredAnnotatorNode(e.target)) return;
      if (state.activeTextBoxId) {
        state.activeTextBoxId = null;
        if (richBarEl) richBarEl.hidden = true;
        scheduleRender();
      }
      const sel = window.getSelection();
      if (sel && !sel.isCollapsed) return;
      closePopovers();

      // Clicking any existing text highlight opens its inspector card!
      if (state.visible && (!state.studioOpen || ["select", "highlight", "underline", "wavy"].includes(state.tool))) {
        const hit = hitTestAnnotationAtViewport(e.clientX, e.clientY, 0);
        if (hit && hit.anchor && hit.anchor.anchorType === "text") {
          openInspectorCard(hit.id, e.clientX, e.clientY, false);
        }
      }
    });

    // Pro Single-Key & Clipboard Shortcuts
    window.addEventListener("keydown", e => {
      const tag = e.target && e.target.tagName;
      const editingText = tag === "INPUT" || tag === "TEXTAREA" || (e.target && e.target.isContentEditable);
      if (e.altKey && (e.key === "a" || e.key === "A")) {
        e.preventDefault();
        toggleStudio();
        return;
      }
      if (editingText) {
        if (e.key === "Escape") {
          e.target.blur();
          state.activeTextBoxId = null;
          if (richBarEl) richBarEl.hidden = true;
          scheduleRender();
        }
        return;
      }

      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && (e.key === "z" || e.key === "Z")) {
        if (state.studioOpen && state.undoStack.length) { e.preventDefault(); undo(); }
        return;
      }
      if ((e.ctrlKey || e.metaKey) && (e.key === "y" || e.key === "Y" || (e.shiftKey && (e.key === "z" || e.key === "Z")))) {
        if (state.studioOpen && state.redoStack.length) { e.preventDefault(); redo(); }
        return;
      }

      // Multi-Selection Clipboard & Delete Shortcuts
      if (state.selectedIds.size) {
        if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); deleteSelected(); return; }
        if ((e.ctrlKey || e.metaKey) && (e.key === "d" || e.key === "D")) { e.preventDefault(); duplicateSelected(); return; }
        if ((e.ctrlKey || e.metaKey) && (e.key === "c" || e.key === "C")) { e.preventDefault(); copySelectedToClipboard(false); return; }
        if ((e.ctrlKey || e.metaKey) && (e.key === "x" || e.key === "X")) { e.preventDefault(); copySelectedToClipboard(true); return; }
      }
      if (state.studioOpen && (e.ctrlKey || e.metaKey) && (e.key === "v" || e.key === "V")) {
        e.preventDefault();
        pasteFromClipboard(22);
        return;
      }

      // Brush / Eraser Size [ and ] keys + Tool Hotkeys when Studio Open
      if (state.studioOpen && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === "[" || e.key === "]") {
          const bucket = getActiveSizeBucket(state.tool);
          const cfg = SIZE_RANGES[bucket] || SIZE_RANGES.pen;
          const dir = e.key === "]" ? 1 : -1;
          state.sizes[bucket] = clampNum(state.sizes[bucket] + dir * cfg.step * 2, cfg.min, cfg.max, cfg.def);
          saveSizes();
          updateToolbarStates();
          return;
        }
        const keyMap = {
          r: "select", v: "marquee", g: "lasso", h: "highlight",
          p: "pen", m: "marker", t: "textbox", c: "circle",
          b: "box", a: "arrow", n: "note", q: "question",
          e: "eraser", l: "laser"
        };
        const mapped = keyMap[e.key.toLowerCase()];
        if (mapped) { setTool(mapped); return; }
      }

      if (e.key === "Escape") {
        closePopovers();
        state.selectedIds.clear();
        scheduleRender();
        if (modalEl && !modalEl.hidden) modalEl.hidden = true;
      }
    });

    window.addEventListener("resize", () => { resizeLiveCanvas(); scheduleRender(); });
    window.addEventListener("scroll", () => {
      if (state.selectedIds.size) syncSelectionUi();
      if (state.activeTextBoxId) {
        const boxEl = objectsLayer && objectsLayer.querySelector(`[data-anno-id="${state.activeTextBoxId}"]`);
        if (boxEl) positionRichToolbarFor(boxEl);
      }
    }, { passive: true });
    window.addEventListener("lg:themechange", () => scheduleRender());
    document.addEventListener("toggle", () => scheduleRender(), true);

    if ("ResizeObserver" in window) {
      const ro = new ResizeObserver(() => scheduleRender());
      ro.observe(document.body);
    }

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

  async function boot() {
    injectUi();
    setTool(state.studioOpen ? state.tool : "select");

    const localDoc = await readLocalDoc();
    if (localDoc) {
      state.items = localDoc.items || [];
      state.deletedIds = new Set(localDoc.deletedIds || []);
      state.updatedAt = localDoc.updatedAt || null;
      resolveAllTextRanges();
      renderAll();
    }
    loadFromCloud({ manual: false });
  }

  window.__VP_ANNOTATOR__ = {
    version: "2.0",
    getSlug: () => pageSlug,
    getState: () => ({
      slug: pageSlug,
      count: state.items.length,
      selectedCount: state.selectedIds.size,
      visible: state.visible,
      studioOpen: state.studioOpen,
      tool: state.tool,
      color: state.color,
      sizes: { ...state.sizes },
      eraserMode: state.eraserMode,
      markerSnapText: state.markerSnapText,
      penAutoShape: state.penAutoShape,
      allNotesCollapsed: state.allNotesCollapsed,
      syncState: state.syncState,
      items: state.items.slice()
    }),
    setTool,
    setColor: c => { if (COLORS[c]) { state.color = c; updateToolbarStates(); } },
    setSize: (bucket, px) => {
      if (SIZE_RANGES[bucket]) {
        state.sizes[bucket] = clampNum(px, SIZE_RANGES[bucket].min, SIZE_RANGES[bucket].max, SIZE_RANGES[bucket].def);
        saveSizes();
        updateToolbarStates();
      }
    },
    setEraserMode: m => { if (m === "stroke" || m === "area") { state.eraserMode = m; updateToolbarStates(); } },
    setMarkerSnapText: v => { state.markerSnapText = Boolean(v); updateToolbarStates(); },
    setPenAutoShape: v => { state.penAutoShape = Boolean(v); updateToolbarStates(); },
    toggleAllNotesCollapsed,
    toggleStudio,
    setVisibility,
    copySelectedToClipboard,
    pasteFromClipboard,
    duplicateSelected,
    deleteSelected,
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
