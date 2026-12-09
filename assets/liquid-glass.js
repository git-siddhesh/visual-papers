/* ==========================================================================
   Visual Papers — Liquid Glass Engine
   Top-Left Back Pill, Top-Right Theme Switcher (Dark | Light | Minimal),
   Ambient Aurora + Bubbles, Silky Spring-Damped Smooth Scroll,
   Scroll-Reveal & Bottom-Right Motion Scale Dock
   ========================================================================== */
(() => {
  "use strict";

  if (window.__LG_INIT__) return;
  window.__LG_INIT__ = true;

  const MOTION_STORAGE_KEY = "vp_motion_scale";
  const THEME_STORAGE_KEY = "vp_theme_mode";

  const VALID_SCALES = [0, 1, 1.5, 2];
  const MOTION_PRESETS = [
    { scale: 0, label: "Off", title: "Disable ambient motion and smooth scroll" },
    { scale: 1, label: "1\u00d7", title: "Normal animation scale (1x)" },
    { scale: 1.5, label: "1.5\u00d7", title: "Smooth animation scale (1.5x)" },
    { scale: 2, label: "2\u00d7", title: "Liquid slow-motion animation scale (2x)" }
  ];

  const VALID_MODES = ["dark", "light", "minimal"];
  const THEME_PRESETS = [
    { mode: "dark", label: "Dark", title: "Cosmic obsidian dark theme" },
    { mode: "light", label: "Light", title: "Warm ivory frosted-glass theme" },
    { mode: "minimal", label: "Minimal", title: "Minimalistic layout with smooth animations" }
  ];

  const rootEl = document.documentElement;
  const prefersReducedQuery =
    window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  const prefersReduced = () => Boolean(prefersReducedQuery && prefersReducedQuery.matches);

  // Detect whether this script is running on the root landing page or a subpage
  const scriptEl =
    document.currentScript ||
    document.querySelector('script[src*="liquid-glass.js"]');
  const scriptSrc = scriptEl ? scriptEl.getAttribute("src") || "" : "";
  const isRootPage =
    scriptSrc.startsWith("./assets/") ||
    scriptSrc.startsWith("assets/") ||
    Boolean(document.querySelector('link[href="./feed.xml"]'));
  rootEl.dataset.lgRoot = isRootPage ? "true" : "false";

  const assetsPrefix = scriptSrc
    ? scriptSrc.replace(/liquid-glass\.js(?:\?.*)?$/, "")
    : isRootPage
    ? "./assets/"
    : "../assets/";

  function ensureAnnotatorStylesheet() {
    if (!document.head) return;
    if (document.querySelector('link[href*="annotator.css"]')) return;
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = assetsPrefix + "annotator.css";
    document.head.appendChild(link);
  }
  ensureAnnotatorStylesheet();

  function ensureAnnotatorRuntime() {
    if (window.__VP_ANNOTATOR__ || document.querySelector('script[src*="annotator.js"]')) return;
    ensureAnnotatorStylesheet();
    const s = document.createElement("script");
    s.src = assetsPrefix + "annotator.js";
    s.defer = true;
    (document.body || document.head || rootEl).appendChild(s);
  }

  let naturalTheme = "light";
  let currentMode = "light";
  let currentScale = 1.5;
  let lastNonZeroScale = 1.5;
  let syncingExternal = false;
  let dockButtons = [];
  let themeButtons = [];

  /* ------------------------------------------------------------------------
     1. Natural Page Luminance Detection (runs before any mode override)
     ------------------------------------------------------------------------ */
  function parseRgb(colorStr) {
    if (!colorStr) return null;
    const m = colorStr.match(
      /rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)(?:[\s,/]+([\d.]+))?\s*\)/i
    );
    if (!m) return null;
    return {
      r: Number(m[1]),
      g: Number(m[2]),
      b: Number(m[3]),
      a: m[4] === undefined ? 1 : Number(m[4])
    };
  }

  function detectNaturalTheme() {
    const presetNatural = rootEl.dataset.lgNaturalTheme;
    if (presetNatural === "dark" || presetNatural === "light") {
      naturalTheme = presetNatural;
    } else {
      const bodyStyle = window.getComputedStyle(document.body);
      const htmlStyle = window.getComputedStyle(rootEl);
      let bg = parseRgb(bodyStyle.backgroundColor);
      if (!bg || bg.a < 0.05) {
        bg = parseRgb(htmlStyle.backgroundColor);
      }

      let isDark = false;
      if (bg && bg.a >= 0.05) {
        const luminance = (0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b) / 255;
        isDark = luminance < 0.45;
      } else {
        const fg = parseRgb(bodyStyle.color);
        if (fg) {
          const fgLum = (0.2126 * fg.r + 0.7152 * fg.g + 0.0722 * fg.b) / 255;
          isDark = fgLum > 0.55;
        } else {
          const metaScheme = document.querySelector('meta[name="color-scheme"]');
          isDark = Boolean(metaScheme && /^\s*dark\b/i.test(metaScheme.content || ""));
        }
      }

      naturalTheme = isDark ? "dark" : "light";
      rootEl.dataset.lgNaturalTheme = naturalTheme;
    }

    if (document.querySelector(".aurora-stage")) {
      rootEl.dataset.lgHasAurora = "true";
    }
    return naturalTheme;
  }

  /* ------------------------------------------------------------------------
     2. Theme Mode Persistence & Application (Dark | Light | Minimal)
     ------------------------------------------------------------------------ */
  function readSavedThemeMode() {
    try {
      const raw = window.localStorage.getItem(THEME_STORAGE_KEY);
      if (raw && VALID_MODES.includes(raw)) {
        return raw;
      }
    } catch (_) {
      // Ignore storage errors (private mode / file:// restrictions)
    }
    return naturalTheme;
  }

  function saveThemeMode(mode) {
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, mode);
    } catch (_) {
      // Ignore storage errors
    }
  }

  function applyThemeMode(mode, opts = {}) {
    const { persist = true, dispatch = true } = opts;
    const next = VALID_MODES.includes(mode) ? mode : naturalTheme;
    currentMode = next;

    rootEl.setAttribute("data-lg-mode", next);
    rootEl.setAttribute("data-theme", next);
    rootEl.setAttribute("data-lg-theme", next === "dark" ? "dark" : "light");

    themeButtons.forEach(btn => {
      const isActive = btn.dataset.lgMode === next;
      btn.setAttribute("aria-pressed", String(isActive));
    });

    if (persist) saveThemeMode(next);

    if (dispatch) {
      window.dispatchEvent(
        new CustomEvent("lg:themechange", {
          detail: {
            mode: next,
            theme: next === "dark" ? "dark" : "light",
            naturalTheme
          }
        })
      );
    }
  }

  /* ------------------------------------------------------------------------
     3. Inject Ambient Liquid-Glass Backdrop (3 Aurora Blobs + 10 Bubbles)
     ------------------------------------------------------------------------ */
  function injectBackdrop() {
    if (document.querySelector(".lg-backdrop")) return;

    const backdrop = document.createElement("div");
    backdrop.className = "lg-backdrop";
    backdrop.setAttribute("aria-hidden", "true");

    for (let i = 1; i <= 3; i++) {
      const blob = document.createElement("div");
      blob.className = `lg-blob lg-blob-${i}`;
      backdrop.appendChild(blob);
    }

    // 10 translucent glass soap-bubbles with staggered distribution & buoyancy
    const bubbleSpecs = [
      { left: "6%",  size: 56, dur: 25, delay: -4,  sway: 26,  op: 0.54 },
      { left: "15%", size: 30, dur: 19, delay: -13, sway: -18, op: 0.48 },
      { left: "24%", size: 74, dur: 31, delay: -9,  sway: 30,  op: 0.44 },
      { left: "36%", size: 38, dur: 22, delay: -17, sway: -22, op: 0.50 },
      { left: "48%", size: 26, dur: 18, delay: -6,  sway: 16,  op: 0.46 },
      { left: "59%", size: 64, dur: 29, delay: -21, sway: -28, op: 0.45 },
      { left: "69%", size: 42, dur: 23, delay: -2,  sway: 24,  op: 0.52 },
      { left: "78%", size: 86, dur: 34, delay: -15, sway: -32, op: 0.40 },
      { left: "87%", size: 34, dur: 21, delay: -11, sway: 20,  op: 0.52 },
      { left: "93%", size: 50, dur: 26, delay: -19, sway: -24, op: 0.48 }
    ];

    bubbleSpecs.forEach(spec => {
      const b = document.createElement("span");
      b.className = "lg-bubble";
      b.style.setProperty("--lg-left", spec.left);
      b.style.setProperty("--lg-size", `${spec.size}px`);
      b.style.setProperty("--lg-dur", `${spec.dur}s`);
      b.style.setProperty("--lg-delay", `${spec.delay}s`);
      b.style.setProperty("--lg-sway", `${spec.sway}px`);
      b.style.setProperty("--lg-opacity", String(spec.op));
      backdrop.appendChild(b);
    });

    document.body.prepend(backdrop);
  }

  /* ------------------------------------------------------------------------
     4. Top-Left Back Pill (.lg-back-btn) & Top-Right Theme Pill (.lg-theme-pill)
     ------------------------------------------------------------------------ */
  function injectTopControls() {
    if (!document.querySelector(".lg-mobile-bar")) {
      const bar = document.createElement("div");
      bar.className = "lg-mobile-bar";
      bar.setAttribute("aria-hidden", "true");
      document.body.appendChild(bar);
    }

    if (!document.querySelector(".lg-back-btn")) {
      const back = document.createElement("a");
      back.className = "lg-back-btn";

      if (isRootPage) {
        back.href = "https://git-siddhesh.github.io/";
        back.innerHTML =
          '<span class="lg-back-arrow" aria-hidden="true">&larr;</span>' +
          '<span class="lg-back-label">Portfolio</span>';
        back.title = "Return to Siddhesh Dosi's Portfolio";
        back.setAttribute("aria-label", "Back to Portfolio");
      } else {
        back.href = window.location.protocol === "file:" ? "../index.html" : "../";
        back.innerHTML =
          '<span class="lg-back-arrow" aria-hidden="true">&larr;</span>' +
          '<span class="lg-back-label">Visual Papers</span>';
        back.title = "Return to Visual Papers library";
        back.setAttribute("aria-label", "Back to Visual Papers");
      }

      document.body.appendChild(back);
    }

    if (!document.querySelector(".lg-theme-pill")) {
      const pill = document.createElement("div");
      pill.className = "lg-theme-pill";
      pill.setAttribute("role", "group");
      pill.setAttribute("aria-label", "Theme mode");

      themeButtons = THEME_PRESETS.map(preset => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "lg-theme-btn";
        btn.dataset.lgMode = preset.mode;
        btn.textContent = preset.label;
        btn.title = preset.title;
        btn.setAttribute("aria-pressed", "false");
        btn.addEventListener("click", () => {
          applyThemeMode(preset.mode, { persist: true, dispatch: true });
        });
        pill.appendChild(btn);
        return btn;
      });

      document.body.appendChild(pill);
    }
  }

  /* ------------------------------------------------------------------------
     5. Sync with Existing Page Pause / Motion Controls
     ------------------------------------------------------------------------ */
  function getExternalPauseControl() {
    return (
      document.getElementById("global-pause-btn") ||
      document.getElementById("motion-toggle") ||
      document.getElementById("pause-motion") ||
      document.getElementById("motion") ||
      document.getElementById("map-motion")
    );
  }

  function isExternalPaused(extBtn) {
    if (typeof window.GLOBAL_PAUSED === "boolean") {
      return window.GLOBAL_PAUSED;
    }
    // visual-design-atlas uses body[data-motion="on"|"off"] with inverted aria-pressed
    if (document.body && document.body.dataset.motion !== undefined) {
      return document.body.dataset.motion === "off";
    }
    if (rootEl.hasAttribute("data-static")) return true;
    if (rootEl.dataset.paused === "true") return true;
    if (
      document.body.classList.contains("motion-paused") ||
      document.body.classList.contains("motion-off") ||
      document.body.classList.contains("paused")
    ) {
      return true;
    }
    if (extBtn) {
      return extBtn.getAttribute("aria-pressed") === "true";
    }
    return false;
  }

  function syncExternalControl(shouldPause) {
    const extBtn = getExternalPauseControl();
    if (!extBtn || extBtn.disabled) return;
    const currentlyPaused = isExternalPaused(extBtn);
    if (currentlyPaused === shouldPause) return;

    syncingExternal = true;
    try {
      extBtn.click();
    } finally {
      window.setTimeout(() => {
        syncingExternal = false;
      }, 0);
    }
  }

  function bindExternalControlListener() {
    const extBtn = getExternalPauseControl();
    if (!extBtn) return;

    extBtn.addEventListener("click", () => {
      if (syncingExternal) return;
      // Let the page's own click handler update attributes/state first
      window.setTimeout(() => {
        const pausedNow = isExternalPaused(extBtn);
        if (pausedNow && currentScale !== 0) {
          applyScale(0, { persist: true, syncExternal: false });
        } else if (!pausedNow && currentScale === 0) {
          applyScale(lastNonZeroScale || 1.5, { persist: true, syncExternal: false });
        }
      }, 0);
    });
  }

  /* ------------------------------------------------------------------------
     6. Motion Scale Persistence & State Application
     ------------------------------------------------------------------------ */
  function normalizeScale(rawVal) {
    const parsed = Number(rawVal);
    if (parsed === 2.2) return 2;
    return VALID_SCALES.includes(parsed) ? parsed : null;
  }

  function readSavedScale() {
    try {
      const raw = window.localStorage.getItem(MOTION_STORAGE_KEY);
      if (raw !== null) {
        const normalized = normalizeScale(raw);
        if (normalized !== null) return normalized;
      }
    } catch (_) {
      // Ignore storage access errors (private mode / file:// restrictions)
    }
    return prefersReduced() ? 0 : 1.5;
  }

  function saveScale(scale) {
    try {
      window.localStorage.setItem(MOTION_STORAGE_KEY, String(scale));
    } catch (_) {
      // Ignore storage access errors
    }
  }

  function revealAllImmediately() {
    document.querySelectorAll(".lg-reveal").forEach(el => {
      el.classList.add("lg-reveal-in");
    });
  }

  function applyScale(scale, opts = {}) {
    const { persist = true, syncExternal = true } = opts;
    const normalized = normalizeScale(scale);
    const next = normalized !== null ? normalized : 1.5;
    currentScale = next;
    if (next > 0) lastNonZeroScale = next;

    rootEl.style.setProperty("--lg-scale", String(next));
    rootEl.dataset.lgMotion = next === 0 ? "off" : String(next);

    dockButtons.forEach(btn => {
      const val = Number(btn.dataset.lgScale);
      btn.setAttribute("aria-pressed", String(val === next));
    });

    if (next === 0) {
      cancelSmoothScroll();
      revealAllImmediately();
    }

    if (persist) saveScale(next);
    if (syncExternal) syncExternalControl(next === 0);
  }

  /* ------------------------------------------------------------------------
     7. Bottom-Right Floating Liquid-Glass Motion Dock (.lg-dock)
        Purely Motion Scale (Back lives cleanly at top-left .lg-back-btn)
     ------------------------------------------------------------------------ */
  function injectDock() {
    if (document.querySelector(".lg-dock")) return;

    const dock = document.createElement("aside");
    dock.className = "lg-dock";
    dock.setAttribute("aria-label", "Motion scale control");

    const seg = document.createElement("div");
    seg.className = "lg-seg";
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", "Motion scale");

    const lbl = document.createElement("span");
    lbl.className = "lg-seg-label";
    lbl.textContent = "Motion:";
    seg.appendChild(lbl);

    dockButtons = MOTION_PRESETS.map(preset => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lg-seg-btn";
      btn.dataset.lgScale = String(preset.scale);
      btn.textContent = preset.label;
      btn.title = preset.title;
      btn.setAttribute("aria-pressed", "false");
      btn.addEventListener("click", () => {
        applyScale(preset.scale, { persist: true, syncExternal: true });
      });
      seg.appendChild(btn);
      return btn;
    });

    dock.appendChild(seg);
    document.body.appendChild(dock);
  }

  /* ------------------------------------------------------------------------
     8. Apple / Android-Style Silky Spring-Damped Smooth Wheel Scrolling
     ------------------------------------------------------------------------ */
  let smoothTargetY = 0;
  let smoothCurrentY = 0;
  let smoothRafId = null;
  let smoothLastTs = 0;
  let lastWrittenY = 0;

  function maxScrollY() {
    return Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
  }

  function cancelSmoothScroll() {
    if (smoothRafId !== null) {
      window.cancelAnimationFrame(smoothRafId);
      smoothRafId = null;
    }
    smoothLastTs = 0;
    smoothCurrentY = window.scrollY;
    smoothTargetY = window.scrollY;
    lastWrittenY = window.scrollY;
  }

  function shouldBypassSmoothScroll(target, deltaY) {
    let el = target && target.nodeType === 1 ? target : target && target.parentElement;
    while (el && el !== document.body && el !== rootEl) {
      const tag = el.tagName;
      if (tag === "TEXTAREA" || tag === "SELECT") return true;

      if (
        el.getAttribute("role") === "dialog" ||
        el.classList.contains("modal")
      ) {
        return true;
      }

      const canScrollVert = el.scrollHeight > el.clientHeight + 2;
      if (canScrollVert) {
        const cls = el.classList;
        const isKnownInner =
          tag === "PRE" ||
          tag === "CODE" ||
          cls.contains("table-wrap") ||
          cls.contains("svg-wrap") ||
          cls.contains("scroll") ||
          cls.contains("process-scroll") ||
          cls.contains("equation-scroll") ||
          cls.contains("restore-table-wrap") ||
          cls.contains("diagram-container") ||
          cls.contains("story-screen") ||
          cls.contains("story-wrap") ||
          cls.contains("screen") ||
          cls.contains("full-head-values") ||
          cls.contains("prefix-table");

        const oy = isKnownInner ? "auto" : window.getComputedStyle(el).overflowY;
        if (oy === "auto" || oy === "scroll" || oy === "overlay") {
          const atTop = el.scrollTop <= 1;
          const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 1;
          if ((deltaY > 0 && !atBottom) || (deltaY < 0 && !atTop)) {
            return true;
          }
        }
      }

      el = el.parentElement;
    }
    return false;
  }

  function stepSmoothScroll(ts) {
    if (currentScale <= 0) {
      cancelSmoothScroll();
      return;
    }

    // If user or script scrolled externally (scrollbar drag, scrollIntoView, etc.), yield immediately
    if (Math.abs(window.scrollY - lastWrittenY) > 6) {
      cancelSmoothScroll();
      return;
    }

    const dt = smoothLastTs ? Math.min(48, Math.max(4, ts - smoothLastTs)) : 16.667;
    smoothLastTs = ts;

    // Exponential spring damping scaled by --lg-scale (1.5x & 2x feel heavier and glass-smooth)
    const baseLerp = Math.min(0.28, 0.085 / (currentScale * 0.65));
    const alpha = 1 - Math.pow(1 - baseLerp, dt / 16.667);

    // Re-clamp target in case dynamic content (e.g. <details>) changed document height
    const maxY = maxScrollY();
    if (smoothTargetY > maxY) smoothTargetY = maxY;

    const diff = smoothTargetY - smoothCurrentY;
    if (Math.abs(diff) < 0.45) {
      smoothCurrentY = smoothTargetY;
      lastWrittenY = smoothCurrentY;
      window.scrollTo({ top: smoothCurrentY, left: window.scrollX, behavior: "instant" });
      smoothRafId = null;
      smoothLastTs = 0;
      return;
    }

    smoothCurrentY += diff * alpha;
    lastWrittenY = smoothCurrentY;
    window.scrollTo({ top: smoothCurrentY, left: window.scrollX, behavior: "instant" });
    smoothRafId = window.requestAnimationFrame(stepSmoothScroll);
  }

  function initSmoothScroll() {
    window.addEventListener(
      "wheel",
      e => {
        if (currentScale <= 0) return;
        if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.shiftKey) return;
        if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
        if (e.deltaY === 0) return;
        // Let precision trackpads keep native OS inertia (avoid double-inertia lag)
        if (e.deltaMode === 0 && Math.abs(e.deltaY) < 40) return;
        if (shouldBypassSmoothScroll(e.target, e.deltaY)) return;

        let dy = e.deltaY;
        if (e.deltaMode === 1) dy *= 32;
        else if (e.deltaMode === 2) dy *= window.innerHeight * 0.85;

        const maxY = maxScrollY();
        if (maxY <= 0) return;

        e.preventDefault();

        if (smoothRafId === null) {
          smoothCurrentY = window.scrollY;
          smoothTargetY = window.scrollY;
          lastWrittenY = window.scrollY;
        }

        smoothTargetY = Math.max(0, Math.min(maxY, smoothTargetY + dy));

        if (smoothRafId === null) {
          smoothLastTs = 0;
          smoothRafId = window.requestAnimationFrame(stepSmoothScroll);
        }
      },
      { passive: false }
    );

    // Immediately cancel momentum on touch, pointer/scrollbar drag, keyboard scroll, or hash jumps
    window.addEventListener("touchstart", cancelSmoothScroll, { passive: true });
    window.addEventListener("pointerdown", cancelSmoothScroll, { passive: true });
    window.addEventListener("hashchange", cancelSmoothScroll, { passive: true });
    window.addEventListener("keydown", e => {
      if (
        e.key === "ArrowDown" ||
        e.key === "ArrowUp" ||
        e.key === "PageDown" ||
        e.key === "PageUp" ||
        e.key === "Home" ||
        e.key === "End" ||
        e.key === " "
      ) {
        cancelSmoothScroll();
      }
    });
    document.addEventListener(
      "click",
      e => {
        const a = e.target && e.target.closest ? e.target.closest('a[href^="#"]') : null;
        if (a) cancelSmoothScroll();
      },
      { passive: true }
    );
  }

  /* ------------------------------------------------------------------------
     9. Below-the-Fold Spring Scroll-Reveal & Subtle Hero Buoyancy
     ------------------------------------------------------------------------ */
  function initRevealsAndFloat() {
    // Subtle floating buoyancy on hero badges/eyebrow pills
    const floatSelectors = [
      ".hero .eyebrow",
      ".hero .kicker",
      ".article-header .eyebrow",
      ".hero .badge",
      ".hero-plate .badge",
      ".hero-diagram .tag"
    ];
    document.querySelectorAll(floatSelectors.join(",")).forEach(el => {
      el.classList.add("lg-float");
    });

    if (!("IntersectionObserver" in window)) return;

    const candidateSelectors = isRootPage
      ? [".principles .p-card:not(.reveal)"]
      : [
          ".lab",
          ".panel",
          ".callout",
          ".story-lab",
          ".story-figure",
          ".official",
          ".official-figure",
          ".official-panel",
          ".reference-chapter",
          ".reference-tier",
          ".example",
          ".decision",
          ".stat-card",
          ".glossary-card",
          ".summary-card",
          ".eq-box",
          ".chapter > h2",
          ".story-step > h2"
        ];

    const foldThreshold = window.innerHeight * 0.92;
    const candidates = Array.from(document.querySelectorAll(candidateSelectors.join(",")));
    const toObserve = [];

    candidates.forEach(el => {
      if (el.classList.contains("reveal") || el.classList.contains("lg-reveal")) return;
      if (
        el.closest(
          ".hero, header, .masthead, .topbar, .mast, .nav, .lg-dock, .lg-back-btn, .lg-theme-pill"
        )
      ) {
        return;
      }
      if (el.closest("details:not([open])")) return;
      if (el.parentElement && el.parentElement.closest(".lg-reveal")) return;

      const rect = el.getBoundingClientRect();
      // Never hide anything visible above or near the initial fold
      if (rect.height === 0 || rect.top <= foldThreshold) return;

      el.classList.add("lg-reveal");
      toObserve.push(el);
    });

    if (!toObserve.length) return;

    if (currentScale === 0 || prefersReduced()) {
      revealAllImmediately();
      return;
    }

    const observer = new IntersectionObserver(
      entries => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            entry.target.classList.add("lg-reveal-in");
            observer.unobserve(entry.target);
          }
        });
      },
      { rootMargin: "0px 0px -6% 0px", threshold: 0.04 }
    );

    toObserve.forEach(el => observer.observe(el));
  }

  /* ------------------------------------------------------------------------
     10. Cross-Tab Storage Sync & Public Helper API
     ------------------------------------------------------------------------ */
  function bindStorageSync() {
    window.addEventListener("storage", e => {
      if (e.key === THEME_STORAGE_KEY && e.newValue && VALID_MODES.includes(e.newValue)) {
        applyThemeMode(e.newValue, { persist: false, dispatch: true });
      } else if (e.key === MOTION_STORAGE_KEY && e.newValue !== null) {
        const normalized = normalizeScale(e.newValue);
        if (normalized !== null) {
          applyScale(normalized, { persist: false, syncExternal: true });
        }
      }
    });
  }

  function getPalette() {
    const isDark = currentMode === "dark";
    return isDark
      ? {
          isDark: true,
          mode: currentMode,
          canvasBg: "#0d1324",
          cardBg: "#131c33",
          wellBg: "#0b1020",
          trackBg: "#1e293b",
          border: "#334155",
          cardBorder: "#293548",
          grid: "rgba(148, 163, 184, 0.14)",
          zero: "rgba(148, 163, 184, 0.42)",
          text: "#eef2ff",
          textBody: "#cbd5e1",
          textDim: "#94a3b8",
          resultant: "#f8fafc",
          cyan: "#38bdf8",
          gar: "#fb923c",
          garFill: "#f97316",
          gold: "#fbbf24",
          goldFill: "#f59e0b",
          coral: "#fb7185",
          emerald: "#34d399",
          violet: "#a78bfa",
          teal: "#2dd4bf",
          pink: "#e879f9",
          sky: "#60a5fa",
          slate: "#94a3b8"
        }
      : {
          isDark: false,
          mode: currentMode,
          canvasBg: "#fcfbf8",
          cardBg: "#ffffff",
          wellBg: "#f4f1ea",
          trackBg: "#e7e5de",
          border: "#cbd5e1",
          cardBorder: "#d6d3c9",
          grid: "rgba(15, 23, 42, 0.08)",
          zero: "rgba(15, 23, 42, 0.34)",
          text: "#18202c",
          textBody: "#2b3545",
          textDim: "#475569",
          resultant: "#0f172a",
          cyan: "#0369a1",
          gar: "#c2410c",
          garFill: "#ea580c",
          gold: "#a14a08",
          goldFill: "#d97706",
          coral: "#be123c",
          emerald: "#047857",
          violet: "#4f46e5",
          teal: "#0f766e",
          pink: "#a21caf",
          sky: "#1d4ed8",
          slate: "#64748b"
        };
  }

  window.__LG__ = {
    getMode: () => currentMode,
    getNaturalTheme: () => naturalTheme,
    getPalette,
    setMode: mode => applyThemeMode(mode, { persist: true, dispatch: true }),
    getScale: () => currentScale,
    setScale: scale => applyScale(scale, { persist: true, syncExternal: true })
  };

  /* ------------------------------------------------------------------------
     11. Boot Sequence
     ------------------------------------------------------------------------ */
  function boot() {
    detectNaturalTheme();
    injectBackdrop();
    injectTopControls();
    injectDock();

    const initialMode = readSavedThemeMode();
    applyThemeMode(initialMode, { persist: false, dispatch: true });

    const initialScale = readSavedScale();
    // Apply initial scale; sync external pause button only if user explicitly saved 0
    const hasExplicitSavedOff = (() => {
      try {
        return window.localStorage.getItem(MOTION_STORAGE_KEY) === "0";
      } catch (_) {
        return false;
      }
    })();

    applyScale(initialScale, { persist: false, syncExternal: hasExplicitSavedOff });
    bindExternalControlListener();
    bindStorageSync();
    initSmoothScroll();
    ensureAnnotatorRuntime();

    // Defer reveal scanning one frame so layout/fonts/dynamic scripts settle
    window.requestAnimationFrame(() => {
      initRevealsAndFloat();
    });

    if (prefersReducedQuery && prefersReducedQuery.addEventListener) {
      prefersReducedQuery.addEventListener("change", e => {
        if (e.matches) {
          applyScale(0, { persist: false, syncExternal: true });
        }
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    boot();
  }
})();
