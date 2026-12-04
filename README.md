# Visual Papers — Interactive ML & Systems Explainers

Live open-reading library: **https://git-siddhesh.github.io/visual-papers/**

## Published Interactive Explainers

| Explainer | Topic | Live URL |
|---|---|---|
| **Routing in Gradient Space** (`arXiv:2609.36724v2`) | MoE & Gradient-Aligned Routing | [Open Tutorial](https://git-siddhesh.github.io/visual-papers/routing-in-gradient-space/) |
| **H-Net, One Byte at a Time** | Dynamic Chunking & Byte-Level Modeling | [Open Tutorial](https://git-siddhesh.github.io/visual-papers/hnet/) |
| **Serving Systems \| Concept Learning** | LLM Serving, KV-Cache & Prefix Caching | [Open Tutorial](https://git-siddhesh.github.io/visual-papers/serving-systems/) |
| **Diffusion, from Noise to Tokens** | Continuous & Discrete Language Diffusion | [Open Tutorial](https://git-siddhesh.github.io/visual-papers/diffusion-models/) |
| **Decision Models — A Hands-On Field Guide** | Offline RL & Decision Transformers | [Open Tutorial](https://git-siddhesh.github.io/visual-papers/decision-models/) |
| **Beyond Miniatures \| Visual Explanation Atlas** | Interactive Visual Craft & Motion | [Open Tutorial](https://git-siddhesh.github.io/visual-papers/visual-design-atlas/) |
| **Research Papers Vault & Venn Atlas** *(Password-gated)* | 127 Curated Papers, Overlapping Venn & Fuzzy Search | [Open Vault](https://git-siddhesh.github.io/visual-papers/papers/) |
| **Research Capture & Ideas Hub** *(Planned Roadmap)* | Future Clipper, arXiv Indexer & Ideas Blueprint | [View Roadmap](https://git-siddhesh.github.io/visual-papers/inbox/) |

## Adding a Future Explainer (HTML/JS or In-Browser Python WASM)

1. Drop your folder into `<slug>/index.html` (pure HTML/Canvas/SVG or exported `marimo export html-wasm` / `quarto-live` Pyodide HTML).
2. Add one entry to `PAPERS` in `index.html`, `feed.xml`, and `sitemap.xml`.
3. Review `git status` carefully (never blindly run `git add .`!), then stage explicit files: `git add <slug>/ index.html feed.xml sitemap.xml && git commit -m "Add <slug>" && git push` — GitHub Pages publishes live automatically in ~30 seconds.

---
*Personal open-reading project by Siddhesh Dosi covering public research papers and foundational CS/ML concepts. All views are my own.*
