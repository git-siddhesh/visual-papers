"""Inventory figure panels and table rows; export reviewed DSpark crops."""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
import pymupdf

from collect import HERE, cell_text, fetch, save_json


DSPARK = {
    "figure 1": (5, 74, 358, "Architecture and decoding cycle"),
    "table 1": (11, 82, 295, "Accepted length by target, drafter and task"),
    "figure 2": (12, 83, 210, "Conditional acceptance by draft position"),
    "figure 3": (13, 83, 258, "Drafter depth ablation"),
    "figure 4": (13, 311, 435, "Draft length and round cost"),
    "figure 5": (15, 83, 239, "Static threshold sweep"),
    "figure 6": (15, 306, 445, "Prefix-survival reliability"),
    "figure 7": (18, 79, 265, "Per-user speed vs aggregate throughput"),
    "figure 8": (19, 221, 490, "Load and verification budgets"),
}

OTHER_CROPS = {
    "dit": ("figure 3", 3, [47, 60, 552, 284], "DiT architecture and conditioning variants", "William Peebles and Saining Xie",
            "See the left latent-patch pipeline, then compare adaptive layer normalization, cross-attention, and in-context conditioning. The outputs labelled noise and covariance are from this variant."),
    "mdlm": ("figure 1", 2, [104, 61, 511, 233], "MDLM: train over different masking rates", "Subham Sahoo et al.",
             "Read the left: different noise levels hide different subsets of the same clean tokens. The chart at bottom right is LM1B likelihood-bound evidence, not throughput or universal perplexity."),
    "block-diffusion": ("figure 1", 2, [99, 76, 520, 252], "Block diffusion: commit across blocks, denoise within", "Marianne Arriola et al.",
                        "Read the highlighted current block against the completed prefix above or to its left. The authors' high/low-quality labels summarize their scope; not a universal ranking."),
    "diffusiongemma": ("figure 2", 2, [63, 94, 532, 170], "DiffusionGemma: warm-start and two training stages", "DiffusionGemma Team",
                         "Start from the existing AR weights, bypass new pretraining, adapt with SFT, then run sampler distillation and RL. This is a training diagram, not the decoding loop."),
}

# Layout exceptions verified against the downloaded, versioned PDF pages.
PDF_FALLBACKS = {
    "flow-matching": {"figure 5": 8},
    "ldm": {"figure 3": 4, "table 1": 6, "table 2": 6},
    "dit": {"figure 9": 8},
    "dream": {"figure 1": 1, "figure 2": 4, "figure 3": 5},
}


def short_meaning(caption, label):
    query = caption.lower()
    for pattern, name in (
        ("architecture|pipeline|framework|algorithm|overview|graphical model", "Mechanism: trace inputs, transforms and outputs."),
        ("calibrat|reliability|ece", "Calibration: compare predicted probability with observed frequency; mind bin counts."),
        ("ablation|effect of|sensitivity|comparison of", "Ablation: identify the changed factor and the held-fixed setup."),
        ("speed|latency|throughput|step|nfes", "Cost/steps: check the timing unit, budget and hardware; do not infer quality."),
        ("loss|likelihood|perplexity|bits per", "Probabilistic fit: check the objective, bound and evaluation units."),
        ("fid|bleu|inception score|benchmark|results|performance", "Benchmark: compare within the stated dataset/model/protocol."),
        ("sample|images|example|generated", "Qualitative: demonstrates possible outputs, not expected performance."),
    ):
        if re.search(pattern, query):
            return name
    return "Table: inspect column units and protocol." if label.startswith("table") else "Figure: inspect the caption and surrounding text before making quantitative claims."


def asset(job):
    url, out = job
    try:
        limit = 48_000_000 if url.endswith(("/2011.13456v2/figures/celeba_interp.png", "/2212.09748v2/visual_scaling_new.png")) else 8_000_000
        fetch(url, out, limit)
        return {"name": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    except ValueError as exc:
        return {"name": out.name, "issue": str(exc)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    args = p.parse_args()
    inventory = json.loads((HERE / "inventory.json").read_text(encoding="utf-8"))
    records = {}
    tasks = {}
    notes = ["# Paper figure and table catalogue", "",
             "Automated inventory and caption-based reading prompts. Dedicated interpretive notes: [04-visual-evidence.md](./04-visual-evidence.md).",
             "Page links refer to the downloaded PDF revision. Visual PDF pages and raw panels/CSV files stay in the local archive; figure extraction does not grant redistribution rights.", ""]
    for key, source in inventory["papers"].items():
        dst = Path(source["local"])
        web = dst / "paper.html"
        soup = BeautifulSoup(web.read_bytes(), "html.parser") if web.exists() else None
        entries = []
        notes += [f"## {source.get('version',key)} · {source.get('title',key)}", "", source["focus"], ""]
        notes += ["| Item | Location | Capture | How to read it |", "|---|---|---|---|"]
        for item in sorted(source["figures"] + source["tables"], key=lambda item: (item["label"].split()[0], int(re.search(r"\d+",item["label"])[0]))):
            label = item["label"]
            page, anchor = item["page"], item["anchor"]
            if not page and label in PDF_FALLBACKS.get(key, {}):
                page = PDF_FALLBACKS[key][label]
                visual = f"page-{page:03d}.png"
                if not (dst / visual).exists():
                    with pymupdf.open(dst / "paper.pdf") as pdf:
                        pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False).save(dst / visual)
                item = {**item, "page": page, "visual_page": visual}
            tag = soup.find(id=anchor) if soup is not None and anchor else None
            caption_tag = tag.find("figcaption", recursive=False) if tag else None
            caption = cell_text(caption_tag) if caption_tag else label
            files = []
            if tag and label.startswith("figure"):
                stem = label.replace(" ", "-").replace(".", "-")
                for i, img in enumerate(tag.select("img.ltx_graphics[src]"), 1):
                    url = urljoin("https://arxiv.org/html/", img["src"])
                    parsed = urlsplit(url)
                    suffix = Path(parsed.path).suffix.lower()
                    if parsed.netloc == "arxiv.org" and suffix in {".png", ".jpeg", ".jpg", ".webp", ".svg"}:
                        out = dst / f"panel-{stem}-{i:02d}{suffix}"
                        tasks.setdefault(url, (url, out))
                        files.append(url)
            linked = f"{source['html_url']}#{anchor}" if anchor else source["pdf_url"] + (f"#page={page}" if page else "")
            capture = (f"PDF p. {page}" if page else "Linked source")
            if files:
                capture += f"; {len(files)} source panels requested"
            if item.get("subtables"):
                capture += f"; {item['subtables']} CSV export(s)"
            reading = short_meaning(caption, label)
            entries.append({**item, "url": linked, "analysis_kind": "caption-based", "reading": reading, "panel_urls": files})
            notes.append(f"| {label.title()} | [Source]({linked}) | {capture} | {reading} |")
        notes.append("")
        records[key] = entries

    with ThreadPoolExecutor(max_workers=6) as pool:
        fetched = dict(zip(tasks, pool.map(asset, tasks.values())))
    for entries in records.values():
        for entry in entries:
            entry["panels"] = [fetched[u] for u in entry.pop("panel_urls")]

    source = inventory["papers"]["dspark"]
    if "creativecommons.org/licenses/by/4.0/" not in source["license"]:
        raise ValueError("DSpark crop export needs CC BY 4.0 evidence.")
    crop_dir = HERE.parent / "assets"
    crop_dir.mkdir(exist_ok=True)
    official = []
    with pymupdf.open(Path(source["local"]) / "paper.pdf") as pdf:
        for label, (page, y0, y1, title) in DSPARK.items():
            page_obj = pdf[page - 1]
            clip = pymupdf.Rect(67, y0, page_obj.rect.width - 67, y1)
            asset_path = crop_dir / ("dspark-" + label.replace(" ", "-") + ".png")
            pix = page_obj.get_pixmap(matrix=pymupdf.Matrix(2.2, 2.2), clip=clip, alpha=False)
            pix.save(asset_path)
            official.append({"id": label, "title": title, "file": f"assets/{asset_path.name}",
                             "dimensions": [pix.width, pix.height], "pdf_page": page, "crop_pts": list(clip),
                             "sha256": hashlib.sha256(asset_path.read_bytes()).hexdigest(),
                             "source": f"{source['pdf_url']}#page={page}"})
    save_json(crop_dir / "provenance.json", {"credit": "Cheng et al., DSpark (2026)", "revision": source["version"],
                                           "license": "https://creativecommons.org/licenses/by/4.0/",
                                           "license_basis": f"https://arxiv.org/abs/{source['version']}",
                                           "modification": "PDF cropped to the numbered figure or table and rasterized; no data redrawn.",
                                           "items": official})
    foundation = []
    generation_crop = ("diffusiongemma", ("figure 4", 7, [80, 78, 519, 278],
        "DiffusionGemma: generate one canvas and extend the context", "DiffusionGemma Team",
        "Follow the numbered arrows: encode the prompt into causal KV, refine a mutable bidirectional canvas with self-conditioning, then encode and append the finalized canvas. The decoder and encoder share weights; there is no separate target verifier."))
    for key, (label, page, box, title, author, interpretation) in [*OTHER_CROPS.items(), generation_crop]:
        paper = inventory["papers"][key]
        if "creativecommons.org/licenses/by/4.0/" not in paper["license"]:
            raise ValueError(f"{key} crop needs a verified reuse basis.")
        output = crop_dir / f"{key}-{label.replace(' ', '-')}.png"
        with pymupdf.open(Path(paper["local"]) / "paper.pdf") as pdf:
            pix = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=pymupdf.Rect(box), alpha=False)
            pix.save(output)
        foundation.append({"id": key, "label": label, "credit": author, "title": title, "interpretation": interpretation,
                           "file": f"assets/{output.name}", "dimensions": [pix.width, pix.height], "pdf_page": page,
                           "crop_pts": box, "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                           "source": f"{paper['pdf_url']}#page={page}", "revision": paper["version"],
                           "license_basis": f"https://arxiv.org/abs/{paper['version']}"})
    save_json(crop_dir / "foundations-provenance.json", {
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "modification": "PDF cropped to the diagram and rasterized; no data redrawn.", "items": foundation,
    })
    counts = Counter(e["label"].split()[0] for rows in records.values() for e in rows)
    save_json(HERE / "media-inventory.json", {"records": records, "captions": dict(counts),
              "external_panels": {"success": sum("sha256" in x for x in fetched.values()), "failed": sum("issue" in x for x in fetched.values())},
              "csv_exports": sum(e.get("subtables", 0) for rows in records.values() for e in rows),
              "dspark_visuals": len(official), "foundation_visuals": len(foundation)})
    (HERE / "media-index.md").write_text("\n".join(notes), encoding="utf-8")
    print(f"Computed catalogue: {dict(counts)}, {len(fetched)} panel URLs; DSpark crops: {len(official)}.")


if __name__ == "__main__":
    main()
