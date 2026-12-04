"""Acquire and extract a bounded public paper corpus. Keep paper copies local."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pymupdf
import pymupdf4llm
from bs4 import BeautifulSoup
from markdownify import markdownify


HERE = Path(__file__).resolve().parent
ARXIV = "https://arxiv.org"
CAPTION = re.compile(r"((?:Figure|Fig\.|Table)\s+(?:[A-Z][.\-]?)?\d+(?:\.\d+)?)(?=\s*[.:|]|\s*$)", re.I)
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cell_text(cell):
    return " ".join("".join(p.itertext()).split()) if not hasattr(cell, "get_text") else " ".join(cell.get_text(" ", strip=True).split())


def md_table(rows):
    width = max(map(len, rows))
    escaped = [(row + [""] * (width - len(row))) for row in rows]
    return "\n".join("| " + " | ".join(item.replace("|", r"\|").replace("\n", " ") for item in row) + " |"
                     for row in [escaped[0], ["---"] * width, *escaped[1:]])


def word_dump(source, root):
    out = root / "word"
    out.mkdir(exist_ok=True)
    with ZipFile(source) as archive:
        body = ET.fromstring(archive.read("word/document.xml")).find(f"{W}body")
        if body is None:
            raise ValueError("Missing Word document body")
        sections, tables, media = [], [], []
        for block in body:
            if block.tag == f"{W}p":
                text = "".join(node.text or "" for node in block.iter(f"{W}t")).strip()
                if text:
                    style = block.find(f"{W}pPr/{W}pStyle")
                    token = style.get(f"{W}val", "") if style is not None else ""
                    match = re.fullmatch(r"Heading(\d)", token)
                    prefix = "#" * (int(match[1]) + 1) + " " if match else "# " if token == "Title" else "- " if token == "ListBullet" else ""
                    sections.append(prefix + text)
            elif block.tag == f"{W}tbl":
                rows = [[" ".join("".join(n.text or "" for n in p.iter(f"{W}t")) for p in c.iter(f"{W}p")).strip()
                         for c in row.findall(f"{W}tc")] for row in block.findall(f"{W}tr")]
                path = out / f"table-{len(tables) + 1:02d}.csv"
                with path.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows(rows)
                tables.append(path.name)
                sections.append(md_table(rows))
        for name in archive.namelist():
            if name.startswith("word/media/") and not name.endswith("/"):
                asset = out / Path(name).name
                asset.write_bytes(archive.read(name))
                media.append(asset.name)
    dest = out / "report.md"
    dest.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return {"sha256": sha(source), "markdown": str(dest), "table_files": tables, "media_files": media,
            "source_links": len(set(re.findall(r'https://[^\s)>]+', "\n".join(sections))))}


def fetch(url, path, limit=48_000_000):
    if path.is_file() and path.stat().st_size:
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    result = subprocess.run(
        ["curl.exe", "--proto", "=https", "--proto-redir", "=https", "--fail", "--silent", "--show-error", "--location",
         "--max-time", "90" if limit > 12_000_000 else "24", "--max-filesize", str(limit), "--output", str(temp), url],
        check=False, capture_output=True, text=True,
    )
    if result.returncode:
        temp.unlink(missing_ok=True)
        raise ValueError(f"{url}: {result.stderr.strip()}")
    temp.replace(path)


def table_rows(tab):
    return [[cell_text(c) for c in row.find_all(["th", "td"], recursive=False)] for row in tab.find_all("tr")]


def extract_paper(paper, root):
    key, paper_id = paper["key"], paper["id"]
    if not re.fullmatch(r"\d{4}\.\d{5}", paper_id) or not re.fullmatch(r"[a-z0-9-]+", key):
        raise ValueError(f"Invalid corpus entry: {paper}")
    dst = root / "papers" / key
    dst.mkdir(parents=True, exist_ok=True)
    result = {**paper, "local": str(dst), "issues": [], "figures": [], "tables": []}
    abstract = dst / "abstract.html"
    try:
        fetch(f"{ARXIV}/abs/{paper_id}", abstract, 1_000_000)
        abs_html = BeautifulSoup(abstract.read_bytes(), "html.parser")
        versioned = [int(m) for link in abs_html.find_all("a", href=True)
                     for m in re.findall(r"/(?:abs|html|pdf)/" + re.escape(paper_id) + r"v(\d+)(?:$|[#?])", link["href"])]
        if not versioned:
            raise ValueError("No versioned arXiv link in the abstract")
        version = paper_id + "v" + str(max(versioned))
        result["version"] = version
        title = abs_html.find("meta", attrs={"name": "citation_title"})
        result["title"] = title["content"] if title else paper["key"]
        result["author"] = [tag.get("content", "") for tag in abs_html.find_all("meta", attrs={"name": "citation_author"})]
        terms = abs_html.find("a", title="Rights to this article")
        result["license"] = terms.get("href", "") if terms else "not found"
    except ValueError as exc:
        result["issues"].append(str(exc))
        result["status"] = "abstract unavailable"
        return result

    result["pdf_url"] = f"{ARXIV}/pdf/{version}"
    result["html_url"] = f"{ARXIV}/html/{version}"
    pdf_path, web_path = dst / "paper.pdf", dst / "paper.html"
    try:
        fetch(result["pdf_url"], pdf_path)
        if pdf_path.read_bytes()[:5] != b"%PDF-":
            raise ValueError("Unexpected PDF signature")
    except ValueError as exc:
        result["issues"].append(str(exc))
        result["status"] = "PDF unavailable"
        return result
    result["pdf_sha256"] = sha(pdf_path)
    result["status"] = "extracted"
    with pymupdf.open(pdf_path) as pdf:
        result["page_count"] = len(pdf)
        result["page_bytes"] = pdf_path.stat().st_size
        try:
            if not (dst / "paper-pdf.md").is_file():
                md = pymupdf4llm.to_markdown(pdf, show_progress=False, ignore_images=True)
                (dst / "paper-pdf.md").write_text(md, encoding="utf-8")
        except (RuntimeError, ValueError) as exc:
            result["issues"].append(f"Layout conversion: {exc}")

        page_hits = {}
        for page in pdf:
            text = page.get_text()
            matches = list(re.finditer(r"(?im)^[ \t]*((?:Figure|Fig\.|Table)\s+(?:[A-Z][.\-]?)?\d+(?:\.\d+)?)[ \t]*[.:|][ \t]*(\S[^\r\n]*)", text))
            for match in matches:
                label = re.sub(r"^fig\.", "figure", match[1], flags=re.I).lower()
                page_hits.setdefault(label, (page.number + 1, match[0].strip()))
            if matches and not (dst / f"page-{page.number + 1:03d}.png").is_file():
                pix = page.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False)
                pix.save(dst / f"page-{page.number + 1:03d}.png")

        try:
            fetch(result["html_url"], web_path, 12_000_000)
            soup = BeautifulSoup(web_path.read_bytes(), "html.parser")
            article = soup.select_one("article.ltx_document") or soup.select_one(".ltx_document")
            if article is None or not article.select_one(".ltx_section"):
                raise ValueError("arXiv HTML has no LaTeXML article sections")
            for script in article.select("script,style,iframe,object"):
                script.decompose()
            figures = article.select("figure.ltx_figure, figure.ltx_table, figure.ltx_float")
            for fig in figures:
                cap = fig.find("figcaption", recursive=False)
                if cap is None:
                    continue
                tag = cap.select_one(".ltx_tag")
                match = CAPTION.search(cell_text(tag or cap))
                if match is None:
                    continue
                label = re.sub(r"\s+", " ", match[1]).lower().replace("fig.", "figure")
                identity = re.sub(r"[^a-z0-9-]+", "-", label).strip("-")
                cells = fig.select("table")
                record = {"label": label, "anchor": fig.get("id"), "page": page_hits.get(label, (None,))[0]}
                if label.startswith("table"):
                    record["subtables"] = len(cells)
                    for i, table in enumerate(cells):
                        # Retain spans, numbers and formatting; the CSV companion flattens spans.
                        (dst / f"{identity}-{i + 1}.html.txt").write_text(str(table), encoding="utf-8")
                        with (dst / f"{identity}-{i + 1}.csv").open("w", newline="", encoding="utf-8") as stream:
                            csv.writer(stream).writerows(table_rows(table))
                    result["tables"].append(record)
                else:
                    record["images"] = len(fig.select("img.ltx_graphics, svg"))
                    result["figures"].append(record)
            for math in article.select("math"):
                alt = math.get("alttext")
                if alt:
                    math.replace_with(f"`${alt}$`")
            md = markdownify(str(article), heading_style="ATX")
            (dst / "paper-html.md").write_text(md, encoding="utf-8")
            result["html_status"] = "LaTeXML parsed"
        except ValueError as exc:
            result["html_status"] = "unavailable; use PDF"
            result["issues"].append(str(exc))

        for label, (num, _) in page_hits.items():
            group = result["tables"] if label.startswith("table") else result["figures"]
            if not any(row["label"] == label for row in group):
                group.append({"label": label, "anchor": None, "page": num})
        for record in result["figures"] + result["tables"]:
            if record["page"]:
                record["visual_page"] = f"page-{record['page']:03d}.png"
            else:
                record["visual_page"] = None
        result["text_sha256"] = sha(dst / "paper-pdf.md") if (dst / "paper-pdf.md").exists() else None
        # Caption links are useful even if a table did not have usable machine-readable cells.
        (dst / "caption-locations.md").write_text("\n".join(
            [f"# {result['title']}", "", "Machine-located captions, not an accuracy or reuse certification.", ""]
            + [f"- {label.title()}, p. {num}: {caption}" for label, (num, caption) in page_hits.items()]
        ) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--word", type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    args.archive.mkdir(parents=True, exist_ok=True)
    papers = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))["papers"]
    if args.only:
        papers = [p for p in papers if p["key"] in args.only]
        if len(papers) != len(set(args.only)):
            parser.error("Unknown paper in --only")
    checkpoint = HERE / "inventory.json"
    inventory = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {"papers": {}}
    if args.word:
        inventory["word"] = word_dump(args.word, args.archive)
        save_json(checkpoint, inventory)
        print(f"Word: {len(inventory['word']['table_files'])} tables; {len(inventory['word']['media_files'])} embedded images", flush=True)
    if not papers:
        parser.error("No papers selected")
    with ProcessPoolExecutor(max_workers=3) as pool:
        for n, result in enumerate(pool.map(partial(extract_paper, root=args.archive), papers), 1):
            inventory["papers"][result["key"]] = result
            save_json(checkpoint, inventory)
            print(f"[{n}/{len(papers)}] {result['key']}: {result['status']}, "
                  f"{len(result['figures'])} figure and {len(result['tables'])} table records; "
                  f"{len(result['issues'])} extraction issues", flush=True)
    if any(row["status"] != "extracted" or not row["text_sha256"] for row in inventory["papers"].values()):
        raise SystemExit("At least one paper or PDF-to-Markdown conversion is unresolved; see inventory.json.")


if __name__ == "__main__":
    main()
