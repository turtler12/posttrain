"""Fetch clean ML/AI arXiv papers (with HTML bodies) for the 75-min Abstract GRPO sprint.

Splits:
- train (150) + dev (30): 2024-2025 cs.LG / cs.CL / cs.AI papers
- test (50): strictly temporally held-out Nov-Dec 2026 papers (post-cutoff!)

Strips Abstract, Introduction, and Conclusion from the HTML body so downstream brief
synthesis uses ONLY Methods + Experiments + Results + Tables (no sentence copying!).
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "abstracts"

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def fetch_arxiv_metadata(query: str, max_results: int, start: int = 0) -> list[dict[str, Any]]:
    params = {
        "search_query": query,
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    resp = httpx.get(ARXIV_API, params=params, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", "", ATOM_NS).strip()
        m = re.search(r"(\d{4}\.\d{4,5})", raw_id)
        if not m:
            continue
        aid = m.group(1)
        title = normalize_ws(entry.findtext("atom:title", "", ATOM_NS))
        abstract = normalize_ws(entry.findtext("atom:summary", "", ATOM_NS))
        published = entry.findtext("atom:published", "", ATOM_NS).strip()
        authors = [normalize_ws(a.findtext("atom:name", "", ATOM_NS)) for a in entry.findall("atom:author", ATOM_NS)]
        wc = len(abstract.split())
        # Keep clean single-paragraph research abstracts in the 110-280 word sweet spot
        if not (110 <= wc <= 280):
            continue
        papers.append(
            {
                "id": aid,
                "url": f"https://arxiv.org/abs/{aid}",
                "html_url": f"https://arxiv.org/html/{aid}",
                "title": title,
                "published": published,
                "authors": authors[:6],
                "abstract": abstract,
                "abstract_words": wc,
            }
        )
    return papers


def extract_methods_experiments_from_html(html: str) -> str | None:
    """Parse arXiv LaTeXML HTML, stripping Abstract, Introduction, Related Work, and Conclusion."""
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("article") or soup.find("div", class_="ltx_page_content") or soup.body
    if not article:
        return None

    # Remove references, bibliography, footnotes, nav, scripts
    for tag in article.select("nav, script, style, .ltx_bibliography, .ltx_abstract, .ltx_authors, .ltx_dates"):
        tag.decompose()

    sections = article.find_all("section", class_=re.compile(r"ltx_section"))
    skip_titles = (
        "introduction",
        "related work",
        "background",
        "conclusion",
        "conclusions",
        "discussion and conclusion",
        "acknowledgment",
        "acknowledgements",
        "references",
        "broader impact",
        "ethics",
        "limitation",
    )

    kept_chunks: list[str] = []
    if sections:
        for sec in sections:
            h = sec.find(re.compile(r"^h[1-4]$"))
            htitle = normalize_ws(h.get_text(" ", strip=True)).lower() if h else ""
            # Strip leading section number like "1 introduction"
            htitle_clean = re.sub(r"^\d+(\.\d+)*\s*", "", htitle)
            if any(htitle_clean.startswith(st) for st in skip_titles):
                continue
            txt = normalize_ws(sec.get_text(" ", strip=True))
            if len(txt.split()) >= 80:
                kept_chunks.append(txt[:5000])
    else:
        txt = normalize_ws(article.get_text(" ", strip=True))
        if len(txt.split()) >= 600:
            # Skip first ~18% (intro) and last ~12% (conclusion)
            words = txt.split()
            lo = int(len(words) * 0.18)
            hi = int(len(words) * 0.88)
            kept_chunks.append(" ".join(words[lo:hi]))

    body = "\n\n".join(kept_chunks)
    if len(body.split()) < 350:
        return None
    return body[:16000]


async def fetch_html_body(client: httpx.AsyncClient, sem: asyncio.Semaphore, paper: dict[str, Any]) -> dict[str, Any] | None:
    async with sem:
        for url in [paper["html_url"], f"https://arxiv.org/html/{paper['id']}v1"]:
            try:
                r = await client.get(url, timeout=15.0, follow_redirects=True)
                if r.status_code == 200 and len(r.text) > 5000:
                    body = extract_methods_experiments_from_html(r.text)
                    if body:
                        return {**paper, "body_text": body, "body_words": len(body.split())}
            except Exception:
                pass
    return None


async def collect_pool(query: str, target_count: int, max_fetch: int) -> list[dict[str, Any]]:
    meta = fetch_arxiv_metadata(query, max_results=max_fetch)
    print(f"Query '{query[:60]}...' -> {len(meta)} candidate papers with 110-280w abstracts", flush=True)
    sem = asyncio.Semaphore(16)
    headers = {"User-Agent": "tinker-posttrain-research/1.0"}
    collected: list[dict[str, Any]] = []
    async with httpx.AsyncClient(headers=headers) as client:
        # Process in chunks of 40 so we stop as soon as we hit target_count
        for i in range(0, len(meta), 40):
            chunk = meta[i : i + 40]
            res = await asyncio.gather(*[fetch_html_body(client, sem, p) for p in chunk])
            for r in res:
                if r is not None:
                    collected.append(r)
            print(f"  progress: {len(collected)}/{target_count} HTML bodies parsed", flush=True)
            if len(collected) >= target_count:
                break
    return collected[:target_count]


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Strictly temporally held-out test set: Nov-Dec 2026 ML/AI papers
    test_query = "(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND submittedDate:[202611100000 TO 202612182359]"
    test_papers = await collect_pool(test_query, target_count=50, max_fetch=180)

    # 2. Train + Dev pool: 2024-2025 ML/AI papers (disjoint years from test!)
    train_dev_query = "(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND submittedDate:[202406010000 TO 202510312359]"
    train_dev_papers = await collect_pool(train_dev_query, target_count=180, max_fetch=420)

    # Deduplicate just in case
    test_ids = {p["id"] for p in test_papers}
    train_dev_papers = [p for p in train_dev_papers if p["id"] not in test_ids]

    dev_papers = train_dev_papers[:30]
    train_papers = train_dev_papers[30:180]

    for name, rows in [("train", train_papers), ("dev", dev_papers), ("test", test_papers)]:
        p = OUT_DIR / f"raw_{name}.jsonl"
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        avg_abs = sum(r["abstract_words"] for r in rows) / max(len(rows), 1)
        avg_body = sum(r["body_words"] for r in rows) / max(len(rows), 1)
        print(f"Saved {len(rows)} {name} papers -> {p} (avg abstract={avg_abs:.0f}w, avg body={avg_body:.0f}w)")


if __name__ == "__main__":
    asyncio.run(main())
