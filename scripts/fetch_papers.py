#!/usr/bin/env python3
"""
Fetch and extract clean text/Markdown from direct academic PDFs and
Jacob Andreas's (Google Scholar: dnZ8udEAAAAJ, OpenAlex: A5070829652)
top 30 most-cited papers.

Outputs:
  - data/clean/papers/<slug>.md
  - data/clean/papers.jsonl
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
import requests

WORKSPACE_DIR = Path("/Users/conceptguest/.gemini/antigravity/scratch/tinker_posttrain")
OUT_DIR = WORKSPACE_DIR / "data" / "clean" / "papers"
JSONL_PATH = WORKSPACE_DIR / "data" / "clean" / "papers.jsonl"

OPENALEX_AUTHOR_ID = "A5070829652"  # Jacob Andreas (Google Scholar: dnZ8udEAAAAJ)
SCHOLAR_USER_ID = "dnZ8udEAAAAJ"
TOP_N_SCHOLAR = 30

DIRECT_PAPERS = [
    {
        "id": "arxiv_1905_04660",
        "arxiv_id": "1905.04660",
        "url": "https://arxiv.org/pdf/1905.04660",
        "source": "direct_pdf",
    },
    {
        "id": "arxiv_2010_04157",
        "arxiv_id": "2010.04157",
        "url": "https://arxiv.org/pdf/2010.04157",
        "source": "direct_pdf",
    },
    {
        "id": "neurips_2025_learning_linear_attention",
        "arxiv_id": None,
        "url": "https://proceedings.neurips.cc/paper_files/paper/2025/file/e033b7666615284bba1db00f4f029322-Paper-Conference.pdf",
        "source": "direct_pdf",
        "title": "Learning Linear Attention in Polynomial Time",
        "author": "Morris Yau, Ekin Akyürek, Jiayuan Mao, Joshua B. Tenenbaum, Stefanie Jegelka, Jacob Andreas",
        "year": 2025,
    },
]

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": "Mozilla/5.0 (compatible; AcademicCorpusBuilder/1.0; mailto:research@example.org)",
        "Accept": "application/pdf,application/json,text/html;q=0.9,*/*;q=0.8",
    }
)


def slugify(text: str, max_len: int = 72) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return text[:max_len].strip("_") or "paper"


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def reconstruct_openalex_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    if not inv_idx:
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inv_idx.items():
        for p in positions:
            pos_to_word[p] = word
    if not pos_to_word:
        return ""
    max_pos = max(pos_to_word)
    return " ".join(pos_to_word.get(i, "") for i in range(max_pos + 1)).strip()


def fetch_arxiv_metadata(arxiv_id: str) -> dict[str, Any]:
    url = f"http://export.arxiv.org/api/query?id_list={arxiv_id}"
    r = SESSION.get(url, timeout=20)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = root.find("a:entry", ns)
    if entry is None:
        return {}
    title = " ".join((entry.findtext("a:title", "", ns) or "").split())
    summary = " ".join((entry.findtext("a:summary", "", ns) or "").split())
    authors = [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)]
    published = entry.findtext("a:published", "", ns) or ""
    year = int(published[:4]) if published[:4].isdigit() else None
    return {
        "title": title,
        "author": ", ".join(a for a in authors if a),
        "year": year,
        "abstract": summary,
    }


def lookup_openalex_citations(title: str) -> int | None:
    try:
        r = SESSION.get(
            "https://api.openalex.org/works",
            params={"search": title, "per-page": 3},
            timeout=15,
        )
        if not r.ok:
            return None
        target = normalize_title(title)
        for w in r.json().get("results", []):
            wt = normalize_title(w.get("title") or "")
            if wt == target or target in wt or wt in target:
                return w.get("cited_by_count")
    except Exception:
        pass
    return None


def search_arxiv_pdf_by_title(title: str) -> str | None:
    try:
        q = f'ti:"{title}"'
        r = SESSION.get(
            "http://export.arxiv.org/api/query",
            params={"search_query": q, "max_results": 3},
            timeout=20,
        )
        if not r.ok:
            return None
        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        target = normalize_title(title)
        for entry in root.findall("a:entry", ns):
            et = normalize_title(" ".join((entry.findtext("a:title", "", ns) or "").split()))
            if et == target or target in et or et in target:
                aid_url = entry.findtext("a:id", "", ns) or ""
                m = re.search(r"arxiv\.org/abs/([^\s]+)", aid_url)
                if m:
                    return f"https://arxiv.org/pdf/{m.group(1)}.pdf"
    except Exception:
        pass
    return None


def extract_arxiv_id_from_url(url: str) -> str | None:
    if not url:
        return None
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", url)
    if m:
        return m.group(1)
    m2 = re.search(r"arxiv\.org/(?:abs|pdf)/([a-z\-]+/[0-9]{7}(?:v\d+)?)", url)
    if m2:
        return m2.group(1)
    return None


def collect_candidate_pdf_urls(work: dict[str, Any]) -> list[str]:
    arxiv_pdfs: list[str] = []
    other_pdfs: list[str] = []

    def add_url(u: str | None) -> None:
        if not u:
            return
        aid = extract_arxiv_id_from_url(u)
        if aid:
            pdf = f"https://arxiv.org/pdf/{aid}.pdf"
            if pdf not in arxiv_pdfs:
                arxiv_pdfs.append(pdf)
            return
        if "aclanthology.org/" in u:
            clean_u = u.rstrip("/")
            if not clean_u.endswith(".pdf"):
                clean_u = clean_u + ".pdf"
            if clean_u not in other_pdfs:
                other_pdfs.append(clean_u)
            return
        if u not in other_pdfs:
            other_pdfs.append(u)

    best_oa = work.get("best_oa_location") or {}
    add_url(best_oa.get("pdf_url"))
    add_url(best_oa.get("landing_page_url"))

    for loc in work.get("locations") or []:
        add_url(loc.get("pdf_url"))
        landing = loc.get("landing_page_url") or ""
        if "arxiv.org" in landing or "aclanthology.org" in landing:
            add_url(landing)

    oa = work.get("open_access") or {}
    if oa.get("oa_url"):
        add_url(oa.get("oa_url"))

    # Filter out non-PDF landing pages from other_pdfs if they clearly aren't PDFs,
    # keeping those that end in .pdf or contain /pdf/ or proceedings/openreview/pmlr
    filtered_other = [
        u
        for u in other_pdfs
        if u.lower().endswith(".pdf")
        or "/pdf" in u.lower()
        or "openreview.net/pdf" in u.lower()
        or "proceedings." in u.lower()
        or "aclanthology.org" in u.lower()
        or "nature.com" in u.lower()
    ]
    return arxiv_pdfs + filtered_other


def download_pdf(urls: list[str]) -> tuple[bytes | None, str | None]:
    for url in urls:
        try:
            r = SESSION.get(url, timeout=35, allow_redirects=True)
            if r.status_code == 200 and (
                r.content[:5] == b"%PDF-"
                or "application/pdf" in (r.headers.get("Content-Type") or "").lower()
            ):
                if r.content[:5] == b"%PDF-":
                    return r.content, r.url
        except Exception:
            continue
    return None, None


def clean_pdf_text(pdf_bytes: bytes) -> str:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    raw_pages: list[list[str]] = []

    for page in doc:
        txt = page.get_text("text")
        txt = txt.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n").replace("\x85", "\n")
        lines = [ln.rstrip() for ln in txt.split("\n")]
        raw_pages.append(lines)
    doc.close()

    # Identify repeated running headers/footers across pages
    n_pages = len(raw_pages)
    edge_counter: Counter[str] = Counter()
    if n_pages >= 3:
        for lines in raw_pages:
            non_empty = [ln.strip() for ln in lines if ln.strip()]
            if not non_empty:
                continue
            candidates = set(non_empty[:2] + non_empty[-2:])
            for c in candidates:
                norm = re.sub(r"\d+", "#", c).strip()
                if len(norm) <= 120:
                    edge_counter[norm] += 1

    repeated_edges = {
        norm
        for norm, cnt in edge_counter.items()
        if cnt >= max(3, int(0.3 * n_pages))
    }

    cleaned_pages: list[str] = []
    for lines in raw_pages:
        kept: list[str] = []
        non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
        edge_indices = set(non_empty_indices[:2] + non_empty_indices[-2:])
        for i, ln in enumerate(lines):
            s = ln.strip()
            if not s:
                kept.append("")
                continue
            # Strip standalone page numbers
            if re.fullmatch(r"\d{1,3}", s):
                continue
            # Strip arXiv vertical sidebar stamps
            if re.match(r"^arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*\[", s):
                continue
            # Strip repeated running headers/footers at page edges
            if i in edge_indices:
                norm = re.sub(r"\d+", "#", s).strip()
                if norm in repeated_edges:
                    continue
            kept.append(ln)
        cleaned_pages.append("\n".join(kept))

    text = "\n\n".join(cleaned_pages)

    # Fix common ligatures and control chars
    ligatures = {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00ad": "",
        "\u200b": "",
        "\x0c": "\n\n",
    }
    for k, v in ligatures.items():
        text = text.replace(k, v)

    # Remove non-printable control characters except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0e-\x1f\x7f]", "", text)

    # Fix hyphenated line-breaks (word-\ncontinuation -> wordcontinuation)
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Reflow hard-wrapped lines within paragraphs
    reflowed_blocks: list[str] = []
    for block in text.split("\n\n"):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        merged: list[str] = []
        for ln in lines:
            if not merged:
                merged.append(ln)
                continue
            prev = merged[-1]
            # Keep line break if this looks like a section header, bullet, or numbered item
            is_heading_or_list = bool(
                re.match(r"^(\d+(\.\d+)*\.?\s+[A-Z]|[-•*]\s+|Table\s+\d+|Figure\s+\d+|Algorithm\s+\d+)", ln)
            )
            prev_short_heading = len(prev) < 60 and not prev.endswith((".", ",", ";", ":", ")")) and prev[0].isupper()
            if is_heading_or_list or prev_short_heading:
                merged.append(ln)
            else:
                merged[-1] = prev + " " + ln
        reflowed_blocks.append("\n".join(merged))

    text = "\n\n".join(reflowed_blocks)

    # Strip References / Bibliography section (preserving Appendix if present after it)
    ref_pattern = re.compile(
        r"\n+(?:(?:\d+\.?\s+)?(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY))\s*\n",
    )
    matches = list(ref_pattern.finditer(text))
    if matches:
        # Pick the first match in the second half of the document (or last match if earlier)
        chosen = None
        for m in matches:
            if m.start() >= int(0.35 * len(text)):
                chosen = m
                break
        if chosen is None:
            chosen = matches[-1]

        before_ref = text[: chosen.start()].rstrip()
        after_ref = text[chosen.end() :]

        # Check if there is an Appendix / Supplementary Material section after References
        app_pattern = re.compile(
            r"\n+(?:(?:Appendix|APPENDIX|Supplementary Material|SUPPLEMENTARY MATERIAL|A\s+[A-Z][A-Za-z ]{3,}))\b"
        )
        app_match = app_pattern.search(after_ref)
        if app_match:
            text = before_ref + "\n\n" + after_ref[app_match.start() :].lstrip()
        else:
            text = before_ref

    # Normalize spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def fetch_top_scholar_papers(author_id: str, limit: int = 30) -> list[dict[str, Any]]:
    r = SESSION.get(
        "https://api.openalex.org/works",
        params={
            "filter": f"authorships.author.id:{author_id}",
            "sort": "cited_by_count:desc",
            "per-page": limit + 15,
        },
        timeout=30,
    )
    r.raise_for_status()
    works = r.json().get("results", [])

    deduped: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for w in works:
        title = (w.get("title") or "").strip()
        if not title:
            continue
        nt = normalize_title(title)
        if nt in seen_titles:
            continue
        seen_titles.add(nt)
        deduped.append(w)
        if len(deduped) >= limit:
            break
    return deduped


def write_markdown(record: dict[str, Any], slug: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md_path = OUT_DIR / f"{slug}.md"
    header = [
        f"# {record['title']}",
        "",
        f"- **ID:** `{record['id']}`",
        f"- **Authors:** {record['author']}",
        f"- **Year:** {record['year']}",
        f"- **Citations:** {record['citations']}",
        f"- **URL:** {record['url']}",
        f"- **Source:** {record['source']}",
        f"- **Word count:** {record['word_count']}",
        "",
        "---",
        "",
        record["text"],
        "",
    ]
    md_path.write_text("\n".join(header), encoding="utf-8")
    return md_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    stats = {
        "direct_full_text": 0,
        "direct_abstract_only": 0,
        "direct_failed": 0,
        "scholar_full_text": 0,
        "scholar_abstract_only": 0,
        "scholar_failed": 0,
    }

    print("=== Processing 3 Direct PDFs ===")
    for item in DIRECT_PAPERS:
        meta: dict[str, Any] = {}
        if item.get("arxiv_id"):
            meta = fetch_arxiv_metadata(item["arxiv_id"])
            time.sleep(0.3)

        title = item.get("title") or meta.get("title") or item["id"]
        author = item.get("author") or meta.get("author") or "Unknown"
        year = item.get("year") or meta.get("year")
        citations = lookup_openalex_citations(title)
        pdf_bytes, final_url = download_pdf([item["url"]])

        if pdf_bytes:
            text = clean_pdf_text(pdf_bytes)
            stats["direct_full_text"] += 1
            mode = "full_text"
        elif meta.get("abstract"):
            text = f"Abstract\n\n{meta['abstract']}"
            stats["direct_abstract_only"] += 1
            mode = "abstract_only"
        else:
            stats["direct_failed"] += 1
            print(f"  [FAIL] {item['id']} ({item['url']})")
            continue

        wc = len(text.split())
        rec = {
            "id": item["id"],
            "url": final_url or item["url"],
            "source": item["source"],
            "author": author,
            "title": title,
            "year": year,
            "citations": citations,
            "source_type": "paper",
            "word_count": wc,
            "text": text,
        }
        slug = slugify(f"{year or 'nd'}_{title}")
        write_markdown(rec, slug)
        records.append(rec)
        seen_titles.add(normalize_title(title))
        print(f"  [OK:{mode:13s}] {wc:6d} words | {year} | {title[:65]}")

    print(f"\n=== Processing Top {TOP_N_SCHOLAR} Papers for Jacob Andreas ({SCHOLAR_USER_ID} / {OPENALEX_AUTHOR_ID}) ===")
    works = fetch_top_scholar_papers(OPENALEX_AUTHOR_ID, limit=TOP_N_SCHOLAR)

    for idx, w in enumerate(works, 1):
        title = (w.get("title") or "").strip()
        nt = normalize_title(title)
        if nt in seen_titles:
            print(f"  [SKIP:duplicate] {title[:65]}")
            continue

        year = w.get("publication_year")
        citations = w.get("cited_by_count")
        authors = [
            (a.get("author") or {}).get("display_name", "")
            for a in (w.get("authorships") or [])
        ]
        author_str = ", ".join(a for a in authors if a) or "Jacob Andreas"
        oa_id = (w.get("id") or "").rsplit("/", 1)[-1]
        paper_id = f"scholar_{SCHOLAR_USER_ID}_{oa_id or idx}"

        candidate_urls = collect_candidate_pdf_urls(w)
        pdf_bytes, final_url = download_pdf(candidate_urls)

        # Fallback: search arXiv by title if direct OA PDF failed
        if not pdf_bytes:
            arxiv_fallback = search_arxiv_pdf_by_title(title)
            if arxiv_fallback:
                pdf_bytes, final_url = download_pdf([arxiv_fallback])
                time.sleep(0.3)

        if pdf_bytes:
            try:
                text = clean_pdf_text(pdf_bytes)
            except Exception as exc:
                print(f"  [WARN] PDF parse error for {title[:50]}: {exc}")
                text = ""
        else:
            text = ""

        if text and len(text.split()) >= 200:
            stats["scholar_full_text"] += 1
            mode = "full_text"
            url_used = final_url or (w.get("doi") or w.get("id") or "")
        else:
            abstract = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
            if abstract:
                text = f"Abstract\n\n{abstract}"
                stats["scholar_abstract_only"] += 1
                mode = "abstract_only"
                url_used = (w.get("best_oa_location") or {}).get("landing_page_url") or w.get("doi") or w.get("id") or ""
            else:
                stats["scholar_failed"] += 1
                print(f"  [FAIL] #{idx:2d} {title[:65]}")
                continue

        wc = len(text.split())
        rec = {
            "id": paper_id,
            "url": url_used,
            "source": f"google_scholar:{SCHOLAR_USER_ID}",
            "author": author_str,
            "title": title,
            "year": year,
            "citations": citations,
            "source_type": "paper",
            "word_count": wc,
            "text": text,
        }
        slug = slugify(f"{idx:02d}_{year or 'nd'}_{title}")
        write_markdown(rec, slug)
        records.append(rec)
        seen_titles.add(nt)
        print(f"  [{idx:2d}/{len(works)} {mode:13s}] {wc:6d} words | {year} | ({citations:4d} cites) {title[:55]}")
        time.sleep(0.25)

    with JSONL_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    wcs = [r["word_count"] for r in records]
    total_words = sum(wcs)
    avg_words = total_words / len(wcs) if wcs else 0
    median_words = sorted(wcs)[len(wcs) // 2] if wcs else 0

    print("\n=== Summary ===")
    print(f"Total records written: {len(records)} -> {JSONL_PATH}")
    print(f"Direct PDFs:   {stats['direct_full_text']} full_text, {stats['direct_abstract_only']} abstract_only, {stats['direct_failed']} failed")
    print(f"Scholar Top30: {stats['scholar_full_text']} full_text, {stats['scholar_abstract_only']} abstract_only, {stats['scholar_failed']} failed")
    print(f"Word counts:   total={total_words:,}, mean={avg_words:,.0f}, median={median_words:,}, min={min(wcs):,}, max={max(wcs):,}")


if __name__ == "__main__":
    main()
