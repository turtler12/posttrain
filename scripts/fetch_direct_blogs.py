#!/usr/bin/env python3
"""Fetch and clean 14 direct technical blog posts into publication-grade Markdown and JSONL."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import html2text
import httpx
import trafilatura
from bs4 import BeautifulSoup, NavigableString, Tag

BASE_DIR = Path("/Users/conceptguest/.gemini/antigravity/scratch/tinker_posttrain")
OUT_MD_DIR = BASE_DIR / "data" / "clean" / "blogs" / "direct"
OUT_JSONL = BASE_DIR / "data" / "clean" / "direct_blogs.jsonl"

URLS: list[str] = [
    "https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key",
    "https://hazyresearch.stanford.edu/blog/2026-10-12-ncm",
    "https://thinkingmachines.ai/blog/end-to-end-4-bit-training/",
    "https://thinkingmachines.ai/news/zero-train-inference-mismatch/",
    "https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/",
    "https://thinkingmachines.ai/blog/modular-manifolds/",
    "https://thinkingmachines.ai/blog/lora/",
    "https://thinkingmachines.ai/blog/on-policy-distillation/",
    "https://thinkingmachines.ai/blog/interaction-models/",
    "https://thinkingmachines.ai/blog/the-future-worth-building-is-human/",
    "https://www.sophielwang.com/cues",
    "https://www.sophielwang.com/tokens",
    "https://www.sophielwang.com/sensory",
    "https://www.anthropic.com/research/global-workspace",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

DATE_PATTERNS = [
    "%b %d, %Y",
    "%B %d, %Y",
    "%Y-%m-%d",
    "%d %b %Y",
    "%d %B %Y",
]


@dataclass
class PostMeta:
    slug: str
    source: str
    title: str
    author: str
    date: str


def normalize_date(raw: str) -> str:
    """Normalize a date string to YYYY-MM-DD when possible."""
    if not raw:
        return ""
    s = raw.strip()
    # ISO timestamp
    m_iso = re.match(r"^(\d{4}-\d{2}-\d{2})", s)
    if m_iso:
        return m_iso.group(1)
    # Extract Month Day, Year
    m_mdy = re.search(r"([A-Z][a-z]+\.?\s+\d{1,2},\s+\d{4})", s)
    if m_mdy:
        cand = m_mdy.group(1).replace(".", "")
        for fmt in DATE_PATTERNS:
            try:
                return datetime.strptime(cand, fmt).strftime("%Y-%m-%d")
            except ValueError:
                pass
    for fmt in DATE_PATTERNS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    # Fallback: 4-digit year
    m_yr = re.search(r"\b(20\d{2})\b", s)
    if m_yr:
        return m_yr.group(1)
    return s


def make_slug_and_source(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path_parts = [p for p in parsed.path.strip("/").split("/") if p]
    tail = path_parts[-1] if path_parts else "index"
    tail = re.sub(r"[^a-zA-Z0-9_-]+", "-", tail).strip("-").lower()

    if "hazyresearch.stanford.edu" in host:
        return f"hazyresearch-{tail}", "Hazy Research"
    if "thinkingmachines.ai" in host:
        return f"thinkingmachines-{tail}", "Thinking Machines Lab"
    if "sophielwang.com" in host:
        return f"sophielwang-{tail}", "Sophie L. Wang"
    if "anthropic.com" in host:
        return f"anthropic-{tail}", "Anthropic"
    prefix = re.sub(r"^www\.", "", host).split(".")[0]
    return f"{prefix}-{tail}", host


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_json_ld(soup: BeautifulSoup) -> dict[str, Any]:
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        if not script.string:
            continue
        try:
            data = json.loads(script.string)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("@type") in ("Article", "BlogPosting", "NewsArticle"):
                        return item
                if data and isinstance(data[0], dict):
                    return data[0]
            elif isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return {}


def extract_hazyresearch(soup: BeautifulSoup, url: str) -> tuple[PostMeta, Tag | None]:
    slug, source = make_slug_and_source(url)
    main = soup.find("main")
    title = ""
    author = ""
    date = ""

    # Date from URL if present
    m_url_date = re.search(r"(\d{4}-\d{2}-\d{2})", url)
    if m_url_date:
        date = m_url_date.group(1)

    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        title = clean_whitespace(str(og["content"]))

    if main:
        h1 = main.find("h1")
        if h1 and not title:
            title = clean_whitespace(h1.get_text(" ", strip=True))
        wrapper = main.find("div")
        if wrapper:
            children = wrapper.find_all(recursive=False)
            if children:
                header_div = children[0]
                # Authors are typically after the h1 in header_div
                if h1:
                    author_parts = []
                    for sib in h1.find_next_siblings():
                        txt = clean_whitespace(sib.get_text(" ", strip=True))
                        if txt:
                            author_parts.append(txt)
                    if author_parts:
                        author = re.sub(r"\s*,\s*", ", ", " ".join(author_parts))
                if not date:
                    date = normalize_date(header_div.get_text(" ", strip=True))

    if not title:
        og = soup.find("meta", attrs={"property": "og:title"})
        if og and og.get("content"):
            title = clean_whitespace(str(og["content"]))

    body = soup.find("div", class_=lambda c: c and any("Post_content" in cls for cls in (c if isinstance(c, list) else [c])))
    if body is None:
        body = main
    return PostMeta(slug=slug, source=source, title=title, author=author or source, date=date), body


def extract_thinkingmachines(soup: BeautifulSoup, url: str) -> tuple[PostMeta, Tag | None]:
    slug, source = make_slug_and_source(url)
    title = ""
    author = ""
    date = ""

    heading = soup.find("div", class_="post-heading")
    if heading:
        h1 = heading.find("h1")
        if h1:
            title = clean_whitespace(h1.get_text(" ", strip=True))
        # Find date (often in <time> or a div/p/span matching Month Day, Year)
        time_el = heading.find("time")
        if time_el:
            date = normalize_date(time_el.get("datetime") or time_el.get_text(" ", strip=True))
        else:
            date = normalize_date(heading.get_text(" ", strip=True))

        # Author: look for author class or text lines in heading that aren't title or date
        author_el = heading.find(class_=lambda c: c and "author" in str(c).lower())
        if author_el:
            author = clean_whitespace(author_el.get_text(" ", strip=True))
        else:
            lines = [clean_whitespace(x) for x in heading.get_text("\n", strip=True).split("\n")]
            cand_lines = []
            for ln in lines:
                if not ln or ln == title:
                    continue
                if re.fullmatch(r"[A-Z][a-z]+\.?\s+\d{1,2},\s+\d{4}", ln):
                    if not date:
                        date = normalize_date(ln)
                    continue
                cand_lines.append(ln)
            if cand_lines:
                author = clean_whitespace(" ".join(cand_lines))

    if not title:
        og = soup.find("meta", attrs={"property": "og:title"})
        if og and og.get("content"):
            title = clean_whitespace(str(og["content"]))

    # Clean non-breaking hyphens to regular hyphens in title if needed? Keep readable Unicode or normalize \u2011 -> -
    title = title.replace("\u2011", "-")

    body = soup.find("article", class_="content") or soup.find("article") or soup.find("main")
    return PostMeta(slug=slug, source=source, title=title, author=author or source, date=date), body


def extract_sophielwang(soup: BeautifulSoup, url: str) -> tuple[PostMeta, Tag | None]:
    slug, source = make_slug_and_source(url)
    main = soup.find("main")
    title = ""
    author = ""
    date = ""

    if main:
        header = main.find("header")
        if header:
            h1 = header.find("h1")
            if h1:
                title = clean_whitespace(h1.get_text(" ", strip=True))
            # Author line is usually in the first div/p after h1 inside header (excluding nav/TOC)
            header_copy = BeautifulSoup(str(header), "html.parser")
            for tag in header_copy.find_all(["h1", "nav", "ul", "ol"]):
                tag.decompose()
            # Also remove links like [Code] [Paper] or Contents
            raw_lines = [clean_whitespace(x) for x in header_copy.get_text("\n", strip=True).split("\n") if clean_whitespace(x)]
            # Filter out "Contents", "[Code]", "[Paper]", numbered TOC items
            author_tokens = []
            for ln in raw_lines:
                if ln in ("Contents", "[", "]", "Code", "Paper", "Blog", "arXiv", "GitHub"):
                    continue
                if re.match(r"^\d+\.?$", ln):
                    continue
                author_tokens.append(ln)
            if author_tokens:
                # Join carefully around commas and asterisks
                joined = " ".join(author_tokens)
                joined = re.sub(r"\s+,", ",", joined)
                joined = re.sub(r"\s+\*", "*", joined)
                # Stop before "Contents", venue slash ("/ ICML ..."), or links if any slipped in
                joined = re.split(r"\bContents\b|\[Code\]|\[Paper\]|\s+/\s+", joined)[0].strip()
                author = clean_whitespace(joined)

        # Try to extract year from BibTeX section if present
        full_text = main.get_text(" ", strip=True)
        m_year = re.search(r"year\s*=\s*\{(\d{4})\}", full_text)
        if m_year:
            date = m_year.group(1)

        # Build a clean body container from main excluding header and tiny "return" back-link divs
        body_soup = BeautifulSoup("<div></div>", "html.parser")
        container = body_soup.div
        assert container is not None
        for ch in main.find_all(recursive=False):
            if ch.name == "header":
                continue
            txt = clean_whitespace(ch.get_text(" ", strip=True))
            if txt.lower() in ("return", "back", "← return", "← back"):
                continue
            container.append(BeautifulSoup(str(ch), "html.parser"))
        body: Tag | None = container
    else:
        body = soup.body

    if not title and soup.title and soup.title.string:
        title = clean_whitespace(soup.title.string)

    return PostMeta(slug=slug, source=source, title=title, author=author or source, date=date), body


def extract_anthropic(soup: BeautifulSoup, url: str) -> tuple[PostMeta, Tag | None]:
    slug, source = make_slug_and_source(url)
    ld = extract_json_ld(soup)
    title = clean_whitespace(str(ld.get("headline", "")))
    date = normalize_date(str(ld.get("datePublished", "")))
    author = ""
    ld_author = ld.get("author")
    if isinstance(ld_author, dict):
        author = clean_whitespace(str(ld_author.get("name", "")))
    elif isinstance(ld_author, list):
        author = ", ".join(clean_whitespace(str(a.get("name", ""))) for a in ld_author if isinstance(a, dict) and a.get("name"))

    if not title:
        og = soup.find("meta", attrs={"property": "og:title"})
        if og and og.get("content"):
            title = clean_whitespace(str(og["content"]))
    if not date:
        m_pub = soup.find("meta", attrs={"property": "article:published_time"})
        if m_pub and m_pub.get("content"):
            date = normalize_date(str(m_pub["content"]))

    # Target the main prose body inside ContentWrapper (excludes TOC bar, header TOC, and Related articles)
    art = soup.find("article")
    body = None
    if art:
        cw = art.find("div", class_=lambda c: c and any("ContentWrapper" in cls for cls in (c if isinstance(c, list) else [c])))
        if cw:
            body = cw.find("div", class_=lambda c: c and any("_body" in cls for cls in (c if isinstance(c, list) else [c])))
        if body is None:
            body = art
    else:
        body = soup.find("main")

    return PostMeta(slug=slug, source=source, title=title, author=author or "Anthropic", date=date), body


def extract_katex_text(el: Tag) -> str:
    """Extract LaTeX from a KaTeX element via <annotation encoding='application/x-tex'>, or clean HTML fallback."""
    ann = el.find("annotation", attrs={"encoding": "application/x-tex"})
    if ann and ann.get_text():
        return ann.get_text().strip()
    # Fallback when only katex-html is rendered (e.g., Hazy Research)
    txt = el.get_text("", strip=False)
    txt = txt.replace("\u200b", "").replace("\xa0", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def html_to_clean_markdown(body_tag: Tag) -> str:
    """Convert an extracted article body Tag to clean, publication-grade Markdown."""
    # Work on a fresh copy so we don't mutate caller's tree
    frag = BeautifulSoup(str(body_tag), "html.parser")

    placeholders: dict[str, str] = {}
    counter = 0

    def next_token(kind: str) -> str:
        nonlocal counter
        counter += 1
        return f"ZZZPLACEHOLDER{kind}{counter}ZZZ"

    # 1. Replace display math (.katex-display) first
    for el in list(frag.find_all(class_="katex-display")):
        tex = extract_katex_text(el)
        if not tex:
            el.decompose()
            continue
        tok = next_token("DISP")
        # If it had LaTeX annotation, wrap in $$; if plain Unicode fallback, still wrap cleanly or keep block
        placeholders[tok] = f"\n\n$$\n{tex}\n$$\n\n"
        el.replace_with(NavigableString(f" {tok} "))

    # 2. Replace inline math (.katex)
    for el in list(frag.find_all(class_="katex")):
        tex = extract_katex_text(el)
        if not tex:
            el.decompose()
            continue
        tok = next_token("MATH")
        placeholders[tok] = f"${tex}$"
        el.replace_with(NavigableString(tok))

    # 3. Replace <pre> code blocks with fenced code placeholders
    for pre in list(frag.find_all("pre")):
        lang = pre.get("data-language") or ""
        if not lang:
            code_tag = pre.find("code")
            if code_tag and code_tag.get("class"):
                for cls in code_tag.get("class"):
                    if cls.startswith("language-"):
                        lang = cls[len("language-"):]
                        break
        if lang == "plaintext":
            lang = ""
        # Preserve exact text with newlines
        code_text = pre.get_text("", strip=False).strip("\n")
        tok = next_token("CODE")
        placeholders[tok] = f"\n\n```{lang}\n{code_text}\n```\n\n"
        pre.replace_with(NavigableString(f"\n\n{tok}\n\n"))

    # 4. Strip clutter tags (scripts, styles, svgs, buttons, nav, footer, forms, interactive controls)
    for tag in frag.find_all(["script", "style", "noscript", "svg", "iframe", "button", "form", "input", "select", "textarea", "nav", "footer", "aside"]):
        tag.decompose()

    # Move <caption> out of <table> so it doesn't merge into the first header cell
    for cap in list(frag.find_all("caption")):
        txt = clean_whitespace(cap.get_text(" ", strip=True))
        table = cap.find_parent("table")
        if txt and table is not None:
            p = frag.new_tag("p")
            strong = frag.new_tag("strong")
            strong.string = txt
            p.append(strong)
            table.insert_before(p)
        cap.decompose()

    # Remove copy-button / anchor-link '#' inside headings
    for h in frag.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        for a in list(h.find_all("a")):
            txt = a.get_text("", strip=True)
            if txt in ("#", "##", "###", "####", "¶", "§", ""):
                a.decompose()
        for sp in list(h.find_all("span")):
            txt = sp.get_text("", strip=True)
            if txt in ("#", "##", "###", "####", "¶", "§"):
                sp.decompose()

    # Strip data-URI images and decorative empty-alt images; keep informative images or captions
    for img in list(frag.find_all("img")):
        src = str(img.get("src") or "")
        alt = clean_whitespace(str(img.get("alt") or ""))
        if src.startswith("data:") or not src:
            img.decompose()
        elif not alt:
            img.decompose()

    # Convert <figcaption> to italicized caption paragraph so it's readable
    for cap in frag.find_all("figcaption"):
        txt = clean_whitespace(cap.get_text(" ", strip=True))
        if txt:
            p = frag.new_tag("p")
            em = frag.new_tag("em")
            em.string = txt
            p.append(em)
            cap.replace_with(p)
        else:
            cap.decompose()

    # 5. Run html2text
    h2t = html2text.HTML2Text()
    h2t.body_width = 0
    h2t.ignore_links = False
    h2t.ignore_images = True  # Keep clean prose & captions without noisy image URL clutter
    h2t.ignore_emphasis = False
    h2t.protect_links = True
    h2t.unicode_snob = True
    h2t.mark_code = False
    h2t.single_line_break = False

    md = h2t.handle(str(frag))

    # 6. Restore placeholders (math and code blocks)
    for tok, val in placeholders.items():
        md = md.replace(tok, val)

    # 7. Clean up Markdown formatting artifacts
    # Normalize non-breaking spaces and zero-width chars
    md = md.replace("\xa0", " ").replace("\u200b", "").replace("\u2011", "-")
    # Remove trailing spaces on lines
    md = "\n".join(line.rstrip() for line in md.splitlines())
    # Collapse 3+ consecutive blank lines to 2 newlines
    md = re.sub(r"\n{3,}", "\n\n", md)
    # Remove stray empty brackets/anchor remnants in headings
    md = re.sub(r"(?m)^(#{1,6})\s+#+\s*", r"\1 ", md)
    # Fix numbered headings where section number concatenated with title (e.g. "## 1Rotations...")
    md = re.sub(r"(?m)^(#{1,6})\s+(\d+)([A-Z])", r"\1 \2. \3", md)
    return md.strip()


def fetch_and_process(client: httpx.Client, url: str) -> dict[str, Any]:
    resp = client.get(url)
    resp.raise_for_status()
    html = resp.text
    soup = BeautifulSoup(html, "html.parser")

    host = urlparse(url).netloc.lower()
    if "hazyresearch.stanford.edu" in host:
        meta, body = extract_hazyresearch(soup, url)
    elif "thinkingmachines.ai" in host:
        meta, body = extract_thinkingmachines(soup, url)
    elif "sophielwang.com" in host:
        meta, body = extract_sophielwang(soup, url)
    elif "anthropic.com" in host:
        meta, body = extract_anthropic(soup, url)
    else:
        slug, source = make_slug_and_source(url)
        title = soup.title.string.strip() if soup.title and soup.title.string else slug
        meta = PostMeta(slug=slug, source=source, title=title, author=source, date="")
        body = soup.find("article") or soup.find("main") or soup.body

    md_body = html_to_clean_markdown(body) if body is not None else ""

    # Fallback to trafilatura only if custom extraction yields near-empty text
    if len(md_body.split()) < 30:
        traf = trafilatura.extract(
            html,
            output_format="markdown",
            include_comments=False,
            include_tables=True,
            include_links=True,
        )
        if traf and len(traf.split()) > len(md_body.split()):
            md_body = traf.strip()

    full_text = f"# {meta.title}\n\n{md_body}".strip() if meta.title else md_body.strip()
    word_count = len(full_text.split())

    return {
        "id": meta.slug,
        "url": url,
        "source": meta.source,
        "author": meta.author,
        "title": meta.title,
        "date": meta.date,
        "source_type": "blog_post",
        "word_count": word_count,
        "text": full_text,
    }


def yaml_escape(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def write_markdown_file(record: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{record['id']}.md"
    frontmatter = "\n".join(
        [
            "---",
            f"id: {yaml_escape(record['id'])}",
            f"title: {yaml_escape(record['title'])}",
            f"author: {yaml_escape(record['author'])}",
            f"date: {yaml_escape(record['date'])}",
            f"source: {yaml_escape(record['source'])}",
            f"url: {yaml_escape(record['url'])}",
            f"source_type: {yaml_escape(record['source_type'])}",
            f"word_count: {record['word_count']}",
            "---",
            "",
        ]
    )
    path.write_text(frontmatter + record["text"] + "\n", encoding="utf-8")
    return path


def main() -> int:
    OUT_MD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    with httpx.Client(follow_redirects=True, timeout=30.0, headers=HEADERS) as client:
        for url in URLS:
            try:
                rec = fetch_and_process(client, url)
                if rec["word_count"] < 50:
                    failures.append((url, f"Too few words extracted ({rec['word_count']})"))
                    continue
                write_markdown_file(rec, OUT_MD_DIR)
                records.append(rec)
                print(
                    f"[OK]   {rec['word_count']:5d} words | {rec['date'] or '----':10s} | "
                    f"{rec['source']:22s} | {rec['title']}"
                )
            except Exception as exc:
                failures.append((url, str(exc)))
                print(f"[FAIL] {url} -> {exc}", file=sys.stderr)

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(records)}/{len(URLS)} posts to {OUT_MD_DIR} and {OUT_JSONL}")
    if failures:
        print(f"Failures ({len(failures)}):", file=sys.stderr)
        for u, err in failures:
            print(f"  - {u}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
