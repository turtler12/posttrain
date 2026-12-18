#!/usr/bin/env python3
"""Crawl and extract Anthropic Research team blog posts (Alignment & Interpretability)
into clean Markdown files and a structured JSONL dataset.

Usage:
    python scripts/fetch_anthropic_blogs.py [--concurrency 5] [--min-words 300]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import html2text
import httpx
from bs4 import BeautifulSoup, Tag

BASE_URL = "https://www.anthropic.com"

TEAMS = [
    ("alignment", "anthropic_alignment", f"{BASE_URL}/research/team/alignment"),
    ("interpretability", "anthropic_interpretability", f"{BASE_URL}/research/team/interpretability"),
]

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

NOISE_CLASS_RE = re.compile(
    r"(tableofcontents|constellationpanel|relatedarticle|related[-_]?post|"
    r"subscribe|newsletter|cookie|banner|share|social|breadcrumb|pagination|"
    r"modal|dialog|skip[-_]?link|stickybar|tocbar|_bar$)",
    re.IGNORECASE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fetch_anthropic_blogs")


@dataclass
class PostMeta:
    slug: str
    url: str
    source: str
    title: str
    date: str


def slug_from_url(url: str) -> str:
    path = urlparse(url).path.strip("/")
    if not path:
        return "index"
    last = path.split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", last).strip("-").lower()


async def discover_team_posts(
    client: httpx.AsyncClient,
    team_slug: str,
    source_name: str,
    team_page_url: str,
) -> tuple[list[PostMeta], list[str]]:
    """Discover all posts for a team using Anthropic's paginated listing endpoint,
    falling back to parsing links from the team page HTML if needed.
    Returns (posts, skipped_external_urls).
    """
    posts: list[PostMeta] = []
    skipped_external: list[str] = []

    page = 1
    api_ok = False
    while True:
        api_url = f"{BASE_URL}/listing/team-{team_slug}/default/{page}"
        try:
            resp = await client.get(api_url)
            if resp.status_code != 200:
                if page == 1:
                    logger.warning("Listing API %s returned %d; will fallback to HTML", api_url, resp.status_code)
                break
            data = resp.json()
            api_ok = True
        except Exception as exc:
            if page == 1:
                logger.warning("Listing API %s failed (%s); will fallback to HTML", api_url, exc)
            break

        batch = data.get("posts") or []
        for item in batch:
            title = (item.get("title") or "").strip()
            date = (item.get("publishedOn") or "").strip()
            linked_url = (item.get("linkedUrl") or "").strip()
            slug_obj = item.get("slug") or {}
            slug_val = (slug_obj.get("current") or "").strip() if isinstance(slug_obj, dict) else ""
            article_type = (item.get("articleType") or "research").strip()

            if linked_url:
                full_url = urljoin(BASE_URL, linked_url)
            elif slug_val:
                prefix = "news" if article_type == "news" else "research"
                full_url = f"{BASE_URL}/{prefix}/{slug_val}"
            else:
                logger.warning("Skipping listing item with no URL/slug: %s", title)
                continue

            parsed = urlparse(full_url)
            if parsed.path.lower().endswith(".pdf") and parsed.netloc != urlparse(BASE_URL).netloc:
                skipped_external.append(full_url)
                continue

            post_slug = slug_val.lower() if slug_val else slug_from_url(full_url)
            posts.append(
                PostMeta(
                    slug=post_slug,
                    url=full_url,
                    source=source_name,
                    title=title,
                    date=date,
                )
            )

        if not data.get("hasNextPage") or not batch:
            break
        page += 1

    if api_ok:
        logger.info("Discovered %d posts for %s via listing API (%d pages)", len(posts), source_name, page)
        return posts, skipped_external

    # Fallback: parse HTML links on the team page
    resp = await client.get(team_page_url)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    main = soup.find("main") or soup
    seen: set[str] = set()
    for a in main.find_all("a", href=True):
        href = a["href"].strip()
        if (href.startswith("/research/") or href.startswith("/news/")) and not href.startswith("/research/team/"):
            full_url = urljoin(BASE_URL, href)
            if full_url not in seen:
                seen.add(full_url)
                posts.append(
                    PostMeta(
                        slug=slug_from_url(full_url),
                        url=full_url,
                        source=source_name,
                        title=a.get_text(" ", strip=True),
                        date="",
                    )
                )
    logger.info("Discovered %d posts for %s via HTML fallback", len(posts), source_name)
    return posts, skipped_external


def _has_noise_class(tag: Tag) -> bool:
    classes = tag.get("class")
    if not classes:
        return False
    cls_str = " ".join(classes) if isinstance(classes, list) else str(classes)
    return bool(NOISE_CLASS_RE.search(cls_str))


def _preserve_math_and_code(container: Tag, soup: BeautifulSoup) -> None:
    """Replace KaTeX math blocks with LaTeX delimiters and normalize <pre><code> blocks."""
    # KaTeX display math first
    for katex in container.select(".katex-display"):
        ann = katex.find("annotation", attrs={"encoding": "application/x-tex"})
        if ann and ann.string:
            latex = ann.string.strip()
            p = soup.new_tag("p")
            p.string = f"\n$$\n{latex}\n$$\n"
            katex.replace_with(p)

    # Inline KaTeX
    for katex in container.select(".katex"):
        ann = katex.find("annotation", attrs={"encoding": "application/x-tex"})
        if ann and ann.string:
            latex = ann.string.strip()
            katex.replace_with(soup.new_string(f"${latex}$"))

    # Raw MathML <math> fallback
    for math_el in container.find_all("math"):
        ann = math_el.find("annotation", attrs={"encoding": "application/x-tex"})
        if ann and ann.string:
            latex = ann.string.strip()
            display = math_el.get("display") == "block"
            delim = f"\n$$\n{latex}\n$$\n" if display else f"${latex}$"
            math_el.replace_with(soup.new_string(delim))

    # Preserve fenced code blocks with language hints using placeholders
    for pre in container.find_all("pre"):
        code_el = pre.find("code")
        lang = ""
        if code_el:
            for cls in code_el.get("class") or []:
                m = re.match(r"(?:language|lang)-([a-zA-Z0-9_+#.-]+)", cls)
                if m:
                    lang = m.group(1)
                    break
            code_text = code_el.get_text()
        else:
            code_text = pre.get_text()
        code_text = code_text.strip("\n")
        placeholder = soup.new_tag("p")
        placeholder.string = f"\n<<<CODEBLOCK_START:{lang}>>>\n{code_text}\n<<<CODEBLOCK_END>>>\n"
        pre.replace_with(placeholder)


def _select_content_container(soup: BeautifulSoup) -> Tag | None:
    """Select the cleanest article body container on Anthropic pages."""
    article = soup.find("article")
    if article:
        # Prefer the dedicated body div inside <article> (e.g. PA4F1q_body)
        body_div = article.find(
            "div",
            class_=lambda c: c
            and any(re.search(r"(^|_)body$", cls, re.I) for cls in (c if isinstance(c, list) else [c])),
        )
        if body_div and len(body_div.get_text(" ", strip=True)) >= 200:
            return body_div

        # Fallback: dedicated content div inside <article> (e.g. TxMZxG_content for /institute/)
        content_div = article.find(
            "div",
            class_=lambda c: c
            and any(re.search(r"(^|_)content$", cls, re.I) for cls in (c if isinstance(c, list) else [c])),
        )
        if content_div and len(content_div.get_text(" ", strip=True)) >= 200:
            return content_div

        return article

    main = soup.find("main")
    if main:
        return main

    return soup.body


def _extract_fallback_title(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    if h1:
        txt = h1.get_text(" ", strip=True)
        if txt:
            return txt
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        return og["content"].strip()
    if soup.title and soup.title.string:
        return re.sub(r"\s*\\?\s*Anthropic\s*$", "", soup.title.string).strip()
    return ""


def _extract_fallback_date(soup: BeautifulSoup) -> str:
    for meta_attr in [
        {"property": "article:published_time"},
        {"name": "publish-date"},
        {"name": "date"},
    ]:
        tag = soup.find("meta", attrs=meta_attr)
        if tag and tag.get("content"):
            m = re.match(r"(\d{4}-\d{2}-\d{2})", tag["content"].strip())
            if m:
                return m.group(1)
    time_tag = soup.find("time")
    if time_tag and time_tag.get("datetime"):
        m = re.match(r"(\d{4}-\d{2}-\d{2})", time_tag["datetime"].strip())
        if m:
            return m.group(1)
    return ""


def html_to_clean_markdown(html: str, title: str, url: str) -> tuple[str, str, str]:
    """Extract clean Markdown, title, and date from an Anthropic page HTML."""
    soup = BeautifulSoup(html, "html.parser")

    resolved_title = title or _extract_fallback_title(soup)
    resolved_date = _extract_fallback_date(soup)

    container = _select_content_container(soup)
    if container is None:
        return "", resolved_title, resolved_date

    # Work on a fresh parse of the selected container so we don't mutate shared state
    frag = BeautifulSoup(str(container), "html.parser")

    # Remove unwanted structural / interactive tags
    for tag in frag.find_all(["script", "style", "noscript", "svg", "iframe", "form", "button", "nav", "aside", "footer"]):
        tag.decompose()

    # If we fell back to <article> or <main>, also strip top <header> if it's just hero/TOC chrome
    if container.name in ("article", "main"):
        for hdr in frag.find_all("header"):
            hdr.decompose()

    # Strip elements with noisy CSS classes (related posts, TOC bars, subscribe banners, etc.)
    for tag in list(frag.find_all(True)):
        if tag.parent is None:
            continue
        if _has_noise_class(tag):
            tag.decompose()

    # Strip empty inline emphasis tags (CMS artifacts like <em> </em> -> "__" or <strong></strong> -> "****")
    for em in list(frag.find_all(["em", "i", "strong", "b"])):
        if not em.get_text(strip=True):
            em.replace_with(em.get_text())

    # Strip <figcaption> noise? Keep figcaptions as italicized text, remove pure empty figures
    for fig in list(frag.find_all("figure")):
        if not fig.get_text(" ", strip=True):
            fig.decompose()

    # Resolve relative links to absolute URLs
    for a in frag.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith("/"):
            a["href"] = urljoin(BASE_URL, href)
        elif href.startswith("#"):
            # Unwrap pure anchor jump links (e.g. heading anchor icons) if empty
            if not a.get_text(" ", strip=True):
                a.decompose()

    _preserve_math_and_code(frag, frag)

    converter = html2text.HTML2Text(baseurl=url)
    converter.body_width = 0
    converter.ignore_images = True
    converter.ignore_links = False
    converter.ignore_emphasis = False
    converter.unicode_snob = True
    converter.skip_internal_links = False
    converter.single_line_break = False

    md = converter.handle(str(frag))

    # Restore fenced code blocks from placeholders
    def _restore_code(match: re.Match[str]) -> str:
        lang = match.group(1).strip()
        body = match.group(2).strip("\n")
        return f"\n```{lang}\n{body}\n```\n"

    md = re.sub(
        r"<<<CODEBLOCK_START:([^>]*)>>>\n?(.*?)\n?<<<CODEBLOCK_END>>>",
        _restore_code,
        md,
        flags=re.DOTALL,
    )

    # Clean up whitespace & common minor artifacts
    lines = [line.rstrip() for line in md.splitlines()]
    md = "\n".join(lines)
    # Remove standalone empty link artifacts like "[]" or "[](url)"
    md = re.sub(r"\[\s*\]\([^)]*\)", "", md)
    # Collapse 3+ consecutive newlines to 2
    md = re.sub(r"\n{3,}", "\n\n", md).strip()

    # Prepend H1 title if not already starting with it
    if resolved_title:
        first_line = md.splitlines()[0].strip() if md else ""
        if not first_line.startswith("# "):
            md = f"# {resolved_title}\n\n{md}" if md else f"# {resolved_title}"

    return md, resolved_title, resolved_date


async def fetch_with_retries(
    client: httpx.AsyncClient,
    url: str,
    semaphore: asyncio.Semaphore,
    max_retries: int = 3,
) -> tuple[int, str, str]:
    """Fetch a URL politely with concurrency limit and exponential backoff.
    Returns (status_code, final_url, text).
    """
    async with semaphore:
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = await client.get(url)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    wait = 1.5 * (2 ** (attempt - 1))
                    logger.warning("HTTP %d for %s (attempt %d/%d); retrying in %.1fs", resp.status_code, url, attempt, max_retries, wait)
                    await asyncio.sleep(wait)
                    continue
                # Small polite delay between requests
                await asyncio.sleep(0.15)
                return resp.status_code, str(resp.url), resp.text
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    wait = 1.5 * (2 ** (attempt - 1))
                    logger.warning("Error fetching %s (%s, attempt %d/%d); retrying in %.1fs", url, exc, attempt, max_retries, wait)
                    await asyncio.sleep(wait)
        raise RuntimeError(f"Failed after {max_retries} attempts: {last_exc}")


async def run(concurrency: int, min_words: int, workspace: Path) -> int:
    md_dir = workspace / "data" / "clean" / "blogs" / "anthropic"
    jsonl_path = workspace / "data" / "clean" / "anthropic_blogs.jsonl"
    md_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    async with httpx.AsyncClient(
        headers=headers,
        follow_redirects=True,
        timeout=httpx.Timeout(30.0, connect=15.0),
    ) as client:
        raw_posts: list[PostMeta] = []
        skipped_external: list[str] = []

        for team_slug, source_name, team_url in TEAMS:
            team_posts, team_ext = await discover_team_posts(client, team_slug, source_name, team_url)
            raw_posts.extend(team_posts)
            skipped_external.extend(team_ext)

        # Deduplicate by normalized URL (keeping first seen)
        deduped: list[PostMeta] = []
        seen_urls: dict[str, str] = {}
        duplicates: list[tuple[str, str, str]] = []
        for p in raw_posts:
            norm_url = p.url.rstrip("/")
            if norm_url in seen_urls:
                duplicates.append((p.url, seen_urls[norm_url], p.source))
                continue
            seen_urls[norm_url] = p.source
            deduped.append(p)

        # Ensure unique slugs across deduped posts
        used_slugs: set[str] = set()
        for p in deduped:
            base_slug = p.slug
            candidate = base_slug
            idx = 2
            while candidate in used_slugs:
                candidate = f"{base_slug}-{idx}"
                idx += 1
            p.slug = candidate
            used_slugs.add(candidate)

        logger.info(
            "Total discovered: %d raw -> %d unique (%d duplicates across teams, %d external PDFs skipped)",
            len(raw_posts),
            len(deduped),
            len(duplicates),
            len(skipped_external),
        )
        for dup_url, kept_src, dropped_src in duplicates:
            logger.info("  Duplicate URL kept as %s (skipped from %s): %s", kept_src, dropped_src, dup_url)

        semaphore = asyncio.Semaphore(concurrency)
        records: list[dict[str, Any]] = []
        skipped_short: list[tuple[str, int, str]] = []
        failed: list[tuple[str, str]] = []

        async def process_one(meta: PostMeta) -> None:
            try:
                status, final_url, html = await fetch_with_retries(client, meta.url, semaphore)
            except Exception as exc:
                logger.error("FAILED %s: %s", meta.url, exc)
                failed.append((meta.url, str(exc)))
                return

            if status != 200:
                logger.error("FAILED %s: HTTP %d", meta.url, status)
                failed.append((meta.url, f"HTTP {status}"))
                return

            md, resolved_title, fallback_date = html_to_clean_markdown(html, meta.title, final_url)
            word_count = len(md.split())
            final_date = meta.date or fallback_date

            if word_count < min_words:
                logger.info("SKIPPED (<%d words, got %d): %s", min_words, word_count, meta.url)
                skipped_short.append((meta.url, word_count, resolved_title))
                return

            record = {
                "id": f"anthropic_{meta.slug}",
                "url": meta.url,
                "source": meta.source,
                "author": "Anthropic",
                "title": resolved_title,
                "date": final_date,
                "source_type": "blog_post",
                "word_count": word_count,
                "text": md,
            }
            records.append(record)

            out_md = md_dir / f"{meta.slug}.md"
            out_md.write_text(md + "\n", encoding="utf-8")

        await asyncio.gather(*(process_one(m) for m in deduped))

    # Sort deterministically by date desc, then id
    records.sort(key=lambda r: (r["date"] or "0000-00-00", r["id"]), reverse=True)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Summary statistics
    word_counts = [r["word_count"] for r in records]
    by_source: dict[str, int] = {}
    for r in records:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1

    print("\n=== Anthropic Research Blog Crawl Summary ===")
    print(f"Raw posts discovered:       {len(raw_posts)}")
    print(f"Duplicates across teams:    {len(duplicates)}")
    print(f"Unique URLs fetched:        {len(deduped)}")
    print(f"Cleaned & saved (>={min_words}w):  {len(records)}  ({by_source})")
    print(f"Skipped (<{min_words} words):        {len(skipped_short)}")
    print(f"Failed fetches:             {len(failed)}")
    if word_counts:
        sorted_wc = sorted(word_counts)
        n = len(sorted_wc)
        p25 = sorted_wc[int(0.25 * (n - 1))]
        p75 = sorted_wc[int(0.75 * (n - 1))]
        print(
            f"Word counts:                total={sum(word_counts):,} | "
            f"min={min(word_counts):,} | p25={p25:,} | median={int(statistics.median(word_counts)):,} | "
            f"mean={int(statistics.mean(word_counts)):,} | p75={p75:,} | max={max(word_counts):,}"
        )
    if skipped_short:
        print("\nSkipped (< min_words):")
        for u, wc, t in sorted(skipped_short, key=lambda x: x[1]):
            print(f"  [{wc:3d}w] {u}  ({t})")
    if failed:
        print("\nFailed URLs:")
        for u, err in failed:
            print(f"  {u} -> {err}")
    print(f"\nMarkdown dir: {md_dir}")
    print(f"JSONL output: {jsonl_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Anthropic Alignment & Interpretability blog posts.")
    parser.add_argument("--concurrency", type=int, default=5, help="Max concurrent HTTP requests (default: 5)")
    parser.add_argument("--min-words", type=int, default=300, help="Minimum word count to keep a post (default: 300)")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Workspace root directory (default: repo root)",
    )
    args = parser.parse_args()
    return asyncio.run(run(args.concurrency, args.min_words, args.workspace))


if __name__ == "__main__":
    sys.exit(main())
