"""Build stratified train/val/test splits, reverse-engineer messy engineer briefs,
and generate per-prompt binary eval rubrics using Claude (separate family from OpenAI judge).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

import anthropic
from src.metrics import evaluate_post_deterministic, compute_corpus_diversity

BRIEF_MODEL = "claude-sonnet-5-5"

BRIEF_SYSTEM = """You are helping construct training and evaluation data for a technical blog post writer.
Given a published human ML/AI research blog post, reverse-engineer the realistic, messy raw notes ("engineer's brief") an author would have handed a writing assistant BEFORE writing the post.

STRICT RULES:
1. Include ALL key technical facts, experimental numbers/benchmarks, equations/mechanisms, architecture details, code/API names, failure modes, and tradeoffs mentioned in the post.
2. Write the brief as rough, unpolished engineer bullet notes / outline fragments — NOT polished prose.
3. NEVER copy distinctive phrasing, metaphors, opening hooks, or sentence structures from the original post.
4. Keep `raw_notes` dense and concise (~200-400 words of tight bullet points) so every key number/mechanism fits cleanly.
5. Return ONLY valid JSON (properly escaping quotes and newlines inside strings) with this exact schema:
{
  "genre": "one of: systems_deep_dive | research_explainer | empirical_study | essay_perspective | safety_alignment",
  "audience": "concise description of intended reader",
  "angle": "1-sentence thesis / core takeaway",
  "target_words": <integer rounded to nearest 100 matching the original post length>,
  "raw_notes": "multi-line messy bullet notes with all concrete facts, numbers, mechanisms, code/math details, and tradeoffs"
}"""

RUBRIC_SYSTEM = """You are designing an anti-gaming, binary (0/1) evaluation rubric for a technical research blog post.
Given an engineer's brief and the published human reference post, produce exactly 6 concrete, verifiable, binary yes/no rubric criteria.

STRICT RULES:
- Each criterion must be independently gradable as PASS (1) or FAIL (0) with minimal ambiguity.
- Cover: (1) concrete technical grounding / exact numbers or mechanisms from the brief, (2) explaining WHY / mechanism rather than hand-waving, (3) honest discussion of limitations/tradeoffs/failure modes, (4) strong non-generic opening (no "In today's rapidly evolving AI landscape..." throat-clearing), (5) clear technical structure & pacing without repetitive AI-slop bullet templates, (6) authentic, direct researcher voice without hype or fluff.
- Make at least 3 criteria specifically tied to concrete facts/concepts in THIS brief.
- Return ONLY valid JSON: {"rubric": [{"id": "c1", "dimension": "...", "criterion": "..."}, ...]}"""

PAPER_BRIEF_SYSTEM = """You are converting an academic ML/CS paper into a realistic engineer's brief for writing an engaging 1,200-1,600 word technical research blog post (in the style of Thinking Machines Lab, Hazy Research, or Anthropic Research).
Extract the core problem, key insight/theorem/method, concrete empirical numbers/results, and real limitations into rough engineer bullet notes.
Return ONLY valid JSON:
{
  "genre": "research_explainer",
  "audience": "ML researchers and systems engineers",
  "angle": "1-sentence hook/thesis",
  "target_words": 1400,
  "raw_notes": "multi-line messy bullet notes with concrete results, mechanisms, and limitations"
}"""


def load_and_filter_blogs() -> list[dict]:
    seen = set()
    blogs = []
    for rel in ["data/clean/direct_blogs.jsonl", "data/clean/anthropic_blogs.jsonl"]:
        with open(ROOT / rel) as f:
            for line in f:
                r = json.loads(line)
                url = r["url"].rstrip("/")
                if url in seen:
                    continue
                seen.add(url)
                if 450 <= r["word_count"] <= 7500:
                    # Normalize source name for global-workspace
                    if r["source"] == "Anthropic":
                        r["source"] = "anthropic_interpretability"
                    blogs.append(r)
    return blogs


def stratified_split(blogs: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for b in blogs:
        by_source[b["source"]].append(b)
    for k in by_source:
        by_source[k].sort(key=lambda x: x["id"])
        rng.shuffle(by_source[k])

    # Target test counts per source (total 15 test, 6 val, 38 train)
    test_quota = {
        "Thinking Machines Lab": 2,
        "Hazy Research": 1,
        "Sophie L. Wang": 1,
        "anthropic_interpretability": 3,
        "anthropic_alignment": 8,
    }
    val_quota = {
        "Thinking Machines Lab": 1,
        "Hazy Research": 0,
        "Sophie L. Wang": 0,
        "anthropic_interpretability": 1,
        "anthropic_alignment": 4,
    }

    splits = {"train": [], "val": [], "test": []}
    for src, items in by_source.items():
        tq = test_quota.get(src, 0)
        vq = val_quota.get(src, 0)
        splits["test"].extend(items[:tq])
        splits["val"].extend(items[tq : tq + vq])
        splits["train"].extend(items[tq + vq :])
    return splits


def _resp_text(resp) -> str:
    return "\n".join(b.text for b in resp.content if hasattr(b, "text") and b.text).strip()


def _extract_json(text: str) -> dict:
    s = text.strip()
    candidates = []
    if "```" in s:
        for p in s.split("```"):
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{") and p.endswith("}"):
                candidates.append(p)
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1:
        candidates.append(s[start : end + 1])
    last_err = None
    for c in candidates:
        try:
            return json.loads(c, strict=False)
        except Exception as e:
            last_err = e
    raise ValueError(f"Could not parse JSON ({last_err}): {s[:200]}")


async def extract_brief(
    client: anthropic.AsyncAnthropic, sem: asyncio.Semaphore, post: dict, cache_dir: Path
) -> dict:
    cache_file = cache_dir / f"brief_{post['id']}.json"
    if cache_file.exists():
        return {**post, "brief": json.loads(cache_file.read_text())}
    body = post["text"][:32000]
    user_msg = (
        f"TITLE: {post['title']}\n"
        f"SOURCE: {post['source']}\n"
        f"WORD_COUNT: {post['word_count']}\n\n"
        f"FULL POST:\n{body}"
    )
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.messages.create(
                    model=BRIEF_MODEL,
                    max_tokens=6000,
                    system=BRIEF_SYSTEM,
                    messages=[{"role": "user", "content": user_msg}],
                )
                data = _extract_json(_resp_text(resp))
                cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))
                return {**post, "brief": data}
            except Exception as e:
                if attempt == 2:
                    raise RuntimeError(f"Failed brief for {post['id']}: {e}") from e
                await asyncio.sleep(2 * (attempt + 1))


async def extract_rubric(
    client: anthropic.AsyncAnthropic, sem: asyncio.Semaphore, post: dict, cache_dir: Path
) -> dict:
    cache_file = cache_dir / f"rubric_{post['id']}.json"
    if cache_file.exists():
        return {**post, "rubric": json.loads(cache_file.read_text())}
    body = post["text"][:24000]
    user_msg = (
        f"TITLE: {post['title']}\n"
        f"BRIEF:\n{json.dumps(post['brief'], indent=2)}\n\n"
        f"REFERENCE HUMAN POST:\n{body}"
    )
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.messages.create(
                    model=BRIEF_MODEL,
                    max_tokens=4000,
                    system=RUBRIC_SYSTEM,
                    messages=[{"role": "user", "content": user_msg}],
                )
                data = _extract_json(_resp_text(resp))
                cache_file.write_text(json.dumps(data["rubric"], ensure_ascii=False, indent=2))
                return {**post, "rubric": data["rubric"]}
            except Exception as e:
                if attempt == 2:
                    raise RuntimeError(f"Failed rubric for {post['id']}: {e}") from e
                await asyncio.sleep(2 * (attempt + 1))


async def extract_paper_brief(
    client: anthropic.AsyncAnthropic, sem: asyncio.Semaphore, paper: dict, cache_dir: Path
) -> dict:
    cache_file = cache_dir / f"paper_brief_{paper['id']}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text())
    else:
        body = paper["text"][:22000]
        user_msg = f"PAPER TITLE: {paper['title']}\nAUTHOR: {paper['author']}\nYEAR: {paper.get('year')}\n\nPAPER EXCERPT:\n{body}"
        async with sem:
            resp = await client.messages.create(
                model=BRIEF_MODEL,
                max_tokens=4500,
                system=PAPER_BRIEF_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            )
            data = _extract_json(_resp_text(resp))
            cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return {
        "id": paper["id"],
        "title": paper["title"],
        "source": paper["source"],
        "author": paper["author"],
        "url": paper["url"],
        "source_type": "paper_brief",
        "brief": data,
    }


async def main() -> None:
    out_dir = ROOT / "data" / "processed"
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    blogs = load_and_filter_blogs()
    splits = stratified_split(blogs, seed=42)
    print("Split sizes:", {k: len(v) for k, v in splits.items()})
    for k, v in splits.items():
        print(f"  {k}: {dict(Counter(r['source'] for r in v))}")

    client = anthropic.AsyncAnthropic()
    sem = asyncio.Semaphore(10)

    # 1. Extract briefs for all 59 posts in parallel
    all_items = [(split_name, item) for split_name, items in splits.items() for item in items]
    print(f"Extracting reverse-engineered briefs for {len(all_items)} posts via {BRIEF_MODEL}...")
    brief_tasks = [extract_brief(client, sem, item, cache_dir) for _, item in all_items]
    enriched_flat = await asyncio.gather(*brief_tasks)

    enriched_splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for (split_name, _), enriched in zip(all_items, enriched_flat):
        enriched["split"] = split_name
        enriched_splits[split_name].append(enriched)

    # 2. Generate binary eval rubrics for held-out test (15) + val (6)
    print("Generating 6-item binary rubrics for val & test sets...")
    val_rubric_tasks = [extract_rubric(client, sem, item, cache_dir) for item in enriched_splits["val"]]
    test_rubric_tasks = [extract_rubric(client, sem, item, cache_dir) for item in enriched_splits["test"]]
    enriched_splits["val"] = await asyncio.gather(*val_rubric_tasks)
    enriched_splits["test"] = await asyncio.gather(*test_rubric_tasks)

    # 3. Extract 6 paper-to-blog briefs (3 direct PDFs + top 3 Jacob Andreas papers)
    papers = [json.loads(l) for l in open(ROOT / "data/clean/papers.jsonl")]
    selected_papers = papers[:6]
    print(f"Extracting {len(selected_papers)} Paper->Blog stress-test / demo briefs...")
    paper_briefs = await asyncio.gather(*[extract_paper_brief(client, sem, p, cache_dir) for p in selected_papers])

    # Save everything
    for split_name, items in enriched_splits.items():
        path = out_dir / f"{split_name}.jsonl"
        with open(path, "w") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved {len(items)} items -> {path}")

    paper_path = out_dir / "paper_briefs.jsonl"
    with open(paper_path, "w") as f:
        for item in paper_briefs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(paper_briefs)} paper briefs -> {paper_path}")

    # 4. Print Human Gold deterministic baseline on test set
    test_metrics = [
        evaluate_post_deterministic(
            item["text"],
            brief=item["brief"]["raw_notes"],
            target_words=item["brief"].get("target_words", item["word_count"]),
        )
        for item in enriched_splits["test"]
    ]
    div = compute_corpus_diversity([item["text"] for item in enriched_splits["test"]])
    avg_slop = sum(m["slop_per_1k"] for m in test_metrics) / len(test_metrics)
    avg_burst = sum(m["sentence_len_burstiness"] for m in test_metrics) / len(test_metrics)
    avg_words = sum(m["word_count"] for m in test_metrics) / len(test_metrics)
    avg_bold_b = sum(m["bold_colon_bullets"] for m in test_metrics) / len(test_metrics)
    print("\n=== HUMAN GOLD TEST SET DETERMINISTIC BASELINE (n=15) ===")
    print(f"  Avg words:            {avg_words:.0f}")
    print(f"  Avg slop_per_1k:      {avg_slop:.2f}")
    print(f"  Avg bold_bullets:     {avg_bold_b:.2f}")
    print(f"  Avg burstiness:       {avg_burst:.3f}")
    print(f"  Corpus distinct-3:    {div['corpus_distinct_3']:.3f}")
    print(f"  Repeated openings:    {div['repeated_opening_trigrams']}")


if __name__ == "__main__":
    asyncio.run(main())
