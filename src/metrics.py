"""Deterministic, un-gameable metrics for technical blog post evaluation."""

from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from typing import Any

# Common LLM writing clichés / "AI slop" tells (lowercased regexes)
SLOP_PHRASES: list[tuple[str, str]] = [
    ("delve", r"\bdelv(?:e|es|ing|ed)\b"),
    ("tapestry", r"\btapestry\b"),
    ("testament", r"\ba testament to\b"),
    ("fast_paced", r"\bin today'?s (?:fast-paced|rapidly evolving|modern|digital)\b"),
    ("dive_in", r"\blet'?s dive (?:in|into|deep)\b"),
    ("game_changer", r"\bgame[- ]changer\b"),
    ("paradigm_shift", r"\bparadigm shift\b"),
    ("cutting_edge", r"\bcutting[- ]edge\b"),
    ("revolutionary", r"\brevolutionary\b|\brevolutioniz(?:e|ing)\b"),
    ("unlock_potential", r"\bunlock(?:ing)? (?:the )?(?:full )?(?:potential|power)\b"),
    ("in_conclusion", r"\bin conclusion\b|\bto sum(?:marize| up)\b"),
    ("worth_noting", r"\bit(?:'s| is) worth noting\b"),
    ("needless_to_say", r"\bneedless to say\b"),
    ("at_its_core", r"\bat its core\b"),
    ("seamlessly", r"\bseamless(?:ly)?\b"),
    ("robust", r"\brobust\b"),
    ("leverage", r"\bleverag(?:e|es|ing|ed)\b"),
    ("furthermore_moreover", r"\b(?:furthermore|moreover|additionally),"),
    ("crucially_importantly", r"\b(?:crucially|importantly|notably),"),
    ("not_just_but", r"\bnot (?:just|only|merely) [^.,;]{3,60},? but (?:also )?\b"),
    ("imagine_world", r"\bimagine a world\b"),
    ("enter_x", r"(?:^|\n)enter [A-Z][a-zA-Z0-9_-]+[\.:!]"),
]

COMPILED_SLOP = [(name, re.compile(pat, re.IGNORECASE)) for name, pat in SLOP_PHRASES]

BOLD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+\*\*[^*]{2,60}:\*\*")
ANY_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+\.)\s+")
HEADING_RE = re.compile(r"(?m)^#{1,6}\s+(.+)$")
CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\n]{2,60})`")
METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*(?:%|ms|s|us|μs|ns|GB|MB|KB|TB|B|M|K|x|×|bit|bits|-bit|tok/s|TFLOPS|GHz|Hz|k|m))\b",
    re.IGNORECASE,
)
PLAIN_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`])")


def strip_code_blocks(text: str) -> str:
    return CODE_BLOCK_RE.sub("\n", text)


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def compute_slop_metrics(text: str) -> dict[str, Any]:
    prose = strip_code_blocks(text)
    words = max(word_count(prose), 1)
    hits: dict[str, int] = {}
    total_hits = 0
    for name, pat in COMPILED_SLOP:
        c = len(pat.findall(prose))
        if c > 0:
            hits[name] = c
            total_hits += c

    bold_bullets = len(BOLD_BULLET_RE.findall(prose))
    total_bullets = len(ANY_BULLET_RE.findall(prose))
    em_dashes = prose.count("—") + prose.count(" -- ")

    # Formulaic conclusion heading check
    headings = [h.strip().lower() for h in HEADING_RE.findall(prose)]
    has_generic_conclusion = any(
        h in {"conclusion", "summary", "in conclusion", "wrapping up", "final thoughts"}
        for h in headings[-2:]
    )

    # Composite slop rate per 1k prose words
    # Penalize phrases (1.0 each), bold-colon bullets (0.5 each), excessive em-dashes (>4/1k), generic conclusion (+1.0)
    excess_em_dashes = max(0.0, em_dashes - (4.0 * words / 1000.0))
    raw_slop = total_hits + 0.5 * bold_bullets + 0.25 * excess_em_dashes + (1.0 if has_generic_conclusion else 0.0)
    slop_per_1k = round(1000.0 * raw_slop / words, 2)

    return {
        "slop_phrase_hits": total_hits,
        "slop_breakdown": hits,
        "bold_colon_bullets": bold_bullets,
        "total_bullets": total_bullets,
        "em_dashes_per_1k": round(1000.0 * em_dashes / words, 2),
        "has_generic_conclusion": has_generic_conclusion,
        "slop_per_1k": slop_per_1k,
    }


def compute_style_metrics(text: str) -> dict[str, Any]:
    prose = strip_code_blocks(text)
    # Remove markdown headings for sentence stats
    prose_no_h = HEADING_RE.sub("", prose)
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(prose_no_h) if len(s.strip().split()) >= 3]
    sent_lens = [len(s.split()) for s in sentences]
    if len(sent_lens) >= 2:
        mean_len = sum(sent_lens) / len(sent_lens)
        var = sum((x - mean_len) ** 2 for x in sent_lens) / len(sent_lens)
        std_len = math.sqrt(var)
        burstiness = round(std_len / max(mean_len, 1e-6), 3)
    else:
        mean_len = sent_lens[0] if sent_lens else 0.0
        std_len = 0.0
        burstiness = 0.0

    tokens = re.findall(r"[a-z0-9']+", prose.lower())
    n = max(len(tokens), 1)
    bigrams = list(zip(tokens, tokens[1:]))
    trigrams = list(zip(tokens, tokens[1:], tokens[2:]))
    distinct_2 = round(len(set(bigrams)) / max(len(bigrams), 1), 3)
    distinct_3 = round(len(set(trigrams)) / max(len(trigrams), 1), 3)

    headings = HEADING_RE.findall(text)
    paragraphs = [p.strip() for p in prose.split("\n\n") if p.strip() and not p.strip().startswith("#")]

    return {
        "word_count": word_count(text),
        "prose_word_count": word_count(prose),
        "num_headings": len(headings),
        "num_paragraphs": len(paragraphs),
        "mean_sentence_len": round(mean_len, 1),
        "sentence_len_burstiness": burstiness,
        "distinct_2": distinct_2,
        "distinct_3": distinct_3,
    }


def compute_code_metrics(text: str) -> dict[str, Any]:
    blocks = CODE_BLOCK_RE.findall(text)
    py_total = 0
    py_valid = 0
    json_total = 0
    json_valid = 0
    for lang, code in blocks:
        lang_l = lang.strip().lower()
        code_s = code.strip()
        if not code_s:
            continue
        if lang_l in {"python", "py"}:
            py_total += 1
            try:
                ast.parse(code_s)
                py_valid += 1
            except SyntaxError:
                pass
        elif lang_l == "json":
            json_total += 1
            try:
                json.loads(code_s)
                json_valid += 1
            except json.JSONDecodeError:
                pass
    return {
        "code_blocks": len(blocks),
        "python_blocks": py_total,
        "python_valid_rate": round(py_valid / py_total, 3) if py_total else None,
        "json_blocks": json_total,
        "json_valid_rate": round(json_valid / json_total, 3) if json_total else None,
    }


def _normalize_metric(m: str) -> str:
    return re.sub(r"\s+", "", m.lower()).replace("×", "x")


def compute_grounding_metrics(brief: str, post: str) -> dict[str, Any]:
    brief_metrics = {_normalize_metric(m) for m in METRIC_RE.findall(brief)}
    post_metrics = {_normalize_metric(m) for m in METRIC_RE.findall(post)}
    post_nums = set(PLAIN_NUMBER_RE.findall(post))

    matched_metrics = 0
    for bm in brief_metrics:
        num_part = re.match(r"\d+(?:\.\d+)?", bm)
        if bm in post_metrics or (num_part and num_part.group(0) in post_nums):
            matched_metrics += 1

    metric_recall = round(matched_metrics / len(brief_metrics), 3) if brief_metrics else None

    # Check inline code / technical terms from brief
    brief_terms = {t.strip().lower() for t in INLINE_CODE_RE.findall(brief) if len(t.strip()) >= 3}
    post_lower = post.lower()
    term_hits = sum(1 for t in brief_terms if t in post_lower)
    term_recall = round(term_hits / len(brief_terms), 3) if brief_terms else None

    # Novel metrics invented in post that don't appear in brief
    brief_nums = set(PLAIN_NUMBER_RE.findall(brief))
    novel_metrics = []
    for pm in post_metrics:
        num_part = re.match(r"\d+(?:\.\d+)?", pm)
        if pm not in brief_metrics and (not num_part or num_part.group(0) not in brief_nums):
            novel_metrics.append(pm)

    return {
        "brief_metric_count": len(brief_metrics),
        "brief_metric_recall": metric_recall,
        "brief_term_count": len(brief_terms),
        "brief_term_recall": term_recall,
        "novel_metric_count": len(novel_metrics),
    }


def evaluate_post_deterministic(
    post: str,
    brief: str | None = None,
    target_words: int | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    res.update(compute_slop_metrics(post))
    res.update(compute_style_metrics(post))
    res.update(compute_code_metrics(post))
    if brief:
        res.update(compute_grounding_metrics(brief, post))
    if target_words and target_words > 0:
        ratio = res["word_count"] / target_words
        res["target_word_count"] = target_words
        res["length_ratio"] = round(ratio, 3)
        res["in_length_band"] = 0.70 <= ratio <= 1.35
    return res


def compute_corpus_diversity(posts: list[str]) -> dict[str, Any]:
    """Detect style collapse across a model's held-out outputs."""
    if not posts:
        return {}
    all_trigrams: list[tuple[str, str, str]] = []
    opening_trigrams: Counter[tuple[str, str, str]] = Counter()
    for p in posts:
        prose = HEADING_RE.sub("", strip_code_blocks(p))
        toks = re.findall(r"[a-z0-9']+", prose.lower())
        tris = list(zip(toks, toks[1:], toks[2:]))
        all_trigrams.extend(tris)
        for t in tris[:20]:
            opening_trigrams[t] += 1

    corpus_distinct_3 = round(len(set(all_trigrams)) / max(len(all_trigrams), 1), 3)
    repeated_openings = sum(1 for _, c in opening_trigrams.items() if c >= 3)
    return {
        "corpus_distinct_3": corpus_distinct_3,
        "repeated_opening_trigrams": repeated_openings,
    }
