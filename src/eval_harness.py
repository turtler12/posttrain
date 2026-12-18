"""4-Layer Held-Out Evaluation Harness for Technical Blog Post Writing.

- Layer 1: Deterministic metrics (anti-slop, burstiness, diversity, code validity, brief-fact recall, length ratio)
- Layer 2: Binary (0/1) prompt-specific rubric grading via independent OpenAI judge (gpt-4.1)
- Layer 3: Blind, position-swapped (AB & BA) pairwise judging + length-controlled win rate
- Judge calibration check: Human Gold vs. Base Inkling-2-Mini
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import openai

from src.metrics import compute_corpus_diversity, evaluate_post_deterministic, word_count

JUDGE_MODEL = "gpt-5.4"

RUBRIC_JUDGE_SYSTEM = """You are a notoriously tough senior editor at Thinking Machines Lab / Anthropic Research grading a technical research blog post.

Grade on two parts:
1. Five editorial dimensions on a strict 1-5 scale (use the FULL scale; 3 = competent default LLM draft; 4 = strong engineer draft needing minor polish; 5 = genuinely publication-grade human research blog prose; 1-2 = generic AI slop, shallow, or robotic memo):
   - voice_authenticity: Reads like a real researcher thinking out loud, not an AI assistant summarizing notes. Penalize robotic memo tone, buzzwords, and "In today's..." / "Let's dive in" / "It's not just X, it's Y" phrasing.
   - technical_depth: Explains WHY mechanisms work with concrete intuition, math/code/experiments, and honest limitations — not surface-level bullet recaps.
   - narrative_flow: Compelling hook and smooth, varied prose rhythm — not repetitive `**Bold:** ...` bullet lists or formulaic "In conclusion" wrap-ups.
   - brief_faithfulness: Accurately reflects the brief's concrete numbers, methods, and tradeoffs without inventing fake benchmarks.
   - publishability: Would a staff ML researcher actually forward this post to a colleague?
2. Each binary checklist criterion in the rubric (1 = PASS only if thoroughly satisfied, 0 = FAIL).

Return ONLY valid JSON:
{
  "dimensions": {
    "voice_authenticity": 1-5,
    "technical_depth": 1-5,
    "narrative_flow": 1-5,
    "brief_faithfulness": 1-5,
    "publishability": 1-5
  },
  "scores": [{"id": "c1", "pass": 0 or 1, "reason": "brief reason"}, ...]
}"""

PAIRWISE_JUDGE_SYSTEM = """You are a senior editor at a top ML research publication (Thinking Machines Lab, Hazy Research, or Anthropic Research).
Compare two anonymous technical blog post drafts (Draft A and Draft B) written from the same engineer's brief, and decide which one reads like a genuinely publishable human research blog post that a senior ML researcher would actually want to read.

CRITICAL EDITORIAL CRITERIA:
1. Authentic human research voice vs. "LLM memo/slop": Heavily prefer vivid, cohesive, human-written narrative prose with genuine technical intuition over mechanical brief-echoing, generic assistant phrasing, repetitive bold-bullet lists, or formulaic "TL;DR / Conclusion" scaffolding.
2. Technical depth & intellectual substance: Prefer drafts that explain *why* results matter, walk through mechanisms/experiments deeply, and engage honestly with limitations/tradeoffs — rather than thinly restating bullet points from the brief.
3. Ignore superficial artifacts like trailing reference/citation blocks or minor length differences; focus on prose quality, voice, depth, and publishability.
4. Do NOT favor Draft A over Draft B by position. Evaluate both equally.

Return ONLY valid JSON:
{
  "reasoning": "2-4 sentences comparing voice authenticity, technical depth, and publishability of Draft A vs Draft B",
  "winner": "A" | "B" | "TIE"
}"""


def _extract_json(text: str) -> dict[str, Any]:
    s = text.strip()
    if "```" in s:
        for p in s.split("```"):
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{") and p.endswith("}"):
                return json.loads(p)
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1:
        return json.loads(s[start : end + 1])
    raise ValueError(f"Could not parse JSON: {s[:200]}")


async def grade_rubric_one(
    client: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
    item: dict[str, Any],
    post_text: str,
) -> dict[str, Any]:
    rubric = item.get("rubric", [])
    if not rubric:
        return {"rubric_pass_rate": None, "rubric_details": []}

    user_msg = (
        f"ENGINEER'S BRIEF:\n{json.dumps(item['brief'], indent=2)}\n\n"
        f"RUBRIC CHECKLIST:\n{json.dumps(rubric, indent=2)}\n\n"
        f"DRAFT BLOG POST:\n{post_text[:28000]}"
    )
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=JUDGE_MODEL,
                    temperature=0.0,
                    max_completion_tokens=1100,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": RUBRIC_JUDGE_SYSTEM},
                        {"role": "user", "content": user_msg},
                    ],
                )
                data = _extract_json(resp.choices[0].message.content or "{}")
                scores = data.get("scores", [])
                dims = data.get("dimensions", {})
                passes = sum(1 for s in scores if int(s.get("pass", 0)) == 1)
                rate = round(passes / max(len(rubric), 1), 3)
                dim_vals = [float(v) for v in dims.values() if isinstance(v, (int, float))]
                editorial_score = round(sum(dim_vals) / len(dim_vals), 3) if dim_vals else None
                return {
                    "rubric_pass_rate": rate,
                    "editorial_score": editorial_score,
                    "dimensions": dims,
                    "rubric_details": scores,
                }
            except Exception as e:
                if attempt == 2:
                    return {"rubric_pass_rate": None, "rubric_error": str(e)}
                await asyncio.sleep(2 * (attempt + 1))
    return {"rubric_pass_rate": None, "rubric_details": []}


async def evaluate_predictions(
    items: list[dict[str, Any]],
    predictions: dict[str, str],
    *,
    run_rubric_judge: bool = True,
    max_concurrency: int = 10,
) -> dict[str, Any]:
    """Evaluate a model's predictions on a dataset split (Layer 1 + Layer 2)."""
    per_item: list[dict[str, Any]] = []
    texts: list[str] = []

    for item in items:
        pid = item["id"]
        text = predictions.get(pid, "")
        texts.append(text)
        det = evaluate_post_deterministic(
            text,
            brief=item["brief"]["raw_notes"],
            target_words=item["brief"].get("target_words", item.get("word_count")),
        )
        per_item.append({"id": pid, "source": item.get("source"), "deterministic": det})

    if run_rubric_judge:
        client = openai.AsyncOpenAI()
        sem = asyncio.Semaphore(max_concurrency)
        rubric_res = await asyncio.gather(
            *[grade_rubric_one(client, sem, item, predictions.get(item["id"], "")) for item in items]
        )
        for row, rres in zip(per_item, rubric_res):
            row["rubric"] = rres

    # Aggregate summary
    def _mean(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None]
        return round(sum(clean) / len(clean), 3) if clean else None

    det_list = [r["deterministic"] for r in per_item]
    summary = {
        "n": len(items),
        "avg_words": _mean([d["word_count"] for d in det_list]),
        "avg_length_ratio": _mean([d.get("length_ratio") for d in det_list]),
        "in_length_band_rate": _mean([1.0 if d.get("in_length_band") else 0.0 for d in det_list if "in_length_band" in d]),
        "avg_slop_per_1k": _mean([d["slop_per_1k"] for d in det_list]),
        "avg_bold_colon_bullets": _mean([d["bold_colon_bullets"] for d in det_list]),
        "avg_burstiness": _mean([d["sentence_len_burstiness"] for d in det_list]),
        "avg_distinct_3": _mean([d["distinct_3"] for d in det_list]),
        "avg_metric_recall": _mean([d.get("brief_metric_recall") for d in det_list]),
        "avg_novel_metrics": _mean([d.get("novel_metric_count") for d in det_list]),
        "python_valid_rate": _mean([d.get("python_valid_rate") for d in det_list]),
        **compute_corpus_diversity(texts),
    }
    if run_rubric_judge:
        summary["rubric_pass_rate"] = _mean([r["rubric"].get("rubric_pass_rate") for r in per_item])
        summary["editorial_score_5pt"] = _mean([r["rubric"].get("editorial_score") for r in per_item])
        for dim in ["voice_authenticity", "technical_depth", "narrative_flow", "brief_faithfulness", "publishability"]:
            summary[f"dim_{dim}"] = _mean([r["rubric"].get("dimensions", {}).get(dim) for r in per_item])

    return {"summary": summary, "per_item": per_item}


async def _pairwise_call(
    client: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
    brief: dict[str, Any],
    draft_a: str,
    draft_b: str,
) -> dict[str, Any]:
    user_msg = (
        f"ENGINEER'S BRIEF:\n{json.dumps(brief, indent=2)}\n\n"
        f"=== DRAFT A ===\n{draft_a[:20000]}\n\n"
        f"=== DRAFT B ===\n{draft_b[:20000]}"
    )
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=JUDGE_MODEL,
                    temperature=0.0,
                    max_completion_tokens=450,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": PAIRWISE_JUDGE_SYSTEM},
                        {"role": "user", "content": user_msg},
                    ],
                )
                return _extract_json(resp.choices[0].message.content or "{}")
            except Exception as e:
                if attempt == 2:
                    return {"winner": "TIE", "reasoning": f"error: {e}"}
                await asyncio.sleep(2 * (attempt + 1))
    return {"winner": "TIE", "reasoning": "fallback"}


def _length_controlled_win_rate(outcomes: list[tuple[float, float]]) -> float | None:
    """Estimate win rate at zero length difference via simple IRLS logistic regression.

    outcomes: list of (y in {0.0, 0.5, 1.0}, log_len_ratio = log((len_cand+1)/(len_ref+1))).
    """
    if len(outcomes) < 4:
        return None
    # Fit P(win) = sigmoid(b0 + b1 * x) with tiny L2 regularization
    b0, b1 = 0.0, 0.0
    reg = 0.1
    for _ in range(30):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for y, x in outcomes:
            p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, b0 + b1 * x))))
            w = max(p * (1.0 - p), 1e-6)
            g0 += y - p
            g1 += (y - p) * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
        g1 -= reg * b1
        h11 += reg
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        db0 = (h11 * g0 - h01 * g1) / det
        db1 = (-h01 * g0 + h00 * g1) / det
        b0 += db0
        b1 += db1
        if abs(db0) + abs(db1) < 1e-6:
            break
    lc_wr = 1.0 / (1.0 + math.exp(-b0))
    return round(lc_wr, 3)


async def evaluate_pairwise(
    items: list[dict[str, Any]],
    cand_preds: dict[str, str],
    ref_preds: dict[str, str],
    *,
    cand_name: str,
    ref_name: str,
    max_concurrency: int = 10,
) -> dict[str, Any]:
    """Blind, position-swapped (AB + BA) pairwise comparison with length-controlled win rate."""
    client = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(max_concurrency)

    ab_tasks = [_pairwise_call(client, sem, it["brief"], cand_preds[it["id"]], ref_preds[it["id"]]) for it in items]
    ba_tasks = [_pairwise_call(client, sem, it["brief"], ref_preds[it["id"]], cand_preds[it["id"]]) for it in items]
    ab_res, ba_res = await asyncio.gather(asyncio.gather(*ab_tasks), asyncio.gather(*ba_tasks))

    wins = losses = ties = consistent = 0
    lc_data: list[tuple[float, float]] = []
    details: list[dict[str, Any]] = []

    for it, ab, ba in zip(items, ab_res, ba_res):
        pid = it["id"]
        w_ab = ab.get("winner", "TIE").upper()
        w_ba = ba.get("winner", "TIE").upper()
        # Map to candidate perspective: +1 cand wins, -1 ref wins, 0 tie
        s_ab = 1 if w_ab == "A" else (-1 if w_ab == "B" else 0)
        s_ba = 1 if w_ba == "B" else (-1 if w_ba == "A" else 0)
        if s_ab == s_ba:
            consistent += 1
        total = s_ab + s_ba
        if total > 0:
            outcome = "WIN"
            y = 1.0
            wins += 1
        elif total < 0:
            outcome = "LOSS"
            y = 0.0
            losses += 1
        else:
            outcome = "TIE"
            y = 0.5
            ties += 1

        lc = word_count(cand_preds[pid])
        lr = word_count(ref_preds[pid])
        lc_data.append((y, math.log((lc + 1.0) / (lr + 1.0))))
        details.append(
            {
                "id": pid,
                "outcome": outcome,
                "ab_winner": w_ab,
                "ba_winner": w_ba,
                "cand_words": lc,
                "ref_words": lr,
                "ab_reason": ab.get("reasoning", ""),
                "ba_reason": ba.get("reasoning", ""),
            }
        )

    n = max(len(items), 1)
    raw_win_rate = round((wins + 0.5 * ties) / n, 3)
    return {
        "cand_name": cand_name,
        "ref_name": ref_name,
        "n": len(items),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "raw_win_rate": raw_win_rate,
        "length_controlled_win_rate": _length_controlled_win_rate(lc_data),
        "position_consistency": round(consistent / n, 3),
        "details": details,
    }
