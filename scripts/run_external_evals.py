"""Unified evaluation runner for the 3 frozen external English benchmarks:
  1. writingbench   — WritingBench Academic & Engineering (n=100 EN, 5 query-specific 1-10 criteria)
  2. arena_hard     — Arena-Hard-Auto v0.1 (n=100 EN, blind AB/BA pairwise vs reference + LC win rate)
  3. longbench_write — LongBench-Write (n=59 EN, official Length Score S_l + Quality Score S_q)

Outputs cached predictions & eval JSONs to outputs/evals/external/<benchmark>/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

import openai

from src.eval_harness import _extract_json, _length_controlled_win_rate
from src.metrics import compute_corpus_diversity, evaluate_post_deterministic, word_count
from src.prompts import PROMPT_ENGINEERED_SYSTEM_PROMPT, PROMPT_REGISTRY, resolve_system_prompt
from src.tinker_utils import (
    DEFAULT_BASE_MODEL,
    create_sampling_client,
    get_inkling_renderer,
    sample_batch_async,
)

BENCH_FILES = {
    "writingbench": ROOT / "data" / "benchmarks" / "writingbench_acad_eng_en.jsonl",
    "arena_hard": ROOT / "data" / "benchmarks" / "arena_hard_100.jsonl",
    "longbench_write": ROOT / "data" / "benchmarks" / "longbench_write_en.jsonl",
}

BENCH_MAX_TOKENS = {
    "writingbench": 3000,
    "arena_hard": 2400,
    "longbench_write": 7500,
}

WB_JUDGE_SYSTEM = """You are an expert academic and engineering writing evaluator.
Given a user writing prompt, a model's response, and a 5-item query-specific scoring rubric (each criterion scored 1 to 10), score the response strictly and accurately on every criterion.
Return ONLY valid JSON:
{
  "scores": [
    {"name": "<criterion name>", "score": <integer 1-10>, "reason": "<1 concise sentence>"}
  ]
}"""

AH_JUDGE_SYSTEM = """You are an impartial, rigorous expert judge evaluating two AI assistant responses (Assistant A and Assistant B) to a challenging user prompt.
Evaluate accuracy, technical depth, completeness, clarity, and instruction-following. Do NOT favor either assistant by position or sheer verbosity.
Choose one of 5 verdicts:
- "A>>B": Assistant A is significantly better
- "A>B": Assistant A is slightly better
- "A=B": Tie / roughly equal
- "B>A": Assistant B is slightly better
- "B>>A": Assistant B is significantly better

Return ONLY valid JSON:
{
  "reasoning": "<2-3 concise sentences>",
  "verdict": "A>>B" | "A>B" | "A=B" | "B>A" | "B>>A"
}"""

LBW_JUDGE_SYSTEM = """You are an expert editor evaluating a long-form writing response against a user prompt.
Score the response on a strict 1-5 scale across six dimensions:
- relevance: Directly addresses the prompt and requirements
- accuracy: Factually sound and internally consistent
- coherence: Well-structured and logically organized over the full length
- clarity: Clear, readable prose without filler or repetition loops
- depth: Substantive detail rather than padded fluff
- reading_experience: Engaging, natural voice without robotic AI clichés

Return ONLY valid JSON:
{
  "relevance": 1-5,
  "accuracy": 1-5,
  "coherence": 1-5,
  "clarity": 1-5,
  "depth": 1-5,
  "reading_experience": 1-5
}"""


def load_bench(name: str, limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in open(BENCH_FILES[name])]
    return rows[:limit] if limit else rows


def build_ext_messages(prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
    if system_prompt:
        return [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
    return [{"role": "user", "content": prompt}]


def longbench_length_score(gen_words: int, target_words: int) -> float:
    """Official LongBench-Write length adherence score S_l in [0, 100]."""
    if not target_words or target_words <= 0:
        return 100.0
    if gen_words <= 0:
        return 0.0
    if gen_words > target_words:
        score = 100.0 * max(0.0, 1.0 - (gen_words / target_words - 1.0) / 3.0)
    else:
        score = 100.0 * max(0.0, 1.0 - (target_words / gen_words - 1.0) / 3.0)
    return round(score, 2)


async def generate_predictions(
    items: list[dict[str, Any]],
    *,
    benchmark: str,
    model_type: str,
    model_id: str,
    effort: float,
    prompt_name: str | None = None,
    temperature: float = 0.7,
    max_concurrency: int = 16,
) -> dict[str, dict[str, Any]]:
    default_prompt = PROMPT_ENGINEERED_SYSTEM_PROMPT if model_type == "tinker_prompted" else None
    sys_prompt = resolve_system_prompt(prompt_name, default=default_prompt)
    convs = [build_ext_messages(it["prompt"], sys_prompt) for it in items]
    is_ckpt = model_id.startswith("tinker://")
    client = create_sampling_client(
        model_path=model_id if is_ckpt else None,
        base_model=DEFAULT_BASE_MODEL if is_ckpt else model_id,
    )
    renderer = get_inkling_renderer()
    outs = await sample_batch_async(
        client,
        renderer,
        convs,
        effort=effort,
        max_tokens=BENCH_MAX_TOKENS[benchmark],
        temperature=temperature,
        num_samples=1,
        max_concurrency=max_concurrency,
    )
    return {it["id"]: {"id": it["id"], **o[0]} for it, o in zip(items, outs)}


async def judge_writingbench(
    items: list[dict[str, Any]],
    preds: dict[str, str],
    *,
    judge_model: str,
    max_concurrency: int = 20,
) -> dict[str, Any]:
    client = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(max_concurrency)

    async def _one(it: dict[str, Any]) -> dict[str, Any]:
        text = preds.get(it["id"], "")
        det = evaluate_post_deterministic(text)
        checklist = it.get("checklist", [])
        user_msg = (
            f"PROMPT:\n{it['prompt'][:12000]}\n\n"
            f"RUBRIC CRITERIA (score each 1-10):\n{json.dumps(checklist, indent=2)[:8000]}\n\n"
            f"MODEL RESPONSE:\n{text[:18000]}"
        )
        scores_out = []
        mean_score = None
        async with sem:
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(
                        model=judge_model,
                        temperature=0.0,
                        max_completion_tokens=700,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": WB_JUDGE_SYSTEM},
                            {"role": "user", "content": user_msg},
                        ],
                    )
                    data = _extract_json(resp.choices[0].message.content or "{}")
                    scores_out = data.get("scores", [])
                    vals = [float(s["score"]) for s in scores_out if isinstance(s.get("score"), (int, float))]
                    mean_score = round(sum(vals) / len(vals), 3) if vals else None
                    break
                except Exception as e:
                    if attempt == 2:
                        scores_out = [{"error": str(e)}]
                    else:
                        await asyncio.sleep(2 * (attempt + 1))
        return {
            "id": it["id"],
            "domain2": it.get("domain2", ""),
            "wb_score_10pt": mean_score,
            "criteria_scores": scores_out,
            "word_count": det["word_count"],
            "slop_per_1k": det["slop_per_1k"],
            "bold_colon_bullets": det["bold_colon_bullets"],
        }

    per_item = await asyncio.gather(*[_one(it) for it in items])
    valid_scores = [r["wb_score_10pt"] for r in per_item if r["wb_score_10pt"] is not None]
    div = compute_corpus_diversity([preds.get(it["id"], "") for it in items])
    summary = {
        "benchmark": "writingbench_acad_eng_en",
        "n": len(items),
        "judge_model": judge_model,
        "wb_score_10pt": round(sum(valid_scores) / max(len(valid_scores), 1), 3),
        "avg_words": round(sum(r["word_count"] for r in per_item) / max(len(per_item), 1), 1),
        "avg_slop_per_1k": round(sum(r["slop_per_1k"] for r in per_item) / max(len(per_item), 1), 3),
        "avg_bold_colon_bullets": round(sum(r["bold_colon_bullets"] for r in per_item) / max(len(per_item), 1), 3),
        **div,
    }
    return {"summary": summary, "per_item": per_item}


async def judge_longbench_write(
    items: list[dict[str, Any]],
    preds: dict[str, str],
    *,
    judge_model: str,
    max_concurrency: int = 20,
) -> dict[str, Any]:
    client = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(max_concurrency)

    async def _one(it: dict[str, Any]) -> dict[str, Any]:
        text = preds.get(it["id"], "")
        det = evaluate_post_deterministic(text)
        target_len = int(it.get("length") or 0)
        s_l = longbench_length_score(det["word_count"], target_len)

        user_msg = (
            f"PROMPT (target length ~{target_len} words):\n{it['prompt'][:6000]}\n\n"
            f"MODEL RESPONSE ({det['word_count']} words):\n{text[:22000]}"
        )
        dims: dict[str, Any] = {}
        s_q = None
        async with sem:
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(
                        model=judge_model,
                        temperature=0.0,
                        max_completion_tokens=300,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": LBW_JUDGE_SYSTEM},
                            {"role": "user", "content": user_msg},
                        ],
                    )
                    dims = _extract_json(resp.choices[0].message.content or "{}")
                    vals = [float(v) for v in dims.values() if isinstance(v, (int, float))]
                    # Official LongBench-Write normalizes 1-5 mean to 0-100 scale
                    s_q = round((sum(vals) / len(vals)) * 20.0, 2) if vals else None
                    break
                except Exception as e:
                    if attempt == 2:
                        dims = {"error": str(e)}
                    else:
                        await asyncio.sleep(2 * (attempt + 1))

        return {
            "id": it["id"],
            "target_words": target_len,
            "word_count": det["word_count"],
            "length_score_Sl": s_l,
            "quality_score_Sq": s_q,
            "dimensions": dims,
            "slop_per_1k": det["slop_per_1k"],
        }

    per_item = await asyncio.gather(*[_one(it) for it in items])
    sl_vals = [r["length_score_Sl"] for r in per_item]
    sq_vals = [r["quality_score_Sq"] for r in per_item if r["quality_score_Sq"] is not None]
    mean_sl = round(sum(sl_vals) / max(len(sl_vals), 1), 2)
    mean_sq = round(sum(sq_vals) / max(len(sq_vals), 1), 2)

    # Bucketed length score
    buckets = {"0-500": [], "500-2000": [], "2000-4000": [], "4000+": []}
    for r in per_item:
        tw = r["target_words"]
        if tw <= 500:
            buckets["0-500"].append(r["length_score_Sl"])
        elif tw <= 2000:
            buckets["500-2000"].append(r["length_score_Sl"])
        elif tw <= 4000:
            buckets["2000-4000"].append(r["length_score_Sl"])
        else:
            buckets["4000+"].append(r["length_score_Sl"])

    summary = {
        "benchmark": "longbench_write_en",
        "n": len(items),
        "judge_model": judge_model,
        "length_score_Sl": mean_sl,
        "quality_score_Sq": mean_sq,
        "overall_score": round(0.5 * (mean_sl + mean_sq), 2),
        "Sl_by_bucket": {k: round(sum(v) / max(len(v), 1), 2) for k, v in buckets.items() if v},
        "avg_words": round(sum(r["word_count"] for r in per_item) / max(len(per_item), 1), 1),
        "avg_slop_per_1k": round(sum(r["slop_per_1k"] for r in per_item) / max(len(per_item), 1), 3),
    }
    return {"summary": summary, "per_item": per_item}


VERDICT_TO_SCORE = {"A>>B": 2, "A>B": 1, "A=B": 0, "B>A": -1, "B>>A": -2}


async def judge_arena_hard_pairwise(
    items: list[dict[str, Any]],
    cand_preds: dict[str, str],
    ref_preds: dict[str, str],
    *,
    cand_name: str,
    ref_name: str,
    judge_model: str,
    max_concurrency: int = 20,
) -> dict[str, Any]:
    client = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(max_concurrency)

    async def _call(prompt: str, a: str, b: str) -> dict[str, Any]:
        user_msg = (
            f"USER PROMPT:\n{prompt[:10000]}\n\n"
            f"=== ASSISTANT A ===\n{a[:14000]}\n\n"
            f"=== ASSISTANT B ===\n{b[:14000]}"
        )
        async with sem:
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(
                        model=judge_model,
                        temperature=0.0,
                        max_completion_tokens=300,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": AH_JUDGE_SYSTEM},
                            {"role": "user", "content": user_msg},
                        ],
                    )
                    return _extract_json(resp.choices[0].message.content or "{}")
                except Exception as e:
                    if attempt == 2:
                        return {"verdict": "A=B", "reasoning": f"error: {e}"}
                    await asyncio.sleep(2 * (attempt + 1))
        return {"verdict": "A=B", "reasoning": "fallback"}

    ab_tasks = [_call(it["prompt"], cand_preds[it["id"]], ref_preds[it["id"]]) for it in items]
    ba_tasks = [_call(it["prompt"], ref_preds[it["id"]], cand_preds[it["id"]]) for it in items]
    ab_res, ba_res = await asyncio.gather(asyncio.gather(*ab_tasks), asyncio.gather(*ba_tasks))

    wins = losses = ties = consistent = 0
    lc_data: list[tuple[float, float]] = []
    details: list[dict[str, Any]] = []

    for it, ab, ba in zip(items, ab_res, ba_res):
        pid = it["id"]
        v_ab = str(ab.get("verdict", "A=B")).strip()
        v_ba = str(ba.get("verdict", "A=B")).strip()
        # From candidate's perspective: in AB cand=A (+), in BA cand=B (-)
        s_ab = VERDICT_TO_SCORE.get(v_ab, 0)
        s_ba = -VERDICT_TO_SCORE.get(v_ba, 0)
        if (s_ab > 0 and s_ba > 0) or (s_ab < 0 and s_ba < 0) or (s_ab == 0 and s_ba == 0):
            consistent += 1
        total = s_ab + s_ba
        if total > 0:
            outcome, y, wins = "WIN", 1.0, wins + 1
        elif total < 0:
            outcome, y, losses = "LOSS", 0.0, losses + 1
        else:
            outcome, y, ties = "TIE", 0.5, ties + 1

        lc = word_count(cand_preds[pid])
        lr = word_count(ref_preds[pid])
        lc_data.append((y, math.log((lc + 1.0) / (lr + 1.0))))
        details.append(
            {
                "id": pid,
                "outcome": outcome,
                "ab_verdict": v_ab,
                "ba_verdict": v_ba,
                "cand_words": lc,
                "ref_words": lr,
            }
        )

    n = max(len(items), 1)
    return {
        "benchmark": "arena_hard_auto",
        "cand_name": cand_name,
        "ref_name": ref_name,
        "judge_model": judge_model,
        "n": len(items),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "raw_win_rate": round((wins + 0.5 * ties) / n, 3),
        "length_controlled_win_rate": _length_controlled_win_rate(lc_data),
        "position_consistency": round(consistent / n, 3),
        "details": details,
    }


async def run_one_benchmark(args: argparse.Namespace, bench: str) -> None:
    items = load_bench(bench, limit=args.limit)
    out_dir = ROOT / "outputs" / "evals" / "external" / bench
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / f"{args.name}_preds.jsonl"

    if preds_path.exists() and not args.force_regen:
        print(f"[{bench}] Loading cached predictions from {preds_path}")
        preds_meta = {r["id"]: r for r in (json.loads(l) for l in open(preds_path))}
    else:
        print(f"[{bench}] Generating {len(items)} responses for {args.name} ({args.model_type}: {args.model_id}, effort={args.effort})...")
        preds_meta = await generate_predictions(
            items,
            benchmark=bench,
            model_type=args.model_type,
            model_id=args.model_id,
            effort=args.effort,
            prompt_name=args.prompt_name,
        )
        with open(preds_path, "w") as f:
            for it in items:
                f.write(json.dumps(preds_meta[it["id"]], ensure_ascii=False) + "\n")
        print(f"[{bench}] Saved predictions -> {preds_path}")

    preds_text = {k: v["text"] for k, v in preds_meta.items()}

    if args.gen_only:
        return

    if bench == "writingbench":
        res = await judge_writingbench(items, preds_text, judge_model=args.judge_model)
        eval_path = out_dir / f"{args.name}_eval.json"
        eval_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\n=== [{bench}] {args.name} ===")
        print(json.dumps(res["summary"], indent=2))

    elif bench == "longbench_write":
        res = await judge_longbench_write(items, preds_text, judge_model=args.judge_model)
        eval_path = out_dir / f"{args.name}_eval.json"
        eval_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\n=== [{bench}] {args.name} ===")
        print(json.dumps(res["summary"], indent=2))

    elif bench == "arena_hard":
        # Always save deterministic stats; run pairwise if --compare-to provided
        det_rows = [evaluate_post_deterministic(preds_text[it["id"]]) for it in items]
        det_summary = {
            "benchmark": "arena_hard_auto",
            "n": len(items),
            "avg_words": round(sum(d["word_count"] for d in det_rows) / max(len(det_rows), 1), 1),
            "avg_slop_per_1k": round(sum(d["slop_per_1k"] for d in det_rows) / max(len(det_rows), 1), 3),
        }
        (out_dir / f"{args.name}_det.json").write_text(json.dumps(det_summary, indent=2))
        print(f"\n=== [{bench}] {args.name} deterministic ===")
        print(json.dumps(det_summary, indent=2))

        for ref_name in args.compare_to:
            ref_path = out_dir / f"{ref_name}_preds.jsonl"
            if not ref_path.exists():
                print(f"[{bench}] WARNING: {ref_path} not found, skipping pairwise.")
                continue
            ref_text = {r["id"]: r["text"] for r in (json.loads(l) for l in open(ref_path))}
            pw = await judge_arena_hard_pairwise(
                items,
                preds_text,
                ref_text,
                cand_name=args.name,
                ref_name=ref_name,
                judge_model=args.judge_model,
            )
            pw_path = out_dir / f"pairwise_{args.name}_vs_{ref_name}.json"
            pw_path.write_text(json.dumps(pw, indent=2, ensure_ascii=False))
            print(
                f"  [{bench}] {args.name} vs {ref_name}: W={pw['wins']} L={pw['losses']} T={pw['ties']} | "
                f"Raw WR={pw['raw_win_rate']:.3f} | LC WR={pw['length_controlled_win_rate']} | "
                f"PosCons={pw['position_consistency']:.3f}"
            )


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-type", required=True, choices=["tinker", "tinker_prompted"])
    ap.add_argument("--model-id", default=DEFAULT_BASE_MODEL)
    ap.add_argument(
        "--benchmarks",
        nargs="+",
        default=["writingbench", "arena_hard", "longbench_write"],
        choices=["writingbench", "arena_hard", "longbench_write"],
    )
    ap.add_argument("--effort", type=float, default=0.25)
    ap.add_argument(
        "--prompt-name",
        default=None,
        choices=sorted(PROMPT_REGISTRY.keys()) + ["none"],
        help="Optional named system prompt from PROMPT_REGISTRY (overrides model-type default)",
    )
    ap.add_argument("--judge-model", default="gpt-4.1")
    ap.add_argument("--compare-to", action="append", default=[])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--force-regen", action="store_true")
    args = ap.parse_args()

    for bench in args.benchmarks:
        await run_one_benchmark(args, bench)


if __name__ == "__main__":
    asyncio.run(main())
