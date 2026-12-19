"""Fast apples-to-apples n=50 Nov-Dec 2026 Abstract eval:
1. Blind AB/BA (gpt-5.4) of grpo_r1, grpo_r2, abstract_opd_v1, grpo_r3 vs. Base Inkling-2-Mini (same prompt)
2. Blind AB/BA (gpt-5.4) of Base & grpo_r3 vs. Frontier GPT-4.1 (same 2-line POLICY_ABSTRACT_SYSTEM prompt)
Updates outputs/grpo/temporal_eval_summary.json cleanly for /benchmark and /grpo.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

import openai

from src.abstract_verifier import POLICY_ABSTRACT_SYSTEM

DATA_DIR = ROOT / "data" / "abstracts"
GRPO_OUT = ROOT / "outputs" / "grpo"

JUDGE_SYS = """You are a Senior Area Chair for NeurIPS / ICLR comparing two anonymous research paper abstracts (Draft A and Draft B) written from the same research notes.

Choose which abstract is stronger and closer to an accepted NeurIPS/ICLR Oral or Spotlight paper on:
1. Information Density & Quantitative Precision (concrete numbers, methods, and exact gains over vague filler)
2. Authentic Human Academic Voice (crisp, direct, understated prose — heavily penalize LLM clichés, throat-clearing, and bloated length >240 words)
3. Clarity, Single-Paragraph Cohesion & Claim Calibration (penalize hallucinated metrics or unsupported claims)

Return ONLY valid JSON:
{
  "winner": "A" | "B" | "TIE",
  "reason": "1 concise sentence"
}"""


async def gen_gpt41_vanilla(oai: openai.AsyncOpenAI, rows: list[dict[str, Any]]) -> list[str]:
    cache_p = GRPO_OUT / "test_preds_gpt41_vanilla.jsonl"
    if cache_p.exists():
        return [json.loads(l)["text"] for l in open(cache_p)]
    sem = asyncio.Semaphore(20)

    async def _one(r: dict[str, Any]) -> str:
        async with sem:
            resp = await oai.chat.completions.create(
                model="gpt-4.1",
                temperature=0.7,
                max_completion_tokens=400,
                messages=[
                    {"role": "system", "content": POLICY_ABSTRACT_SYSTEM},
                    {"role": "user", "content": r["user_prompt"]},
                ],
            )
            return (resp.choices[0].message.content or "").strip()

    txts = await asyncio.gather(*[_one(r) for r in rows])
    with open(cache_p, "w") as f:
        for r, t in zip(rows, txts):
            f.write(json.dumps({"id": r["id"], "text": t}, ensure_ascii=False) + "\n")
    return list(txts)


async def judge_ab_ba(
    oai: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
    rows: list[dict[str, Any]],
    cand_txts: list[str],
    ref_txts: list[str],
) -> dict[str, Any]:
    async def _call(r: dict[str, Any], a: str, b: str) -> str:
        msg = (
            f"PAPER TITLE: {r['title']}\n"
            f"VERIFIED ATOMIC FACTS:\n- " + "\n- ".join(r["atomic_facts"]) + "\n\n"
            f"=== DRAFT A ===\n{a}\n\n"
            f"=== DRAFT B ===\n{b}"
        )
        async with sem:
            for attempt in range(3):
                try:
                    resp = await oai.chat.completions.create(
                        model="gpt-5.4",
                        temperature=0.0,
                        max_completion_tokens=160,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": JUDGE_SYS},
                            {"role": "user", "content": msg},
                        ],
                    )
                    return str(json.loads(resp.choices[0].message.content or "{}").get("winner", "TIE")).upper()
                except Exception:
                    if attempt == 2:
                        return "TIE"
                    await asyncio.sleep(1.5 * (attempt + 1))
        return "TIE"

    ab, ba = await asyncio.gather(
        asyncio.gather(*[_call(r, c, ref) for r, c, ref in zip(rows, cand_txts, ref_txts)]),
        asyncio.gather(*[_call(r, ref, c) for r, c, ref in zip(rows, cand_txts, ref_txts)]),
    )
    wins = losses = ties = cons = 0
    for w1, w2 in zip(ab, ba):
        s1 = 1 if w1 == "A" else (-1 if w1 == "B" else 0)
        s2 = 1 if w2 == "B" else (-1 if w2 == "A" else 0)
        if s1 == s2:
            cons += 1
        tot = s1 + s2
        if tot > 0:
            wins += 1
        elif tot < 0:
            losses += 1
        else:
            ties += 1
    n = max(len(rows), 1)
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round((wins + 0.5 * ties) / n, 3),
        "pos_consistency": round(cons / n, 3),
        "wlt": f"{wins}-{losses}-{ties}",
    }


async def main() -> None:
    t0 = time.time()
    rows = [json.loads(l) for l in open(DATA_DIR / "test.jsonl")]
    summary_p = GRPO_OUT / "temporal_eval_summary.json"
    summary = json.loads(summary_p.read_text())

    preds = {
        name: [json.loads(l)["text"] for l in open(GRPO_OUT / f"test_preds_{name}.jsonl")]
        for name in ["base_inkling_2_mini", "grpo_r1", "grpo_r2", "abstract_opd_v1", "grpo_r3"]
        if (GRPO_OUT / f"test_preds_{name}.jsonl").exists()
    }
    oai = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(25)

    print("Generating apples-to-apples GPT-4.1 (same 2-line prompt) baseline on n=50...", flush=True)
    gpt41_txts = await gen_gpt41_vanilla(oai, rows)
    base_txts = preds["base_inkling_2_mini"]

    # Run all pairwise comparisons concurrently!
    targets = ["grpo_r1", "grpo_r2", "abstract_opd_v1", "grpo_r3"]
    vs_base_tasks = {k: judge_ab_ba(oai, sem, rows, preds[k], base_txts) for k in targets if k in preds}
    vs_gpt41_tasks = {
        k: judge_ab_ba(oai, sem, rows, preds[k], gpt41_txts)
        for k in ["base_inkling_2_mini", "abstract_opd_v1", "grpo_r3"]
        if k in preds
    }

    keys_b = list(vs_base_tasks.keys())
    keys_g = list(vs_gpt41_tasks.keys())
    res_all = await asyncio.gather(*vs_base_tasks.values(), *vs_gpt41_tasks.values())
    res_base = dict(zip(keys_b, res_all[: len(keys_b)]))
    res_gpt41 = dict(zip(keys_g, res_all[len(keys_b) :]))

    for m in summary["models"]:
        nm = m["name"]
        if nm == "base_inkling_2_mini":
            m["wr_vs_base"] = 0.5
            m["wlt_vs_base"] = "anchor"
        elif nm in res_base:
            m["wr_vs_base"] = res_base[nm]["win_rate"]
            m["wlt_vs_base"] = res_base[nm]["wlt"]
        if nm in res_gpt41:
            m["wr_vs_gpt41"] = res_gpt41[nm]["win_rate"]
            m["wlt_vs_gpt41"] = res_gpt41[nm]["wlt"]

    summary_p.write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {time.time()-t0:.1f}s! Updated {summary_p}:\n")
    for k in keys_b:
        r = res_base[k]
        print(f"  {k:18s} vs Base Inkling-2-Mini : WR={r['win_rate']*100:5.1f}% ({r['wlt']}, pos_cons={r['pos_consistency']:.2f})")
    print()
    for k in keys_g:
        r = res_gpt41[k]
        print(f"  {k:18s} vs GPT-4.1 (same prompt): WR={r['win_rate']*100:5.1f}% ({r['wlt']}, pos_cons={r['pos_consistency']:.2f})")


if __name__ == "__main__":
    asyncio.run(main())
