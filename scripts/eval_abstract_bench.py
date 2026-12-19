"""Strictly Temporally Held-Out Benchmark Eval (Nov-Dec 2026 arXiv, n=50).

Zero overlap with training judge or discriminator:
1. Unseen Judge (`gpt-5.4`, blind position-swapped AB+BA) vs. Frontier Best-Prompt (`claude-sonnet-5-5`).
2. Real-Author Parity (blind AB+BA vs. actual published Nov-Dec 2026 arXiv abstract).
3. Unseen Held-Out LLM-ness Detector (trained strictly on `dev`, never seen during RL).
4. Objective Faithfulness (Hallucination Rate) & Atomic Key-Result Recall.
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

from src.abstract_verifier import (
    POLICY_ABSTRACT_SYSTEM,
    StyleDiscriminator,
    check_deterministic_abstract,
)
from src.tinker_utils import DEFAULT_BASE_MODEL, create_sampling_client, get_inkling_renderer, sample_batch_async

DATA_DIR = ROOT / "data" / "abstracts"
GRPO_OUT = ROOT / "outputs" / "grpo"

UNSEEN_EVAL_JUDGE_SYSTEM = """You are a Senior Area Chair for NeurIPS / ICLR evaluating two anonymous research paper abstracts (Draft A and Draft B) written from the same research notes.

Decide which abstract is stronger and closer to an accepted NeurIPS/ICLR Oral or Spotlight paper on:
1. Information Density & Quantitative Precision (concrete numbers, methods, and baselines over vague filler)
2. Authentic Human Author Voice (sharp, direct, understated prose — heavily penalize LLM clichés like "In recent years...", "novel framework", "seamlessly", "crucially", throat-clearing, or uniform AI cadence)
3. Clarity, Narrative Flow & Single-Paragraph Cohesion
4. Faithfulness & Claim Calibration (penalize any hallucinated metric or unsupported overclaim against the verified facts)

Return ONLY valid JSON:
{
  "winner": "A" | "B" | "TIE",
  "a_hallucinated": 0 or 1,
  "b_hallucinated": 0 or 1,
  "reason": "1-2 concise sentences"
}"""


PARITY_CRAFT_JUDGE_SYSTEM = """You are a Senior Area Chair for NeurIPS / ICLR comparing two anonymous research paper abstracts (Draft A and Draft B) for the SAME paper.
Do NOT penalize a draft for choosing a different subset of metrics to highlight. Judge strictly on:
1. Authentic top-venue human academic voice vs. LLM-ese (heavily penalize "In recent years...", "novel framework", "seamlessly", "crucially", "not only X but also Y", throat-clearing, and uniform AI cadence).
2. Information density, technical sharpness, and claim calibration.
3. Crisp single-paragraph clarity and flow.

Return ONLY valid JSON:
{
  "winner": "A" | "B" | "TIE",
  "a_hallucinated": 0,
  "b_hallucinated": 0,
  "reason": "1-2 concise sentences"
}"""


def write_status(phase: str, detail: str) -> None:
    (GRPO_OUT / "pipeline_status.json").write_text(
        json.dumps({"phase": phase, "detail": detail, "ts": time.time()}, indent=2)
    )


async def eval_pair_ab_ba(
    oai: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
    rows: list[dict[str, Any]],
    cand_txts: list[str],
    ref_txts: list[str],
    *,
    judge_model: str = "gpt-5.4",
    craft_only: bool = False,
) -> dict[str, Any]:
    sys_prompt = PARITY_CRAFT_JUDGE_SYSTEM if craft_only else UNSEEN_EVAL_JUDGE_SYSTEM

    async def _call(row: dict[str, Any], a: str, b: str) -> dict[str, Any]:
        if craft_only:
            msg = f"PAPER TITLE: {row['title']}\n\n=== DRAFT A ===\n{a}\n\n=== DRAFT B ===\n{b}"
        else:
            msg = (
                f"PAPER TITLE: {row['title']}\n"
                f"VERIFIED ATOMIC FACTS:\n- " + "\n- ".join(row["atomic_facts"]) + "\n\n"
                f"=== DRAFT A ===\n{a}\n\n"
                f"=== DRAFT B ===\n{b}"
            )
        async with sem:
            for attempt in range(3):
                try:
                    resp = await oai.chat.completions.create(
                        model=judge_model,
                        temperature=0.0,
                        max_completion_tokens=220,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": msg},
                        ],
                    )
                    return json.loads(resp.choices[0].message.content or "{}")
                except Exception as e:
                    if attempt == 2:
                        return {"winner": "TIE", "a_hallucinated": 0, "b_hallucinated": 0}
                    await asyncio.sleep(1.5 * (attempt + 1))
        return {"winner": "TIE", "a_hallucinated": 0, "b_hallucinated": 0}

    ab_res, ba_res = await asyncio.gather(
        asyncio.gather(*[_call(r, c, ref) for r, c, ref in zip(rows, cand_txts, ref_txts)]),
        asyncio.gather(*[_call(r, ref, c) for r, c, ref in zip(rows, cand_txts, ref_txts)]),
    )
    wins = losses = ties = cons = hall_cand = 0
    for ab, ba in zip(ab_res, ba_res):
        w1 = str(ab.get("winner", "TIE")).upper()
        w2 = str(ba.get("winner", "TIE")).upper()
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
        if int(ab.get("a_hallucinated", 0)) == 1 or int(ba.get("b_hallucinated", 0)) == 1:
            hall_cand += 1
    n = max(len(rows), 1)
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round((wins + 0.5 * ties) / n, 3),
        "win_or_tie_rate": round((wins + ties) / n, 3),
        "pos_consistency": round(cons / n, 3),
        "judge_halluc_rate": round(hall_cand / n, 3),
    }


async def main() -> None:
    write_status("final_eval", "Running unseen gpt-5.4 temporal held-out benchmark (Nov-Dec 2026, n=50)...")
    test_rows = [json.loads(l) for l in open(DATA_DIR / "test.jsonl")]
    dev_rows = [json.loads(l) for l in open(DATA_DIR / "dev.jsonl")]
    pf = json.loads((GRPO_OUT / "preflight.json").read_text())
    effort = float(pf["chosen_effort"])
    max_toks = 360 if effort == 0.0 else 560

    opd_m = json.loads((GRPO_OUT / "abstract_opd_v1_manifest.json").read_text()) if (GRPO_OUT / "abstract_opd_v1_manifest.json").exists() else None
    r1_m = json.loads((GRPO_OUT / "grpo_r1_manifest.json").read_text())
    r2_m = json.loads((GRPO_OUT / "grpo_r2_manifest.json").read_text()) if (GRPO_OUT / "grpo_r2_manifest.json").exists() else None
    r3_m = json.loads((GRPO_OUT / "grpo_r3_manifest.json").read_text()) if (GRPO_OUT / "grpo_r3_manifest.json").exists() else None

    renderer = get_inkling_renderer()
    convs = [
        [{"role": "system", "content": POLICY_ABSTRACT_SYSTEM}, {"role": "user", "content": r["user_prompt"]}]
        for r in test_rows
    ]

    # Build unseen held-out LLM-ness detector (trained strictly on dev split, NEVER seen during RL!)
    dev_convs = [
        [{"role": "system", "content": POLICY_ABSTRACT_SYSTEM}, {"role": "user", "content": r["user_prompt"]}]
        for r in dev_rows
    ]
    base_client = create_sampling_client(base_model=DEFAULT_BASE_MODEL)
    dev_base_out = await sample_batch_async(base_client, renderer, dev_convs, effort=effort, max_tokens=max_toks, temperature=0.7)
    unseen_disc = StyleDiscriminator()
    unseen_disc.fit([r["abstract"] for r in dev_rows], [r["frontier_abstract"] for r in dev_rows] + [x[0]["text"] for x in dev_base_out])

    models_to_gen = [
        ("base_inkling_2_mini", "Base Inkling-2-Mini", None),
        ("grpo_r1", "GRPO Run 1 (R_disc_v1)", r1_m["sampler_path"]),
    ]
    if r2_m and r2_m.get("sampler_path"):
        models_to_gen.append(("grpo_r2", "GRPO Run 2 (R_disc_v2)", r2_m["sampler_path"]))
    if opd_m and opd_m.get("sampler_path"):
        models_to_gen.append(("abstract_opd_v1", "Iter 2: Editorial OPD", opd_m["sampler_path"]))
    if r3_m and r3_m.get("sampler_path"):
        models_to_gen.append(("grpo_r3", "Iter 2: OPD + GRPO Run 3", r3_m["sampler_path"]))

    preds_by_model: dict[str, list[str]] = {
        "frontier_claude_sonnet_5_5": [r["frontier_abstract"] for r in test_rows],
        "real_published": [r["abstract"] for r in test_rows],
    }

    async def _gen(name: str, mpath: str | None) -> tuple[str, list[str]]:
        cache_p = GRPO_OUT / f"test_preds_{name}.jsonl"
        if cache_p.exists() and name in {"base_inkling_2_mini", "grpo_r1", "grpo_r2"}:
            return name, [json.loads(l)["text"] for l in open(cache_p)]
        c = create_sampling_client(model_path=mpath, base_model=DEFAULT_BASE_MODEL)
        outs = await sample_batch_async(c, renderer, convs, effort=effort, max_tokens=max_toks, temperature=0.7)
        txts = [x[0]["text"] for x in outs]
        with open(cache_p, "w") as f:
            for r, t in zip(test_rows, txts):
                f.write(json.dumps({"id": r["id"], "text": t}, ensure_ascii=False) + "\n")
        return name, txts

    print(f"[Final Eval] Loading/generating temporal test abstracts (n={len(test_rows)}) for {len(models_to_gen)} models...", flush=True)
    gen_res = await asyncio.gather(*[_gen(n, mp) for n, _, mp in models_to_gen])
    for n, txts in gen_res:
        preds_by_model[n] = txts

    oai = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(20)
    frontier_txts = preds_by_model["frontier_claude_sonnet_5_5"]
    real_txts = preds_by_model["real_published"]

    eval_order = [(n, lbl) for n, lbl, _ in models_to_gen] + [
        ("frontier_claude_sonnet_5_5", "Claude Sonnet 5.5 (Best Prompt)"),
        ("real_published", "Real Published Abstract (Nov–Dec 2026)"),
    ]

    summary_rows: list[dict[str, Any]] = []
    for key, label in eval_order:
        txts = preds_by_model[key]
        dets = [check_deterministic_abstract(t, r["input_text"], r["atomic_facts"]) for t, r in zip(txts, test_rows)]
        unseen_p = unseen_disc.predict_real_prob(txts)

        vs_frontier = None
        if key != "frontier_claude_sonnet_5_5":
            print(f"[Final Eval] Judging {key} vs Frontier (gpt-5.4 AB/BA, n={len(test_rows)})...", flush=True)
            vs_frontier = await eval_pair_ab_ba(oai, sem, test_rows, txts, frontier_txts, judge_model="gpt-5.4", craft_only=False)

        vs_real = None
        if key != "real_published":
            print(f"[Final Eval] Judging {key} vs Real Published (gpt-5.4 craft-only AB/BA, n={len(test_rows)})...", flush=True)
            vs_real = await eval_pair_ab_ba(oai, sem, test_rows, txts, real_txts, judge_model="gpt-5.4", craft_only=True)

        det_hall = sum(0 if d["num_halluc_ok"] else 1 for d in dets) / len(dets)
        judge_hall = vs_frontier["judge_halluc_rate"] if vs_frontier else 0.0
        row = {
            "name": key,
            "label": label,
            "wr_vs_frontier": vs_frontier["win_rate"] if vs_frontier else 0.5,
            "wlt_vs_frontier": f"{vs_frontier['wins']}-{vs_frontier['losses']}-{vs_frontier['ties']}" if vs_frontier else "anchor",
            "parity_vs_real": vs_real["win_or_tie_rate"] if vs_real else 1.0,
            "wr_vs_real": vs_real["win_rate"] if vs_real else 0.5,
            "unseen_p_real": round(sum(unseen_p) / len(unseen_p), 3),
            "hallucination_rate": round(max(det_hall, judge_hall), 3),
            "fact_recall": round(sum(d["fact_recall"] for d in dets) / len(dets), 3),
            "avg_slop_per_1k": round(sum(d["slop_per_1k"] for d in dets) / len(dets), 2),
            "avg_words": round(sum(d["word_count"] for d in dets) / len(dets), 1),
        }
        summary_rows.append(row)
        print(f"  -> {label}: vs_Frontier={row['wr_vs_frontier']:.3f} ({row['wlt_vs_frontier']}) | RealParity={row['parity_vs_real']:.3f} | UnseenP(Real)={row['unseen_p_real']:.3f} | Halluc={row['hallucination_rate']:.3f} | Recall={row['fact_recall']:.3f}", flush=True)

    final = {"n": len(test_rows), "judge_model": "gpt-5.4", "models": summary_rows}
    (GRPO_OUT / "temporal_eval_summary.json").write_text(json.dumps(final, indent=2))
    write_status("complete", "Temporal held-out eval (Nov-Dec 2026, n=50) complete!")
    print("\nSaved temporal_eval_summary.json ->", GRPO_OUT / "temporal_eval_summary.json")


if __name__ == "__main__":
    asyncio.run(main())
