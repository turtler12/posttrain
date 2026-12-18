"""Build on-policy, length-matched DPO preference pairs from Stage-1 SFT + Base slop negatives."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.metrics import evaluate_post_deterministic
from src.prompts import BASE_SYSTEM_PROMPT, build_messages
from src.tinker_utils import (
    DEFAULT_BASE_MODEL,
    create_sampling_client,
    get_inkling_renderer,
    sample_batch_async,
)


def auto_score(det: dict[str, Any]) -> float:
    """Deterministic quality score (higher = better, zero LLM judge gaming)."""
    recall = det.get("brief_metric_recall")
    recall_val = float(recall) if recall is not None else 0.5
    slop = float(det.get("slop_per_1k", 0.0))
    bold_b = float(det.get("bold_colon_bullets", 0.0))
    len_ratio = float(det.get("length_ratio", 1.0))
    burst = float(det.get("sentence_len_burstiness", 0.4))
    # Reward brief metric recall + human-like burstiness; penalize slop, bold-bullet spam, length drift
    return (
        2.0 * recall_val
        + 0.8 * min(burst, 0.8)
        - 0.35 * slop
        - 0.12 * bold_b
        - 0.6 * abs(len_ratio - 1.0)
    )


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-sampler-path", required=True, help="tinker://... sampler path from Stage-1 SFT")
    ap.add_argument("--sft-samples", type=int, default=3)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--out", default="data/processed/dpo_pairs.jsonl")
    args = ap.parse_args()

    train_items = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    renderer = get_inkling_renderer()
    convs = [build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT) for it in train_items]

    print(f"Sampling {args.sft_samples} on-policy drafts per brief from SFT ({len(train_items)} briefs)...")
    sft_client = create_sampling_client(model_path=args.sft_sampler_path)
    sft_outs = await sample_batch_async(
        sft_client,
        renderer,
        convs,
        effort=args.effort,
        max_tokens=3600,
        temperature=0.85,
        num_samples=args.sft_samples,
        max_concurrency=10,
    )

    print(f"Sampling 1 base-model AI-slop hard negative per brief ({len(train_items)} briefs)...")
    base_client = create_sampling_client(base_model=DEFAULT_BASE_MODEL)
    base_outs = await sample_batch_async(
        base_client,
        renderer,
        convs,
        effort=0.25,
        max_tokens=3200,
        temperature=0.75,
        num_samples=1,
        max_concurrency=10,
    )

    pairs: list[dict[str, Any]] = []
    for it, sft_list, base_list in zip(train_items, sft_outs, base_outs):
        brief_notes = it["brief"]["raw_notes"]
        target_w = it["brief"].get("target_words", it["word_count"])
        gold_text = it["text"]
        gold_det = evaluate_post_deterministic(gold_text, brief=brief_notes, target_words=target_w)
        gold_words = max(gold_det["word_count"], 1)

        scored_sft = []
        for cand in sft_list:
            txt = cand["text"].strip()
            if len(txt.split()) < 250:
                continue
            det = evaluate_post_deterministic(txt, brief=brief_notes, target_words=target_w)
            scored_sft.append((auto_score(det), det, txt))
        scored_sft.sort(key=lambda x: x[0])

        # Pair Type A: Human Gold vs Worst On-Policy SFT draft (length-filtered to prevent length drift)
        if scored_sft:
            worst_sc, worst_det, worst_txt = scored_sft[0]
            ratio = worst_det["word_count"] / gold_words
            if 0.45 <= ratio <= 1.8:
                pairs.append(
                    {
                        "id": f"{it['id']}__gold_vs_sft_worst",
                        "pair_type": "gold_vs_sft_onpolicy",
                        "messages": build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT),
                        "chosen": gold_text,
                        "rejected": worst_txt,
                        "chosen_words": gold_det["word_count"],
                        "rejected_words": worst_det["word_count"],
                        "chosen_slop": gold_det["slop_per_1k"],
                        "rejected_slop": worst_det["slop_per_1k"],
                    }
                )

        # Pair Type B: Pure On-Policy Best SFT vs Worst SFT (when clear deterministic quality gap & similar length)
        if len(scored_sft) >= 2:
            worst_sc, worst_det, worst_txt = scored_sft[0]
            best_sc, best_det, best_txt = scored_sft[-1]
            len_ratio_bw = best_det["word_count"] / max(worst_det["word_count"], 1)
            if (best_sc - worst_sc) >= 0.35 and 0.70 <= len_ratio_bw <= 1.40:
                pairs.append(
                    {
                        "id": f"{it['id']}__sft_best_vs_worst",
                        "pair_type": "sft_onpolicy_pair",
                        "messages": build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT),
                        "chosen": best_txt,
                        "rejected": worst_txt,
                        "chosen_words": best_det["word_count"],
                        "rejected_words": worst_det["word_count"],
                        "chosen_slop": best_det["slop_per_1k"],
                        "rejected_slop": worst_det["slop_per_1k"],
                    }
                )

        # Pair Type C: Human Gold vs Base Instruct AI-Slop Hard Negative (length-filtered)
        base_txt = base_list[0]["text"].strip()
        if len(base_txt.split()) >= 250:
            base_det = evaluate_post_deterministic(base_txt, brief=brief_notes, target_words=target_w)
            ratio_b = base_det["word_count"] / gold_words
            if 0.45 <= ratio_b <= 1.8:
                pairs.append(
                    {
                        "id": f"{it['id']}__gold_vs_base_slop",
                        "pair_type": "gold_vs_base_slop",
                        "messages": build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT),
                        "chosen": gold_text,
                        "rejected": base_txt,
                        "chosen_words": gold_det["word_count"],
                        "rejected_words": base_det["word_count"],
                        "chosen_slop": gold_det["slop_per_1k"],
                        "rejected_slop": base_det["slop_per_1k"],
                    }
                )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    n = max(len(pairs), 1)
    avg_cw = sum(p["chosen_words"] for p in pairs) / n
    avg_rw = sum(p["rejected_words"] for p in pairs) / n
    avg_cs = sum(p["chosen_slop"] for p in pairs) / n
    avg_rs = sum(p["rejected_slop"] for p in pairs) / n
    by_type = {}
    for p in pairs:
        by_type[p["pair_type"]] = by_type.get(p["pair_type"], 0) + 1
    print(f"\nSaved {len(pairs)} DPO pairs -> {out_path}")
    print(f"  By type:         {by_type}")
    print(f"  Avg words:       chosen={avg_cw:.0f} vs rejected={avg_rw:.0f}")
    print(f"  Avg slop_per_1k: chosen={avg_cs:.2f} vs rejected={avg_rs:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
