"""Evaluate models on the Real GitHub Repo -> Technical Blog Benchmark
(turtler12/kv_personal and turtler12/modded-nanogpt).

Outputs cached predictions & evals to outputs/evals/external/repo_to_blog/.
"""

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

from src.eval_harness import evaluate_pairwise, evaluate_predictions
from src.prompts import BASE_SYSTEM_PROMPT, PROMPT_ENGINEERED_SYSTEM_PROMPT, build_messages
from src.tinker_utils import (
    DEFAULT_BASE_MODEL,
    create_sampling_client,
    get_inkling_renderer,
    sample_batch_async,
)

BENCH_PATH = ROOT / "data" / "benchmarks" / "repo_to_blog.jsonl"
OUT_DIR = ROOT / "outputs" / "evals" / "external" / "repo_to_blog"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-type", required=True, choices=["tinker", "tinker_prompted"])
    ap.add_argument("--model-id", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--effort", type=float, default=0.25)
    ap.add_argument("--compare-to", action="append", default=[])
    ap.add_argument("--force-regen", action="store_true")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(BENCH_PATH)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preds_path = OUT_DIR / f"{args.name}_preds.jsonl"

    if preds_path.exists() and not args.force_regen:
        print(f"[repo_to_blog] Loading cached predictions from {preds_path}")
        preds_meta = {r["id"]: r for r in (json.loads(l) for l in open(preds_path))}
    else:
        sys_prompt = PROMPT_ENGINEERED_SYSTEM_PROMPT if args.model_type == "tinker_prompted" else BASE_SYSTEM_PROMPT
        convs = [build_messages(it["brief"], system_prompt=sys_prompt, title_hint=it["title"]) for it in items]
        is_ckpt = args.model_id.startswith("tinker://")
        print(f"[repo_to_blog] Generating {len(items)} repo blog posts for {args.name} (effort={args.effort})...")
        client = create_sampling_client(
            model_path=args.model_id if is_ckpt else None,
            base_model=DEFAULT_BASE_MODEL if is_ckpt else args.model_id,
        )
        renderer = get_inkling_renderer()
        outs = await sample_batch_async(
            client,
            renderer,
            convs,
            effort=args.effort,
            max_tokens=3800,
            temperature=0.7,
            num_samples=1,
            max_concurrency=4,
        )
        preds_meta = {it["id"]: {"id": it["id"], "repo_url": it["repo_url"], **o[0]} for it, o in zip(items, outs)}
        with open(preds_path, "w") as f:
            for it in items:
                f.write(json.dumps(preds_meta[it["id"]], ensure_ascii=False) + "\n")
        print(f"[repo_to_blog] Saved predictions -> {preds_path}")

    preds_text = {k: v["text"] for k, v in preds_meta.items()}

    print(f"[repo_to_blog] Evaluating {args.name} (deterministic + 6-item repo rubric + 5pt editorial)...")
    eval_res = await evaluate_predictions(items, preds_text, run_rubric_judge=True)
    eval_path = OUT_DIR / f"{args.name}_eval.json"
    eval_path.write_text(json.dumps(eval_res, indent=2, ensure_ascii=False))
    print(f"\n=== [repo_to_blog] SUMMARY: {args.name} ===")
    print(json.dumps(eval_res["summary"], indent=2))

    for ref_name in args.compare_to:
        ref_path = OUT_DIR / f"{ref_name}_preds.jsonl"
        if not ref_path.exists():
            print(f"[repo_to_blog] WARNING: {ref_path} not found, skipping pairwise.")
            continue
        ref_text = {r["id"]: r["text"] for r in (json.loads(l) for l in open(ref_path))}
        pw = await evaluate_pairwise(items, preds_text, ref_text, cand_name=args.name, ref_name=ref_name)
        pw_path = OUT_DIR / f"pairwise_{args.name}_vs_{ref_name}.json"
        pw_path.write_text(json.dumps(pw, indent=2, ensure_ascii=False))
        print(
            f"  [repo_to_blog] {args.name} vs {ref_name}: W={pw['wins']} L={pw['losses']} T={pw['ties']} | "
            f"Raw WR={pw['raw_win_rate']:.3f} | PosCons={pw['position_consistency']:.3f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
