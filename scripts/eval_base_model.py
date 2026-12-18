"""Evaluate raw Inkling-2-Mini-Base checkpoints (inkling2_role_colon renderer) on held-out Blog Test."""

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

import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.eval_harness import evaluate_pairwise, evaluate_predictions
from src.prompts import BASE_SYSTEM_PROMPT, build_messages

BASE_PRETRAINED_MODEL = "thinkingmachines/Inkling-2-Mini-Base"


async def generate_base_ckpt(
    items: list[dict[str, Any]],
    *,
    model_path: str | None,
    max_tokens: int = 3200,
    temperature: float = 0.7,
) -> dict[str, dict[str, Any]]:
    tok = get_tokenizer(BASE_PRETRAINED_MODEL)
    renderer = renderers.get_renderer("inkling2_role_colon", tok)
    sc = tinker.ServiceClient()
    client = (
        sc.create_sampling_client(model_path=model_path)
        if model_path
        else sc.create_sampling_client(base_model=BASE_PRETRAINED_MODEL)
    )
    params = types.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        stop=renderer.get_stop_sequences(),
    )
    sem = asyncio.Semaphore(10)

    async def _one(it: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        msgs = build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT)
        prompt = renderer.build_generation_prompt(msgs)
        async with sem:
            resp = await client.sample_async(prompt=prompt, num_samples=1, sampling_params=params)
        seq = resp.sequences[0]
        parsed, status = renderer.parse_response(seq.tokens)
        content = parsed.get("content", "")
        text = content.strip() if isinstance(content, str) else str(content).strip()
        return it["id"], {"id": it["id"], "text": text, "status": str(status), "num_tokens": len(seq.tokens)}

    res = await asyncio.gather(*[_one(it) for it in items])
    return dict(res)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--compare-to", action="append", default=[])
    args = ap.parse_args()

    items = [json.loads(l) for l in open(ROOT / "data" / "processed" / f"{args.split}.jsonl")]
    out_dir = ROOT / "outputs" / "evals" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / f"{args.name}_preds.jsonl"

    print(f"Generating {len(items)} drafts for {args.name} (inkling2_role_colon)...")
    preds_meta = await generate_base_ckpt(items, model_path=args.model_path)
    with open(preds_path, "w") as f:
        for it in items:
            f.write(json.dumps(preds_meta[it["id"]], ensure_ascii=False) + "\n")

    preds_text = {k: v["text"] for k, v in preds_meta.items()}
    eval_res = await evaluate_predictions(items, preds_text, run_rubric_judge=True)
    (out_dir / f"{args.name}_eval.json").write_text(json.dumps(eval_res, indent=2, ensure_ascii=False))
    print(f"\n=== SUMMARY: {args.name} ({args.split}, n={len(items)}) ===")
    print(json.dumps(eval_res["summary"], indent=2))

    for ref_name in args.compare_to:
        ref_path = out_dir / f"{ref_name}_preds.jsonl"
        if not ref_path.exists():
            continue
        ref_text = {r["id"]: r["text"] for r in (json.loads(l) for l in open(ref_path))}
        pw = await evaluate_pairwise(items, preds_text, ref_text, cand_name=args.name, ref_name=ref_name)
        (out_dir / f"pairwise_{args.name}_vs_{ref_name}.json").write_text(json.dumps(pw, indent=2, ensure_ascii=False))
        print(
            f"  {args.name} vs {ref_name}: W={pw['wins']} L={pw['losses']} T={pw['ties']} | "
            f"Raw WR={pw['raw_win_rate']:.3f} | LC-WR={pw['length_controlled_win_rate']} | PosCons={pw['position_consistency']:.3f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
