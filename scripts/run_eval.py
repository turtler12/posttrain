"""Unified evaluation runner for base, prompted, frontier, and post-trained checkpoints."""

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

import anthropic
import openai

from src.eval_harness import evaluate_pairwise, evaluate_predictions
from src.prompts import (
    BASE_SYSTEM_PROMPT,
    PROMPT_ENGINEERED_SYSTEM_PROMPT,
    PROMPT_REGISTRY,
    build_messages,
    resolve_system_prompt,
)
from src.tinker_utils import (
    DEFAULT_BASE_MODEL,
    create_sampling_client,
    get_inkling_renderer,
    sample_batch_async,
)


def load_split(split: str) -> list[dict[str, Any]]:
    path = ROOT / "data" / "processed" / f"{split}.jsonl"
    return [json.loads(l) for l in open(path)]


async def generate_tinker(
    items: list[dict[str, Any]],
    *,
    model_path: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    system_prompt: str = BASE_SYSTEM_PROMPT,
    effort: float = 0.25,
    max_tokens: int = 3800,
    temperature: float = 0.7,
) -> dict[str, dict[str, Any]]:
    client = create_sampling_client(model_path=model_path, base_model=base_model)
    renderer = get_inkling_renderer()
    convs = [build_messages(it["brief"], system_prompt=system_prompt) for it in items]
    outs = await sample_batch_async(
        client,
        renderer,
        convs,
        effort=effort,
        max_tokens=max_tokens,
        temperature=temperature,
        num_samples=1,
        max_concurrency=10,
    )
    preds: dict[str, dict[str, Any]] = {}
    for it, o in zip(items, outs):
        preds[it["id"]] = o[0]
    return preds


async def generate_anthropic(
    items: list[dict[str, Any]],
    *,
    model_id: str = "claude-sonnet-5-5",
    system_prompt: str = BASE_SYSTEM_PROMPT,
    max_tokens: int = 3800,
) -> dict[str, dict[str, Any]]:
    client = anthropic.AsyncAnthropic()
    sem = asyncio.Semaphore(8)

    async def _one(it: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        msgs = build_messages(it["brief"], system_prompt=system_prompt)
        async with sem:
            resp = await client.messages.create(
                model=model_id,
                max_tokens=max_tokens,
                system=msgs[0]["content"],
                messages=[msgs[1]],
            )
        text = "\n".join(b.text for b in resp.content if hasattr(b, "text") and b.text).strip()
        return it["id"], {"text": text, "thinking": "", "status": "ok"}

    res = await asyncio.gather(*[_one(it) for it in items])
    return dict(res)


async def generate_openai(
    items: list[dict[str, Any]],
    *,
    model_id: str = "gpt-4.1",
    system_prompt: str = BASE_SYSTEM_PROMPT,
    max_tokens: int = 3800,
) -> dict[str, dict[str, Any]]:
    client = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(8)

    async def _one(it: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        msgs = build_messages(it["brief"], system_prompt=system_prompt)
        async with sem:
            resp = await client.chat.completions.create(
                model=model_id,
                max_tokens=max_tokens,
                temperature=0.7,
                messages=msgs,
            )
        text = (resp.choices[0].message.content or "").strip()
        return it["id"], {"text": text, "thinking": "", "status": "ok"}

    res = await asyncio.gather(*[_one(it) for it in items])
    return dict(res)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-type", required=True, choices=["tinker", "tinker_prompted", "anthropic", "openai", "human_gold"])
    ap.add_argument("--model-id", default=DEFAULT_BASE_MODEL, help="Tinker model_path (tinker://...) or base/API model ID")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--effort", type=float, default=0.25)
    ap.add_argument(
        "--prompt-name",
        default=None,
        choices=sorted(PROMPT_REGISTRY.keys()),
        help="Optional named system prompt from PROMPT_REGISTRY (overrides model-type default)",
    )
    ap.add_argument("--compare-to", action="append", default=[], help="Reference run name(s) for pairwise judging")
    ap.add_argument("--skip-rubric", action="store_true")
    ap.add_argument("--force-regen", action="store_true")
    args = ap.parse_args()

    items = load_split(args.split)
    out_dir = ROOT / "outputs" / "evals" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / f"{args.name}_preds.jsonl"

    if preds_path.exists() and not args.force_regen:
        print(f"Loading cached predictions from {preds_path}")
        preds_meta = {r["id"]: r for r in (json.loads(l) for l in open(preds_path))}
    else:
        print(f"Generating {len(items)} drafts for {args.name} ({args.model_type}: {args.model_id})...")
        if args.model_type == "human_gold":
            preds_meta = {it["id"]: {"id": it["id"], "text": it["text"], "thinking": "", "status": "gold"} for it in items}
        elif args.model_type in {"tinker", "tinker_prompted"}:
            default_prompt = PROMPT_ENGINEERED_SYSTEM_PROMPT if args.model_type == "tinker_prompted" else BASE_SYSTEM_PROMPT
            sys_prompt = resolve_system_prompt(args.prompt_name, default=default_prompt) or BASE_SYSTEM_PROMPT
            is_ckpt = args.model_id.startswith("tinker://")
            raw = await generate_tinker(
                items,
                model_path=args.model_id if is_ckpt else None,
                base_model=DEFAULT_BASE_MODEL if is_ckpt else args.model_id,
                system_prompt=sys_prompt,
                effort=args.effort,
            )
            preds_meta = {k: {"id": k, **v} for k, v in raw.items()}
        elif args.model_type == "anthropic":
            raw = await generate_anthropic(items, model_id=args.model_id)
            preds_meta = {k: {"id": k, **v} for k, v in raw.items()}
        elif args.model_type == "openai":
            raw = await generate_openai(items, model_id=args.model_id)
            preds_meta = {k: {"id": k, **v} for k, v in raw.items()}
        else:
            raise ValueError(args.model_type)

        with open(preds_path, "w") as f:
            for it in items:
                f.write(json.dumps(preds_meta[it["id"]], ensure_ascii=False) + "\n")
        print(f"Saved predictions -> {preds_path}")

    preds_text = {k: v["text"] for k, v in preds_meta.items()}

    print(f"Evaluating {args.name} (deterministic + rubric={not args.skip_rubric})...")
    eval_res = await evaluate_predictions(items, preds_text, run_rubric_judge=not args.skip_rubric)
    eval_path = out_dir / f"{args.name}_eval.json"
    eval_path.write_text(json.dumps(eval_res, indent=2, ensure_ascii=False))
    print(f"\n=== SUMMARY: {args.name} ({args.split}, n={len(items)}) ===")
    print(json.dumps(eval_res["summary"], indent=2))

    for ref_name in args.compare_to:
        ref_path = out_dir / f"{ref_name}_preds.jsonl"
        if not ref_path.exists():
            print(f"WARNING: Reference predictions {ref_path} not found; skipping pairwise.")
            continue
        ref_text = {r["id"]: r["text"] for r in (json.loads(l) for l in open(ref_path))}
        print(f"\nRunning blind position-swapped pairwise eval: {args.name} vs {ref_name}...")
        pw = await evaluate_pairwise(items, preds_text, ref_text, cand_name=args.name, ref_name=ref_name)
        pw_path = out_dir / f"pairwise_{args.name}_vs_{ref_name}.json"
        pw_path.write_text(json.dumps(pw, indent=2, ensure_ascii=False))
        print(
            f"  {args.name} vs {ref_name}: W={pw['wins']} L={pw['losses']} T={pw['ties']} | "
            f"Raw WR={pw['raw_win_rate']:.3f} | Length-Controlled WR={pw['length_controlled_win_rate']} | "
            f"Pos Consistency={pw['position_consistency']:.3f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
