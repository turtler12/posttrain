"""Track B (For Fun & Research): Post-Training RAW `Inkling-2-Mini-Base` (Zero RLHF Slop!).

Stage 1: Direct Pure-Human-Prose LoRA SFT on `thinkingmachines/Inkling-2-Mini-Base`
using `inkling2_role_colon` renderer. Because Base has zero generic chatbot RLHF baked in,
we see how cleanly a raw pre-trained checkpoint absorbs authentic research-blog voice.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.renderers.base import TrainOnWhat
from tinker_cookbook.supervised import common as sft_common
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.prompts import BASE_SYSTEM_PROMPT, build_messages

BASE_PRETRAINED_MODEL = "thinkingmachines/Inkling-2-Mini-Base"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in open(path)]


def build_datums(items: list[dict[str, Any]], renderer: Any, max_length: int = 12000) -> list[tinker.Datum]:
    datums: list[tinker.Datum] = []
    for it in items:
        msgs = build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT)
        msgs.append({"role": "assistant", "content": it["text"]})
        exs = renderer.build_supervised_examples(msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        for mi, w in exs:
            datums.append(sft_common.datum_from_model_input_weights(mi, w, max_length=max_length))
    return datums


def eval_nll(training_client: tinker.TrainingClient, val_datums: list[tinker.Datum]) -> float:
    fwd = training_client.forward(val_datums, loss_fn="cross_entropy").result()
    lps = [out["logprobs"] for out in fwd.loss_fn_outputs]
    ws = [d.loss_fn_inputs["weights"] for d in val_datums]
    return float(sft_common.compute_mean_nll(lps, ws))


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float = 1e-5) -> float:
    warmup = max(1, int(0.1 * total_steps))
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="base_sft_v1")
    ap.add_argument("--base-model", default=BASE_PRETRAINED_MODEL)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = get_tokenizer(args.base_model)
    renderer = renderers.get_renderer("inkling2_role_colon", tok)
    train_items = load_jsonl(ROOT / "data/processed/train.jsonl")
    val_items = load_jsonl(ROOT / "data/processed/val.jsonl")

    train_datums = build_datums(train_items, renderer)
    val_datums = build_datums(val_items, renderer)
    print(f"[Base SFT] {len(train_datums)} train, {len(val_datums)} val datums on {args.base_model}")

    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(
        base_model=args.base_model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
    ).result()

    val_nll_0 = eval_nll(tc, val_datums)
    print(f"[Base SFT Epoch 0] val_nll={val_nll_0:.4f}", flush=True)

    rng = random.Random(args.seed)
    steps_per_epoch = math.ceil(len(train_datums) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    global_step = 0
    t0 = time.time()

    checkpoints: list[dict[str, Any]] = []
    train_curve: list[float] = []
    val_curve: list[dict[str, Any]] = [{"step": 0, "val": round(val_nll_0, 4), "label": "Ep 0 (Raw Base)"}]
    best_val = val_nll_0
    best_ckpt: dict[str, Any] | None = None

    for epoch in range(1, args.epochs + 1):
        idxs = list(range(len(train_datums)))
        rng.shuffle(idxs)
        ep_losses: list[float] = []
        for start in range(0, len(idxs), args.batch_size):
            batch = [train_datums[i] for i in idxs[start : start + args.batch_size]]
            lr = cosine_lr(global_step, total_steps, args.lr)
            fb_f = tc.forward_backward(batch, loss_fn="cross_entropy")
            opt_f = tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
            fb_res = fb_f.result()
            opt_f.result()
            lps = [out["logprobs"] for out in fb_res.loss_fn_outputs]
            ws = [d.loss_fn_inputs["weights"] for d in batch]
            bnll = float(sft_common.compute_mean_nll(lps, ws))
            ep_losses.append(bnll)
            train_curve.append(round(bnll, 4))
            global_step += 1
            print(f"  base_sft step {global_step:2d}/{total_steps} (ep {epoch}) | lr={lr:.2e} | nll={bnll:.4f}", flush=True)

        val_nll = eval_nll(tc, val_datums)
        mean_tr = sum(ep_losses) / max(len(ep_losses), 1)
        val_curve.append({"step": global_step, "val": round(val_nll, 4), "label": f"Ep {epoch}"})
        print(f"[Base SFT Epoch {epoch}] train_nll={mean_tr:.4f} | val_nll={val_nll:.4f} | {time.time()-t0:.1f}s", flush=True)

        ckpt_name = f"{args.run_name}_ep{epoch}"
        sp = tc.save_weights_for_sampler(name=ckpt_name).result().path
        stp = tc.save_state(name=f"{ckpt_name}_state").result().path
        rec = {
            "epoch": epoch,
            "step": global_step,
            "train_nll": round(mean_tr, 4),
            "val_nll": round(val_nll, 4),
            "sampler_path": sp,
            "state_path": stp,
        }
        checkpoints.append(rec)
        if val_nll < best_val:
            best_val = val_nll
            best_ckpt = rec

    out_dir = ROOT / "outputs" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_name": args.run_name,
        "base_model": args.base_model,
        "renderer": "inkling2_role_colon",
        "rank": args.rank,
        "epochs": args.epochs,
        "lr": args.lr,
        "val_nll_epoch0": round(val_nll_0, 4),
        "train_curve": train_curve,
        "val_curve": val_curve,
        "best_checkpoint": best_ckpt,
        "sampler_path": best_ckpt["sampler_path"] if best_ckpt else None,
        "state_path": best_ckpt["state_path"] if best_ckpt else None,
        "checkpoints": checkpoints,
    }
    out_path = out_dir / f"{args.run_name}_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved Base SFT manifest -> {out_path}")
    print("Best checkpoint:", json.dumps(best_ckpt, indent=2))


if __name__ == "__main__":
    main()
