"""Stage 1: Grounded LoRA SFT on Tinker (Inkling-2-Mini:peft:65536:free).

Follows Thinking Machines' "LoRA Without Regret" best practices:
- Apply LoRA to MLP + attention + unembed layers (rank=32)
- Mask prompt tokens (train strictly on assistant blog post tokens)
- Track held-out validation NLL each epoch to prevent overfitting / style collapse
- Save both sampler weights and resumable training state for Stage 2 DPO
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
from tinker_cookbook.renderers.base import TrainOnWhat
from tinker_cookbook.supervised import common as sft_common

from src.prompts import BASE_SYSTEM_PROMPT, build_messages
from src.tinker_utils import DEFAULT_BASE_MODEL, get_inkling_renderer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in open(path)]


def build_datums(
    items: list[dict[str, Any]],
    renderer: Any,
    *,
    effort: float = 0.0,
    max_length: int = 12000,
) -> list[tinker.Datum]:
    datums: list[tinker.Datum] = []
    for it in items:
        msgs = build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT)
        msgs.append({"role": "assistant", "content": it["text"]})
        exs = renderer.build_supervised_examples(
            msgs,
            train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
            effort=effort,
        )
        for model_input, weights in exs:
            datum = sft_common.datum_from_model_input_weights(
                model_input, weights, max_length=max_length
            )
            datums.append(datum)
    return datums


def eval_nll(training_client: tinker.TrainingClient, val_datums: list[tinker.Datum]) -> float:
    fwd = training_client.forward(val_datums, loss_fn="cross_entropy").result()
    logprobs = [out["logprobs"] for out in fwd.loss_fn_outputs]
    weights = [d.loss_fn_inputs["weights"] for d in val_datums]
    return float(sft_common.compute_mean_nll(logprobs, weights))


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float = 1e-5) -> float:
    warmup = max(1, int(0.1 * total_steps))
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="sft_v1")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--max-length", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_items = load_jsonl(ROOT / "data/processed/train.jsonl")
    val_items = load_jsonl(ROOT / "data/processed/val.jsonl")
    renderer = get_inkling_renderer()

    print(f"Building SFT datums: train={len(train_items)}, val={len(val_items)}, effort={args.effort}...")
    train_datums = build_datums(train_items, renderer, effort=args.effort, max_length=args.max_length)
    val_datums = build_datums(val_items, renderer, effort=args.effort, max_length=args.max_length)
    total_train_tokens = sum(len(d.loss_fn_inputs["weights"].data) for d in train_datums)
    print(f"Datums ready: {len(train_datums)} train ({total_train_tokens:,} tokens), {len(val_datums)} val")

    sc = tinker.ServiceClient()
    training_client = sc.create_lora_training_client(
        base_model=args.base_model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
    ).result()

    val_nll_0 = eval_nll(training_client, val_datums)
    print(f"[Epoch 0 | Step 0] Val NLL = {val_nll_0:.4f}")

    rng = random.Random(args.seed)
    steps_per_epoch = math.ceil(len(train_datums) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    global_step = 0

    history: list[dict[str, Any]] = [{"epoch": 0, "step": 0, "val_nll": round(val_nll_0, 4)}]
    checkpoints: list[dict[str, Any]] = []
    best_val_nll = val_nll_0
    best_ckpt: dict[str, Any] | None = None

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        indices = list(range(len(train_datums)))
        rng.shuffle(indices)
        epoch_losses: list[float] = []

        for start in range(0, len(indices), args.batch_size):
            batch = [train_datums[i] for i in indices[start : start + args.batch_size]]
            lr = cosine_lr(global_step, total_steps, args.lr)

            fb_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
            opt_future = training_client.optim_step(
                types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
            )
            fb_res = fb_future.result()
            opt_future.result()

            logprobs = [out["logprobs"] for out in fb_res.loss_fn_outputs]
            weights = [d.loss_fn_inputs["weights"] for d in batch]
            batch_nll = float(sft_common.compute_mean_nll(logprobs, weights))
            epoch_losses.append(batch_nll)
            global_step += 1
            print(
                f"  step {global_step:3d}/{total_steps} (ep {epoch}) | lr={lr:.2e} | train_nll={batch_nll:.4f}",
                flush=True,
            )

        val_nll = eval_nll(training_client, val_datums)
        mean_train_nll = sum(epoch_losses) / max(len(epoch_losses), 1)
        elapsed = time.time() - t0
        print(
            f"[Epoch {epoch} | Step {global_step}] train_nll={mean_train_nll:.4f} | val_nll={val_nll:.4f} | elapsed={elapsed:.1f}s",
            flush=True,
        )

        # Save sampler weights & state for every epoch so we can pick or ablate
        ckpt_name = f"{args.run_name}_ep{epoch}"
        sampler_path = training_client.save_weights_for_sampler(name=ckpt_name).result().path
        state_path = training_client.save_state(name=f"{ckpt_name}_state").result().path
        ckpt_rec = {
            "epoch": epoch,
            "step": global_step,
            "train_nll": round(mean_train_nll, 4),
            "val_nll": round(val_nll, 4),
            "sampler_path": sampler_path,
            "state_path": state_path,
        }
        checkpoints.append(ckpt_rec)
        history.append(ckpt_rec)
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_ckpt = ckpt_rec

    ckpt_dir = ROOT / "outputs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_name": args.run_name,
        "base_model": args.base_model,
        "rank": args.rank,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "effort": args.effort,
        "val_nll_epoch0": round(val_nll_0, 4),
        "best_checkpoint": best_ckpt,
        "checkpoints": checkpoints,
    }
    out_path = ckpt_dir / f"{args.run_name}_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved SFT manifest -> {out_path}")
    print("Best checkpoint:", json.dumps(best_ckpt, indent=2))


if __name__ == "__main__":
    main()
