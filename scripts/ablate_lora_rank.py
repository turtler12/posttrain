"""Sequential 5-rank LoRA ablation (r in {4, 8, 16, 32, 64}) on Tinker SFT.

Runs 1 training client at a time (avoiding Tinker's concurrent-client rate limit),
seeds already-completed r=4 and r=32, and writes outputs/ablations/lora_rank_ablation.json
incrementally after each rank so the webpage graph updates live.
"""

from __future__ import annotations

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

RANKS = [4, 8, 16, 32, 64]
EPOCHS = 2
BATCH_SIZE = 4
PEAK_LR = 8e-5
SEED = 42

# Already completed under identical seed=42, batch_size=4, lr=8e-5, effort=0.0
SEEDED_RESULTS: dict[int, dict[str, Any]] = {
    4: {
        "rank": 4,
        "elapsed_s": 410.8,
        "val_nll_ep0": 1.5749,
        "val_nll_ep1": 1.4025,
        "val_nll_ep2": 1.3932,
        "train_nll_ep1": 1.3557,
        "train_nll_ep2": 1.3059,
        "val_drop": 0.1817,
    },
    32: {
        "rank": 32,
        "elapsed_s": 279.8,
        "val_nll_ep0": 1.5749,
        "val_nll_ep1": 1.4099,
        "val_nll_ep2": 1.3955,
        "train_nll_ep1": 1.3978,
        "train_nll_ep2": 1.3132,
        "val_drop": 0.1794,
    },
}


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float = 1e-5) -> float:
    warmup = max(1, int(0.1 * total_steps))
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_datums(items: list[dict[str, Any]], renderer: Any) -> list[tinker.Datum]:
    datums: list[tinker.Datum] = []
    for it in items:
        msgs = build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT)
        msgs.append({"role": "assistant", "content": it["text"]})
        exs = renderer.build_supervised_examples(
            msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=0.0
        )
        for mi, w in exs:
            datums.append(sft_common.datum_from_model_input_weights(mi, w, max_length=12000))
    return datums


def eval_nll(tc: tinker.TrainingClient, val_datums: list[tinker.Datum]) -> float:
    fwd = tc.forward(val_datums, loss_fn="cross_entropy").result()
    logprobs = [out["logprobs"] for out in fwd.loss_fn_outputs]
    weights = [d.loss_fn_inputs["weights"] for d in val_datums]
    return float(sft_common.compute_mean_nll(logprobs, weights))


def save_progress(out_path: Path, by_rank: dict[int, dict[str, Any]]) -> None:
    results = [by_rank[r] for r in sorted(by_rank)]
    done = all(r in by_rank and "val_nll_ep2" in by_rank[r] for r in RANKS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {"ranks": RANKS, "epochs": EPOCHS, "lr": PEAK_LR, "done": done, "results": results},
            indent=2,
        )
    )


def run_one_rank(
    rank: int, train_datums: list[tinker.Datum], val_datums: list[tinker.Datum]
) -> dict[str, Any]:
    t0 = time.time()
    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(
        base_model=DEFAULT_BASE_MODEL,
        rank=rank,
        seed=SEED,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
    ).result()
    val0 = eval_nll(tc, val_datums)
    print(f"[r={rank:2d}] ep0 val_nll={val0:.4f}", flush=True)

    rng = random.Random(SEED)
    steps_per_ep = math.ceil(len(train_datums) / BATCH_SIZE)
    total_steps = steps_per_ep * EPOCHS
    step = 0
    ep_vals: dict[int, tuple[float, float]] = {}

    for ep in range(1, EPOCHS + 1):
        idxs = list(range(len(train_datums)))
        rng.shuffle(idxs)
        train_losses: list[float] = []
        for s in range(0, len(idxs), BATCH_SIZE):
            batch = [train_datums[i] for i in idxs[s : s + BATCH_SIZE]]
            lr = cosine_lr(step, total_steps, PEAK_LR)
            fb_fut = tc.forward_backward(batch, loss_fn="cross_entropy")
            opt_fut = tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
            fb_res = fb_fut.result()
            opt_fut.result()
            lps = [out["logprobs"] for out in fb_res.loss_fn_outputs]
            ws = [d.loss_fn_inputs["weights"] for d in batch]
            train_losses.append(float(sft_common.compute_mean_nll(lps, ws)))
            step += 1

        val_nll = eval_nll(tc, val_datums)
        mean_tr = sum(train_losses) / max(len(train_losses), 1)
        ep_vals[ep] = (round(mean_tr, 4), round(val_nll, 4))
        print(
            f"[r={rank:2d}] ep{ep} train_nll={mean_tr:.4f} | val_nll={val_nll:.4f} | {time.time() - t0:.1f}s",
            flush=True,
        )

    return {
        "rank": rank,
        "elapsed_s": round(time.time() - t0, 1),
        "val_nll_ep0": round(val0, 4),
        "val_nll_ep1": ep_vals[1][1],
        "val_nll_ep2": ep_vals[2][1],
        "train_nll_ep1": ep_vals[1][0],
        "train_nll_ep2": ep_vals[2][0],
        "val_drop": round(val0 - ep_vals[2][1], 4),
    }


def main() -> None:
    out_path = ROOT / "outputs" / "ablations" / "lora_rank_ablation.json"
    by_rank: dict[int, dict[str, Any]] = dict(SEEDED_RESULTS)
    if out_path.exists():
        try:
            for rec in json.loads(out_path.read_text()).get("results", []):
                by_rank[int(rec["rank"])] = rec
        except Exception:
            pass
    save_progress(out_path, by_rank)

    train_items = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    val_items = [json.loads(l) for l in open(ROOT / "data/processed/val.jsonl")]
    renderer = get_inkling_renderer()
    train_datums = build_datums(train_items, renderer)
    val_datums = build_datums(val_items, renderer)

    for r in RANKS:
        if r in by_rank and "val_nll_ep2" in by_rank[r]:
            print(f"[r={r:2d}] already done (val_nll_ep2={by_rank[r]['val_nll_ep2']:.4f}), skipping", flush=True)
            continue
        by_rank[r] = run_one_rank(r, train_datums, val_datums)
        save_progress(out_path, by_rank)

    print("\n=== LORA RANK ABLATION SUMMARY (2 epochs SFT, same seed/LR) ===")
    for r in RANKS:
        rec = by_rank[r]
        print(
            f"  r={r:2d} | ep0={rec['val_nll_ep0']:.4f} | ep1={rec['val_nll_ep1']:.4f} | "
            f"ep2={rec['val_nll_ep2']:.4f} (drop -{rec['val_drop']:.4f}) | {rec['elapsed_s']}s"
        )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
