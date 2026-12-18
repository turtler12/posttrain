"""Stage 2: On-Policy Length-Matched DPO (+ mild RPO NLL anchor) on Tinker.

Initializes weights from Stage-1 SFT state, freezes Stage-1 SFT as the reference policy,
and optimizes DPO loss with a mild chosen-NLL anchor (alpha=0.05) to prevent likelihood
displacement on long-form technical blog posts.
"""

from __future__ import annotations

import argparse
import asyncio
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
import torch
import torch.nn.functional as F
from tinker import types
from tinker_cookbook.renderers.base import TrainOnWhat
from tinker_cookbook.supervised import common as sft_common

from src.tinker_utils import get_inkling_renderer


def build_pair_datums(
    pairs: list[dict[str, Any]],
    renderer: Any,
    *,
    effort: float = 0.0,
    max_length: int = 10000,
) -> list[tuple[tinker.Datum, tinker.Datum]]:
    out: list[tuple[tinker.Datum, tinker.Datum]] = []
    for p in pairs:
        c_msgs = [*p["messages"], {"role": "assistant", "content": p["chosen"]}]
        r_msgs = [*p["messages"], {"role": "assistant", "content": p["rejected"]}]
        c_mi, c_w = renderer.build_supervised_examples(
            c_msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=effort
        )[0]
        r_mi, r_w = renderer.build_supervised_examples(
            r_msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=effort
        )[0]
        c_d = sft_common.datum_from_model_input_weights(c_mi, c_w, max_length=max_length)
        r_d = sft_common.datum_from_model_input_weights(r_mi, r_w, max_length=max_length)
        out.append((c_d, r_d))
    return out


async def compute_ref_logprobs(
    ref_client: tinker.SamplingClient, datums: list[tinker.Datum]
) -> list[torch.Tensor]:
    full_seqs = []
    for d in datums:
        target_tokens = d.loss_fn_inputs["target_tokens"].data
        if target_tokens:
            full_seqs.append(d.model_input.append_int(int(target_tokens[-1])))
        else:
            full_seqs.append(d.model_input)
    all_lps = await asyncio.gather(*[ref_client.compute_logprobs_async(s) for s in full_seqs])
    return [torch.tensor(lps[1:], dtype=torch.float32) for lps in all_lps]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="dpo_v1")
    ap.add_argument("--sft-state-path", required=True, help="tinker://... state_path from Stage-1 SFT")
    ap.add_argument("--pairs-path", default="data/processed/dpo_pairs.jsonl")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4, help="Number of pairs per step")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-alpha", type=float, default=0.05, help="RPO chosen-NLL anchor weight")
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--max-length", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pairs = [json.loads(l) for l in open(ROOT / args.pairs_path)]
    renderer = get_inkling_renderer()
    print(f"Building DPO datums for {len(pairs)} preference pairs...")
    pair_datums = build_pair_datums(pairs, renderer, effort=args.effort, max_length=args.max_length)

    sc = tinker.ServiceClient()
    print(f"Loading Stage-1 SFT weights from {args.sft_state_path}...")
    training_client = sc.create_training_client_from_state(args.sft_state_path).result()
    ref_client = training_client.save_weights_and_get_sampling_client().result()

    rng = random.Random(args.seed)
    steps_per_epoch = math.ceil(len(pair_datums) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    global_step = 0
    t0 = time.time()
    step_logs: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        idxs = list(range(len(pair_datums)))
        rng.shuffle(idxs)
        for start in range(0, len(idxs), args.batch_size):
            batch_pairs = [pair_datums[i] for i in idxs[start : start + args.batch_size]]
            interleaved: list[tinker.Datum] = []
            for c_d, r_d in batch_pairs:
                interleaved.extend([c_d, r_d])

            ref_lps = asyncio.run(compute_ref_logprobs(ref_client, interleaved))
            chosen_ref_seqs = [ref_lps[i] for i in range(0, len(interleaved), 2)]
            rejected_ref_seqs = [ref_lps[i] for i in range(1, len(interleaved), 2)]

            chosen_data = [interleaved[i] for i in range(0, len(interleaved), 2)]
            rejected_data = [interleaved[i] for i in range(1, len(interleaved), 2)]

            def dpo_loss_fn(
                data: list[tinker.Datum], logprobs_list: list[torch.Tensor]
            ) -> tuple[torch.Tensor, dict[str, float]]:
                c_lps = [logprobs_list[i] for i in range(0, len(data), 2)]
                r_lps = [logprobs_list[i] for i in range(1, len(data), 2)]

                c_ratios = []
                r_ratios = []
                c_nlls = []
                for i in range(len(chosen_data)):
                    cw = torch.tensor(chosen_data[i].loss_fn_inputs["weights"].data, dtype=torch.float32)
                    rw = torch.tensor(rejected_data[i].loss_fn_inputs["weights"].data, dtype=torch.float32)
                    c_lp = torch.dot(c_lps[i].float(), cw)
                    c_rlp = torch.dot(chosen_ref_seqs[i].float(), cw)
                    r_lp = torch.dot(r_lps[i].float(), rw)
                    r_rlp = torch.dot(rejected_ref_seqs[i].float(), rw)

                    c_ratios.append(c_lp - c_rlp)
                    r_ratios.append(r_lp - r_rlp)
                    c_nlls.append(-c_lp / cw.sum().clamp_min(1.0))

                c_ratio_t = torch.stack(c_ratios)
                r_ratio_t = torch.stack(r_ratios)
                dpo_loss = -F.logsigmoid(args.beta * (c_ratio_t - r_ratio_t)).mean()
                nll_loss = torch.stack(c_nlls).mean()
                total_loss = dpo_loss + args.nll_alpha * nll_loss

                acc = (c_ratio_t > r_ratio_t).float().mean().item()
                margin = (args.beta * (c_ratio_t - r_ratio_t)).mean().item()
                return total_loss, {
                    "dpo_loss": float(dpo_loss.item()),
                    "nll_loss": float(nll_loss.item()),
                    "accuracy": float(acc),
                    "margin": float(margin),
                }

            lr = args.lr * max(0.1, 1.0 - global_step / max(total_steps, 1))
            fb_res = training_client.forward_backward_custom(interleaved, dpo_loss_fn).result()
            training_client.optim_step(
                types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
            ).result()

            global_step += 1
            m = fb_res.metrics
            step_logs.append({"step": global_step, "epoch": epoch, "lr": lr, **m})
            print(
                f"  step {global_step:3d}/{total_steps} (ep {epoch}) | lr={lr:.2e} | "
                f"dpo_loss={m.get('dpo_loss', 0):.4f} | acc={m.get('accuracy', 0):.2f} | "
                f"margin={m.get('margin', 0):.3f} | nll={m.get('nll_loss', 0):.4f}",
                flush=True,
            )

    sampler_path = training_client.save_weights_for_sampler(name=args.run_name).result().path
    state_path = training_client.save_state(name=f"{args.run_name}_state").result().path
    elapsed = time.time() - t0

    out_dir = ROOT / "outputs" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_name": args.run_name,
        "sft_state_path": args.sft_state_path,
        "pairs_path": args.pairs_path,
        "num_pairs": len(pair_datums),
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "nll_alpha": args.nll_alpha,
        "effort": args.effort,
        "elapsed_sec": round(elapsed, 1),
        "sampler_path": sampler_path,
        "state_path": state_path,
        "steps": step_logs,
    }
    out_path = out_dir / f"{args.run_name}_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved DPO manifest -> {out_path}")
    print(f"Sampler path: {sampler_path}")


if __name__ == "__main__":
    main()
