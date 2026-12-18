"""Track B Cool Technique #2: Anti-Slop Contrastive DPO (+ RPO NLL Anchor) on Raw `Inkling-2-Mini-Base`.

Starts from `base_sft_v1` (which has zero generic RLHF baggage), samples on-policy drafts
from `base_sft_v1` AND pulls vanilla Instruct-model AI-slop drafts as explicit hard negatives,
then trains DPO + mild chosen-NLL anchor (alpha=0.05) so the raw Base model actively rejects
chatbot clichés while sharpening pure human engineering prose.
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
from tinker_cookbook import renderers
from tinker_cookbook.renderers.base import TrainOnWhat
from tinker_cookbook.supervised import common as sft_common
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.metrics import evaluate_post_deterministic
from src.prompts import BASE_SYSTEM_PROMPT, build_messages
from src.tinker_utils import DEFAULT_BASE_MODEL, get_inkling_renderer, sample_batch_async

BASE_PRETRAINED_MODEL = "thinkingmachines/Inkling-2-Mini-Base"


async def build_base_dpo_pairs(
    train_items: list[dict[str, Any]],
    sft_sampler_path: str,
) -> list[dict[str, Any]]:
    tok = get_tokenizer(BASE_PRETRAINED_MODEL)
    base_renderer = renderers.get_renderer("inkling2_role_colon", tok)
    sc = tinker.ServiceClient()
    sft_client = sc.create_sampling_client(model_path=sft_sampler_path)
    params = types.SamplingParams(
        max_tokens=2600,
        temperature=0.85,
        stop=base_renderer.get_stop_sequences(),
    )
    sem = asyncio.Semaphore(10)

    async def _sample_sft(it: dict[str, Any]) -> list[str]:
        msgs = build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT)
        prompt = base_renderer.build_generation_prompt(msgs)
        async with sem:
            resp = await sft_client.sample_async(prompt=prompt, num_samples=2, sampling_params=params)
        outs = []
        for seq in resp.sequences:
            parsed, _ = base_renderer.parse_response(seq.tokens)
            c = parsed.get("content", "")
            outs.append(c.strip() if isinstance(c, str) else str(c).strip())
        return outs

    print(f"[Base DPO] Sampling 2 on-policy drafts from base_sft_v1 across {len(train_items)} briefs...")
    sft_samples = await asyncio.gather(*[_sample_sft(it) for it in train_items])

    print(f"[Base DPO] Sampling 1 Instruct-model AI-slop hard negative per brief...")
    inst_client = sc.create_sampling_client(base_model=DEFAULT_BASE_MODEL)
    inst_renderer = get_inkling_renderer()
    convs = [build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT) for it in train_items]
    inst_outs = await sample_batch_async(
        inst_client, inst_renderer, convs, effort=0.25, max_tokens=2600, temperature=0.75, num_samples=1
    )

    pairs: list[dict[str, Any]] = []
    for it, sft_list, inst_list in zip(train_items, sft_samples, inst_outs):
        gold = it["text"]
        gold_w = max(len(gold.split()), 1)
        msgs = build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT)

        # Pair 1: Human Gold vs worst on-policy base_sft_v1 draft (length-filtered)
        valid_sft = [t for t in sft_list if len(t.split()) >= 200]
        if valid_sft:
            worst = max(valid_sft, key=lambda t: evaluate_post_deterministic(t, brief=it["brief"]["raw_notes"])["slop_per_1k"])
            if 0.40 <= len(worst.split()) / gold_w <= 2.0:
                pairs.append({"id": f"{it['id']}__onpolicy", "messages": msgs, "chosen": gold, "rejected": worst})

        # Pair 2: Human Gold vs Instruct AI-Slop Hard Negative (length-filtered)
        slop_neg = inst_list[0]["text"].strip()
        if len(slop_neg.split()) >= 200 and 0.40 <= len(slop_neg.split()) / gold_w <= 2.0:
            pairs.append({"id": f"{it['id']}__instruct_slop", "messages": msgs, "chosen": gold, "rejected": slop_neg})

    print(f"[Base DPO] Built {len(pairs)} length-filtered contrastive pairs.")
    return pairs


async def compute_ref_lps(ref_client: tinker.SamplingClient, datums: list[tinker.Datum]) -> list[torch.Tensor]:
    seqs = []
    for d in datums:
        t = d.loss_fn_inputs["target_tokens"].data
        seqs.append(d.model_input.append_int(int(t[-1])) if t else d.model_input)
    lps = await asyncio.gather(*[ref_client.compute_logprobs_async(s) for s in seqs])
    return [torch.tensor(x[1:], dtype=torch.float32) for x in lps]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="base_dpo_v1")
    ap.add_argument("--sft-sampler-path", required=True)
    ap.add_argument("--sft-state-path", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_items = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    pairs = asyncio.run(build_base_dpo_pairs(train_items, args.sft_sampler_path))

    tok = get_tokenizer(BASE_PRETRAINED_MODEL)
    renderer = renderers.get_renderer("inkling2_role_colon", tok)
    pair_datums: list[tuple[tinker.Datum, tinker.Datum]] = []
    for p in pairs:
        c_mi, c_w = renderer.build_supervised_examples(
            [*p["messages"], {"role": "assistant", "content": p["chosen"]}],
            train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        )[0]
        r_mi, r_w = renderer.build_supervised_examples(
            [*p["messages"], {"role": "assistant", "content": p["rejected"]}],
            train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        )[0]
        pair_datums.append(
            (
                sft_common.datum_from_model_input_weights(c_mi, c_w, max_length=10000),
                sft_common.datum_from_model_input_weights(r_mi, r_w, max_length=10000),
            )
        )

    sc = tinker.ServiceClient()
    tc = sc.create_training_client_from_state(args.sft_state_path).result()
    ref_client = tc.save_weights_and_get_sampling_client().result()

    rng = random.Random(args.seed)
    steps_per_ep = math.ceil(len(pair_datums) / args.batch_size)
    total_steps = steps_per_ep * args.epochs
    global_step = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        idxs = list(range(len(pair_datums)))
        rng.shuffle(idxs)
        for start in range(0, len(idxs), args.batch_size):
            batch_pairs = [pair_datums[i] for i in idxs[start : start + args.batch_size]]
            interleaved = [d for pair in batch_pairs for d in pair]
            ref_lps = asyncio.run(compute_ref_lps(ref_client, interleaved))
            c_ref = [ref_lps[i] for i in range(0, len(interleaved), 2)]
            r_ref = [ref_lps[i] for i in range(1, len(interleaved), 2)]
            c_data = [interleaved[i] for i in range(0, len(interleaved), 2)]
            r_data = [interleaved[i] for i in range(1, len(interleaved), 2)]

            def loss_fn(data, lps_list):
                c_lps = [lps_list[i] for i in range(0, len(data), 2)]
                r_lps = [lps_list[i] for i in range(1, len(data), 2)]
                c_ratios, r_ratios, c_nlls = [], [], []
                for i in range(len(c_data)):
                    cw = torch.tensor(c_data[i].loss_fn_inputs["weights"].data, dtype=torch.float32)
                    rw = torch.tensor(r_data[i].loss_fn_inputs["weights"].data, dtype=torch.float32)
                    clp = torch.dot(c_lps[i].float(), cw)
                    rlp = torch.dot(r_lps[i].float(), rw)
                    c_ratios.append(clp - torch.dot(c_ref[i].float(), cw))
                    r_ratios.append(rlp - torch.dot(r_ref[i].float(), rw))
                    c_nlls.append(-clp / cw.sum().clamp_min(1.0))
                cr_t, rr_t = torch.stack(c_ratios), torch.stack(r_ratios)
                dpo = -F.logsigmoid(args.beta * (cr_t - rr_t)).mean()
                nll = torch.stack(c_nlls).mean()
                return dpo + args.nll_alpha * nll, {
                    "dpo_loss": float(dpo.item()),
                    "acc": float((cr_t > rr_t).float().mean().item()),
                    "margin": float((args.beta * (cr_t - rr_t)).mean().item()),
                }

            lr = args.lr * max(0.15, 1.0 - global_step / max(total_steps, 1))
            fb = tc.forward_backward_custom(interleaved, loss_fn).result()
            tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)).result()
            global_step += 1
            m = fb.metrics
            print(
                f"  base_dpo step {global_step:2d}/{total_steps} | lr={lr:.2e} | "
                f"dpo={m.get('dpo_loss', 0):.4f} | acc={m.get('acc', 0):.2f} | margin={m.get('margin', 0):.3f}",
                flush=True,
            )

    sp = tc.save_weights_for_sampler(name=args.run_name).result().path
    stp = tc.save_state(name=f"{args.run_name}_state").result().path
    out_path = ROOT / "outputs" / "checkpoints" / f"{args.run_name}_manifest.json"
    out_path.write_text(
        json.dumps(
            {
                "run_name": args.run_name,
                "base_model": BASE_PRETRAINED_MODEL,
                "renderer": "inkling2_role_colon",
                "num_pairs": len(pair_datums),
                "sampler_path": sp,
                "state_path": stp,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    print(f"\nSaved Base DPO manifest -> {out_path}\nSampler path: {sp}")


if __name__ == "__main__":
    main()
