"""Hillclimbing Stage 3: Cross-Model Multi-Task Hybrid OPD (`opd_comm_v3`).

Intentional upgrades over opd_hybrid_v2 to hillclimb ALL 4 benchmarks simultaneously:
1. Stronger Teacher: `thinkingmachines/Inkling-2-Small` + `COMMUNICATION_SYSTEM_PROMPT`
   (breaks the self-distillation ceiling while staying 100% tokenizer-aligned).
2. Zero-Prompt Student: `thinkingmachines/Inkling-2-Mini:peft:65536:free` with NO system
   prompt, internalizing communication_v2 + human craft directly into LoRA weights.
3. Multi-Task Prompt Mix (50% blog/paper briefs, 30% structured/long-form writing,
   20% hard technical reasoning) to boost WritingBench, LongBench-Write, and Arena-Hard
   alongside our primary Blog Test.
4. Verifiable Deterministic RL Bonus (anti-slop, zero em-dash/bold-bullet spam,
   length-band adherence, brief-metric recall) with zero LLM judge in the training loop.
"""

from __future__ import annotations

import argparse
import asyncio
import json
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
from tinker import types

from src.metrics import evaluate_post_deterministic
from src.prompts import COMMUNICATION_SYSTEM_PROMPT, format_brief_user_message
from src.tinker_utils import DEFAULT_BASE_MODEL, extract_text_and_thinking, get_inkling_renderer

DEFAULT_TEACHER_MODEL = "thinkingmachines/Inkling-2-Small"


def load_multitask_pools() -> dict[str, list[dict[str, Any]]]:
    blog_items = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    paper_path = ROOT / "data/processed/paper_briefs.jsonl"
    paper_items = [json.loads(l) for l in open(paper_path)] if paper_path.exists() else []
    mt_path = ROOT / "data/processed/multitask_opd_prompts.jsonl"
    mt_items = [json.loads(l) for l in open(mt_path)] if mt_path.exists() else []

    blog_pool = [
        {
            "id": it["id"],
            "domain": "blog",
            "user_msg": format_brief_user_message(it["brief"]),
            "brief_notes": it["brief"]["raw_notes"],
            "target_words": it["brief"].get("target_words", 1400),
        }
        for it in (blog_items + paper_items)
    ]
    writing_pool = [
        {
            "id": it["id"],
            "domain": "writing",
            "user_msg": it["prompt"],
            "brief_notes": it["prompt"],
            "target_words": it.get("target_words"),
        }
        for it in mt_items
        if it.get("domain") == "writing"
    ]
    reasoning_pool = [
        {
            "id": it["id"],
            "domain": "reasoning",
            "user_msg": it["prompt"],
            "brief_notes": None,
            "target_words": None,
        }
        for it in mt_items
        if it.get("domain") == "reasoning"
    ]
    return {"blog": blog_pool, "writing": writing_pool, "reasoning": reasoning_pool}


def sample_stratified_batch(pools: dict[str, list[dict[str, Any]]], batch_size: int, rng: random.Random) -> list[dict[str, Any]]:
    """50% blog, 30% diverse/long-form writing, 20% hard reasoning."""
    out: list[dict[str, Any]] = []
    domains = ["blog", "writing", "reasoning"]
    weights = [0.50, 0.30, 0.20]
    for _ in range(batch_size):
        d = rng.choices(domains, weights=weights, k=1)[0]
        pool = pools[d] or pools["blog"]
        out.append(rng.choice(pool))
    return out


async def run_opd_v3(args: argparse.Namespace) -> None:
    pools = load_multitask_pools()
    print(
        f"[OPD v3] Pools: blog={len(pools['blog'])}, writing={len(pools['writing'])}, reasoning={len(pools['reasoning'])}"
    )
    print(f"[OPD v3] Teacher={args.teacher_model} (communication_v2) -> Student={args.base_model} (zero-prompt)")

    renderer = get_inkling_renderer()
    stop_seqs = renderer.get_stop_sequences()

    sc = tinker.ServiceClient()
    teacher_client = sc.create_sampling_client(base_model=args.teacher_model)
    if args.init_state_path:
        print(f"[OPD v3] Resuming LoRA weights from {args.init_state_path}...")
        training_client = sc.create_training_client_from_state(args.init_state_path).result()
    else:
        training_client = sc.create_lora_training_client(
            base_model=args.base_model,
            rank=args.rank,
            seed=args.seed,
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
        ).result()
    student_sampler = training_client.save_weights_and_get_sampling_client().result()

    rng = random.Random(args.seed)
    sampling_params = types.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stop=stop_seqs,
    )

    out_dir = ROOT / "outputs" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / f"{args.run_name}_manifest.json"

    t0 = time.time()
    step_logs: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        batch_items = sample_stratified_batch(pools, args.batch_size, rng)

        # Student: ZERO system prompt (pure weights!)
        student_prompts = [
            renderer.build_generation_prompt(
                [{"role": "user", "content": it["user_msg"]}],
                effort=args.effort,
            )
            for it in batch_items
        ]
        # Teacher: Inkling-2-Small + COMMUNICATION_SYSTEM_PROMPT
        teacher_prompts = [
            renderer.build_generation_prompt(
                [
                    {"role": "system", "content": COMMUNICATION_SYSTEM_PROMPT},
                    {"role": "user", "content": it["user_msg"]},
                ],
                effort=args.effort,
            )
            for it in batch_items
        ]

        sample_resps = await asyncio.gather(
            *[
                student_sampler.sample_async(
                    prompt=sp,
                    num_samples=args.group_size,
                    sampling_params=sampling_params,
                )
                for sp in student_prompts
            ]
        )

        trajs: list[tuple[dict[str, Any], tinker.ModelInput, tinker.ModelInput, list[int], list[float]]] = []
        for it, sp, tp, resp in zip(batch_items, student_prompts, teacher_prompts, sample_resps):
            for seq in resp.sequences:
                if not seq.tokens or not seq.logprobs:
                    continue
                trajs.append((it, sp, tp, list(seq.tokens), [float(x) for x in seq.logprobs]))

        if not trajs:
            continue

        teacher_full_seqs = []
        teacher_prefix_lens = []
        for _, _, tp, toks, _ in trajs:
            tp_ints = tp.to_ints()
            teacher_prefix_lens.append(len(tp_ints))
            teacher_full_seqs.append(tinker.ModelInput.from_ints(tp_ints + toks))

        teacher_lps_all = await asyncio.gather(
            *[teacher_client.compute_logprobs_async(seq) for seq in teacher_full_seqs]
        )

        # Compute deterministic verifiable rewards per trajectory
        traj_dets: list[dict[str, Any] | None] = []
        det_rewards: list[float] = []
        for it, _, _, toks, _ in trajs:
            parsed, _ = renderer.parse_response(toks)
            txt, _ = extract_text_and_thinking(parsed)
            if txt:
                det = evaluate_post_deterministic(
                    txt,
                    brief=it.get("brief_notes"),
                    target_words=it.get("target_words"),
                )
                traj_dets.append(det)
                if it["domain"] == "reasoning":
                    # For reasoning: mild slop/bullet penalty only (don't force length)
                    r_det = -0.30 * float(det["slop_per_1k"]) - 0.15 * float(det["bold_colon_bullets"])
                else:
                    recall = det.get("brief_metric_recall")
                    recall_v = float(recall) if recall is not None else 0.85
                    len_r = float(det.get("length_ratio", 1.0)) if it.get("target_words") else 1.0
                    em_d = float(det.get("em_dashes_per_1k", 0.0))
                    r_det = (
                        -0.50 * float(det["slop_per_1k"])
                        - 0.30 * float(det["bold_colon_bullets"])
                        - 0.10 * max(0.0, em_d - 2.0)
                        + 1.5 * recall_v
                        - 0.8 * abs(len_r - 1.0)
                    )
                det_rewards.append(r_det)
            else:
                traj_dets.append(None)
                det_rewards.append(-3.0)

        mean_r = sum(det_rewards) / max(len(det_rewards), 1)
        std_r = (sum((x - mean_r) ** 2 for x in det_rewards) / max(len(det_rewards), 1)) ** 0.5 + 1e-6

        datums: list[tinker.Datum] = []
        kl_vals: list[float] = []
        slop_vals: list[float] = []
        word_vals: list[int] = []

        for (it, sp, _, toks, s_lps), t_lps_full, tp_len, det, r_det in zip(
            trajs, teacher_lps_all, teacher_prefix_lens, traj_dets, det_rewards
        ):
            t_len = len(toks)
            t_lps_slice = t_lps_full[tp_len : tp_len + t_len]
            if len(t_lps_slice) != t_len or any(x is None for x in t_lps_slice):
                continue

            s_lp_t = torch.tensor(s_lps, dtype=torch.float32)
            t_lp_t = torch.tensor([float(x) for x in t_lps_slice], dtype=torch.float32)
            rev_kl = s_lp_t - t_lp_t
            kl_vals.append(float(rev_kl.mean().item()))
            rl_bonus = args.det_reward_coef * ((r_det - mean_r) / std_r)
            adv_comp = torch.clamp(-args.kl_coef * rev_kl + rl_bonus, -5.0, 5.0)

            sp_ints = sp.to_ints()
            full_s = sp_ints + toks
            inp_ints = full_s[:-1]
            tgt_ints = full_s[1:]
            prompt_pad = len(sp_ints) - 1

            logprobs_padded = torch.cat([torch.zeros(prompt_pad, dtype=torch.float32), s_lp_t])
            adv_padded = torch.cat([torch.zeros(prompt_pad, dtype=torch.float32), adv_comp])

            datums.append(
                tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(inp_ints),
                    loss_fn_inputs={
                        "target_tokens": tinker.TensorData.from_torch(torch.tensor(tgt_ints, dtype=torch.int64)),
                        "logprobs": tinker.TensorData.from_torch(logprobs_padded),
                        "advantages": tinker.TensorData.from_torch(adv_padded),
                    },
                )
            )
            if det:
                slop_vals.append(det["slop_per_1k"])
                word_vals.append(det["word_count"])

        if not datums:
            continue

        lr = args.lr * max(0.15, 1.0 - (step - 1) / max(args.steps, 1))
        training_client.forward_backward(datums, loss_fn="importance_sampling").result()
        training_client.optim_step(
            types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
        ).result()
        student_sampler = training_client.save_weights_and_get_sampling_client().result()

        mean_kl = sum(kl_vals) / max(len(kl_vals), 1)
        mean_slop = sum(slop_vals) / max(len(slop_vals), 1) if slop_vals else 0.0
        mean_words = sum(word_vals) / max(len(word_vals), 1) if word_vals else 0.0
        elapsed = time.time() - t0
        rec = {
            "step": step,
            "lr": round(lr, 7),
            "num_trajs": len(datums),
            "reverse_kl": round(mean_kl, 4),
            "avg_slop_per_1k": round(mean_slop, 2),
            "avg_words": round(mean_words, 0),
            "elapsed_s": round(elapsed, 1),
        }
        step_logs.append(rec)
        print(
            f"[OPD v3 Step {step:2d}/{args.steps}] trajs={len(datums)} | rev_KL={mean_kl:.4f} | "
            f"slop/1k={mean_slop:.2f} | words={mean_words:.0f} | lr={lr:.2e} | {elapsed:.1f}s",
            flush=True,
        )

        if step in {12, args.steps}:
            ckpt_name = f"{args.run_name}_step{step}"
            sp = training_client.save_weights_for_sampler(name=ckpt_name).result().path
            stp = training_client.save_state(name=f"{ckpt_name}_state").result().path
            checkpoints.append(
                {"step": step, "reverse_kl": round(mean_kl, 4), "sampler_path": sp, "state_path": stp}
            )
            print(f"  -> Saved checkpoint {ckpt_name}: {sp}", flush=True)

        latest = checkpoints[-1] if checkpoints else {}
        manifest_path.write_text(
            json.dumps(
                {
                    "run_name": args.run_name,
                    "method": "cross_model_multitask_hybrid_opd",
                    "teacher_model": args.teacher_model,
                    "base_model": args.base_model,
                    "rank": args.rank,
                    "steps": args.steps,
                    "batch_size": args.batch_size,
                    "group_size": args.group_size,
                    "lr": args.lr,
                    "kl_coef": args.kl_coef,
                    "det_reward_coef": args.det_reward_coef,
                    "effort": args.effort,
                    "sampler_path": latest.get("sampler_path"),
                    "state_path": latest.get("state_path"),
                    "checkpoints": checkpoints,
                    "history": step_logs,
                },
                indent=2,
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="opd_comm_v3")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    ap.add_argument("--init-state-path", default=None)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-coef", type=float, default=1.5)
    ap.add_argument("--det-reward-coef", type=float, default=0.18)
    ap.add_argument("--effort", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=2800)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    asyncio.run(run_opd_v3(args))


if __name__ == "__main__":
    main()
