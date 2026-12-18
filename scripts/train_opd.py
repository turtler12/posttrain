"""Stage 2 (Pivot after SFT ablation): In-Context Editorial On-Policy Distillation (OPD).

Why this works where naive effort=0.0 SFT failed:
- Preserves Inkling-2-Mini's <thinking> planning capacity (effort=0.25)
- Trains strictly ON-POLICY on the student's own rollouts (zero exposure bias)
- Teacher = Inkling-2-Mini conditioned on our editorial style guide + 3 curated human gold
  excerpts from the TRAIN split (zero test leakage)
- Student = Inkling-2-Mini with ONLY the short vanilla system prompt (zero prompt bloat)
- Supervision = dense per-token negative reverse KL: (teacher_logprob - student_logprob)
  across BOTH thinking tokens and blog post prose tokens!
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
from src.prompts import BASE_SYSTEM_PROMPT, PROMPT_ENGINEERED_SYSTEM_PROMPT, build_messages
from src.tinker_utils import DEFAULT_BASE_MODEL, extract_text_and_thinking, get_inkling_renderer


def build_editorial_teacher_system(train_items: list[dict[str, Any]]) -> tuple[str, set[str]]:
    """Build an in-context editorial teacher prompt anchored to 3 real human TRAIN excerpts.

    Returns (teacher_system_prompt, exemplar_ids) so exemplar posts are excluded from the OPD
    prompt pool and the teacher never sees verbatim source text for the active training brief.
    """
    # Pick 3 diverse, high-craft TRAIN posts (Thinking Machines, Hazy Research, Anthropic Interp)
    preferred_sources = ["Thinking Machines Lab", "Hazy Research", "anthropic_interpretability"]
    picked: list[dict[str, Any]] = []
    for src in preferred_sources:
        for it in train_items:
            if it["source"] == src and 800 <= it["word_count"] <= 4500:
                picked.append(it)
                break

    exemplar_blocks = []
    for i, it in enumerate(picked, 1):
        # Take clean opening ~650 words so total teacher prefix stays tight (~2.8k tokens)
        excerpt = " ".join(it["text"].split()[:650])
        exemplar_blocks.append(
            f"### Human Reference Excerpt {i} ({it['source']} — {it['title']})\n{excerpt}\n"
        )

    teacher_system = (
        PROMPT_ENGINEERED_SYSTEM_PROMPT
        + "\n\nBelow are excerpts of the exact human research-blog voice, pacing, and intellectual "
        "restraint to emulate (match this prose craft, NOT the specific topics):\n\n"
        + "\n".join(exemplar_blocks)
    )
    exemplar_ids = {it["id"] for it in picked}
    return teacher_system, exemplar_ids


async def run_opd(args: argparse.Namespace) -> None:
    train_items = [json.loads(l) for l in open(ROOT / "data/processed/train.jsonl")]
    paper_path = ROOT / "data/processed/paper_briefs.jsonl"
    extra_prompts = [json.loads(l) for l in open(paper_path)] if paper_path.exists() else []

    teacher_system, exemplar_ids = build_editorial_teacher_system(train_items)
    filtered_train = [it for it in train_items if it["id"] not in exemplar_ids]
    prompt_pool = filtered_train + extra_prompts
    print(
        f"OPD prompt pool: {len(filtered_train)} blog briefs (excluded {len(exemplar_ids)} teacher exemplars) "
        f"+ {len(extra_prompts)} paper briefs = {len(prompt_pool)}"
    )
    renderer = get_inkling_renderer()
    stop_seqs = renderer.get_stop_sequences()

    sc = tinker.ServiceClient()
    teacher_client = sc.create_sampling_client(base_model=args.base_model)
    if args.init_state_path:
        print(f"Resuming LoRA weights from {args.init_state_path}...")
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

    t0 = time.time()
    step_logs: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        batch_items = rng.sample(prompt_pool, k=min(args.batch_size, len(prompt_pool)))

        student_prompts = [
            renderer.build_generation_prompt(
                build_messages(it["brief"], system_prompt=BASE_SYSTEM_PROMPT),
                effort=args.effort,
            )
            for it in batch_items
        ]
        teacher_prompts = [
            renderer.build_generation_prompt(
                build_messages(it["brief"], system_prompt=teacher_system),
                effort=args.effort,
            )
            for it in batch_items
        ]

        # 1. Sample on-policy rollouts from current student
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

        # Flatten trajectories
        trajs: list[tuple[dict[str, Any], tinker.ModelInput, tinker.ModelInput, list[int], list[float]]] = []
        for it, sp, tp, resp in zip(batch_items, student_prompts, teacher_prompts, sample_resps):
            for seq in resp.sequences:
                if not seq.tokens or not seq.logprobs:
                    continue
                trajs.append((it, sp, tp, list(seq.tokens), [float(x) for x in seq.logprobs]))

        if not trajs:
            print(f"[Step {step}] No valid trajectories, skipping.")
            continue

        # 2. Score every student rollout token under the in-context editorial teacher
        teacher_full_seqs = []
        teacher_prefix_lens = []
        for _, _, tp, toks, _ in trajs:
            tp_ints = tp.to_ints()
            teacher_prefix_lens.append(len(tp_ints))
            teacher_full_seqs.append(tinker.ModelInput.from_ints(tp_ints + toks))

        teacher_lps_all = await asyncio.gather(
            *[teacher_client.compute_logprobs_async(seq) for seq in teacher_full_seqs]
        )

        # 3. Assemble importance_sampling Datums with per-token negative reverse KL + optional deterministic RL reward
        datums: list[tinker.Datum] = []
        kl_vals: list[float] = []
        slop_vals: list[float] = []
        word_vals: list[int] = []
        det_rewards: list[float] = []

        # Precompute deterministic rewards per trajectory for group-centered GRPO bonus
        traj_dets: list[dict[str, Any] | None] = []
        for it, _, _, toks, _ in trajs:
            parsed, _ = renderer.parse_response(toks)
            txt, _ = extract_text_and_thinking(parsed)
            if txt:
                det = evaluate_post_deterministic(
                    txt,
                    brief=it["brief"]["raw_notes"],
                    target_words=it["brief"].get("target_words", 1400),
                )
                traj_dets.append(det)
                recall = det.get("brief_metric_recall")
                recall_v = float(recall) if recall is not None else 0.8
                len_r = float(det.get("length_ratio", 1.0))
                # Verifiable reward: strongly penalize AI-slop & bold-bullet spam, reward metric recall & target length
                r_det = (
                    -0.45 * float(det["slop_per_1k"])
                    - 0.25 * float(det["bold_colon_bullets"])
                    + 1.5 * recall_v
                    - 0.6 * abs(len_r - 1.0)
                )
                det_rewards.append(r_det)
            else:
                traj_dets.append(None)
                det_rewards.append(-3.0)

        mean_r = sum(det_rewards) / max(len(det_rewards), 1)
        std_r = (sum((x - mean_r) ** 2 for x in det_rewards) / max(len(det_rewards), 1)) ** 0.5 + 1e-6

        for (it, sp, _, toks, s_lps), t_lps_full, tp_len, det, r_det in zip(
            trajs, teacher_lps_all, teacher_prefix_lens, traj_dets, det_rewards
        ):
            t_len = len(toks)
            t_lps_slice = t_lps_full[tp_len : tp_len + t_len]
            if len(t_lps_slice) != t_len or any(x is None for x in t_lps_slice):
                continue

            s_lp_t = torch.tensor(s_lps, dtype=torch.float32)
            t_lp_t = torch.tensor([float(x) for x in t_lps_slice], dtype=torch.float32)
            # Negative reverse KL = -(log p - log q) = log q - log p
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

            datum = tinker.Datum(
                model_input=tinker.ModelInput.from_ints(inp_ints),
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData.from_torch(torch.tensor(tgt_ints, dtype=torch.int64)),
                    "logprobs": tinker.TensorData.from_torch(logprobs_padded),
                    "advantages": tinker.TensorData.from_torch(adv_padded),
                },
            )
            datums.append(datum)

            if det:
                slop_vals.append(det["slop_per_1k"])
                word_vals.append(det["word_count"])

        if not datums:
            continue

        # 4. Importance-sampling policy update
        lr = args.lr * max(0.15, 1.0 - (step - 1) / max(args.steps, 1))
        fb_res = training_client.forward_backward(datums, loss_fn="importance_sampling").result()
        training_client.optim_step(
            types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
        ).result()

        # Refresh on-policy sampler weights every step (fast in Tinker!)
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
            f"[OPD Step {step:2d}/{args.steps}] trajs={len(datums)} | rev_KL={mean_kl:.4f} | "
            f"slop/1k={mean_slop:.2f} | words={mean_words:.0f} | lr={lr:.2e} | {elapsed:.1f}s",
            flush=True,
        )

        if step in {12, args.steps}:
            ckpt_name = f"{args.run_name}_step{step}"
            sampler_path = training_client.save_weights_for_sampler(name=ckpt_name).result().path
            state_path = training_client.save_state(name=f"{ckpt_name}_state").result().path
            checkpoints.append(
                {
                    "step": step,
                    "reverse_kl": round(mean_kl, 4),
                    "sampler_path": sampler_path,
                    "state_path": state_path,
                }
            )
            print(f"  -> Saved checkpoint {ckpt_name}: {sampler_path}", flush=True)

        # Flush live manifest every step so /training-recipe polls live progress automatically
        out_dir = ROOT / "outputs" / "checkpoints"
        out_dir.mkdir(parents=True, exist_ok=True)
        latest_ckpt = checkpoints[-1] if checkpoints else {}
        live_manifest = {
            "run_name": args.run_name,
            "method": "in_context_editorial_opd",
            "base_model": args.base_model,
            "rank": args.rank,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "group_size": args.group_size,
            "lr": args.lr,
            "kl_coef": args.kl_coef,
            "det_reward_coef": args.det_reward_coef,
            "effort": args.effort,
            "sampler_path": latest_ckpt.get("sampler_path"),
            "state_path": latest_ckpt.get("state_path"),
            "checkpoints": checkpoints,
            "history": step_logs,
        }
        (out_dir / f"{args.run_name}_manifest.json").write_text(json.dumps(live_manifest, indent=2))

    out_dir = ROOT / "outputs" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = checkpoints[-1] if checkpoints else {}
    manifest = {
        "run_name": args.run_name,
        "method": "in_context_editorial_opd",
        "base_model": args.base_model,
        "rank": args.rank,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "lr": args.lr,
        "effort": args.effort,
        "sampler_path": final_ckpt.get("sampler_path"),
        "state_path": final_ckpt.get("state_path"),
        "checkpoints": checkpoints,
        "history": step_logs,
    }
    out_path = out_dir / f"{args.run_name}_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved OPD manifest -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="opd_v1")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--kl-coef", type=float, default=1.0)
    ap.add_argument("--det-reward-coef", type=float, default=0.0, help="Weight on verifiable anti-slop/grounding RL bonus")
    ap.add_argument("--init-state-path", default=None, help="Optional tinker:// state_path to resume from")
    ap.add_argument("--effort", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=2600)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(run_opd(args))


if __name__ == "__main__":
    main()
