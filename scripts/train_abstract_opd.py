"""Iteration 2 Stage 1: In-Context Editorial On-Policy Distillation (OPD) for Research Abstracts.

Bridges the cold-start gap fast (16 steps x 8 rollouts = 128 on-policy trajectories in ~7-8 min):
- Teacher: Inkling-2-Mini (or Inkling-2-Small) conditioned on our strongest anti-slop
  FRONTIER_ABSTRACT_SYSTEM + 4 curated real published arXiv abstracts from TRAIN!
- Student: Inkling-2-Mini with ONLY the short vanilla POLICY_ABSTRACT_SYSTEM (effort=0.15).
- Dense per-token negative reverse KL across BOTH <thinking> and abstract tokens + mild
  deterministic anti-slop & length-band RL bonus.
- Saves rollouts so Stage 2 GRPO Run 3 co-evolves R_disc_v3 with OPD rollouts as hard negatives!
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

from src.abstract_verifier import (
    POLICY_ABSTRACT_SYSTEM,
    StyleDiscriminator,
    check_deterministic_abstract,
)
from src.tinker_utils import DEFAULT_BASE_MODEL, extract_text_and_thinking, get_inkling_renderer

DATA_DIR = ROOT / "data" / "abstracts"
GRPO_OUT = ROOT / "outputs" / "grpo"

ABSTRACT_TEACHER_BASE = """You are a senior ML researcher writing an abstract for a NeurIPS / ICLR / ICML Oral or Spotlight paper.

Write a single, tight, information-dense paragraph (150-210 words) grounded strictly in the provided research notes/facts.
Rules:
1. Open immediately in sentence 1 with the core technical problem, bottleneck, or key insight—NEVER open with throat-clearing ("In recent years...", "Large language models have revolutionized...", "With the rapid growth of...").
2. Name the exact mechanism/method concretely—zero vague fluff ("novel framework", "comprehensive approach", "robust pipeline", "seamlessly", "crucially", "notably", "delve", "not only X, but also Y").
3. Pack in the exact quantitative results, benchmarks, model scales, and gains verbatim from the notes. Never invent any unprovided number.
4. Calibrate claims precisely and keep rhythm sharp, understated, and human (minimal em-dashes, no bullet lists, no headers, no meta-commentary).
5. Output ONLY the single-paragraph abstract."""


def build_teacher_system(train_rows: list[dict[str, Any]]) -> str:
    # Pick 4 tight, high-density real published abstracts from TRAIN (145-195 words)
    good = [r for r in train_rows if 145 <= r["abstract_words"] <= 195][:4]
    exemplars = "\n\n".join(f"Example {i} ({r['title']}):\n{r['abstract']}" for i, r in enumerate(good, 1))
    return (
        ABSTRACT_TEACHER_BASE
        + "\n\nMatch the crisp academic cadence, density, and understated author voice of these real published abstracts "
        "(emulate their prose craft, never their topics):\n\n"
        + exemplars
    )


def write_status(phase: str, detail: str) -> None:
    GRPO_OUT.mkdir(parents=True, exist_ok=True)
    (GRPO_OUT / "pipeline_status.json").write_text(
        json.dumps({"phase": phase, "detail": detail, "ts": time.time()}, indent=2)
    )


async def run_abstract_opd(args: argparse.Namespace) -> None:
    GRPO_OUT.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in open(DATA_DIR / "train.jsonl")]
    teacher_sys = build_teacher_system(train_rows)
    disc_path = GRPO_OUT / "disc_v2.joblib"
    if not disc_path.exists():
        disc_path = GRPO_OUT / "disc_v1.joblib"
    disc = StyleDiscriminator.load(disc_path) if disc_path.exists() else None

    renderer = get_inkling_renderer()
    stop_seqs = renderer.get_stop_sequences()
    sc = tinker.ServiceClient()
    teacher_client = await sc.create_sampling_client_async(base_model=args.teacher_model)
    tc = await sc.create_lora_training_client_async(
        base_model=DEFAULT_BASE_MODEL, rank=32, seed=args.seed, train_mlp=True, train_attn=True, train_unembed=True
    )
    student_sampler = await tc.save_weights_and_get_sampling_client_async()

    rng = random.Random(args.seed)
    sampling_params = types.SamplingParams(max_tokens=500, temperature=0.85, stop=stop_seqs)
    manifest_path = GRPO_OUT / f"{args.run_name}_manifest.json"
    rollout_log = GRPO_OUT / f"{args.run_name}_rollouts.jsonl"
    rollout_log.write_text("")

    t0 = time.time()
    history: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        write_status(args.run_name, f"Running Iter-2 OPD warm-start step {step}/{args.steps} (teacher={args.teacher_model.split('/')[-1]})...")
        batch = rng.sample(train_rows, k=min(args.batch_size, len(train_rows)))

        s_prompts = [
            renderer.build_generation_prompt(
                [{"role": "system", "content": POLICY_ABSTRACT_SYSTEM}, {"role": "user", "content": r["user_prompt"]}],
                effort=args.effort,
            )
            for r in batch
        ]
        t_prompts = [
            renderer.build_generation_prompt(
                [{"role": "system", "content": teacher_sys}, {"role": "user", "content": r["user_prompt"]}],
                effort=args.effort,
            )
            for r in batch
        ]

        try:
            resps = await asyncio.wait_for(
                asyncio.gather(
                    *[student_sampler.sample_async(prompt=sp, num_samples=args.group_size, sampling_params=sampling_params) for sp in s_prompts]
                ),
                timeout=90.0,
            )
        except Exception as e:
            print(f"[Abstract OPD Step {step}] Sample timeout/err ({e}), retrying...", flush=True)
            student_sampler = await tc.save_weights_and_get_sampling_client_async()
            continue

        trajs = []
        for it, sp, tp, resp in zip(batch, s_prompts, t_prompts, resps):
            for seq in resp.sequences:
                if not seq.tokens or not seq.logprobs:
                    continue
                parsed, _ = renderer.parse_response(seq.tokens)
                txt, _ = extract_text_and_thinking(parsed)
                trajs.append((it, sp, tp, list(seq.tokens), [float(x) for x in seq.logprobs], txt))

        if not trajs:
            continue

        t_seqs, t_lens = [], []
        for _, _, tp, toks, _, _ in trajs:
            tp_ints = tp.to_ints()
            t_lens.append(len(tp_ints))
            t_seqs.append(tinker.ModelInput.from_ints(tp_ints + toks))
        try:
            t_lps_all = await asyncio.wait_for(
                asyncio.gather(*[teacher_client.compute_logprobs_async(s) for s in t_seqs]),
                timeout=90.0,
            )
        except Exception as e:
            print(f"[Abstract OPD Step {step}] Teacher logprobs timeout/err ({e}), skipping step...", flush=True)
            continue

        txts = [x[5] for x in trajs]
        p_reals = disc.predict_real_prob(txts) if disc else [0.5] * len(txts)
        dets = [check_deterministic_abstract(t, it["input_text"], it["atomic_facts"]) for (it, _, _, _, _, _), t in zip(trajs, txts)]

        # Deterministic anti-slop + length-band + p_real bonus
        det_rews = []
        for d, pr in zip(dets, p_reals):
            r_det = 0.6 * min(pr, 0.80) + 0.8 * d["fact_recall"] - 0.15 * min(d["slop_per_1k"], 8.0) - d["len_pen"] - (0.3 if len(d["unsupported_metrics"]) >= 2 else 0.0)
            det_rews.append(r_det)
        mr = sum(det_rews) / max(len(det_rews), 1)
        sr = (sum((x - mr) ** 2 for x in det_rews) / max(len(det_rews), 1)) ** 0.5 + 1e-6

        datums: list[tinker.Datum] = []
        kl_vals, slop_vals, word_vals, preal_vals, faith_vals = [], [], [], [], []
        with open(rollout_log, "a") as rf:
            for (it, sp, _, toks, s_lps, txt), t_full, tp_len, d, pr, r_det in zip(trajs, t_lps_all, t_lens, dets, p_reals, det_rews):
                t_slice = t_full[tp_len : tp_len + len(toks)]
                if len(t_slice) != len(toks) or any(x is None for x in t_slice):
                    continue
                s_t = torch.tensor(s_lps, dtype=torch.float32)
                t_t = torch.tensor([float(x) for x in t_slice], dtype=torch.float32)
                rev_kl = s_t - t_t
                kl_vals.append(float(rev_kl.mean().item()))
                slop_vals.append(d["slop_per_1k"])
                word_vals.append(d["word_count"])
                preal_vals.append(pr)
                faith_vals.append(1.0 if len(d["unsupported_metrics"]) <= 1 else 0.0)
                if len(txt.split()) >= 80:
                    rf.write(json.dumps({"step": step, "id": it["id"], "text": txt, "p_real": pr}, ensure_ascii=False) + "\n")

                adv_comp = torch.clamp(-args.kl_coef * rev_kl + args.det_coef * ((r_det - mr) / sr), -5.0, 5.0)
                sp_ints = sp.to_ints()
                full_s = sp_ints + toks
                pad = len(sp_ints) - 1
                datums.append(
                    tinker.Datum(
                        model_input=tinker.ModelInput.from_ints(full_s[:-1]),
                        loss_fn_inputs={
                            "target_tokens": tinker.TensorData.from_torch(torch.tensor(full_s[1:], dtype=torch.int64)),
                            "logprobs": tinker.TensorData.from_torch(torch.cat([torch.zeros(pad), s_t])),
                            "advantages": tinker.TensorData.from_torch(torch.cat([torch.zeros(pad), adv_comp])),
                        },
                    )
                )

        if not datums:
            continue

        lr = args.lr * max(0.2, 1.0 - (step - 1) / max(args.steps, 1))
        await (await tc.forward_backward_async(datums, loss_fn="importance_sampling")).result_async()
        await (await tc.optim_step_async(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))).result_async()
        student_sampler = await tc.save_weights_and_get_sampling_client_async()

        elapsed = time.time() - t0
        rec = {
            "step": step,
            "reverse_kl": round(sum(kl_vals) / max(len(kl_vals), 1), 4),
            "avg_slop_per_1k": round(sum(slop_vals) / max(len(slop_vals), 1), 2),
            "mean_disc": round(sum(preal_vals) / max(len(preal_vals), 1), 4),
            "faith_pass_rate": round(sum(faith_vals) / max(len(faith_vals), 1), 4),
            "avg_words": round(sum(word_vals) / max(len(word_vals), 1), 1),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(rec)
        print(
            f"[Abstract OPD Step {step:2d}/{args.steps}] rev_KL={rec['reverse_kl']:.4f} | "
            f"p_real={rec['mean_disc']:.3f} | slop={rec['avg_slop_per_1k']:.2f} | "
            f"faith={rec['faith_pass_rate']*100:.0f}% | words={rec['avg_words']:.0f} | {elapsed:.1f}s",
            flush=True,
        )

        if step in {args.steps // 2, args.steps}:
            cname = f"{args.run_name}_step{step}"
            sp = (await (await tc.save_weights_for_sampler_async(name=cname)).result_async()).path
            stp = (await (await tc.save_state_async(name=f"{cname}_state")).result_async()).path
            checkpoints.append({"step": step, "sampler_path": sp, "state_path": stp, "reverse_kl": rec["reverse_kl"]})
            print(f"  -> Saved checkpoint {cname}: {sp}", flush=True)

        latest = checkpoints[-1] if checkpoints else {}
        manifest_path.write_text(
            json.dumps(
                {
                    "run_name": args.run_name,
                    "teacher_model": args.teacher_model,
                    "total_steps": args.steps,
                    "effort": args.effort,
                    "sampler_path": latest.get("sampler_path"),
                    "state_path": latest.get("state_path"),
                    "checkpoints": checkpoints,
                    "history": history,
                },
                indent=2,
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="abstract_opd_v1")
    ap.add_argument("--teacher-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--kl-coef", type=float, default=1.5)
    ap.add_argument("--det-coef", type=float, default=0.15)
    ap.add_argument("--effort", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()
    asyncio.run(run_abstract_opd(args))


if __name__ == "__main__":
    main()
