"""Online GRPO for Research Paper Abstracts (Run 1 & Run 2 Co-Evolving Anti-Slop Loop).

- Group size G=6, batch_size=4 prompts -> 24 on-policy rollouts/step (~35-45s/step!)
- Gated privileged-info reward:
    R_total = faith_gate * (0.55 * R_h2h + 0.25 * min(p_real, 0.78)/0.78 + 0.20 * R_density)
              - hall_pen - fmt_pen - slop_pen
- Group-centered GRPO advantages + per-token KL anchor to warm-start policy
- Saves all rollouts so Run 1 -> Run 2 co-evolves R_disc_v2 & mines hard prompts!
- Flushes manifest JSON every step so http://127.0.0.1:8000/grpo updates live every 5s!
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

import openai
import tinker
import torch
from tinker import types

from src.abstract_verifier import (
    POLICY_ABSTRACT_SYSTEM,
    StyleDiscriminator,
    check_deterministic_abstract,
    compute_gated_reward,
    judge_h2h_one,
)
from src.tinker_utils import DEFAULT_BASE_MODEL, extract_text_and_thinking, get_inkling_renderer

DATA_DIR = ROOT / "data" / "abstracts"
GRPO_OUT = ROOT / "outputs" / "grpo"


def write_status(phase: str, detail: str) -> None:
    GRPO_OUT.mkdir(parents=True, exist_ok=True)
    (GRPO_OUT / "pipeline_status.json").write_text(
        json.dumps({"phase": phase, "detail": detail, "ts": time.time()}, indent=2)
    )


def co_evolve_disc_v2() -> tuple[Path, list[str], dict[str, str]]:
    """Between Run 1 & Run 2: train R_disc_v2 with Run 1 rollouts as negatives + mine hard prompts."""
    write_status("co_evolving", "Co-evolving R_disc_v1 -> R_disc_v2 with Run 1 rollouts & mining hard prompts...")
    train_rows = [json.loads(l) for l in open(DATA_DIR / "train.jsonl")]
    dev_rows = [json.loads(l) for l in open(DATA_DIR / "dev.jsonl")]
    base_negs = [json.loads(l)["text"] for l in open(GRPO_OUT / "train_base_negatives.jsonl")]
    r1_log_path = GRPO_OUT / "grpo_r1_rollouts.jsonl"
    r1_rollouts = [json.loads(l) for l in open(r1_log_path)] if r1_log_path.exists() else []
    opd_log_path = GRPO_OUT / "abstract_opd_v1_rollouts.jsonl"
    opd_rollouts = [json.loads(l) for l in open(opd_log_path)] if opd_log_path.exists() else []

    r1_texts = [x["text"] for x in r1_rollouts if len(x.get("text", "").split()) >= 80]
    opd_texts = [x["text"] for x in opd_rollouts if len(x.get("text", "").split()) >= 80]
    real_tr = [r["abstract"] for r in train_rows]
    # Negatives = frontier + base + Run 1 + OPD rollouts (capped to balance classes)
    llm_tr = [r["frontier_abstract"] for r in train_rows] + base_negs + r1_texts[-140:] + opd_texts[-140:]

    disc_v2 = StyleDiscriminator()
    disc_v2.fit(real_tr, llm_tr)
    dev_real = [r["abstract"] for r in dev_rows]
    dev_llm = [r["frontier_abstract"] for r in dev_rows] + (opd_texts[:30] or r1_texts[:30])
    auroc_v2 = disc_v2.evaluate_auroc(dev_real, dev_llm)
    disc_v2_path = GRPO_OUT / ("disc_v3.joblib" if opd_texts else "disc_v2.joblib")
    disc_v2.save(disc_v2_path)
    print(f"[Co-Evolve] {disc_v2_path.name} trained with {len(r1_texts[-140:])} R1 + {len(opd_texts[-140:])} OPD negatives -> dev AUROC={auroc_v2:.4f}", flush=True)

    # Mine hard prompts (lowest avg H2H or lowest fact_recall in Run 1) & cache Run 1 self-play opponents
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for x in r1_rollouts:
        by_pid.setdefault(x["id"], []).append(x)
    hard_ids: list[str] = []
    r1_best_by_pid: dict[str, str] = {}
    for pid, recs in by_pid.items():
        avg_h2h = sum(r["r_h2h"] for r in recs) / len(recs)
        avg_faith = sum(r["faith_gate"] for r in recs) / len(recs)
        if avg_h2h < 0.65 or avg_faith < 0.85:
            hard_ids.append(pid)
        best = max(recs, key=lambda r: r["total_reward"])
        r1_best_by_pid[pid] = best["text"]

    print(f"[Co-Evolve] Hard-mined {len(hard_ids)} prompts + {len(r1_best_by_pid)} Run-1 self-play opponents.", flush=True)
    return disc_v2_path, hard_ids, r1_best_by_pid


async def run_grpo(args: argparse.Namespace) -> None:
    GRPO_OUT.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in open(DATA_DIR / "train.jsonl")]
    pf = json.loads((GRPO_OUT / "preflight.json").read_text())
    effort = args.effort if args.effort is not None else float(pf["chosen_effort"])

    hard_ids: set[str] = set()
    r1_opponents: dict[str, str] = {}
    if args.co_evolve:
        disc_path, hlist, r1_opponents = co_evolve_disc_v2()
        hard_ids = set(hlist)
    else:
        disc_path = Path(args.disc_path or pf["disc_v1_path"])

    disc = StyleDiscriminator.load(disc_path)
    renderer = get_inkling_renderer()
    stop_seqs = renderer.get_stop_sequences()
    oai = openai.AsyncOpenAI()
    oai_sem = asyncio.Semaphore(24)

    sc = tinker.ServiceClient()
    sft_manifest_path = GRPO_OUT / "sft_warm_manifest.json"
    if args.init_state_path:
        print(f"[{args.run_name}] Resuming LoRA from {args.init_state_path} | disc={disc_path.name} | effort={effort}", flush=True)
        tc = sc.create_training_client_from_state(args.init_state_path).result()
        # Anchor KL to the starting checkpoint (e.g. OPD warm-start) rather than weak base!
        ref_client = tc.save_weights_and_get_sampling_client().result()
    elif sft_manifest_path.exists():
        sft_manifest = json.loads(sft_manifest_path.read_text())
        ref_client = sc.create_sampling_client(model_path=sft_manifest["sampler_path"])
        print(f"[{args.run_name}] Resuming LoRA from SFT warm {sft_manifest['state_path']} | disc={disc_path.name} | effort={effort}", flush=True)
        tc = sc.create_training_client_from_state(sft_manifest["state_path"]).result()
    else:
        # Direct thinking-preserving GRPO from Base Inkling-2-Mini (avoids off-policy SFT thinking mismatch!)
        print(f"[{args.run_name}] Starting fresh LoRA directly from {DEFAULT_BASE_MODEL} | disc={disc_path.name} | effort={effort}", flush=True)
        ref_client = sc.create_sampling_client(base_model=DEFAULT_BASE_MODEL)
        tc = sc.create_lora_training_client(
            base_model=DEFAULT_BASE_MODEL, rank=32, seed=args.seed, train_mlp=True, train_attn=True, train_unembed=True
        ).result()
    policy_sampler = tc.save_weights_and_get_sampling_client().result()

    # Weighted prompt pool (upweight hard-mined prompts 2.5x in Run 2)
    weighted_pool: list[dict[str, Any]] = []
    for r in train_rows:
        weighted_pool.append(r)
        if r["id"] in hard_ids:
            weighted_pool.append(r)
            weighted_pool.append(r)

    rng = random.Random(args.seed)
    max_toks = 360 if effort == 0.0 else 520
    sampling_params = types.SamplingParams(max_tokens=max_toks, temperature=args.temperature, stop=stop_seqs)

    manifest_path = GRPO_OUT / f"{args.run_name}_manifest.json"
    rollout_log_path = GRPO_OUT / f"{args.run_name}_rollouts.jsonl"
    rollout_log_path.write_text("")

    t0 = time.time()
    history: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []

    for step in range(1, args.steps + 1):
        write_status(args.run_name, f"Running {args.run_name} step {step}/{args.steps} (G={args.group_size}, bs={args.batch_size})...")
        # Sample batch_size unique prompts from weighted_pool
        batch_items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        while len(batch_items) < args.batch_size:
            cand = rng.choice(weighted_pool)
            if cand["id"] not in seen_ids:
                seen_ids.add(cand["id"])
                batch_items.append(cand)

        prompts = [
            renderer.build_generation_prompt(
                [{"role": "system", "content": POLICY_ABSTRACT_SYSTEM}, {"role": "user", "content": it["user_prompt"]}],
                effort=effort,
            )
            for it in batch_items
        ]

        # 1. Sample G rollouts per prompt on-policy
        resps = await asyncio.gather(
            *[policy_sampler.sample_async(prompt=p, num_samples=args.group_size, sampling_params=sampling_params) for p in prompts]
        )

        # Flatten valid rollouts grouped by prompt index
        groups: list[list[dict[str, Any]]] = []
        all_texts: list[str] = []
        for gi, (it, p, resp) in enumerate(zip(batch_items, prompts, resps)):
            grp: list[dict[str, Any]] = []
            for seq in resp.sequences:
                if not seq.tokens or not seq.logprobs:
                    continue
                parsed, _ = renderer.parse_response(seq.tokens)
                txt, _ = extract_text_and_thinking(parsed)
                if not txt:
                    txt = ""
                grp.append(
                    {
                        "item": it,
                        "prompt": p,
                        "tokens": list(seq.tokens),
                        "s_lps": [float(x) for x in seq.logprobs],
                        "text": txt,
                    }
                )
                all_texts.append(txt)
            groups.append(grp)

        # 2. Score R_disc in one fast vectorized batch (<5ms)
        all_p_real = disc.predict_real_prob(all_texts)
        idx_ptr = 0
        for grp in groups:
            for r in grp:
                r["p_real"] = all_p_real[idx_ptr]
                r["det"] = check_deterministic_abstract(r["text"], r["item"]["input_text"], r["item"]["atomic_facts"])
                idx_ptr += 1

        # 3. Score privileged-info R_h2h in parallel (randomized A/B swap, rotating opponent in Run 2)
        judge_tasks = []
        flat_refs = []
        for grp in groups:
            for ri, r in enumerate(grp):
                it = r["item"]
                # Run 2: 70% vs Frontier, 30% vs Run 1 self-play (when available)
                use_r1 = (args.self_play_ratio > 0) and (it["id"] in r1_opponents) and (rng.random() < args.self_play_ratio)
                opp_text = r1_opponents[it["id"]] if use_r1 else it["frontier_abstract"]
                judge_tasks.append(
                    judge_h2h_one(
                        oai, oai_sem,
                        cand_text=r["text"], opp_text=opp_text,
                        real_abstract=it["abstract"], atomic_facts=it["atomic_facts"],
                        judge_model=args.judge_model, swap=((step + ri) % 2 == 1),
                    )
                )
                flat_refs.append(r)

        # 4. Simultaneously compute ref logprobs for light KL anchor to warm-start policy
        ref_seqs = [tinker.ModelInput.from_ints(r["prompt"].to_ints() + r["tokens"]) for r in flat_refs]
        judge_results, ref_lps_all = await asyncio.gather(
            asyncio.gather(*judge_tasks),
            asyncio.gather(*[ref_client.compute_logprobs_async(s) for s in ref_seqs]),
        )

        for r, jres, ref_full in zip(flat_refs, judge_results, ref_lps_all):
            r["judge"] = jres
            rew = compute_gated_reward(
                h2h_score=jres["h2h_score"],
                judge_faithful=jres["judge_faithful"],
                p_real=r["p_real"],
                det=r["det"],
            )
            r["reward_dict"] = rew
            p_len = len(r["prompt"].to_ints())
            t_len = len(r["tokens"])
            r["ref_lps"] = ref_full[p_len : p_len + t_len]

        # 5. Compute group-relative GRPO advantages + light per-token KL penalty
        datums: list[tinker.Datum] = []
        all_rews, all_h2h, all_disc, all_faith, all_words, all_kls = [], [], [], [], [], []
        with open(rollout_log_path, "a") as rlog:
            for grp in groups:
                if len(grp) < 2:
                    continue
                g_rews = [r["reward_dict"]["total"] for r in grp]
                g_mean = sum(g_rews) / len(g_rews)
                g_std = (sum((x - g_mean) ** 2 for x in g_rews) / len(g_rews)) ** 0.5
                if g_std < 1e-4:
                    continue
                for r in grp:
                    rd = r["reward_dict"]
                    all_rews.append(rd["total"])
                    all_h2h.append(rd["r_h2h"])
                    all_disc.append(rd["p_real"])
                    all_faith.append(rd["faith_gate"])
                    all_words.append(r["det"]["word_count"])
                    rlog.write(
                        json.dumps(
                            {
                                "step": step,
                                "id": r["item"]["id"],
                                "text": r["text"],
                                "total_reward": rd["total"],
                                "r_h2h": rd["r_h2h"],
                                "p_real": rd["p_real"],
                                "faith_gate": rd["faith_gate"],
                                "fact_recall": r["det"]["fact_recall"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    if len(r["ref_lps"]) != len(r["tokens"]) or any(x is None for x in r["ref_lps"]):
                        continue
                    s_lp_t = torch.tensor(r["s_lps"], dtype=torch.float32)
                    ref_lp_t = torch.tensor([float(x) for x in r["ref_lps"]], dtype=torch.float32)
                    kl_t = s_lp_t - ref_lp_t
                    all_kls.append(float(kl_t.mean().item()))

                    grpo_adv = (rd["total"] - g_mean) / (g_std + 1e-6)
                    adv_comp = torch.clamp(grpo_adv - args.kl_coef * kl_t, -4.0, 4.0)

                    p_ints = r["prompt"].to_ints()
                    full_s = p_ints + r["tokens"]
                    pad = len(p_ints) - 1
                    datums.append(
                        tinker.Datum(
                            model_input=tinker.ModelInput.from_ints(full_s[:-1]),
                            loss_fn_inputs={
                                "target_tokens": tinker.TensorData.from_torch(torch.tensor(full_s[1:], dtype=torch.int64)),
                                "logprobs": tinker.TensorData.from_torch(torch.cat([torch.zeros(pad), s_lp_t])),
                                "advantages": tinker.TensorData.from_torch(torch.cat([torch.zeros(pad), adv_comp])),
                            },
                        )
                    )

        if not datums:
            print(f"[{args.run_name} Step {step}] Zero-variance group, skipping update.", flush=True)
            continue

        lr = args.lr * max(0.2, 1.0 - (step - 1) / max(args.steps, 1))
        tc.forward_backward(datums, loss_fn="importance_sampling").result()
        tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)).result()
        policy_sampler = tc.save_weights_and_get_sampling_client().result()

        elapsed = time.time() - t0
        rec = {
            "step": step,
            "num_rollouts": len(datums),
            "mean_reward": round(sum(all_rews) / max(len(all_rews), 1), 4),
            "h2h_win_rate": round(sum(all_h2h) / max(len(all_h2h), 1), 4),
            "mean_disc": round(sum(all_disc) / max(len(all_disc), 1), 4),
            "faith_pass_rate": round(sum(all_faith) / max(len(all_faith), 1), 4),
            "avg_words": round(sum(all_words) / max(len(all_words), 1), 1),
            "kl_to_ref": round(sum(all_kls) / max(len(all_kls), 1), 4),
            "lr": round(lr, 7),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(rec)
        print(
            f"[{args.run_name} Step {step:2d}/{args.steps}] rew={rec['mean_reward']:.3f} | "
            f"h2h={rec['h2h_win_rate']*100:.1f}% | p_real={rec['mean_disc']:.3f} | "
            f"faith={rec['faith_pass_rate']*100:.0f}% | words={rec['avg_words']:.0f} | "
            f"kl={rec['kl_to_ref']:.4f} | {elapsed:.1f}s",
            flush=True,
        )

        if step in {args.steps // 2, args.steps}:
            cname = f"{args.run_name}_step{step}"
            sp = tc.save_weights_for_sampler(name=cname).result().path
            stp = tc.save_state(name=f"{cname}_state").result().path
            checkpoints.append({"step": step, "sampler_path": sp, "state_path": stp, "mean_reward": rec["mean_reward"]})
            print(f"  -> Saved checkpoint {cname}: {sp}", flush=True)

        latest = checkpoints[-1] if checkpoints else {}
        manifest_path.write_text(
            json.dumps(
                {
                    "run_name": args.run_name,
                    "total_steps": args.steps,
                    "group_size": args.group_size,
                    "batch_size": args.batch_size,
                    "effort": effort,
                    "disc_path": str(disc_path),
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
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--effort", type=float, default=None)
    ap.add_argument("--judge-model", default="gpt-4.1-mini")
    ap.add_argument("--init-state-path", default=None)
    ap.add_argument("--disc-path", default=None)
    ap.add_argument("--co-evolve", action="store_true")
    ap.add_argument("--self-play-ratio", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(run_grpo(args))


if __name__ == "__main__":
    main()
