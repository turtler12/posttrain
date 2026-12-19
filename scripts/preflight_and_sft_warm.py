"""Pre-Flight Calibration + R_disc_v1 + Light SFT Warm-Start for Abstract GRPO Sprint.

1. Generates Base Inkling-2-Mini dev abstracts at effort=0.0 vs effort=0.15 (picks best/fastest).
2. Trains R_disc_v1 (format-normalized Real vs Frontier+Base classifier) and verifies dev AUROC.
3. Calibrates R_h2h judge on dev (Real Published Abstract vs Frontier Best-Prompt, AB/BA).
4. Runs light 1-epoch SFT warm-start (80 train pairs) so GRPO starts in human-abstract territory.
"""

from __future__ import annotations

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

import openai
import tinker
from tinker import types
from tinker_cookbook.renderers.base import TrainOnWhat
from tinker_cookbook.supervised import common as sft_common

from src.abstract_verifier import (
    POLICY_ABSTRACT_SYSTEM,
    StyleDiscriminator,
    check_deterministic_abstract,
    judge_h2h_one,
)
from src.tinker_utils import DEFAULT_BASE_MODEL, create_sampling_client, get_inkling_renderer, sample_batch_async

DATA_DIR = ROOT / "data" / "abstracts"
GRPO_OUT = ROOT / "outputs" / "grpo"


def write_status(phase: str, detail: str) -> None:
    GRPO_OUT.mkdir(parents=True, exist_ok=True)
    (GRPO_OUT / "pipeline_status.json").write_text(
        json.dumps({"phase": phase, "detail": detail, "ts": time.time()}, indent=2)
    )


async def run_preflight() -> dict[str, Any]:
    train_rows = [json.loads(l) for l in open(DATA_DIR / "train.jsonl")]
    dev_rows = [json.loads(l) for l in open(DATA_DIR / "dev.jsonl")]
    renderer = get_inkling_renderer()
    base_client = create_sampling_client(base_model=DEFAULT_BASE_MODEL)
    oai = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(20)

    # 1. Sample base abstracts on dev (effort=0.0 vs effort=0.15) AND on train (60 rows for R_disc_v1 negatives)
    write_status("preflight", "Checking effort=0.0 vs effort=0.15 on dev (n=30) + sampling base negatives...")
    print("[Pre-flight] Sampling Base Inkling-2-Mini on dev (effort=0.0 vs 0.15) & 60 train negatives...", flush=True)
    dev_convs = [
        [{"role": "system", "content": POLICY_ABSTRACT_SYSTEM}, {"role": "user", "content": r["user_prompt"]}]
        for r in dev_rows
    ]
    tr_sub = train_rows[:60]
    tr_convs = [
        [{"role": "system", "content": POLICY_ABSTRACT_SYSTEM}, {"role": "user", "content": r["user_prompt"]}]
        for r in tr_sub
    ]

    t0 = time.time()
    dev_e0, dev_e15, tr_base = await asyncio.gather(
        sample_batch_async(base_client, renderer, dev_convs, effort=0.0, max_tokens=360, temperature=0.7),
        sample_batch_async(base_client, renderer, dev_convs, effort=0.15, max_tokens=560, temperature=0.7),
        sample_batch_async(base_client, renderer, tr_convs, effort=0.0, max_tokens=360, temperature=0.7),
    )
    dev_e0_txts = [x[0]["text"] for x in dev_e0]
    dev_e15_txts = [x[0]["text"] for x in dev_e15]
    tr_base_txts = [x[0]["text"] for x in tr_base]
    print(f"[Pre-flight] Sampled in {time.time()-t0:.1f}s.", flush=True)

    # Compare effort=0.0 vs effort=0.15 on dev vs frontier
    e0_judges, e15_judges = await asyncio.gather(
        asyncio.gather(
            *[
                judge_h2h_one(
                    oai, sem, cand_text=t, opp_text=r["frontier_abstract"],
                    real_abstract=r["abstract"], atomic_facts=r["atomic_facts"],
                    judge_model="gpt-4.1-mini", swap=(i % 2 == 1),
                )
                for i, (r, t) in enumerate(zip(dev_rows, dev_e0_txts))
            ]
        ),
        asyncio.gather(
            *[
                judge_h2h_one(
                    oai, sem, cand_text=t, opp_text=r["frontier_abstract"],
                    real_abstract=r["abstract"], atomic_facts=r["atomic_facts"],
                    judge_model="gpt-4.1-mini", swap=(i % 2 == 1),
                )
                for i, (r, t) in enumerate(zip(dev_rows, dev_e15_txts))
            ]
        ),
    )
    e0_wr = sum(x["h2h_score"] for x in e0_judges) / len(e0_judges)
    e15_wr = sum(x["h2h_score"] for x in e15_judges) / len(e15_judges)
    e0_toks = sum(x[0]["num_tokens"] for x in dev_e0) / len(dev_e0)
    e15_toks = sum(x[0]["num_tokens"] for x in dev_e15) / len(dev_e15)
    # Prefer effort=0.0 unless effort=0.15 beats it by > 0.08 (since effort=0.0 is 2x faster for GRPO!)
    chosen_effort = 0.15 if (e15_wr - e0_wr) > 0.08 else 0.0
    print(
        f"[Pre-flight] Effort check: e=0.0 WR={e0_wr:.3f} ({e0_toks:.0f} tok) vs "
        f"e=0.15 WR={e15_wr:.3f} ({e15_toks:.0f} tok) -> chosen effort={chosen_effort}",
        flush=True,
    )

    # 2. Train R_disc_v1 (format-normalized Real vs Frontier + Base)
    write_status("preflight", "Training format-normalized R_disc_v1 & calibrating R_h2h judge on dev...")
    real_tr = [r["abstract"] for r in train_rows]
    llm_tr = [r["frontier_abstract"] for r in train_rows] + tr_base_txts
    disc = StyleDiscriminator()
    disc.fit(real_tr, llm_tr)
    dev_real = [r["abstract"] for r in dev_rows]
    dev_llm = [r["frontier_abstract"] for r in dev_rows] + dev_e0_txts
    auroc_v1 = disc.evaluate_auroc(dev_real, dev_llm)
    disc_path = GRPO_OUT / "disc_v1.joblib"
    disc.save(disc_path)
    print(f"[Pre-flight] R_disc_v1 trained -> dev AUROC={auroc_v1:.4f} (saved {disc_path})", flush=True)

    # 3. Calibrate R_h2h judge on Real Published Abstract vs Frontier Best-Prompt (AB + BA on 20 dev papers)
    cal_rows = dev_rows[:20]
    ab_res, ba_res = await asyncio.gather(
        asyncio.gather(
            *[
                judge_h2h_one(
                    oai, sem, cand_text=r["abstract"], opp_text=r["frontier_abstract"],
                    real_abstract=r["abstract"], atomic_facts=r["atomic_facts"],
                    judge_model="gpt-4.1-mini", swap=False,
                )
                for r in cal_rows
            ]
        ),
        asyncio.gather(
            *[
                judge_h2h_one(
                    oai, sem, cand_text=r["abstract"], opp_text=r["frontier_abstract"],
                    real_abstract=r["abstract"], atomic_facts=r["atomic_facts"],
                    judge_model="gpt-4.1-mini", swap=True,
                )
                for r in cal_rows
            ]
        ),
    )
    consistent = sum(1 for a, b in zip(ab_res, ba_res) if a["h2h_score"] == b["h2h_score"])
    real_vs_frontier_wr = sum(0.5 * (a["h2h_score"] + b["h2h_score"]) for a, b in zip(ab_res, ba_res)) / len(cal_rows)
    pos_cons = consistent / len(cal_rows)
    print(
        f"[Pre-flight] Judge calibration (Real vs Frontier, n=20): WR={real_vs_frontier_wr:.3f}, "
        f"pos_consistency={pos_cons:.3f}",
        flush=True,
    )

    preflight = {
        "chosen_effort": chosen_effort,
        "e0_wr": round(e0_wr, 3),
        "e15_wr": round(e15_wr, 3),
        "e0_avg_tokens": round(e0_toks, 1),
        "e15_avg_tokens": round(e15_toks, 1),
        "disc_v1_auroc": round(auroc_v1, 4),
        "disc_v1_path": str(disc_path),
        "judge_real_vs_frontier_wr": round(real_vs_frontier_wr, 3),
        "judge_pos_consistency": round(pos_cons, 3),
    }
    (GRPO_OUT / "preflight.json").write_text(json.dumps(preflight, indent=2))
    # Save dev base predictions for later comparison
    with open(GRPO_OUT / "train_base_negatives.jsonl", "w") as f:
        for r, t in zip(tr_sub, tr_base_txts):
            f.write(json.dumps({"id": r["id"], "text": t}) + "\n")
    return preflight


def run_warm_sft(chosen_effort: float) -> dict[str, Any]:
    """Very light 1-epoch SFT warm-start on 80 train pairs (~2-3 min on Tinker)."""
    write_status("sft_warm", f"Running light 1-epoch SFT warm-start (80 pairs, effort={chosen_effort})...")
    train_rows = [json.loads(l) for l in open(DATA_DIR / "train.jsonl")][:80]
    dev_rows = [json.loads(l) for l in open(DATA_DIR / "dev.jsonl")]
    renderer = get_inkling_renderer()

    def _make_datums(rows):
        ds = []
        for r in rows:
            msgs = [
                {"role": "system", "content": POLICY_ABSTRACT_SYSTEM},
                {"role": "user", "content": r["user_prompt"]},
                {"role": "assistant", "content": r["abstract"]},
            ]
            mi, w = renderer.build_supervised_examples(
                msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=chosen_effort
            )[0]
            ds.append(sft_common.datum_from_model_input_weights(mi, w, max_length=2048))
        return ds

    tr_datums = _make_datums(train_rows)
    dv_datums = _make_datums(dev_rows)

    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(
        base_model=DEFAULT_BASE_MODEL, rank=32, seed=42, train_mlp=True, train_attn=True, train_unembed=True
    ).result()

    def _nll(ds):
        fwd = tc.forward(ds, loss_fn="cross_entropy").result()
        return float(
            sft_common.compute_mean_nll([o["logprobs"] for o in fwd.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in ds])
        )

    val0 = _nll(dv_datums)
    print(f"[SFT Warm] Step 0 dev_nll={val0:.4f}", flush=True)
    rng = random.Random(42)
    idxs = list(range(len(tr_datums)))
    rng.shuffle(idxs)
    bs = 8
    steps = math.ceil(len(idxs) / bs)
    t0 = time.time()
    for step, start in enumerate(range(0, len(idxs), bs), 1):
        batch = [tr_datums[i] for i in idxs[start : start + bs]]
        lr = 6e-5 * max(0.2, 1.0 - (step - 1) / max(steps, 1))
        fb = tc.forward_backward(batch, loss_fn="cross_entropy").result()
        tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)).result()
        bnll = float(
            sft_common.compute_mean_nll([o["logprobs"] for o in fb.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in batch])
        )
        print(f"  [SFT Warm] step {step:2d}/{steps} | lr={lr:.2e} | train_nll={bnll:.4f}", flush=True)

    val1 = _nll(dv_datums)
    sp = tc.save_weights_for_sampler(name="abstract_sft_warm").result().path
    stp = tc.save_state(name="abstract_sft_warm_state").result().path
    print(f"[SFT Warm] Done in {time.time()-t0:.1f}s | dev_nll {val0:.4f} -> {val1:.4f} | {sp}", flush=True)
    manifest = {
        "run_name": "abstract_sft_warm",
        "effort": chosen_effort,
        "dev_nll_0": round(val0, 4),
        "dev_nll_1": round(val1, 4),
        "sampler_path": sp,
        "state_path": stp,
    }
    (GRPO_OUT / "sft_warm_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    GRPO_OUT.mkdir(parents=True, exist_ok=True)
    pf = asyncio.run(run_preflight())
    run_warm_sft(pf["chosen_effort"])
    write_status("ready_for_grpo_r1", "Pre-flight calibrated & SFT warm-start complete; launching GRPO Run 1.")


if __name__ == "__main__":
    main()
