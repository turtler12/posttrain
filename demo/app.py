"""Live Demo & Training Recipe Server for Inkling-2-Mini Post-Training."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.abstract_verifier import POLICY_ABSTRACT_SYSTEM
from src.prompts import BASE_SYSTEM_PROMPT, PROMPT_ENGINEERED_SYSTEM_PROMPT
from src.tinker_utils import (
    DEFAULT_BASE_MODEL,
    create_sampling_client,
    get_inkling_renderer,
    sample_batch_async,
)

TRAINING_METRICS_URL = os.getenv("TRAINING_METRICS_URL", "http://127.0.0.1:8765/metrics")

# Tinker renderer & sampling clients initialized on the main event loop
_RENDERER = None
_CLIENTS: dict[str, Any] = {}

POSTTRAINED_CATALOG: dict[str, dict[str, Any]] = {
    "opd_comm_v3": {
        "label": "Post-Trained · OPD v3",
        "subtitle": "Cross-Model OPD v3 (zero-prompt weights · effort=0.25)",
        "manifest": "outputs/checkpoints/opd_comm_v3_manifest.json",
        "fallback_path": "tinker://af336cbc-d577-59e7-bb55-7fc5a3f2ee26:train:0/sampler_weights/opd_comm_v3_step15",
        "effort": 0.25,
        "system_prompt": None,
    },
    "opd_hybrid_v2_prompted": {
        "label": "Post-Trained · Hybrid OPD v2",
        "subtitle": "Hybrid OPD v2 + Editorial Prompt (100% Blog WR · effort=0.25)",
        "manifest": "outputs/checkpoints/opd_hybrid_v2_manifest.json",
        "fallback_path": "tinker://35ceea55-b881-57a4-ad71-c5741c110b94:train:0/sampler_weights/opd_hybrid_v2_step20",
        "effort": 0.25,
        "system_prompt": PROMPT_ENGINEERED_SYSTEM_PROMPT,
    },
    "grpo_r3": {
        "label": "Post-Trained · Abstract GRPO r3",
        "subtitle": "Abstract OPD → GRPO Run 3 (2.3× Real Parity · effort=0.15)",
        "manifest": "outputs/grpo/grpo_r3_manifest.json",
        "fallback_path": "tinker://c07b0b20-6dd1-5aa8-9638-d08dc5d656e3:train:0/sampler_weights/grpo_r3_step10",
        "effort": 0.15,
        "system_prompt": POLICY_ABSTRACT_SYSTEM,
    },
}


def _resolve_catalog_path(entry: dict[str, Any]) -> str | None:
    mpath = ROOT / entry["manifest"]
    if mpath.exists():
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
            if data.get("sampler_path"):
                return str(data["sampler_path"])
        except Exception:
            pass
    return entry.get("fallback_path")


def _get_posttrained_config(checkpoint_id: str | None = None) -> dict[str, Any]:
    """Resolve active post-trained checkpoint (supports catalog switcher + env override)."""
    env_path = (os.getenv("POSTTRAINED_MODEL_PATH") or "").strip() or None
    if checkpoint_id and checkpoint_id in POSTTRAINED_CATALOG:
        entry = POSTTRAINED_CATALOG[checkpoint_id]
        model_path = _resolve_catalog_path(entry)
        return {
            "id": checkpoint_id,
            "ready": bool(model_path and os.getenv("TINKER_API_KEY")),
            "model_path": model_path,
            "label": entry["label"],
            "subtitle": entry["subtitle"],
            "effort": entry["effort"],
            "system_prompt": entry["system_prompt"],
        }
    if env_path:
        label = (os.getenv("POSTTRAINED_MODEL_LABEL") or "Post-Trained · OPD v3").strip()
        try:
            effort = float(os.getenv("POSTTRAINED_EFFORT", "0.25"))
        except ValueError:
            effort = 0.25
        return {
            "id": "env_override",
            "ready": bool(os.getenv("TINKER_API_KEY")),
            "model_path": env_path,
            "label": label,
            "subtitle": f"{label} (effort={effort})",
            "effort": effort,
            "system_prompt": None,
        }
    # Default to our best zero-prompt post-trained checkpoint: Cross-Model OPD v3
    return _get_posttrained_config("opd_comm_v3")


def _get_renderer():
    global _RENDERER
    if _RENDERER is None:
        _RENDERER = get_inkling_renderer()
    return _RENDERER


def _get_client(key: str, model_path: str | None = None):
    if key not in _CLIENTS:
        _CLIENTS[key] = create_sampling_client(
            model_path=model_path,
            base_model=DEFAULT_BASE_MODEL,
        )
    return _CLIENTS[key]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm renderer and base instruct client on the main event loop
    # so the first generation does not stall or bind Tinker futures to a worker thread.
    if os.getenv("TINKER_API_KEY"):
        try:
            _get_renderer()
            _get_client("instruct", model_path=None)
            pt = _get_posttrained_config()
            if pt["ready"] and pt["model_path"]:
                _get_client(f"posttrained:{pt['model_path']}", model_path=pt["model_path"])
        except Exception as exc:
            print(f"[demo] Warning: pre-warm failed: {exc}", flush=True)
    yield


app = FastAPI(title="Inkling-2-Mini Live Demo", lifespan=lifespan)


def _build_messages(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": BASE_SYSTEM_PROMPT},
        {"role": "user", "content": prompt.strip()},
    ]


async def _generate_instruct(prompt: str, max_tokens: int, temperature: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    renderer = _get_renderer()
    client = _get_client("instruct", model_path=None)
    msgs = [{"role": "user", "content": prompt.strip()}]
    outs = await sample_batch_async(
        client,
        renderer,
        [msgs],
        effort=0.25,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    out = outs[0][0]
    text = out.get("text", "")
    latency_s = round(time.perf_counter() - t0, 2)
    return {
        "status": "ok",
        "model": DEFAULT_BASE_MODEL,
        "label": "Instruct Model",
        "text": text,
        "word_count": len(text.split()) if text else 0,
        "num_tokens": out.get("num_tokens", 0),
        "latency_s": latency_s,
    }


async def _generate_posttrained(
    prompt: str, max_tokens: int, temperature: float, checkpoint: str | None = None
) -> dict[str, Any]:
    cfg = _get_posttrained_config(checkpoint)
    if not cfg["ready"]:
        return {
            "status": "not_ready",
            "model": None,
            "label": cfg["label"],
            "text": "",
            "word_count": 0,
            "num_tokens": 0,
            "latency_s": None,
        }

    t0 = time.perf_counter()
    key = f"posttrained:{cfg['model_path']}"
    renderer = _get_renderer()
    client = _get_client(key, model_path=cfg["model_path"])
    if cfg.get("system_prompt"):
        msgs = [
            {"role": "system", "content": cfg["system_prompt"]},
            {"role": "user", "content": prompt.strip()},
        ]
    else:
        msgs = [{"role": "user", "content": prompt.strip()}]
    outs = await sample_batch_async(
        client,
        renderer,
        [msgs],
        effort=cfg["effort"],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    out = outs[0][0]
    text = out.get("text", "")
    latency_s = round(time.perf_counter() - t0, 2)
    return {
        "status": "ok",
        "model": cfg["model_path"],
        "label": cfg["label"],
        "text": text,
        "word_count": len(text.split()) if text else 0,
        "num_tokens": out.get("num_tokens", 0),
        "latency_s": latency_s,
    }


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 2400
    temperature: float = 0.7
    checkpoint: str | None = None


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    pt = _get_posttrained_config()
    options = [
        {
            "id": cid,
            "label": entry["label"],
            "subtitle": entry["subtitle"],
            "model": _resolve_catalog_path(entry),
            "effort": entry["effort"],
        }
        for cid, entry in POSTTRAINED_CATALOG.items()
    ]
    return {
        "instruct": {
            "ready": bool(os.getenv("TINKER_API_KEY")),
            "model": DEFAULT_BASE_MODEL,
            "label": "Instruct Model",
            "subtitle": "Inkling-2-Mini (Base Instruct)",
        },
        "posttrained": {
            "id": pt["id"],
            "ready": pt["ready"],
            "model": pt["model_path"],
            "label": pt["label"],
            "subtitle": pt.get("subtitle", "Inkling-2-Mini (Post-Trained)") if pt["ready"] else "Not ready yet",
            "options": options,
        },
        "training_metrics_url": TRAINING_METRICS_URL,
    }


def _fetch_training_metrics_sync() -> dict[str, Any]:
    req = urllib.request.Request(
        TRAINING_METRICS_URL,
        headers={"Accept": "application/json", "Cache-Control": "no-cache"},
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_manifest_opd(manifest_path: Path) -> dict[str, Any] | None:
    if not manifest_path.exists():
        return None
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    history = m.get("history") or []
    steps = [
        {
            "s": int(h["step"]),
            "kl": float(h["reverse_kl"]),
            "slop": h.get("avg_slop_per_1k"),
            "w": int(h["avg_words"]) if h.get("avg_words") is not None else None,
            "t": h.get("elapsed_s"),
        }
        for h in history
        if "step" in h and "reverse_kl" in h
    ]
    ckpts = [f"{m.get('run_name', 'opd')}_step{c['step']}" for c in (m.get("checkpoints") or []) if "step" in c]
    return {
        "steps": steps,
        "total": int(m.get("steps") or len(steps) or 20),
        "ckpts": ckpts,
        "effort": m.get("effort", 0.25),
        "kl_coef": m.get("kl_coef"),
        "det_reward_coef": m.get("det_reward_coef"),
    }


def _load_lora_rank_ablation(ckpt_dir: Path) -> dict[str, Any]:
    import re
    ranks = [4, 8, 16, 32, 64]
    ab_path = ROOT / "outputs" / "ablations" / "lora_rank_ablation.json"
    if ab_path.exists():
        try:
            raw = json.loads(ab_path.read_text(encoding="utf-8"))
            res = raw.get("results", [])
            rs = raw.get("ranks", ranks)
            done = raw.get("done", sum(1 for r in res if "val_nll_ep2" in r) >= len(rs))
            return {"ranks": rs, "results": res, "done": bool(done)}
        except Exception:
            pass

    by_rank: dict[int, dict[str, Any]] = {}
    # Seed r=32 from sft_v1_manifest if present (identical 2-epoch val NLL)
    sft_m = ckpt_dir / "sft_v1_manifest.json"
    if sft_m.exists():
        try:
            sm = json.loads(sft_m.read_text(encoding="utf-8"))
            c1 = next((c for c in sm.get("checkpoints", []) if c.get("epoch") == 1), None)
            c2 = next((c for c in sm.get("checkpoints", []) if c.get("epoch") == 2), None)
            if c1 and c2:
                by_rank[32] = {
                    "rank": 32,
                    "val_nll_ep0": sm.get("val_nll_epoch0", 1.5749),
                    "val_nll_ep1": c1["val_nll"],
                    "val_nll_ep2": c2["val_nll"],
                    "train_nll_ep2": c2.get("train_nll"),
                    "source": "sft_v1",
                }
        except Exception:
            pass

    log_path = Path("/Users/conceptguest/.gemini/antigravity/brain/5e5efdfe-5276-4fb7-ba13-6523089b5280/.system_generated/tasks/task-284.log")
    if log_path.exists():
        txt = log_path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"\[r=\s*(\d+)\]\s+ep0\s+val_nll=([0-9.]+)", txt):
            r = int(m.group(1))
            by_rank.setdefault(r, {"rank": r})["val_nll_ep0"] = float(m.group(2))
        for m in re.finditer(r"\[r=\s*(\d+)\]\s+ep(\d+)\s+train_nll=([0-9.]+)\s+\|\s+val_nll=([0-9.]+)\s+\|\s+([0-9.]+)s", txt):
            r, ep = int(m.group(1)), int(m.group(2))
            rec = by_rank.setdefault(r, {"rank": r, "val_nll_ep0": 1.5749})
            rec[f"train_nll_ep{ep}"] = float(m.group(3))
            rec[f"val_nll_ep{ep}"] = float(m.group(4))
            rec["elapsed_s"] = float(m.group(5))
            rec["source"] = "ablation"

    results = [by_rank[r] for r in sorted(by_rank)]
    done_ranks = sum(1 for r in results if "val_nll_ep2" in r)
    return {"ranks": ranks, "results": results, "done": done_ranks >= len(ranks)}


@app.get("/api/training-metrics")
async def get_training_metrics():
    data: dict[str, Any] = {}
    try:
        data = await asyncio.to_thread(_fetch_training_metrics_sync)
    except Exception:
        data = {}

    ckpt_dir = ROOT / "outputs" / "checkpoints"
    # Fallback for OPD v1 if port 8765 is offline
    if not data.get("opd_steps"):
        v1 = _load_manifest_opd(ckpt_dir / "opd_v1_manifest.json")
        if v1:
            data["opd_steps"] = v1["steps"]
            data["opd_total"] = v1["total"]
            data["opd_ckpts"] = v1["ckpts"]

    # Always enrich with live Hybrid OPD v2 & Cross-Model OPD v3 manifests
    v2 = _load_manifest_opd(ckpt_dir / "opd_hybrid_v2_manifest.json")
    if v2:
        data["opd_v2_steps"] = v2["steps"]
        data["opd_v2_total"] = v2["total"]
        data["opd_v2_ckpts"] = v2["ckpts"]

    v3 = _load_manifest_opd(ckpt_dir / "opd_comm_v3_manifest.json")
    if v3:
        data["opd_v3_steps"] = v3["steps"]
        data["opd_v3_total"] = v3["total"]
        data["opd_v3_ckpts"] = v3["ckpts"]

    base_sft_path = ckpt_dir / "base_sft_v1_manifest.json"
    if base_sft_path.exists():
        try:
            bm = json.loads(base_sft_path.read_text(encoding="utf-8"))
            data["base_sft_train"] = bm.get("train_curve", [])
            data["base_sft_val"] = bm.get("val_curve", [])
        except Exception:
            pass

    # Live LoRA Rank Ablation (reads final JSON or parses live sweep log)
    data["lora_ablation"] = _load_lora_rank_ablation(ckpt_dir)

    if not data:
        return JSONResponse(
            status_code=503,
            content={"error": f"Unable to reach {TRAINING_METRICS_URL} and no local manifests found."},
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(content=data, headers={"Cache-Control": "no-store"})


BENCHMARK_DESCRIPTIONS: list[dict[str, Any]] = [
    {
        "key": "blog_test",
        "name": "Technical Blog Held-Out Test",
        "sample_size": "n = 15",
        "role": "Primary Target",
        "judge": "gpt-5.4 (AB/BA LC)",
        "description": "Evaluates our core task—turning messy, fact-dense engineering briefs into publication-grade technical blog posts—via blind, position-swapped, length-controlled pairwise win rate and anti-slop metrics.",
        "example": {
            "meta": "thinkingmachines-lora · empirical_study · ~1,700 words",
            "prompt": "Core angle: In a 'low-regret regime' (LoRA on all layers, especially MLP/MoE, and not capacity-limited), LoRA matches FullFT in sample efficiency and final performance, and in RL even at rank 1.\nRaw notes: PEFT/LoRA W' = W + gamma*BA; operational wins (multi-tenant serving via Punica/vLLM/SGLang); caveats on large batch sizes and hyperparameter quirks.",
        },
    },
    {
        "key": "writingbench",
        "name": "WritingBench (Academic & Engineering)",
        "sample_size": "n = 100 EN",
        "role": "OOD Writing",
        "judge": "gpt-4.1 (5-item rubric)",
        "description": "Measures out-of-distribution academic and engineering writing quality across 100 English prompts scored on 5 query-specific rubric criteria (1–10 scale) covering style, format, and technical substance.",
        "example": {
            "meta": "wb_26 · Academic & Engineering / Conclusion · 5 rubric criteria",
            "prompt": "Summarize the main experiences and lessons of artificial intelligence transitioning from the laboratory to industrial implementation in the past five years. Analyze from both the perspectives of technical researchers and engineering practitioners, comparing the differences and contradictions between academic research and production deployment.",
        },
    },
    {
        "key": "arena_hard",
        "name": "Arena-Hard-Auto v0.1",
        "sample_size": "n = 100",
        "role": "Capability Guardrail",
        "judge": "gpt-4.1 (AB/BA LC)",
        "description": "Tests general technical reasoning and complex instruction-following on 100 hard real-world prompts using length-controlled pairwise win rate against base Inkling-2-Mini to catch capability regressions.",
        "example": {
            "meta": "ah_64b7ce92 · Complex Coding & Systems",
            "prompt": "Make an extremely complex Roblox Luau timer that's accurate and uses complex functions, runs on a loop with coroutines and coroutine.yield, and is implemented as a ModuleScript using metatables.",
        },
    },
    {
        "key": "longbench_write",
        "name": "LongBench-Write (EN)",
        "sample_size": "n = 59 EN",
        "role": "Length & Quality",
        "judge": "gpt-4.1 (S_l & S_q)",
        "description": "Probes long-form generation from 100 to 12,000 target words, separating programmatic length adherence (S_l) from 6-dimension prose quality (S_q) to detect length collapse or filler padding.",
        "example": {
            "meta": "lbw_65 · Target length: 2,000+ words",
            "prompt": "As a Java expert blogger, please write a Stack Exchange blog post about implementing hot-pluggable AOP in Spring Boot. The post should be no less than 2000 words and provide specific examples.",
        },
    },
    {
        "key": "repo_to_blog",
        "name": "GitHub Repo → Technical Blog",
        "sample_size": "n = 2 repos",
        "role": "Real-Repo Stress",
        "judge": "gpt-5.4 (rubric + AB/BA)",
        "description": "End-to-end stress test turning two real research repositories (turtler12/kv_personal and turtler12/modded-nanogpt) into grounded engineering blog posts scored on factual accuracy, zero hallucinated numbers, and editorial voice.",
        "example": {
            "meta": "turtler12/kv_personal & turtler12/modded-nanogpt",
            "prompt": "kv_personal: Synthesize cross-model KV-cache transfer wins (Ultravox 8B→1B, 70B→8B, Qwen3-8B→32B 2.089× TTFT) alongside honest k=4 FP32 collapse & V-splice diagnostics.\nmodded-nanogpt: Explain exact SVD spectral maps (affine, y-clip, overshoot) and Chebyshev x-clips inside Muon without fabricating unlogged loss curves.",
        },
    },
    {
        "key": "abstract_grpo",
        "name": "Abstract Temporal Benchmark (Nov–Dec 2026 arXiv)",
        "sample_size": "n = 50 papers",
        "role": "Abstract GRPO",
        "judge": "gpt-5.4 (unseen AB/BA)",
        "description": "Strictly temporally held-out Nov–Dec 2026 arXiv ML papers (post-cutoff) with 3-mix inputs synthesized from Methods & Experiments only; evaluates head-to-head WR vs. Claude Sonnet 5.5 (best prompt) and Real-Author Parity vs. the published abstract.",
    },
]

MODEL_META: dict[str, dict[str, Any]] = {
    "base_inkling_2_mini": {"label": "Base Inkling-2-Mini", "tag": "Anchor", "effort": "0.25", "order": 1},
    "prompted_inkling_2_mini": {"label": "System Prompt v1", "tag": "Prompt Eng", "effort": "0.25", "order": 2},
    "prompted_v2_inkling_2_mini": {"label": "System Prompt v2 (Craft)", "tag": "Prompt Eng", "effort": "0.25", "order": 3},
    "base_sft_v1": {"label": "Base SFT v1", "tag": "Post-Train", "effort": "—", "order": 4},
    "base_dpo_v1": {"label": "Base SFT+DPO", "tag": "Post-Train", "effort": "—", "order": 5},
    "sft_v1": {"label": "SFT v1 (e=0.0)", "tag": "Post-Train", "effort": "0.0", "order": 6},
    "sft_v1_ep3": {"label": "SFT v1 (ep3)", "tag": "Post-Train", "effort": "0.0", "order": 7},
    "sft_v1_ep1_e25": {"label": "SFT v1 (ep1)", "tag": "Post-Train", "effort": "0.25", "order": 8},
    "opd_v1": {"label": "OPD v1 (vanilla)", "tag": "Post-Train", "effort": "0.25", "order": 9},
    "opd_v1_prompted": {"label": "OPD v1 (+Prompt v1)", "tag": "Post-Train", "effort": "0.25", "order": 10},
    "opd_hybrid_v2": {"label": "Hybrid OPD v2 (vanilla)", "tag": "Post-Train", "effort": "0.25", "order": 11},
    "opd_hybrid_v2_prompted": {"label": "Hybrid OPD v2 (+Prompt v1)", "tag": "Post-Train", "effort": "0.25", "order": 12},
    "opd_comm_v3": {"label": "Cross-Model OPD v3", "tag": "Best", "effort": "0.25", "order": 13},
    "opd_comm_v3_comm": {"label": "Cross-Model OPD v3 (+v2)", "tag": "Best", "effort": "0.25", "order": 14},
    "grpo_r1": {"label": "GRPO Run 1 (R_disc v1)", "tag": "GRPO", "effort": "0.15", "order": 15},
    "grpo_r2": {"label": "GRPO Run 2 (R_disc v2)", "tag": "GRPO", "effort": "0.15", "order": 16},
    "abstract_opd_v1": {"label": "Abstract OPD v1", "tag": "GRPO", "effort": "0.15", "order": 17},
    "grpo_r3": {"label": "GRPO Run 3 (OPD→GRPO)", "tag": "GRPO", "effort": "0.15", "order": 18},
    "frontier_claude_sonnet_5_5": {"label": "Claude Sonnet 5.5", "tag": "Frontier", "effort": "—", "order": 20},
    "frontier_gpt41": {"label": "GPT-4.1 (Vanilla)", "tag": "Frontier", "effort": "—", "order": 21},
}


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _se_of_values(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if isinstance(v, (int, float))]
    n = len(clean)
    if n < 2:
        return None
    mean = sum(clean) / n
    var = sum((x - mean) ** 2 for x in clean) / (n - 1)
    return round((var ** 0.5) / (n ** 0.5), 4)


def _se_of_pairwise(pw: dict[str, Any] | None) -> float | None:
    if not pw:
        return None
    details = pw.get("details")
    if isinstance(details, list) and len(details) >= 2:
        ys = [
            1.0 if d.get("outcome") == "WIN" else (0.5 if d.get("outcome") == "TIE" else 0.0)
            for d in details
        ]
        return _se_of_values(ys)
    n = pw.get("n")
    p = pw.get("length_controlled_win_rate") or pw.get("raw_win_rate")
    if isinstance(n, int) and n >= 2 and isinstance(p, (int, float)):
        return round(((max(0.0, p * (1.0 - p))) / n) ** 0.5, 4)
    return None


def _collect_benchmark_results() -> dict[str, Any]:
    test_dir = ROOT / "outputs" / "evals" / "test"
    ext_dir = ROOT / "outputs" / "evals" / "external"
    wb_dir = ext_dir / "writingbench"
    ah_dir = ext_dir / "arena_hard"
    lbw_dir = ext_dir / "longbench_write"
    repo_dir = ext_dir / "repo_to_blog"
    grpo_eval_data = _read_json_safe(ROOT / "outputs" / "grpo" / "temporal_eval_summary.json")
    grpo_by_name: dict[str, dict[str, Any]] = {}
    grpo_n = int(grpo_eval_data.get("n", 50)) if grpo_eval_data else 50
    if grpo_eval_data and isinstance(grpo_eval_data.get("models"), list):
        for gm in grpo_eval_data["models"]:
            gname = gm.get("name")
            if gname and gname != "real_published":
                grpo_by_name[gname] = dict(gm)

        base_gm = grpo_by_name.get("base_inkling_2_mini", {})
        # Enrich Claude Sonnet 5.5 with exact inverse WR vs. Base from base_inkling_2_mini
        if "frontier_claude_sonnet_5_5" in grpo_by_name and grpo_by_name["frontier_claude_sonnet_5_5"].get("wr_vs_base") is None:
            b_vs_f = base_gm.get("wr_vs_frontier")
            if isinstance(b_vs_f, (int, float)):
                grpo_by_name["frontier_claude_sonnet_5_5"]["wr_vs_base"] = round(1.0 - b_vs_f, 3)
                wlt = base_gm.get("wlt_vs_frontier", "")
                if isinstance(wlt, str) and wlt.count("-") == 2:
                    w, l, t = wlt.split("-")
                    grpo_by_name["frontier_claude_sonnet_5_5"]["wlt_vs_base"] = f"{l}-{w}-{t}"

        # Add GPT-4.1 (Vanilla) frontier reference from measured base_inkling_2_mini vs. GPT-4.1
        b_vs_g = base_gm.get("wr_vs_gpt41")
        if isinstance(b_vs_g, (int, float)):
            wlt_g = base_gm.get("wlt_vs_gpt41", "")
            inv_wlt_g = None
            if isinstance(wlt_g, str) and wlt_g.count("-") == 2:
                w, l, t = wlt_g.split("-")
                inv_wlt_g = f"{l}-{w}-{t}"
            grpo_by_name["frontier_gpt41"] = {
                "name": "frontier_gpt41",
                "label": "GPT-4.1 (Vanilla)",
                "wr_vs_base": round(1.0 - b_vs_g, 3),
                "wlt_vs_base": inv_wlt_g,
                "wr_vs_gpt41": 0.5,
                "wlt_vs_gpt41": "anchor",
            }

    discovered: set[str] = set(grpo_by_name.keys())
    for folder, suffix in [
        (test_dir, "_eval.json"),
        (wb_dir, "_eval.json"),
        (lbw_dir, "_eval.json"),
        (ah_dir, "_det.json"),
        (repo_dir, "_eval.json"),
    ]:
        if folder.exists():
            for p in folder.glob(f"*{suffix}"):
                name = p.name[: -len(suffix)]
                if name != "human_gold":
                    discovered.add(name)

    def _sort_key(name: str) -> tuple[int, str]:
        meta = MODEL_META.get(name)
        return (meta["order"], name) if meta else (50, name)

    rows: list[dict[str, Any]] = []
    for name in sorted(discovered, key=_sort_key):
        meta = MODEL_META.get(
            name,
            {"label": name.replace("_", " "), "tag": "Checkpoint", "effort": "—", "order": 50},
        )

        # 1. Internal Blog Test
        blog_eval = _read_json_safe(test_dir / f"{name}_eval.json")
        blog_pw_base = _read_json_safe(test_dir / f"pairwise_{name}_vs_base_inkling_2_mini.json")
        blog_pw_prompted = _read_json_safe(test_dir / f"pairwise_{name}_vs_prompted_inkling_2_mini.json")
        if name == "base_inkling_2_mini":
            lc_vs_base = 0.500
            se_vs_base = None
            pw_inv = _read_json_safe(test_dir / "pairwise_prompted_inkling_2_mini_vs_base_inkling_2_mini.json")
            lc_vs_prompted = round(1.0 - pw_inv["length_controlled_win_rate"], 3) if pw_inv and pw_inv.get("length_controlled_win_rate") is not None else None
            se_vs_prompted = _se_of_pairwise(pw_inv)
        elif name == "prompted_inkling_2_mini":
            lc_vs_base = blog_pw_base.get("length_controlled_win_rate") if blog_pw_base else None
            se_vs_base = _se_of_pairwise(blog_pw_base)
            lc_vs_prompted = 0.500
            se_vs_prompted = None
        else:
            lc_vs_base = blog_pw_base.get("length_controlled_win_rate") if blog_pw_base else None
            se_vs_base = _se_of_pairwise(blog_pw_base)
            lc_vs_prompted = blog_pw_prompted.get("length_controlled_win_rate") if blog_pw_prompted else None
            se_vs_prompted = _se_of_pairwise(blog_pw_prompted)

        blog_block = None
        if blog_eval:
            s = blog_eval.get("summary", {})
            blog_block = {
                "lc_wr_vs_base": lc_vs_base,
                "se_vs_base": se_vs_base,
                "lc_wr_vs_prompted": lc_vs_prompted,
                "se_vs_prompted": se_vs_prompted,
                "slop_per_1k": s.get("avg_slop_per_1k"),
                "avg_words": s.get("avg_words"),
            }

        # 2. WritingBench
        wb_eval = _read_json_safe(wb_dir / f"{name}_eval.json")
        wb_block = None
        if wb_eval:
            s = wb_eval.get("summary", {})
            wb_vals = [
                r["wb_score_10pt"] / 10.0
                for r in wb_eval.get("per_item", [])
                if isinstance(r.get("wb_score_10pt"), (int, float))
            ]
            wb_block = {
                "score_10pt": s.get("wb_score_10pt"),
                "se": _se_of_values(wb_vals),
                "slop_per_1k": s.get("avg_slop_per_1k"),
                "bold_bullets": s.get("avg_bold_colon_bullets"),
                "avg_words": s.get("avg_words"),
            }

        # 3. Arena-Hard-Auto
        ah_det = _read_json_safe(ah_dir / f"{name}_det.json")
        ah_pw = _read_json_safe(ah_dir / f"pairwise_{name}_vs_base_inkling_2_mini.json")
        ah_block = None
        if name == "base_inkling_2_mini" and ah_det:
            ah_block = {
                "raw_wr": 0.500,
                "lc_wr": 0.500,
                "se": None,
                "avg_words": ah_det.get("avg_words"),
                "anchor": True,
            }
        elif ah_pw:
            ah_block = {
                "raw_wr": ah_pw.get("raw_win_rate"),
                "lc_wr": ah_pw.get("length_controlled_win_rate"),
                "se": _se_of_pairwise(ah_pw),
                "wins": ah_pw.get("wins"),
                "losses": ah_pw.get("losses"),
                "ties": ah_pw.get("ties"),
                "avg_words": ah_det.get("avg_words") if ah_det else None,
            }

        # 4. LongBench-Write
        lbw_eval = _read_json_safe(lbw_dir / f"{name}_eval.json")
        lbw_block = None
        if lbw_eval:
            s = lbw_eval.get("summary", {})
            lbw_vals = [
                0.5 * (r["length_score_Sl"] + r["quality_score_Sq"]) / 100.0
                for r in lbw_eval.get("per_item", [])
                if isinstance(r.get("length_score_Sl"), (int, float)) and isinstance(r.get("quality_score_Sq"), (int, float))
            ]
            lbw_block = {
                "overall": s.get("overall_score"),
                "se": _se_of_values(lbw_vals),
                "length_Sl": s.get("length_score_Sl"),
                "quality_Sq": s.get("quality_score_Sq"),
                "slop_per_1k": s.get("avg_slop_per_1k"),
            }

        # 5. GitHub Repo -> Blog
        repo_eval = _read_json_safe(repo_dir / f"{name}_eval.json")
        repo_pw = _read_json_safe(repo_dir / f"pairwise_{name}_vs_base_inkling_2_mini.json")
        repo_block = None
        if repo_eval:
            s = repo_eval.get("summary", {})
            repo_vals = [
                r["rubric"]["editorial_score"] / 5.0
                for r in repo_eval.get("per_item", [])
                if isinstance(r.get("rubric", {}).get("editorial_score"), (int, float))
            ]
            repo_block = {
                "editorial_5pt": s.get("editorial_score_5pt"),
                "se": _se_of_values(repo_vals),
                "rubric_pass": s.get("rubric_pass_rate"),
                "slop_per_1k": s.get("avg_slop_per_1k"),
                "novel_metrics": s.get("avg_novel_metrics"),
                "raw_wr_vs_base": 0.500 if name == "base_inkling_2_mini" else (repo_pw.get("raw_win_rate") if repo_pw else None),
            }

        # 6. Abstract Temporal GRPO Benchmark (Nov-Dec 2026 arXiv, n=50)
        gm = grpo_by_name.get(name)
        abs_block = None
        if gm:
            wr_b = gm.get("wr_vs_base")
            wr_g = gm.get("wr_vs_gpt41")
            wr_f = gm.get("wr_vs_frontier")
            par_r = gm.get("parity_vs_real")
            _bse = lambda p: round(((max(0.0, p * (1.0 - p))) / max(grpo_n, 1)) ** 0.5, 4) if isinstance(p, (int, float)) else None
            abs_block = {
                "wr_vs_base": wr_b,
                "se_vs_base": None if name == "base_inkling_2_mini" else _bse(wr_b),
                "wlt_vs_base": gm.get("wlt_vs_base"),
                "wr_vs_gpt41": wr_g,
                "se_vs_gpt41": None if name == "frontier_gpt41" else _bse(wr_g),
                "wlt_vs_gpt41": gm.get("wlt_vs_gpt41"),
                "wr_vs_frontier": wr_f,
                "se_vs_frontier": _bse(wr_f),
                "wlt_vs_frontier": gm.get("wlt_vs_frontier"),
                "parity_vs_real": par_r,
                "se_parity": _bse(par_r),
                "wr_vs_real": gm.get("wr_vs_real"),
                "unseen_p_real": gm.get("unseen_p_real"),
                "hallucination_rate": gm.get("hallucination_rate"),
                "fact_recall": gm.get("fact_recall"),
                "avg_slop_per_1k": gm.get("avg_slop_per_1k"),
                "avg_words": gm.get("avg_words"),
            }

        rows.append(
            {
                "id": name,
                "label": meta["label"],
                "tag": meta["tag"],
                "effort": meta["effort"],
                "blog_test": blog_block,
                "writingbench": wb_block,
                "arena_hard": ah_block,
                "longbench_write": lbw_block,
                "repo_to_blog": repo_block,
                "abstract_grpo": abs_block,
            }
        )

    return {
        "benchmarks": BENCHMARK_DESCRIPTIONS,
        "models": rows,
    }


@app.get("/api/benchmarks")
def get_benchmarks():
    return JSONResponse(
        content=_collect_benchmark_results(),
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/generate/{target}")
async def generate_single(target: str, req: GenerateRequest) -> dict[str, Any]:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    max_tokens = max(128, min(req.max_tokens, 4096))
    temperature = max(0.0, min(req.temperature, 1.5))

    try:
        if target == "instruct":
            return await _generate_instruct(prompt, max_tokens=max_tokens, temperature=temperature)
        if target == "posttrained":
            return await _generate_posttrained(
                prompt, max_tokens=max_tokens, temperature=temperature, checkpoint=req.checkpoint
            )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc

    raise HTTPException(status_code=404, detail=f"Unknown target: {target}")


@app.post("/api/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    max_tokens = max(128, min(req.max_tokens, 4096))
    temperature = max(0.0, min(req.temperature, 1.5))

    try:
        instruct_res, posttrained_res = await asyncio.gather(
            _generate_instruct(prompt, max_tokens=max_tokens, temperature=temperature),
            _generate_posttrained(
                prompt, max_tokens=max_tokens, temperature=temperature, checkpoint=req.checkpoint
            ),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc

    return {
        "prompt": prompt,
        "instruct": instruct_res,
        "posttrained": posttrained_res,
    }


def _render_index() -> HTMLResponse:
    return HTMLResponse((Path(__file__).parent / "index.html").read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
def page_demo():
    return _render_index()


@app.get("/benchmark", response_class=HTMLResponse)
def page_benchmark():
    return _render_index()


@app.get("/api/grpo-metrics")
def get_grpo_metrics():
    grpo_dir = ROOT / "outputs" / "grpo"
    payload: dict[str, Any] = {
        "status": _read_json_safe(grpo_dir / "pipeline_status.json") or {"phase": "initializing", "detail": "Waiting for pipeline..."},
        "preflight": _read_json_safe(grpo_dir / "preflight.json"),
        "sft_warm": _read_json_safe(grpo_dir / "sft_warm_manifest.json"),
        "sft_v1": _read_json_safe(ROOT / "outputs" / "checkpoints" / "sft_v1_manifest.json"),
        "opd_warm": _read_json_safe(grpo_dir / "abstract_opd_v1_manifest.json"),
        "run1": _read_json_safe(grpo_dir / "grpo_r1_manifest.json"),
        "run2": _read_json_safe(grpo_dir / "grpo_r2_manifest.json"),
        "run3": _read_json_safe(grpo_dir / "grpo_r3_manifest.json"),
        "eval_summary": _read_json_safe(grpo_dir / "temporal_eval_summary.json"),
    }
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@app.get("/training-recipe", response_class=HTMLResponse)
def page_training_recipe():
    return _render_index()


@app.get("/grpo", response_class=HTMLResponse)
def page_grpo():
    return _render_index()
