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

from src.prompts import BASE_SYSTEM_PROMPT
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


def _get_posttrained_config() -> dict[str, Any]:
    """Post-trained model stays opt-in via POSTTRAINED_MODEL_PATH until ready."""
    model_path = (os.getenv("POSTTRAINED_MODEL_PATH") or "").strip() or None
    label = (os.getenv("POSTTRAINED_MODEL_LABEL") or "Post-Trained Model").strip()
    effort_raw = os.getenv("POSTTRAINED_EFFORT", "0.0")
    try:
        effort = float(effort_raw)
    except ValueError:
        effort = 0.0
    return {
        "ready": bool(model_path),
        "model_path": model_path,
        "label": label,
        "effort": effort,
    }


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


async def _generate_posttrained(prompt: str, max_tokens: int, temperature: float) -> dict[str, Any]:
    cfg = _get_posttrained_config()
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
    msgs = _build_messages(prompt)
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


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    pt = _get_posttrained_config()
    return {
        "instruct": {
            "ready": bool(os.getenv("TINKER_API_KEY")),
            "model": DEFAULT_BASE_MODEL,
            "label": "Instruct Model",
            "subtitle": "Inkling-2-Mini (Base Instruct)",
        },
        "posttrained": {
            "ready": pt["ready"],
            "model": pt["model_path"],
            "label": pt["label"],
            "subtitle": "Inkling-2-Mini (Post-Trained)" if pt["ready"] else "Not ready yet",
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

    # Always enrich with live Hybrid OPD v2 manifest (and future updates)
    v2 = _load_manifest_opd(ckpt_dir / "opd_hybrid_v2_manifest.json")
    if v2:
        data["opd_v2_steps"] = v2["steps"]
        data["opd_v2_total"] = v2["total"]
        data["opd_v2_ckpts"] = v2["ckpts"]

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
    },
    {
        "key": "writingbench",
        "name": "WritingBench (Academic & Engineering)",
        "sample_size": "n = 100 EN",
        "role": "OOD Writing",
        "judge": "gpt-4.1 (5-item rubric)",
        "description": "Measures out-of-distribution academic and engineering writing quality across 100 English prompts scored on 5 query-specific rubric criteria (1–10 scale) covering style, format, and technical substance.",
    },
    {
        "key": "arena_hard",
        "name": "Arena-Hard-Auto v0.1",
        "sample_size": "n = 100",
        "role": "Capability Guardrail",
        "judge": "gpt-4.1 (AB/BA LC)",
        "description": "Tests general technical reasoning and complex instruction-following on 100 hard real-world prompts using length-controlled pairwise win rate against base Inkling-2-Mini to catch capability regressions.",
    },
    {
        "key": "longbench_write",
        "name": "LongBench-Write (EN)",
        "sample_size": "n = 59 EN",
        "role": "Length & Quality",
        "judge": "gpt-4.1 (S_l & S_q)",
        "description": "Probes long-form generation from 100 to 12,000 target words, separating programmatic length adherence (S_l) from 6-dimension prose quality (S_q) to detect length collapse or filler padding.",
    },
]

MODEL_META: dict[str, dict[str, Any]] = {
    "base_inkling_2_mini": {"label": "Base Inkling-2-Mini", "tag": "Anchor", "effort": "0.25", "order": 1},
    "prompted_inkling_2_mini": {"label": "Prompted Inkling-2-Mini", "tag": "Prompt Eng", "effort": "0.25", "order": 2},
    "frontier_claude_sonnet_5_5": {"label": "Claude Sonnet 5.5", "tag": "Frontier", "effort": "—", "order": 3},
    "sft_v1_ep1_e25": {"label": "SFT v1 (ep1)", "tag": "Post-Train", "effort": "0.25", "order": 4},
    "sft_v1_ep3": {"label": "SFT v1 (ep3)", "tag": "Post-Train", "effort": "0.0", "order": 5},
    "sft_v1": {"label": "SFT v1 (ep3)", "tag": "Post-Train", "effort": "0.0", "order": 5},
    "opd_v1": {"label": "OPD v1 (vanilla)", "tag": "Post-Train", "effort": "0.25", "order": 6},
    "opd_v1_prompted": {"label": "OPD v1 (prompted)", "tag": "Post-Train", "effort": "0.25", "order": 7},
    "opd_hybrid_v2": {"label": "Hybrid OPD v2 (vanilla)", "tag": "Post-Train", "effort": "0.25", "order": 8},
    "opd_hybrid_v2_prompted": {"label": "Hybrid OPD v2 (prompted)", "tag": "Best", "effort": "0.25", "order": 9},
}


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _collect_benchmark_results() -> dict[str, Any]:
    test_dir = ROOT / "outputs" / "evals" / "test"
    ext_dir = ROOT / "outputs" / "evals" / "external"
    wb_dir = ext_dir / "writingbench"
    ah_dir = ext_dir / "arena_hard"
    lbw_dir = ext_dir / "longbench_write"

    discovered: set[str] = set()
    for folder, suffix in [
        (test_dir, "_eval.json"),
        (wb_dir, "_eval.json"),
        (lbw_dir, "_eval.json"),
        (ah_dir, "_det.json"),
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
            pw_inv = _read_json_safe(test_dir / "pairwise_prompted_inkling_2_mini_vs_base_inkling_2_mini.json")
            lc_vs_prompted = round(1.0 - pw_inv["length_controlled_win_rate"], 3) if pw_inv and pw_inv.get("length_controlled_win_rate") is not None else None
        elif name == "prompted_inkling_2_mini":
            lc_vs_base = blog_pw_base.get("length_controlled_win_rate") if blog_pw_base else None
            lc_vs_prompted = 0.500
        else:
            lc_vs_base = blog_pw_base.get("length_controlled_win_rate") if blog_pw_base else None
            lc_vs_prompted = blog_pw_prompted.get("length_controlled_win_rate") if blog_pw_prompted else None

        blog_block = None
        if blog_eval:
            s = blog_eval.get("summary", {})
            blog_block = {
                "lc_wr_vs_base": lc_vs_base,
                "lc_wr_vs_prompted": lc_vs_prompted,
                "slop_per_1k": s.get("avg_slop_per_1k"),
                "avg_words": s.get("avg_words"),
            }

        # 2. WritingBench
        wb_eval = _read_json_safe(wb_dir / f"{name}_eval.json")
        wb_block = None
        if wb_eval:
            s = wb_eval.get("summary", {})
            wb_block = {
                "score_10pt": s.get("wb_score_10pt"),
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
                "avg_words": ah_det.get("avg_words"),
                "anchor": True,
            }
        elif ah_pw:
            ah_block = {
                "raw_wr": ah_pw.get("raw_win_rate"),
                "lc_wr": ah_pw.get("length_controlled_win_rate"),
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
            lbw_block = {
                "overall": s.get("overall_score"),
                "length_Sl": s.get("length_score_Sl"),
                "quality_Sq": s.get("quality_score_Sq"),
                "slop_per_1k": s.get("avg_slop_per_1k"),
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
            return await _generate_posttrained(prompt, max_tokens=max_tokens, temperature=temperature)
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
            _generate_posttrained(prompt, max_tokens=max_tokens, temperature=temperature),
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


@app.get("/training-recipe", response_class=HTMLResponse)
def page_training_recipe():
    return _render_index()
