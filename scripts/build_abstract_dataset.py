"""Build 3-mix inputs (notes / fact sheet / rough draft), atomic quantitative facts,
and cached strongest-prompt Frontier (`claude-sonnet-5-5`) abstracts for all 230 papers.

Strictly uses ONLY `body_text` (Methods + Experiments + Results; Intro/Abstract stripped)
when synthesizing inputs, and uses `abstract` + `body_text` ONLY for privileged verifier facts.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

import anthropic
import openai

DATA_DIR = ROOT / "data" / "abstracts"
CACHE_DIR = DATA_DIR / "cache"
GRPO_OUT = ROOT / "outputs" / "grpo"

# Strongest anti-slop frontier system prompt for research paper abstracts
FRONTIER_ABSTRACT_SYSTEM = """You are a senior ML researcher writing an abstract for a NeurIPS / ICLR / ICML Oral or Spotlight paper.

Write a single, tight, information-dense paragraph (150-220 words) based ONLY on the provided research notes/facts.
Rules:
1. Open directly with the core technical problem or crisp insight in sentence 1. Never open with throat-clearing ("In recent years...", "Large language models have revolutionized...", "With the rapid advancement of...").
2. State the exact mechanism/method concretely—no vague hand-waving ("a novel framework", "a comprehensive approach", "leverages robust representations").
3. Pack in the exact quantitative results, benchmarks, model scales, and speedups/gains verbatim from the notes. Never fabricate or extrapolate any number not present in the notes.
4. Calibrate claims precisely and mention key scope/tradeoffs naturally where warranted.
5. Write in crisp, understated human researcher prose—no AI clichés ("delve", "paradigm shift", "game-changer", "seamlessly", "crucially", "notably", "it is worth noting", "not only X, but also Y", em-dash spam).
6. Output ONLY the single-paragraph abstract text with no title, no "Abstract:" header, no markdown formatting, and no meta-commentary."""

INPUT_SYNTH_SYSTEM = """You are synthesizing realistic researcher inputs for an abstract-writing task from a paper's Methods & Experiments body.
Return ONLY valid JSON:
{
  "input_text": "<realistic input matching the requested mix format>",
  "atomic_facts": ["<short verifiable factual/quantitative claim 1>", "... (5 to 8 key facts including exact numbers/benchmarks/method names from the paper)"]
}
Rules:
- Ground every fact strictly in the provided paper body (do NOT invent numbers).
- For mix='bullet_notes': write rough, messy researcher bullet points with key problem, method idea, experimental setup, and raw numbers/results (~160-240 words).
- For mix='fact_sheet': write a structured technical fact sheet (Problem / Core Method / Key Baselines & Datasets / Quantitative Results / Limitations) (~170-250 words).
- For mix='rough_draft': write a clunky, wordy, slightly disorganized rough first-draft abstract (~180-250 words) plus a short 'Key facts/numbers to make sure stay accurate' bullet list so the writer can rewrite it cleanly."""


def write_status(phase: str, detail: str) -> None:
    GRPO_OUT.mkdir(parents=True, exist_ok=True)
    p = GRPO_OUT / "pipeline_status.json"
    p.write_text(json.dumps({"phase": phase, "detail": detail, "ts": time.time()}, indent=2))


def assign_mix(idx: int) -> str:
    # 50% messy bullet notes, 30% structured fact sheet, 20% rough draft rewrite
    r = idx % 10
    if r < 5:
        return "bullet_notes"
    if r < 8:
        return "fact_sheet"
    return "rough_draft"


async def synth_one(
    oai: openai.AsyncOpenAI, sem: asyncio.Semaphore, paper: dict[str, Any], mix: str
) -> dict[str, Any]:
    cf = CACHE_DIR / f"inp_{paper['id']}.json"
    if cf.exists():
        data = json.loads(cf.read_text())
        return {**paper, "mix": mix, "input_text": data["input_text"], "atomic_facts": data["atomic_facts"]}

    user_msg = (
        f"MIX FORMAT: {mix}\n"
        f"PAPER TITLE: {paper['title']}\n\n"
        f"METHODS & EXPERIMENTS EXCERPT (Abstract & Intro stripped):\n{paper['body_text'][:12000]}"
    )
    async with sem:
        for attempt in range(3):
            try:
                resp = await oai.chat.completions.create(
                    model="gpt-4.1-mini",
                    temperature=0.3,
                    max_completion_tokens=900,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": INPUT_SYNTH_SYSTEM},
                        {"role": "user", "content": user_msg},
                    ],
                )
                data = json.loads(resp.choices[0].message.content or "{}")
                assert data.get("input_text") and isinstance(data.get("atomic_facts"), list)
                cf.write_text(json.dumps(data, ensure_ascii=False, indent=2))
                return {**paper, "mix": mix, "input_text": data["input_text"], "atomic_facts": data["atomic_facts"]}
            except Exception as e:
                if attempt == 2:
                    print(f"  [skip synth {paper['id']}]: {e}", flush=True)
                    return None
                await asyncio.sleep(1.0 * (attempt + 1))
    return None


def format_abstract_user_prompt(paper: dict[str, Any]) -> str:
    mix = paper["mix"]
    if mix == "rough_draft":
        task = "Rewrite and tighten the rough draft below into a crisp, single-paragraph ML research paper abstract (150-220 words), preserving all exact quantitative results."
    elif mix == "fact_sheet":
        task = "Write a crisp, single-paragraph ML research paper abstract (150-220 words) from the structured technical fact sheet below."
    else:
        task = "Write a crisp, single-paragraph ML research paper abstract (150-220 words) from the raw researcher notes below."
    return f"{task}\n\nPaper title: {paper['title']}\n\n{paper['input_text']}"


async def cache_frontier_one(
    ant: anthropic.AsyncAnthropic, oai: openai.AsyncOpenAI, sem: asyncio.Semaphore, paper: dict[str, Any]
) -> dict[str, Any]:
    cf = CACHE_DIR / f"frontier_{paper['id']}.txt"
    if cf.exists():
        return {**paper, "frontier_abstract": cf.read_text().strip()}

    user_prompt = format_abstract_user_prompt(paper)
    async with sem:
        try:
            resp = await asyncio.wait_for(
                ant.messages.create(
                    model="claude-sonnet-5-5",
                    max_tokens=450,
                    system=FRONTIER_ABSTRACT_SYSTEM,
                    messages=[{"role": "user", "content": user_prompt}],
                ),
                timeout=25.0,
            )
            txt = "\n".join(b.text for b in resp.content if hasattr(b, "text") and b.text).strip()
            if txt:
                cf.write_text(txt)
                return {**paper, "frontier_abstract": txt}
        except Exception as e:
            print(f"  [frontier fallback -> gpt-5.4 for {paper['id']}]: {e}", flush=True)
        # Fast fallback to gpt-5.4 so we never stall on Anthropic rate limits
        resp2 = await oai.chat.completions.create(
            model="gpt-5.4",
            temperature=0.3,
            max_completion_tokens=450,
            messages=[
                {"role": "system", "content": FRONTIER_ABSTRACT_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
        )
        txt = (resp2.choices[0].message.content or "").strip()
        cf.write_text(txt)
        return {**paper, "frontier_abstract": txt}


async def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    oai = openai.AsyncOpenAI()
    ant = anthropic.AsyncAnthropic()
    oai_sem = asyncio.Semaphore(24)
    ant_sem = asyncio.Semaphore(14)

    for split in ["test", "dev", "train"]:
        out_path = DATA_DIR / f"{split}.jsonl"
        if out_path.exists() and split in {"test", "dev"}:
            print(f"[{split}] Already built ({out_path}), skipping.", flush=True)
            continue
        raw_rows = [json.loads(l) for l in open(DATA_DIR / f"raw_{split}.jsonl")]
        if split == "train":
            raw_rows = raw_rows[:100]
        write_status("data_prep", f"Synthesizing 3-mix inputs & atomic facts for {split} ({len(raw_rows)} papers)...")
        print(f"[{split}] Synthesizing 3-mix inputs + atomic facts for {len(raw_rows)} papers...", flush=True)
        t0 = time.time()
        with_inputs_raw = await asyncio.gather(
            *[synth_one(oai, oai_sem, p, assign_mix(i)) for i, p in enumerate(raw_rows)]
        )
        with_inputs = [x for x in with_inputs_raw if x is not None]
        print(f"[{split}] {len(with_inputs)} inputs done in {time.time()-t0:.1f}s. Caching frontier abstracts...", flush=True)
        write_status("data_prep", f"Caching frontier abstracts for {split} ({len(with_inputs)} papers)...")
        t1 = time.time()
        enriched = await asyncio.gather(*[cache_frontier_one(ant, oai, ant_sem, p) for p in with_inputs])
        print(f"[{split}] Frontier cache done in {time.time()-t1:.1f}s.", flush=True)

        with open(out_path, "w") as f:
            for row in enriched:
                row["user_prompt"] = format_abstract_user_prompt(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{split}] Saved {len(enriched)} enriched records -> {out_path}", flush=True)

    write_status("data_ready", "All 230 papers enriched with 3-mix inputs, atomic facts, and frontier abstracts.")


if __name__ == "__main__":
    asyncio.run(main())
