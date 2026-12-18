"""Generate a clean, leak-free multi-task prompt pool for Cross-Model Hybrid OPD (v3)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

import openai

GEN_SYSTEM = (
    "You are creating synthetic training prompts for post-training a technical writer & engineering assistant. "
    'Return ONLY valid JSON: {"prompts": [{"id": "...", "category": "...", "target_words": <int or null>, "prompt": "..."}]}'
)

WRITING_REQ = """Generate exactly 20 diverse, realistic technical writing prompts across:
- systems architecture RFCs / design docs (4)
- incident postmortems with concrete messy timelines & metrics (4)
- deep-dive engineering tutorials / code walkthroughs (4)
- long-form technical monographs / literature syntheses requesting 2000-4000 words (4)
- structured engineering deliverables: API spec, benchmark report, executive memo, abstract (4)

Rules:
- Vary requested target_words across 400, 800, 1200, 1800, 2500, 3500 words (explicitly state the target length in the prompt).
- Include concrete realistic numbers/constraints in at least half of them.
- Keep each prompt 3-6 sentences long and completely original."""

REASONING_REQ = """Generate exactly 16 challenging, realistic software engineering, systems, ML math, and debugging prompts that require concise, technically exact answers (e.g., race condition debugging, distributed consensus edge cases, CUDA/PyTorch numerical stability, SQL query optimization, probability/stats derivations, API design tradeoffs).
Set target_words to null for these."""


async def main() -> None:
    out_path = ROOT / "data" / "processed" / "multitask_opd_prompts.jsonl"
    client = openai.AsyncOpenAI()

    r1, r2 = await asyncio.gather(
        client.chat.completions.create(
            model="gpt-5.4",
            max_completion_tokens=5000,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": WRITING_REQ}],
        ),
        client.chat.completions.create(
            model="gpt-5.4",
            max_completion_tokens=4000,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": REASONING_REQ}],
        ),
    )
    writing = json.loads(r1.choices[0].message.content)["prompts"]
    reasoning = json.loads(r2.choices[0].message.content)["prompts"]
    for p in writing:
        p["domain"] = "writing"
    for p in reasoning:
        p["domain"] = "reasoning"

    combined = writing + reasoning
    with open(out_path, "w") as f:
        for row in combined:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(writing)} writing + {len(reasoning)} reasoning = {len(combined)} prompts -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
