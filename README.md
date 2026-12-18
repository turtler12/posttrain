# Post-Training `Inkling-2-Mini` for Technical Research Blog Writing

Post-training a compact MoE model (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, 26.4B total / ~3.4B active parameters, looped 24→48 effective layers) on **Tinker** to turn messy raw engineering notes into publication-grade technical research blog posts — plus a calibrated 4-layer eval harness and a live side-by-side / blind A/B demo.

---

## Key Results (Held-Out Test Set, `n=15`, Independent Calibrated `gpt-5.4` Judge)

| Model | Avg Words | AI-Slop / 1k ↓ | Bold-Bullets ↓ | Metric Recall ↑ | Editorial (1–5) ↑ | Voice (1–5) ↑ | Pairwise vs. Base (LC-WR) ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_inkling_2_mini` | 1,114 | 3.39 | 0.27 | 1.00 | 3.88 | 3.27 | — |
| `sft_v1` *(off-policy LoRA SFT, `effort=0`)* | 1,075 | 2.47 | 0.27 | 0.85 | 3.33 | 2.60 | 23.3% (23.6%) |
| `opd_v1` *(25-step In-Context OPD, vanilla prompt)* | 980 | 3.23 | 0.07 | 0.94 | 4.13 | 3.93 | 86.7% (89.3%) |
| **`opd_hybrid_v2`** *(+20-step OPD + Verifiable RL, vanilla prompt)* | **1,129** | **2.88** | **0.00** | **0.94** | **3.97** | **3.60** | **96.7% (96.7%)** |
| `prompted_inkling_2_mini` *(hand-crafted editorial prompt)* | 1,070 | 2.31 | 0.00 | 1.00 | 4.19 | 3.93 | 86.7% (88.5%) |
| `opd_v1_prompted` | 1,026 | 1.41 | 0.00 | 0.94 | 4.17 | 4.00 | 96.7% (96.9%) |
| **`opd_hybrid_v2_prompted`** *(best overall)* | **1,072** | **1.09** | **0.00** | **1.00** | **4.24** | **4.07** | **100.0% (100.0%)** |
| `frontier_claude_sonnet_5_5` *(frontier baseline)* | 1,171 | 1.07 | 2.27 | 0.93 | 3.96 | 3.67 | 83.3% (82.6%) |
| `human_gold` *(published human reference)* | 1,716 | 1.17 | 0.00 | 0.88 | 3.91 | 3.53 | 70.0% (70.3%) |

### Headline Pairwise Comparisons (`gpt-5.4`, Blind & Position-Swapped)
* **`opd_hybrid_v2` (zero prompt engineering) vs. `base_inkling_2_mini`:** **14W–0L–1T** (**96.7% Raw WR / 96.7% LC-WR**, `93.3%` pos consistency)
* **`opd_hybrid_v2` (zero prompt engineering) vs. `frontier_claude_sonnet_5_5`:** **11W–2L–2T** (**80.0% Raw WR / 78.9% LC-WR**, `86.7%` pos consistency)
* **`opd_hybrid_v2_prompted` vs. `base_inkling_2_mini`:** **15W–0L–0T** (**100.0% Raw WR / 100.0% LC-WR**, `100.0%` pos consistency)
* **`opd_hybrid_v2_prompted` vs. `prompted_inkling_2_mini` *(same prompt — pure weight-level gain)*:** **8W–2L–5T** (**70.0% Raw WR / 70.1% LC-WR**), cutting lexical AI-slop from `2.31 → 1.09 / 1k` (below Human Gold's `1.17`)
* **`opd_hybrid_v2_prompted` vs. `frontier_claude_sonnet_5_5`:** **13W–0L–2T** (**93.3% Raw WR / 94.2% LC-WR**, `86.7%` pos consistency)
* **`opd_v1` vs. `sft_v1`:** **14W–0L–1T** (**96.7% WR**)

### Trained Tinker Checkpoints
* **Best Zero-Prompt Multi-Task (`opd_comm_v3`):** `tinker://af336cbc-d577-59e7-bb55-7fc5a3f2ee26:train:0/sampler_weights/opd_comm_v3_step15`
* **Best Balanced / Prompted (`opd_hybrid_v2`):** `tinker://35ceea55-b881-57a4-ad71-c5741c110b94:train:0/sampler_weights/opd_hybrid_v2_step20`
* **Stage 2a (`opd_v1`):** `tinker://86a9e436-c7b1-5af3-b683-901093c9522d:train:0/sampler_weights/opd_v1_step25`
* **Stage 1 Ablation (`sft_v1`, `effort=0.0`):** `tinker://653dba24-e2e3-5ea1-8669-95c79e47f7ca:train:0/sampler_weights/sft_v1_ep3`
* **Track B — Raw `Inkling-2-Mini-Base` SFT (`base_sft_v1`):** `tinker://2440cb96-3d34-5b47-ac17-9c2b7d502dfe:train:0/sampler_weights/base_sft_v1_ep2`
* **Track B — Raw `Inkling-2-Mini-Base` Anti-Slop DPO (`base_dpo_v1`):** `tinker://6c8d62dc-8825-5933-8398-6ba1b0acc9b5:train:0/sampler_weights/base_dpo_v1`

---

## Full 4-Benchmark Suite (Zero-Prompt Post-Trained vs. Baselines)

| Model | Blog Test LC-WR vs. Base (Slop/1k) | WritingBench (1–10 / Slop) | Arena-Hard LC-WR | LongBench-Write Overall (`S_l` / `S_q` / Slop) |
|---|---:|---:|---:|---:|
| `base_inkling_2_mini` | 50.0% (`3.39`) | 8.254 (`1.96`) | 50.0% (anchor) | 86.18 (`81.8` / `90.6` / `1.44`) |
| `prompted_inkling_2_mini` | 88.5% (`2.31`) | 8.252 (`1.78`) | 47.5% | 85.37 (`79.0` / `91.8` / `0.81`) |
| `prompted_v2_inkling_2_mini` *(1.2k-tok prompt)* | 96.4% (`0.49`) | 8.456 (`0.61`) | 58.5% | 87.56 (`84.6` / `90.6` / `0.63`) |
| `sft_v1_ep3` *(off-policy SFT)* | 45.3% (`2.02`) | 7.810 (`2.24`) | 41.8% | 82.18 (`75.5` / `88.9` / `1.12`) |
| `opd_hybrid_v2` *(zero-prompt, 45 steps)* | **96.7%** (`2.88`) | 8.182 (`2.01`) | 45.9% *(50.0% raw)* | 85.55 (`82.0` / `89.1` / `1.25`) |
| **`opd_comm_v3`** *(zero-prompt, +15 multi-task `comm_v2` OPD)* | **96.5%** (`1.43`, **55.5%** vs. prompted, **94.0%** vs. Claude) | 8.108 (`1.39`) | 37.5% *(alignment tax)* | **86.23** (`81.7` / **90.8** / **0.77**) |

### Track B: Post-Training Raw `Inkling-2-Mini-Base` (Zero RLHF Slop Experiment)
* **`base_sft_v1`** (38 human posts, `inkling2_role_colon`, `val_nll = 1.3252` — `-0.066` nats lower than Instruct SFT!): Slashed AI-slop to **`1.09 / 1k`** (3.1× lower than Instruct, below Human Gold's `1.17`), confirming raw pre-trained Base has zero chatbot-RLHF baggage — though without prior instruction-tuning it suffered repetition (`distinct_3 = 0.795`) and scored `2.65` editorial.
* **`base_dpo_v1`** (63 length-filtered contrastive pairs pitting human gold against on-policy `base_sft_v1` drafts + Instruct-model AI-slop hard negatives, + RPO NLL anchor `alpha=0.05`): Beat `base_sft_v1` **7W–5L–3T (60.8% LC-WR)**, lifted editorial `2.65 → 2.95`, lifted rubric pass rate `48.9% → 58.9%`, lifted `distinct_3` `0.795 → 0.844`, hit `1.007` length ratio, and drove AI-slop down to **`0.78 / 1k`** (4.4× lower than Instruct).

---

## Design Choices & Tradeoffs

### 1. Task Framing & Data Collection (`scripts/fetch_*.py`, `scripts/build_dataset.py`)
* **Artifact-Grounded Framing (`messy_brief → blog_post`):** Rather than prompting a small 3.4B-active model with bare topics (which triggers hallucinated benchmarks and textbook filler), we framed the task around real Operator usage: turning raw engineer notes, numbers, code, and tradeoffs into a publishable post.
* **Curated Corpus:** Scraped and cleaned **59 human ML research blog posts** (450–7,500 words after filtering stubs and giant policy docs) across Thinking Machines Lab (8), Hazy Research (2), Sophie L. Wang (2), Anthropic Alignment (34), and Anthropic Interpretability (13), plus **33 full-text academic papers** (3 direct PDFs + Jacob Andreas's top 30 papers via OpenAlex) used for Paper→Blog briefs and demo presets.
* **Stratified Split & Zero-Prose-Leakage Reverse Briefs:** Split `38 train / 6 val / 15 held-out test` stratified across all 5 blog sources. Used `claude-sonnet-5-5` (strictly separate model family from our OpenAI eval judge) to reverse-extract messy engineer briefs without copying author prose.

### 2. Solving Eval Gaming & Judge Calibration (`src/metrics.py`, `src/eval_harness.py`)
* **4-Layer Anti-Gaming Eval Suite:**
  1. *Deterministic / Un-gameable metrics:* AI-slop cliché rate per 1k words, bold-colon bullet spam, sentence-length burstiness, brief-metric recall, length ratio, and cross-post `corpus_distinct_3` (to detect style collapse).
  2. *Strict 5-dimension editorial rubric (1–5)* + instance-specific binary checklist.
  3. *Blind, position-swapped (`AB` + `BA`), length-controlled pairwise win rate* via IRLS logistic regression controlling for `log(len_cand / len_ref)`.
  4. *Human-Gold Judge Calibration Check:* Before trusting any judge, we ran `Base Inkling-2-Mini vs. Human Gold`.
* **Critical Catch:** Our initial `gpt-4.1` judge **failed calibration** — it had severe first-position bias (`13–67%` consistency), saturated binary rubrics at `1.00`, and preferred vanilla `Inkling-2-Mini` over real Thinking Machines & Anthropic posts (`10W–0L–5T`) because it rewarded mechanical brief-echoing! Upgrading to **`gpt-5.4`** with an anti-brief-echoing editorial rubric fixed calibration immediately: `Human Gold` beat `Base` **10W–4L–1T (70.0% WR)** with **93.3% position consistency**.

### 3. Training Method Ablations: Why SFT Failed and Hybrid OPD Won
* **Failure Mode 1 — Off-Policy LoRA SFT (`sft_v1`, `effort=0.0`):** Even though validation NLL dropped monotonically (`1.5749 → 1.3909`), held-out win rate vs. base *regressed* to **23.3%**. Inspecting outputs revealed two root causes: (1) training/serving at `effort=0.0` disabled Inkling-2-Mini's `<thinking>` planning, hurting narrative arc and brief-metric recall (`1.00 → 0.85`); (2) teacher-forced SFT on only 38 posts suffered exposure bias.
* **Breakthrough — In-Context Editorial On-Policy Distillation (`opd_v1`, `effort=0.25`):** Leveraging Tinker's native on-policy distillation and Inkling-2-Mini's long context, we conditioned a frozen `Inkling-2-Mini` **teacher** on our editorial style guide + 3 real human reference excerpts from the **train** split, and distilled its token distribution into a vanilla-prompted **student** LoRA via per-token negative reverse KL (`log q - log p`) on on-policy student rollouts across *both* `<thinking>` and prose tokens. Reverse KL dropped `0.0840 → 0.0329`, jumping win rate vs. base to **86.7% (89.3% LC-WR)** and beating `Claude Sonnet 5.5` **70.0% (73.3% LC-WR)** with zero prompt bloat.
* **Refinement — Hybrid OPD + Verifiable Deterministic RL (`opd_hybrid_v2`):** Resuming from `opd_v1` for 20 steps with a group-normalized **verifiable reward bonus** (penalizing lexical AI-slop and bold-bullet spam, rewarding brief-metric recall and target length band — zero LLM judge in the training loop) pushed reverse KL down to `0.0225`, boosted vanilla-prompted win rate vs. base to **96.7% (14W–0L–1T)** and vs. `Claude Sonnet 5.5` to **80.0% (11W–2L–2T)**, and achieved **100.0% (15W–0L–0T)** vs. base and **70.0% (8W–2L–5T)** vs. prompt-engineered base when paired with the editorial prompt.

### 4. Tradeoffs & Potential Next Steps
* **Tradeoffs made for a 5-hour sprint:**
  * *Self-distillation teacher ceiling:* Using in-context `Inkling-2-Mini` as teacher is free, fast, and tokenizer-matched, but caps teacher quality at what `Inkling-2-Mini` can express in-context.
  * *Eval size (`n=15`):* Cleanly stratified across all 5 sources with position swapping, though scaling to `n=50+` + blind human ratings from engineers would tighten confidence intervals.
  * *Length calibration:* Models still average ~1,070 words vs. human gold's ~1,716 words (partly because reverse-extracted briefs are denser than raw long-form drafts).
* **Next Steps:**
  1. **Cross-model OPD from a stronger Tinker teacher** (e.g., `Inkling-2-Small` or `Qwen3.5-397B` with in-context human exemplars) to raise the distillation ceiling further.
  2. **Thinking-preserving SFT + On-Policy DPO** using synthetic editorial `<thinking>` traces paired with real human gold posts, combining direct human-prose supervision with Inkling's reasoning mode.
  3. **Human-in-the-loop preference flywheel** using votes collected from the live demo's Blind A/B Arena mode (`outputs/demo_votes.jsonl`) to run iterative on-policy DPO.

---

## Running the Project & Live Demo

```bash
# 1. Environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python tinker tinker-cookbook tml-renderers openai anthropic fastapi uvicorn python-dotenv httpx beautifulsoup4 html2text trafilatura pymupdf pypdf

# 2. Launch the Live Side-by-Side & Blind A/B Demo
.venv/bin/uvicorn demo.app:app --host 127.0.0.1 --port 8000

# 3. Reproduce training & evals
.venv/bin/python scripts/build_dataset.py
.venv/bin/python scripts/train_opd.py --run-name opd_v1 --steps 25 --effort 0.25
.venv/bin/python scripts/run_eval.py --name opd_hybrid_v2 --model-type tinker \
  --model-id "tinker://35ceea55-b881-57a4-ad71-c5741c110b94:train:0/sampler_weights/opd_hybrid_v2_step20" \
  --split test --effort 0.25 --compare-to base_inkling_2_mini
```
