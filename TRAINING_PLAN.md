# Post-Training & Evaluation Plan — Technical Blog Post Writer (`Inkling-2-Mini`)

> **Goal:** Post-train `thinkingmachines/Inkling-2-Mini:peft:65536:free` on Tinker to write publication-grade engineering & ML research blog posts from messy engineer briefs, demonstrably beating **Vanilla Base**, **Prompt-Engineered Base**, and competing cleanly with **Frontier models** — within a **~5-hour** budget.

---

## 0. Current Repo Snapshot (Before Next Run)

| Asset | Current State | Notes |
|---|---|---|
| Dataset splits | `38 train` / `6 val` / `15 test` (+ `6 paper_briefs`) | Heavy Anthropic share (`11/15` test); several Anthropic posts are policy/product pages rather than engineering deep-dives. Expand with data-cleaning agent before final runs. |
| Baseline evals (`outputs/evals/test/`) | `base_inkling_2_mini`, `prompted_inkling_2_mini`, `frontier_claude_sonnet_5_5`, `human_gold` | Already run on `n=15` test split. |
| Stage-1 prototype | `sft_v1` (`outputs/checkpoints/sft_v1_manifest.json`) | 3 epochs (`val_nll`: `1.5749 → 1.3909`), trained at `effort=0.0`. Not yet evaluated on test/dev. |
| Keys (`.env`, gitignored) | `TINKER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | Already configured locally (never commit `.env`). |

### Key Diagnostic Findings from Existing Baselines (`n=15`)
- **Prompted Base is a real bar:** `prompted_inkling_2_mini` beats `base_inkling_2_mini` **86.7% raw / 88.5% LC win rate** (`13-2-0`, `pos_consistency=1.0`). Post-training must beat *Prompted Base*, not just Vanilla Base.
- **Layer 2 (`rubric_pass_rate` & `editorial_score_5pt`) is saturated & inverted:** Base already hits `93.3%` rubric pass rate (`3.88/5`), and Prompted Base scores `4.187/5` — higher than both `human_gold` (`3.907/5`) and `frontier_claude_sonnet_5_5` (`3.96/5`). Do **not** hillclimb on the current Layer 2 score without recalibrating it.
- **Calibration gap on `human_gold` vs. `base`:** Human Gold beats Base `10-4-1` (`70%`), with the 4 losses occurring mostly on institutional policy/product announcements (e.g. `deprecation-updates-opus-3`, `measuring-pace-of-ai-development`). Cleaning out non-technical announcements should push calibration ≥85%.
- **`python_valid_rate` is `null` across all 15 test items:** Test set currently lacks code-bearing systems/engineering briefs.
- **`effort` mismatch to watch:** `train_sft.py` defaults to `--effort 0.0`, while `run_eval.py` defaults to `--effort 0.25`. Always log and match `effort` explicitly when evaluating checkpoints.

---

## 1. Hillclimbing Benchmark & Eval Architecture

To hillclimb reliably without overfitting to noise or gaming a single LLM judge, split evaluation into **three datasets** and **four metric layers**:

### Splits (Coordinate with Data-Cleaning Agent)
1. **`dev` (Hillclimbing Split — target `25–30` briefs):** Used for every checkpoint comparison, hyperparameter sweep, and DPO ablation. Balanced across engineering blogs (systems, ML research, postmortems, code-heavy deep dives).
2. **`test` (Locked Held-Out Split — target `20–30` briefs):** Untouched until final model selection and deliverable reporting. Filter out policy/product announcements so `Human Gold` beats `Base` ≥85% in judge calibration.
3. **`ood_stress` (Un-Reverse-Engineered OOD Split — `10–15` briefs):** Briefs that were *never* reverse-engineered from human blog posts (e.g., `paper_briefs.jsonl`, raw GitHub PR/incident notes, plus a small engineering subset from **WritingBench**). Directly tests real live-demo generalization.

### Metric Hierarchy (What We Optimize vs. Guardrails)
- **Primary Hillclimbing Objective (North Star):**
  1. Blind, position-swapped (`AB + BA`) **Length-Controlled Win Rate vs. `prompted_inkling_2_mini`** (target: `> 60–65%`).
  2. Blind, position-swapped **Length-Controlled Win Rate vs. Frontier** (`claude-sonnet-5-5` / `gpt-4.1`, target: `≥ 50%` or clear closing of gap).
- **Hard Guardrails (Must Not Regress):**
  - **Factuality & Grounding:** `brief_metric_recall ≥ 0.90`, `novel_metric_count ≈ 0`, plus a dedicated **claim-level faithfulness check** (verify concrete numbers/benchmarks/API names in the draft against the brief).
  - **Anti-Slop & Voice:** `slop_per_1k ≤ 1.2` (Human Gold level), `bold_colon_bullets ≤ 0.5`, `has_generic_conclusion ≈ 0`.
  - **Anti-Collapse & Diversity:** `corpus_distinct_3 ≥ 0.92`, `repeated_opening_trigrams ≤ 1`, `sentence_len_burstiness` in human band (`~0.50–0.65`).
  - **Length Control:** `in_length_band_rate` (`0.70–1.35×` target) `≥ 0.85`.
  - **Code Validity:** `python_valid_rate ≥ 0.95` on code-bearing briefs.
- **Anti-Gaming & Human Verification:**
  - Never use the same judge prompt/model to both *filter DPO pairs* and *report final test win rates*.
  - On final `test`, run a **2-judge panel** (`gpt-5.4` + `claude-sonnet-5-5`) plus a **15-pair blind human spot-check** to report judge–human agreement.

---

## 2. Training Pipeline (~5-Hour Time Budget)

### Phase 1 — Data Lock, Eval Recalibration & Baselines (~45 min)
1. **Sync with data-cleaning agent:**
   - Target `≥ 120–250` clean, technical human blog posts (remove policy/product announcements; include code-bearing engineering posts).
   - Verify **brief-to-post fact alignment** so `human_gold` doesn't contain ungrounded numbers missing from `brief.raw_notes` (prevents SFT from learning to hallucinate).
   - Freeze `train.jsonl`, `dev.jsonl` (hillclimbing), `test.jsonl` (locked), and `ood_stress.jsonl`.
2. **Recalibrate eval harness (`src/eval_harness.py`, `src/metrics.py`):**
   - Tighten Layer 2 rubric (harder binary checks + anchored scoring) or make pairwise LC win rate vs. `prompted_inkling_2_mini` the primary hillclimbing score.
   - Verify **Judge Calibration** on `dev`: `human_gold` must beat `base_inkling_2_mini` ≥85% with `position_consistency ≥ 0.85`.
3. **Run baselines on `dev` (and lock baseline preds on `test`):**
   - `base_inkling_2_mini` (`BASE_SYSTEM_PROMPT`)
   - `prompted_inkling_2_mini` (`PROMPT_ENGINEERED_SYSTEM_PROMPT`)
   - `frontier_claude_sonnet_5_5` (and optionally `gpt-4.1`)
   - `human_gold`

### Phase 2 — Stage 1: Light Grounded LoRA SFT (~45–60 min)
- **Script:** `scripts/train_sft.py`
- **Format:** `(BASE_SYSTEM_PROMPT + formatted brief with genre/audience/target_words/raw_notes) → real human blog post` with loss strictly masked to `TrainOnWhat.LAST_ASSISTANT_MESSAGE`.
- **Tinker Config:**
  - Base: `thinkingmachines/Inkling-2-Mini:peft:65536:free`
  - LoRA: `rank=32`, `train_mlp=True`, `train_attn=True`, `train_unembed=True`
  - Schedule: `1–2` epochs (or `3` if dataset `< 100`), cosine LR decay (`peak ~5e-5 to 8e-5`), save sampler weights + training state every **half-epoch** (or epoch).
  - Keep `effort` consistent between training and eval (verify `effort=0.0` vs. `effort=0.25` early!).
- **Checkpoint Selection on `dev`:**
  - Do **not** select on `val_nll` alone. Evaluate candidate checkpoints (e.g., `ep0.5`, `ep1.0`, `ep1.5`, `ep2.0`) on `dev` for:
    - Pairwise LC win rate vs. `prompted_inkling_2_mini`
    - `slop_per_1k`, `corpus_distinct_3`, `brief_metric_recall`, `in_length_band_rate`
    - Manual eyeball of 5–8 generated posts to check for memorization, repetition, or voice flattening.
- **Error Analysis:** Inspect the top failure modes of the winning SFT checkpoint on `dev` (e.g., lingering clichés, weak hooks, drifted length, hallucinated metrics, listicle formatting) — these directly inform Stage 2 DPO pair selection.

### Phase 3 — Stage 2: On-Policy Length-Matched DPO (+ RPO Anchor) (~60–75 min)
- **Pair Generation (`scripts/build_dpo_pairs.py`):**
  - Sample `3–4` on-policy drafts per training brief from the winning Stage-1 SFT checkpoint (`temperature=0.8–0.85`, matching `effort`), plus `1` draft from `base_inkling_2_mini` as an explicit AI-slop hard negative.
  - Build `~200–350` preference pairs with strict length matching (tighten ratio band to **`0.75–1.30×`** to prevent length drift):
    1. **On-policy `best SFT vs. worst SFT`** (pure on-policy, zero distribution shift — highest priority when quality gap is clear).
    2. **`Human Gold` (or surgical fix of SFT draft when length differs >20%) vs. `worst SFT`**.
    3. **`Human Gold` vs. `Base slop`** (cap at **≤20–25%** of pairs so DPO focuses on SFT's actual mistakes rather than already-fixed Base errors).
  - **Ranking signal for picking `worst` vs. `best` draft:** Combine deterministic score (`auto_score`: brief recall, zero novel metrics, low slop, burstiness, AST validity, length adherence) with a lightweight editorial filter — **using a different model/prompt than the final test judge** to avoid judge hacking.
- **Training (`scripts/train_dpo.py`):**
  - Initialize from winning Stage-1 SFT `state_path`; freeze Stage-1 SFT as reference policy.
  - Start conservative: `1 epoch`, `beta=0.1`, `lr=1e-5 to 1.5e-5`, RPO chosen-NLL anchor `nll_alpha=0.05` (prevents likelihood displacement on long-form prose).
  - Save mid-epoch (`ep0.5`) and end-of-epoch (`ep1.0`) checkpoints; log `dpo_loss`, `accuracy`, `margin`, and `nll_loss` per step.
- **Eval on `dev`:**
  - Compare `SFT → SFT+DPO (ep0.5, ep1.0)` against `prompted_inkling_2_mini` and `frontier`.
  - Check guardrails immediately: if fluency drops or repetition rises, lower `lr` (`5e-6`), bump `beta` (`0.2`), or raise `nll_alpha` (`0.1`).

### Phase 4 — Targeted Hillclimbing Iteration (~45–60 min)
Use `dev` error analysis to run **one focused iteration** where the gain is largest (pick only what the data justifies):
- *If SFT voice is weak or underfit:* Tune SFT epoch/LR or add higher-craft data (clean out dry/memo posts).
- *If DPO shows length drift or style degradation:* Tighten pair length window (`0.80–1.25×`), increase pure on-policy/surgical-edit pairs, or tune `beta` / `nll_alpha`.
- *If hallucinated numbers persist:* Add targeted grounding negative pairs (brief-faithful chosen vs. hallucinated-number rejected).
- *If DPO beats Prompted Base cleanly and time remains:* Run a second on-policy DPO round (iterative DPO) sampling from `dpo_v1`.

### Phase 5 — Final Locked Evaluation, Live Demo & Writeup (~60 min)
1. **Final Locked Eval (`test` + `ood_stress`):**
   - Run the winning model once on locked `test` and `ood_stress`:
     - `Base → Prompted Base → Stage-1 SFT → Stage-2 SFT+DPO → Frontier`
   - Run 2-judge panel (`gpt-5.4` + `claude-sonnet-5-5`) + **15-pair blind human spot-check** (verify judge–human agreement).
2. **Live Side-by-Side Demo (`demo/app.py`, `demo/index.html`):**
   - Wire the winning Tinker `sampler_path` side-by-side against Vanilla Base (and optional Prompted Base toggle) with preset briefs (including OOD paper/PR briefs) + live deterministic metrics readout.
3. **Short Design Writeup:**
   - Explain choices (light SFT + on-policy length-matched RPO/DPO), eval design & calibration, tradeoffs/failures seen, and concrete next steps.

---

## 3. Command Checklist (Do Not Run Until Data & Eval Are Locked)

```bash
# 1. Stage-1 SFT
python scripts/train_sft.py --run-name sft_v2 --rank 32 --epochs 2 --lr 6e-5 --effort 0.0

# 2. Evaluate Stage-1 checkpoints on dev (match effort!)
python scripts/run_eval.py \
  --name sft_v2_ep1 --model-type tinker --model-id "tinker://..." \
  --split val --effort 0.0 --compare-to prompted_inkling_2_mini --compare-to base_inkling_2_mini

# 3. Build on-policy length-matched DPO pairs
python scripts/build_dpo_pairs.py \
  --sft-sampler-path "tinker://..." --sft-samples 3 --effort 0.0 \
  --out data/processed/dpo_pairs_v2.jsonl

# 4. Stage-2 DPO (+ RPO anchor)
python scripts/train_dpo.py \
  --run-name dpo_v1 --sft-state-path "tinker://..." \
  --pairs-path data/processed/dpo_pairs_v2.jsonl \
  --epochs 1 --lr 1.2e-5 --beta 0.1 --nll-alpha 0.05 --effort 0.0

# 5. Final locked test eval
python scripts/run_eval.py \
  --name dpo_v1 --model-type tinker --model-id "tinker://..." \
  --split test --effort 0.0 \
  --compare-to base_inkling_2_mini --compare-to prompted_inkling_2_mini --compare-to frontier_claude_sonnet_5_5
```
