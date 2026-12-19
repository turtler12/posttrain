# 75-Minute Sprint Plan: Privileged-Info GRPO + Co-Evolving Anti-Slop Loop for Research Abstracts

**Window:** `3:15 PM – 4:30 PM` (75 minutes, hard stop at 4:30 PM)  
**Target Section:** Research Paper Abstracts (~150–240 words, single dense paragraph)  
**Base Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free`  
**Live Dashboard:** `http://127.0.0.1:8000/grpo` (auto-polls `/api/grpo-metrics` every 5s)

---

## 1. Why Abstract + Key Anti-Gaming Upgrades
* **5–8× faster RL throughput:** ~180–260 output tokens lets us run hundreds of on-policy GRPO rollouts inside a 30-minute RL budget.
* **Privileged-info verifier:** Policy sees only messy notes / fact sheet / rough draft; verifier sees the real published abstract, extracted atomic quantitative facts, and a cached frontier abstract (`claude-sonnet-5-5` with our strongest abstract prompt).
* **5 critical anti-gaming patches baked in from the start:**
  1. **Multiplicative faithfulness gate (`R_faith`):** `R_total = faith_gate * (0.55 * R_h2h + 0.25 * R_disc_clipped + 0.20 * R_density) - hall_pen` so fabricating a punchy fake number zeros out the win bonus.
  2. **Clipped, format-normalized `R_disc`:** Normalize LaTeX/whitespace/Unicode before training an embedding + n-gram real-vs-LLM classifier, and clip `R_disc = min(p_real, 0.78)` so GRPO escapes LLM-ese without drifting into adversarial classifier-bait.
  3. **Pre-flight judge calibration:** Verify `R_h2h` prefers Real Published Abstract > Frontier Best-Prompt on held-out dev papers before starting GRPO.
  4. **Fast listwise/randomized judging:** Randomize A/B position per rollout (unbiased in expectation, 2× throughput) using a fast train-only judge (`gpt-4.1-mini`), strictly separated from the unseen `gpt-5.4` eval judge.
  5. **Light warm-start SFT + effort check:** Verify `effort=0.0` vs `0.15` on dev abstracts, then run a very light SFT warm-start (1 epoch on 90 train pairs) to land in human-abstract territory without collapsing rollout entropy.

---

## 2. Dataset & Strictly Temporal Holdout (`data/abstracts/`)
* **Source:** arXiv ML/AI papers (`cs.LG`, `cs.CL`, `cs.AI`) with clean HTML bodies (`arxiv.org/html/<id>`), stripping Abstract, Introduction, and Conclusion so the input synthesis draws strictly from **Methods + Experiments + Results + Tables**.
* **Splits (sized for 75-min turnaround):**
  * **Train (`n=150`):** 2024–2025 arXiv papers.
  * **Dev (`n=30`):** 2025 papers for pre-flight calibration, `effort` check, `R_disc_v1 → R_disc_v2` co-evolution, and hard-prompt mining.
  * **Temporal Test (`n=50`):** Brand-new **Nov–Dec 2026** papers (post-cutoff for both base and frontier models — zero memorization).
* **3-Mix Input Synthesis:** ~50% messy researcher bullet notes + raw numbers, ~30% structured technical fact sheet + tables, ~20% rough draft abstract + facts (rewrite mode).
* **Precomputed Caches:**
  * 1 cached abstract per prompt from **`claude-sonnet-5-5`** using our strongest anti-slop abstract system prompt.
  * Extracted atomic quantitative facts/claims per paper for fast `R_faith` & key-result recall.

---

## 3. Schedule (3:15 PM → 4:30 PM)

| Window | Phase | Concrete Deliverable |
|---|---|---|
| **3:15 – 3:25** | Setup + `/grpo` Page + Fetch | Write plan, add live `/grpo` page to web app, fetch 230+ arXiv HTML papers (150 train / 30 dev / 50 Nov–Dec 2026 test). |
| **3:25 – 3:38** | Briefs + Facts + Frontier Cache | Parallel async extraction of 3-mix inputs, atomic facts, and cached `claude-sonnet-5-5` (best prompt) abstracts. |
| **3:38 – 3:46** | Pre-Flight + `R_disc_v1` + Warm SFT | Train `R_disc_v1` (embedding + n-gram classifier), calibrate `R_h2h` on Real vs. Frontier, test `effort=0.0` vs `0.15`, run light SFT warm-start. |
| **3:46 – 4:02** | **GRPO Run 1 (`grpo_r1`)** | 16–18 online GRPO steps (`G=6`, `batch=4`, 24 rollouts/step) with `R_h2h + R_disc_v1 + R_faith + R_density`. Live on `/grpo`. |
| **4:02 – 4:06** | **Co-Evolve `R_disc_v2` + Hard Mining** | Add Run 1 rollouts as negatives to train `R_disc_v2`; upweight prompts where Run 1 lost to Frontier or dropped facts. |
| **4:06 – 4:19** | **GRPO Run 2 (`grpo_r2`)** | 12–14 hardened GRPO steps from Run 1 with `R_disc_v2`, hard-mined prompts, and 70% Frontier / 30% Run 1 opponent mix. Live on `/grpo`. |
| **4:19 – 4:30** | **Temporal Held-Out Eval (`n=50`)** | Blind AB/BA `gpt-5.4` judge (unseen during training!) for **Yours vs. Frontier (+ best prompt)**, **Real-Author Parity vs. Published Abstract**, unseen held-out LLM detector, hallucination rate, and key-result recall. Update `/grpo` & commit. |

---

## 4. Evaluation Metrics (Strictly Held-Out Nov–Dec 2026 Papers, `n=50`)
1. **Blind Head-to-Head Win Rate vs. Frontier (`claude-sonnet-5-5` + best prompt):** Position-swapped AB/BA using unseen `gpt-5.4` judge + dimension breakdown (Information Density, Technical Precision, Clarity/Flow, Authentic Author Voice).
2. **Real-Author Parity:** Blind Win/Tie rate vs. actual published arXiv abstract (compare your gap vs. Frontier's gap).
3. **Unseen Held-Out LLM-ness Detector:** Separate classifier trained on held-out dev split (never seen during RL) to verify genuine LLM-slop reduction rather than Goodharting `R_disc`.
4. **Faithfulness & Key-Result Recall:** Unsupported claim / hallucinated number rate (target `≤` Frontier) + `%` of atomic results captured.
