"""Privileged-Information Verifier & Co-Evolving Style Discriminator for Research Abstracts.

Components:
1. Format-normalized Real-vs-LLM Style Discriminator (R_disc_v1 -> R_disc_v2), clipped at 0.78
   to avoid adversarial classifier-bait collapse.
2. Fast Deterministic Faithfulness, Format & Information Density Gate (R_faith + R_density).
3. Privileged-Info Reference-Calibrated Pairwise Judge (R_h2h) with randomized A/B ordering.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import openai
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.metrics import compute_slop_metrics, compute_style_metrics

NUM_METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*(?:%|x|×|ms|s|GB|MB|B|M|K|k|m|dB|pp|pts|points|tokens?|layers?|bits?|-bit))\b",
    re.IGNORECASE,
)
PLAIN_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

POLICY_ABSTRACT_SYSTEM = (
    "You are an expert ML researcher writing a crisp, information-dense, single-paragraph "
    "research paper abstract (150-220 words). Output ONLY the abstract paragraph with no "
    "title, header, markdown bullets, or commentary."
)

H2H_TRAIN_JUDGE_SYSTEM = """You are a NeurIPS/ICLR Area Chair judging two anonymous candidate abstracts (Draft A and Draft B) written from the same paper notes.
You are given PRIVILEGED REFERENCE information: the actual published abstract and verified atomic facts from the paper.

Treat the PRIVILEGED REFERENCE (Real Published Abstract) as the GOLD STANDARD for voice, conciseness, framing, and what matters most.
Choose the candidate closer to top-venue human author craft:
1. Authentic human academic voice & density: Prefer crisp, understated, tightly compressed human researcher prose that gets straight to the point like the Reference Abstract. Heavily penalize LLM-ese ("In recent years...", "novel framework", "seamlessly", "crucially", "not only X but also Y", throat-clearing, or robotic list-like recaps).
2. Technical sharpness & exact numbers: Prefer exact quantitative results and concrete mechanisms over vague qualitative hype.
3. Faithfulness & claim calibration: Mark faithful=0 if a draft invents an unsupported number/benchmark or significantly overclaims beyond the verified facts.
4. Do NOT penalize a draft for being concise (150-200 words) like the real abstract rather than exhaustively stuffing every single bullet from the notes.

Return ONLY valid JSON:
{
  "winner": "A" | "B" | "TIE",
  "a_faithful": 1 or 0,
  "b_faithful": 1 or 0,
  "reason": "1 concise sentence"
}"""


def normalize_for_disc(text: str) -> str:
    """Strip formatting/LaTeX artifacts so R_disc learns prose style, not LaTeX/Unicode tells."""
    s = text.strip()
    s = re.sub(r"\$\$?[^$]{1,80}\$\$?", " MATH ", s)
    s = re.sub(r"\\[a-zA-Z]+\{([^}]{0,40})\}", r" \1 ", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    s = s.replace("—", " - ").replace("–", "-")
    s = re.sub(r"\b\d+(?:\.\d+)?%?\b", " NUM ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _style_features(texts: list[str]) -> csr_matrix:
    rows = []
    for t in texts:
        sl = compute_slop_metrics(t)
        st = compute_style_metrics(t)
        wc = max(st["word_count"], 1)
        rows.append(
            [
                sl["slop_per_1k"] / 10.0,
                sl["em_dashes_per_1k"] / 10.0,
                sl["bold_colon_bullets"] / 5.0,
                st["sentence_len_burstiness"],
                st["mean_sentence_len"] / 30.0,
                st["distinct_2"],
                min(wc / 250.0, 2.0),
                1.0 if "\n\n" in t.strip() else 0.0,
            ]
        )
    return csr_matrix(np.asarray(rows, dtype=np.float32))


class StyleDiscriminator:
    """Fast, format-normalized Real-vs-LLM style classifier (trains in <1s, scores in <5ms)."""

    def __init__(self) -> None:
        self.word_vec = TfidfVectorizer(ngram_range=(1, 3), max_features=6000, sublinear_tf=True, min_df=2)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=6000, sublinear_tf=True, min_df=3)
        self.clf = LogisticRegression(C=1.5, max_iter=500, class_weight="balanced")

    def _featurize(self, texts: list[str], fit: bool = False):
        norm = [normalize_for_disc(t) for t in texts]
        xw = self.word_vec.fit_transform(norm) if fit else self.word_vec.transform(norm)
        xc = self.char_vec.fit_transform(norm) if fit else self.char_vec.transform(norm)
        xs = _style_features(texts)
        return hstack([xw, xc, xs], format="csr")

    def fit(self, real_texts: list[str], llm_texts: list[str]) -> None:
        texts = real_texts + llm_texts
        y = np.array([1] * len(real_texts) + [0] * len(llm_texts), dtype=np.int32)
        X = self._featurize(texts, fit=True)
        self.clf.fit(X, y)

    def predict_real_prob(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        X = self._featurize(texts, fit=False)
        probs = self.clf.predict_proba(X)[:, 1]
        return [float(p) for p in probs]

    def evaluate_auroc(self, real_texts: list[str], llm_texts: list[str]) -> float:
        y = [1] * len(real_texts) + [0] * len(llm_texts)
        p = self.predict_real_prob(real_texts + llm_texts)
        return float(roc_auc_score(y, p))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "StyleDiscriminator":
        return joblib.load(path)


def _extract_num_set(s: str) -> set[str]:
    return set(PLAIN_NUM_RE.findall(s))


def check_deterministic_abstract(
    abstract: str,
    input_text: str,
    atomic_facts: list[str],
) -> dict[str, Any]:
    """Fast deterministic faithfulness, format, and atomic fact density checks."""
    text = abstract.strip()
    words = text.split()
    wc = len(words)

    # Format check: single dense paragraph, no headers/bullets, 115-265 words
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    has_markdown_junk = bool(re.search(r"(?m)^(?:#{1,6}\s|[-*•]\s|\*\*Abstract)", text))
    in_len_band = 120 <= wc <= 260
    format_ok = (len(paras) <= 2) and (not has_markdown_junk) and in_len_band

    # Numeric faithfulness check: only flag concrete multi-digit metrics (e.g., 14.2%, 3.5x)
    # that cannot be matched (even after rounding) in input_text or atomic_facts.
    src_combined = input_text + "\n" + "\n".join(atomic_facts)
    src_nums_raw = _extract_num_set(src_combined)
    src_floats = []
    for x in src_nums_raw:
        try:
            src_floats.append(float(x))
        except ValueError:
            pass
    abs_metrics = NUM_METRIC_RE.findall(text)
    unsupported_metrics = []
    for m in abs_metrics:
        num = PLAIN_NUM_RE.search(m)
        if not num:
            continue
        ns = num.group(0)
        if ns in src_nums_raw or ns in {"1", "2", "3", "4", "5", "6", "8", "10", "16", "32", "64", "100"}:
            continue
        try:
            v = float(ns)
            # Allow rounding tolerance (e.g., 14.23 -> 14.2 or 14)
            if any(abs(v - sf) <= max(0.15, 0.02 * abs(sf)) for sf in src_floats):
                continue
        except ValueError:
            pass
        unsupported_metrics.append(m)

    # Atomic fact recall proxy (token overlap + number match per atomic fact)
    abs_lower = text.lower()
    abs_nums = _extract_num_set(text)
    fact_hits = 0
    for fact in atomic_facts:
        f_nums = _extract_num_set(fact)
        if f_nums:
            if any(n in abs_nums for n in f_nums):
                fact_hits += 1
        else:
            ftoks = [w for w in re.findall(r"[a-z0-9]{4,}", fact.lower()) if w not in {"with", "from", "that", "this", "which", "using", "model", "models", "paper", "method"}]
            if ftoks and sum(1 for w in set(ftoks) if w in abs_lower) / len(set(ftoks)) >= 0.45:
                fact_hits += 1
    fact_recall = fact_hits / max(len(atomic_facts), 1)

    # Length calibration penalty
    if wc < 110:
        len_pen = 0.35
    elif wc > 275:
        len_pen = min(0.45, 0.004 * (wc - 260))
    else:
        len_pen = 0.0

    slop = compute_slop_metrics(text)
    return {
        "word_count": wc,
        "format_ok": format_ok,
        "has_markdown_junk": has_markdown_junk,
        "unsupported_metrics": unsupported_metrics,
        "num_halluc_ok": len(unsupported_metrics) == 0,
        "fact_recall": round(fact_recall, 3),
        "len_pen": round(len_pen, 3),
        "slop_per_1k": slop["slop_per_1k"],
    }


async def judge_h2h_one(
    oai: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
    *,
    cand_text: str,
    opp_text: str,
    real_abstract: str,
    atomic_facts: list[str],
    judge_model: str = "gpt-4.1-mini",
    swap: bool = False,
) -> dict[str, Any]:
    draft_a, draft_b = (opp_text, cand_text) if swap else (cand_text, opp_text)
    user_msg = (
        f"PRIVILEGED REFERENCE (Real Published Abstract):\n{real_abstract}\n\n"
        f"VERIFIED ATOMIC FACTS:\n- " + "\n- ".join(atomic_facts) + "\n\n"
        f"=== DRAFT A ===\n{draft_a}\n\n"
        f"=== DRAFT B ===\n{draft_b}"
    )
    async with sem:
        for attempt in range(3):
            try:
                resp = await oai.chat.completions.create(
                    model=judge_model,
                    temperature=0.0,
                    max_completion_tokens=220,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": H2H_TRAIN_JUDGE_SYSTEM},
                        {"role": "user", "content": user_msg},
                    ],
                )
                d = json.loads(resp.choices[0].message.content or "{}")
                w = str(d.get("winner", "TIE")).upper()
                if swap:
                    score = 1.0 if w == "B" else (0.0 if w == "A" else 0.5)
                    cand_faithful = int(d.get("b_faithful", 1))
                else:
                    score = 1.0 if w == "A" else (0.0 if w == "B" else 0.5)
                    cand_faithful = int(d.get("a_faithful", 1))
                return {"h2h_score": score, "judge_faithful": cand_faithful, "reason": d.get("reason", "")}
            except Exception as e:
                if attempt == 2:
                    return {"h2h_score": 0.5, "judge_faithful": 1, "reason": f"err: {e}"}
                await asyncio.sleep(1.0 * (attempt + 1))
    return {"h2h_score": 0.5, "judge_faithful": 1, "reason": "fallback"}


def compute_gated_reward(
    *,
    h2h_score: float,
    judge_faithful: int,
    p_real: float,
    det: dict[str, Any],
    disc_cap: float = 0.80,
) -> dict[str, float]:
    """Soft-gated composite reward: penalizes true fabrications without starving GRPO gradients."""
    # Only hard-zero on explicit judge-confirmed fabrication OR >=2 unsupported metrics
    severe_halluc = (judge_faithful == 0) or (len(det.get("unsupported_metrics", [])) >= 2)
    minor_halluc = (not severe_halluc) and (len(det.get("unsupported_metrics", [])) == 1)
    faith_gate = 0.0 if severe_halluc else (0.75 if minor_halluc else 1.0)

    # Clip discriminator reward at disc_cap so GRPO escapes LLM-ese without adversarial collapse
    r_disc = min(p_real, disc_cap) / disc_cap
    r_density = det["fact_recall"]
    slop_pen = 0.03 * min(det["slop_per_1k"], 8.0)
    fmt_pen = (0.20 if det["has_markdown_junk"] else 0.0) + det["len_pen"]
    hall_pen = 0.25 if severe_halluc else 0.0

    core = 0.55 * h2h_score + 0.25 * r_disc + 0.20 * r_density
    total = faith_gate * core - hall_pen - fmt_pen - slop_pen
    return {
        "total": round(total, 4),
        "faith_gate": 1.0 if not severe_halluc else 0.0,
        "r_h2h": round(h2h_score, 4),
        "r_disc_clipped": round(r_disc, 4),
        "p_real": round(p_real, 4),
        "r_density": round(r_density, 4),
    }
