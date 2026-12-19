"""Generate clean Markdown comparison tables from outputs/evals/test/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "outputs" / "evals" / "test"

MODEL_ORDER = [
    "base_inkling_2_mini",
    "prompted_inkling_2_mini",
    "prompted_v2_inkling_2_mini",
    "sft_v1",
    "opd_v1_step12",
    "opd_v1",
    "opd_v1_prompted",
    "dpo_v1",
    "frontier_claude_sonnet_5_5",
    "human_gold",
]


def load_eval(name: str) -> dict | None:
    p = EVAL_DIR / f"{name}_eval.json"
    return json.loads(p.read_text())["summary"] if p.exists() else None


def load_pw(cand: str, ref: str) -> dict | None:
    p = EVAL_DIR / f"pairwise_{cand}_vs_{ref}.json"
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, digits=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def main() -> None:
    print("### Held-Out Test Set Summary (n=15, Independent `gpt-5.4` Judge)\n")
    print(
        "| Model | Avg Words | AI-Slop/1k ↓ | Bold-Bullets ↓ | Metric Recall ↑ | "
        "Editorial (1–5) ↑ | Voice (1–5) ↑ | Depth (1–5) ↑ | vs. Base WR (LC-WR) ↑ |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for name in MODEL_ORDER:
        s = load_eval(name)
        if not s:
            continue
        pw = load_pw(name, "base_inkling_2_mini")
        if pw:
            pw_str = f"{pw['raw_win_rate']*100:.1f}% ({pw['length_controlled_win_rate']*100:.1f}%)"
        elif name == "human_gold":
            inv = load_pw("base_inkling_2_mini", "human_gold")
            if inv:
                pw_str = f"{(1 - inv['raw_win_rate'])*100:.1f}% ({(1 - inv['length_controlled_win_rate'])*100:.1f}%)"
            else:
                pw_str = "—"
        else:
            pw_str = "—"

        print(
            f"| `{name}` | {fmt(s.get('avg_words'), 0)} | {fmt(s.get('avg_slop_per_1k'), 2)} | "
            f"{fmt(s.get('avg_bold_colon_bullets'), 2)} | {fmt(s.get('avg_metric_recall'), 2)} | "
            f"{fmt(s.get('editorial_score_5pt'), 2)} | {fmt(s.get('dim_voice_authenticity'), 2)} | "
            f"{fmt(s.get('dim_technical_depth'), 2)} | {pw_str} |"
        )

    print("\n### All Pairwise Comparisons\n")
    print("| Candidate | Reference | W-L-T | Raw WR | Length-Controlled WR | Pos Consistency |")
    print("|---|---|---|---:|---:|---:|")
    for p in sorted(EVAL_DIR.glob("pairwise_*.json")):
        d = json.loads(p.read_text())
        print(
            f"| `{d['cand_name']}` | `{d['ref_name']}` | {d['wins']}-{d['losses']}-{d['ties']} | "
            f"{d['raw_win_rate']*100:.1f}% | {fmt(d['length_controlled_win_rate']*100 if d['length_controlled_win_rate'] is not None else None, 1)}% | "
            f"{d['position_consistency']*100:.1f}% |"
        )


if __name__ == "__main__":
    main()
