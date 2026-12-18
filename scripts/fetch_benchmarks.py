"""Fetch and freeze English-only subsets of:
1. WritingBench (Academic & Engineering domain, up to n=100 EN, seed=42)
2. Arena-Hard-Auto v0.1 (n=100, seed=42, plus gpt-4-0314 reference answers if available)
3. LongBench-Write (all n=60 English prompts)

Saves frozen JSONL files into data/benchmarks/.
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "benchmarks"
SEED = 42

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def is_english(text: str) -> bool:
    if not text or not text.strip():
        return False
    cjk_count = len(CJK_RE.findall(text))
    return (cjk_count / max(len(text), 1)) < 0.05


def download_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "tinker-posttrain-eval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8")


def try_download_jsonl(urls: list[str]) -> list[dict[str, Any]]:
    last_err: Exception | None = None
    for url in urls:
        try:
            raw = download_text(url)
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if rows:
                print(f"  Loaded {len(rows)} rows from {url}")
                return rows
        except Exception as e:
            last_err = e
            print(f"  [skip] {url}: {e}")
    raise RuntimeError(f"Failed all URLs ({last_err})")


def fetch_writingbench() -> Path:
    print("\n=== 1. WritingBench (Academic & Engineering, English) ===")
    urls = [
        "https://raw.githubusercontent.com/X-PLUG/WritingBench/main/benchmark_query/benchmark_all.jsonl",
        "https://raw.githubusercontent.com/X-PLUG/WritingBench/master/benchmark_query/benchmark_all.jsonl",
    ]
    rows = try_download_jsonl(urls)
    print(f"  Sample keys: {list(rows[0].keys())}")

    # Inspect domain values
    domains = {}
    for r in rows:
        d = str(r.get("domain1", r.get("domain", r.get("primary_domain", ""))))
        domains[d] = domains.get(d, 0) + 1
    print(f"  All domains: {domains}")

    acad_all = []
    acad_en = []
    for i, r in enumerate(rows):
        d1 = str(r.get("domain1", r.get("domain", r.get("primary_domain", "")))).lower()
        q = str(r.get("query", r.get("prompt", "")))
        if "academic" in d1 or "engineering" in d1 or "学术" in d1 or "工程" in d1:
            acad_all.append((i, r))
            if is_english(q):
                acad_en.append((i, r))

    print(f"  Academic & Engineering total={len(acad_all)}, English={len(acad_en)}")
    rng = random.Random(SEED)
    selected = list(acad_en)
    rng.shuffle(selected)
    selected = selected[:100]

    out_rows = []
    for idx, (orig_i, r) in enumerate(selected):
        out_rows.append(
            {
                "id": f"wb_{r.get('index', orig_i)}",
                "benchmark": "writingbench_acad_eng",
                "domain1": r.get("domain1", r.get("domain", "")),
                "domain2": r.get("domain2", r.get("subdomain", "")),
                "prompt": r.get("query", r.get("prompt", "")),
                "checklist": r.get("checklist", r.get("criteria", [])),
            }
        )

    out_path = OUT_DIR / "writingbench_acad_eng_en.jsonl"
    with open(out_path, "w") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Saved {len(out_rows)} items -> {out_path}")
    return out_path


def fetch_arena_hard() -> Path:
    print("\n=== 2. Arena-Hard-Auto v0.1 (n=100, seed=42) ===")
    urls = [
        "https://raw.githubusercontent.com/lmarena/arena-hard-auto/main/data/arena-hard-v0.1/question.jsonl",
        "https://raw.githubusercontent.com/lm-sys/arena-hard-auto/main/data/arena-hard-v0.1/question.jsonl",
        "https://huggingface.co/datasets/lmarena-ai/arena-hard-auto/resolve/main/data/arena-hard-v0.1/question.jsonl",
    ]
    rows = try_download_jsonl(urls)
    print(f"  Sample keys: {list(rows[0].keys())}")

    en_rows = []
    for r in rows:
        turns = r.get("turns", [])
        if turns and isinstance(turns[0], dict):
            prompt = turns[0].get("content", "")
        elif turns and isinstance(turns[0], str):
            prompt = turns[0]
        else:
            prompt = r.get("prompt", "")
        if is_english(prompt):
            en_rows.append((r, prompt))

    print(f"  Arena-Hard total={len(rows)}, English={len(en_rows)}")
    rng = random.Random(SEED)
    rng.shuffle(en_rows)
    selected = en_rows[:100]

    out_rows = []
    for r, prompt in selected:
        out_rows.append(
            {
                "id": f"ah_{r.get('question_id', r.get('uid', ''))}",
                "question_id": r.get("question_id", r.get("uid", "")),
                "benchmark": "arena_hard_auto",
                "category": r.get("category", ""),
                "cluster": r.get("cluster", ""),
                "prompt": prompt,
            }
        )

    out_path = OUT_DIR / "arena_hard_100.jsonl"
    with open(out_path, "w") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Saved {len(out_rows)} items -> {out_path}")
    return out_path


def fetch_longbench_write() -> Path:
    print("\n=== 3. LongBench-Write (English n=60) ===")
    urls = [
        "https://raw.githubusercontent.com/THUDM/LongWriter/main/evaluation/longbench_write.jsonl",
        "https://raw.githubusercontent.com/THUDM/LongWriter/master/evaluation/longbench_write.jsonl",
    ]
    rows = try_download_jsonl(urls)
    print(f"  Sample keys: {list(rows[0].keys())}")

    en_rows = []
    for i, r in enumerate(rows):
        prompt = str(r.get("prompt", ""))
        lang = str(r.get("lang", "")).lower()
        if lang == "en" or (not lang and is_english(prompt)):
            en_rows.append((i, r))

    print(f"  LongBench-Write total={len(rows)}, English={len(en_rows)}")

    out_rows = []
    for orig_i, r in en_rows:
        out_rows.append(
            {
                "id": f"lbw_{orig_i}",
                "benchmark": "longbench_write_en",
                "prompt": r.get("prompt", ""),
                "length": r.get("length"),
                "type": r.get("type", ""),
                "lang": r.get("lang", "en"),
            }
        )

    out_path = OUT_DIR / "longbench_write_en.jsonl"
    with open(out_path, "w") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Saved {len(out_rows)} items -> {out_path}")
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fetch_writingbench()
    fetch_arena_hard()
    fetch_longbench_write()
    print("\nAll 3 external benchmarks fetched and frozen successfully.")


if __name__ == "__main__":
    main()
