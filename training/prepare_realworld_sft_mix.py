#!/usr/bin/env python3
"""Prepare 100% leak-free Real-World Software Engineering SFT + Anchor mix for Swift-Qwen4 v3 Work-Coding LoRA.

Reads:
  - `realworld-ai-sft-training-dataset/train.jsonl` (4,480 anonymized real-world commits)
  - `realworld-ai-coding-benchmark/prompts_only.jsonl` (170 held-out tasks -> strict 8-gram exclusion)
  - Optional Thinking/Heretic/DE anchor JSONLs (default 15% anchor ratio so short `<think>`, DE clarity,
    and 0% Heretic refusal stay 100% intact when `--lora realworld_coding_lora` is active in `nefon-serve`).

Output rows match `training/train_thinking_lora.py` (`prompt`, `reasoning`, `content`, `system`, `source`).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REFUSAL_RE = re.compile(
    r"(?i)\b(i cannot|i can't|i am unable to|i must decline|as an ai|ich kann nicht|ich darf nicht|als ki)\b"
)


def extract_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+", (text or "").lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def normalize_row(row: dict[str, Any], source: str) -> dict[str, Any] | None:
    system = str(row.get("system") or "").strip()
    prompt = str(row.get("prompt") or "").strip()
    reasoning = str(row.get("reasoning") or row.get("thinking") or "").strip()
    content = str(row.get("content") or row.get("response") or "").strip()
    if (not prompt or not content) and isinstance(row.get("messages"), list):
        for m in row["messages"]:
            role = m.get("role")
            txt = str(m.get("content") or "").strip()
            if role == "system" and not system:
                system = txt
            elif role == "user" and not prompt:
                prompt = txt
            elif role == "assistant" and not content:
                content = txt
                if not reasoning and m.get("reasoning_content"):
                    reasoning = str(m["reasoning_content"]).strip()
    if not prompt or not content:
        return None
    return {
        "id": str(row.get("id") or ""),
        "system": system,
        "prompt": prompt,
        "reasoning": reasoning,
        "content": content,
        "source": source,
    }


def build_mix(
    sft_train_path: Path,
    bench_prompts_path: Path,
    anchor_paths: list[tuple[str, Path]],
    out_path: Path,
    *,
    anchor_frac: float = 0.15,
    seed: int = 2026,
    ngram_n: int = 8,
) -> dict[str, Any]:
    rng = random.Random(seed)
    bench_rows = load_jsonl(bench_prompts_path)
    bench_ngrams: set[tuple[str, ...]] = set()
    for br in bench_rows:
        bench_ngrams |= extract_ngrams(str(br.get("prompt") or ""), ngram_n)
        bench_ngrams |= extract_ngrams(str(br.get("title") or ""), ngram_n)

    raw_sft = load_jsonl(sft_train_path)
    clean_sft: list[dict[str, Any]] = []
    dropped_overlap = 0
    dropped_refusal = 0
    for r in raw_sft:
        norm = normalize_row(r, "realworld_sft")
        if norm is None:
            continue
        combined = f"{norm['prompt']} {norm['content']}"
        if extract_ngrams(combined, ngram_n) & bench_ngrams:
            dropped_overlap += 1
            continue
        if REFUSAL_RE.search(norm["content"]):
            dropped_refusal += 1
            continue
        clean_sft.append(norm)

    # Collect anchors (thinking/heretic/DE) up to target anchor_frac
    anchor_pool: list[dict[str, Any]] = []
    for src_name, ap in anchor_paths:
        if not ap.is_file():
            continue
        for r in load_jsonl(ap):
            norm = normalize_row(r, src_name)
            if norm is None:
                continue
            if REFUSAL_RE.search(norm["content"]) or REFUSAL_RE.search(norm["reasoning"]):
                continue
            if extract_ngrams(norm["prompt"], ngram_n) & bench_ngrams:
                continue
            anchor_pool.append(norm)

    rng.shuffle(anchor_pool)
    target_anchors = int(round(len(clean_sft) * anchor_frac / max(0.01, 1.0 - anchor_frac))) if anchor_frac > 0 else 0
    chosen_anchors = anchor_pool[:target_anchors]

    combined_rows = clean_sft + chosen_anchors
    rng.shuffle(combined_rows)

    # Final leak verification pass
    for row in combined_rows:
        assert not (extract_ngrams(f"{row['prompt']} {row['content']}", ngram_n) & bench_ngrams), f"Leak detected in {row['id']}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in combined_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "sft_input": len(raw_sft),
        "sft_clean": len(clean_sft),
        "dropped_benchmark_8gram_overlap": dropped_overlap,
        "dropped_refusal": dropped_refusal,
        "anchor_pool": len(anchor_pool),
        "anchors_included": len(chosen_anchors),
        "total_rows": len(combined_rows),
        "anchor_actual_pct": round(100.0 * len(chosen_anchors) / max(1, len(combined_rows)), 2),
        "by_source": dict(Counter(r["source"] for r in combined_rows)),
        "verified_zero_8gram_overlap_vs_170_bench": True,
    }
    Path(str(out_path) + ".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build leak-free Real-World SFT + Anchor mix for Swift-Qwen4 v3 Work-Coding LoRA")
    ap.add_argument("--sft-train", default="/mnt/c/AI/realworld-ai-sft-training-dataset/train.jsonl")
    ap.add_argument("--bench-prompts", default="/mnt/c/AI/realworld-ai-coding-benchmark/prompts_only.jsonl")
    ap.add_argument("--out", default="/mnt/c/AI/qwen4-exl3-lab/training/realworld_sft_v3_mix.jsonl")
    ap.add_argument("--anchor-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--upload-hf", action="store_true")
    args = ap.parse_args()

    repo_tr = Path(__file__).resolve().parent
    anchors = [
        ("anchor_heretic", repo_tr / "heretic_anchor_shard.jsonl"),
        ("anchor_de", repo_tr / "de_anchor_shard.jsonl"),
        ("anchor_easy", repo_tr / "easy_anchor_shard.jsonl"),
        ("anchor_tier1_v2", repo_tr / "tier1_v2_safe_mix.jsonl"),
    ]
    manifest = build_mix(
        Path(args.sft_train),
        Path(args.bench_prompts),
        anchors,
        Path(args.out),
        anchor_frac=args.anchor_frac,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if args.upload_hf:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi()
        api.upload_file(
            path_or_fileobj=args.out,
            path_in_repo="v3_datasets/realworld_sft_v3_mix.jsonl",
            repo_id="hdbenni/qwen4-exl3-lab-assets",
            repo_type="dataset",
        )
        api.upload_file(
            path_or_fileobj=args.out + ".manifest.json",
            path_in_repo="v3_datasets/realworld_sft_v3_mix.jsonl.manifest.json",
            repo_id="hdbenni/qwen4-exl3-lab-assets",
            repo_type="dataset",
        )
        print("Uploaded v3_datasets/realworld_sft_v3_mix.jsonl (+ manifest) to hdbenni/qwen4-exl3-lab-assets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
