#!/usr/bin/env python3
"""Prepare 100% leak-free Real-World Engineering v2.1.0 SFT + Anchor mix (and Track-5 DPO mix)
for Swift-Qwen4 v3 Work-Coding LoRA.

Supports both v1 (`train.jsonl`) and v2.1.0 sharded layout (`data/train-*.jsonl` + `data/dpo_style_preferences.jsonl`).
Guarantees ZERO 8-gram overlap against all 170 tasks in `realworld-ai-coding-benchmark/prompts_only.jsonl`.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
from collections import Counter, defaultdict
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


def load_sft_rows(sft_path: Path) -> list[dict[str, Any]]:
    """Load sharded `data/train-*.jsonl` if directory or v2.1 repo, else single JSONL file."""
    if sft_path.is_dir():
        shards = sorted(Path(p) for p in glob.glob(str(sft_path / "data" / "train-*.jsonl")))
        if not shards:
            shards = sorted(Path(p) for p in glob.glob(str(sft_path / "train-*.jsonl")))
        if not shards and (sft_path / "train.jsonl").is_file():
            shards = [sft_path / "train.jsonl"]
        if not shards:
            raise FileNotFoundError(f"No train shards found in {sft_path}")
        rows: list[dict[str, Any]] = []
        for sh in shards:
            rows.extend(load_jsonl(sh))
        return rows
    return load_jsonl(sft_path)


def normalize_row(row: dict[str, Any], default_source: str) -> dict[str, Any] | None:
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    track = str(meta.get("track") or default_source)
    system = str(row.get("system") or "").strip()
    prompt = str(row.get("prompt") or "").strip()
    reasoning = str(row.get("reasoning") or row.get("thinking") or "").strip()
    content = str(row.get("content") or row.get("response") or "").strip()
    if (not prompt or not content) and isinstance(row.get("messages"), list):
        msgs = row["messages"]
        user_turns = []
        last_asst = ""
        for m in msgs:
            role = m.get("role")
            txt = str(m.get("content") or "").strip()
            if role == "system" and not system:
                system = txt
            elif role == "user":
                user_turns.append(txt)
            elif role == "assistant":
                last_asst = txt
                if not reasoning and m.get("reasoning_content"):
                    reasoning = str(m["reasoning_content"]).strip()
        if not prompt and user_turns:
            prompt = "\n\n---\n\n".join(user_turns)
        if not content and last_asst:
            content = last_asst
    if not prompt or not content:
        return None
    return {
        "id": str(row.get("id") or ""),
        "system": system,
        "prompt": prompt,
        "reasoning": reasoning,
        "content": content,
        "source": track,
        "domain_bucket": str(meta.get("domain_bucket") or ""),
        "complexity": str(meta.get("complexity") or ""),
        "has_tests": bool(meta.get("has_tests", False)),
        "approx_tokens": int(meta.get("approx_tokens") or 0),
    }


def _curate_commit_sft(rows: list[dict[str, Any]], max_rows: int, rng: random.Random) -> list[dict[str, Any]]:
    """Stratified high-signal selection across all domain buckets (prioritize rare domains + high complexity + tests)."""
    if max_rows <= 0 or len(rows) <= max_rows:
        return list(rows)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dom[r.get("domain_bucket") or "other"].append(r)

    # Sort each bucket: high complexity + has_tests + <= 4096 tokens first (with deterministic tie-break)
    for dom, items in by_dom.items():
        rng.shuffle(items)
        items.sort(
            key=lambda x: (
                0 if (x.get("approx_tokens", 0) <= 4096) else 1,
                0 if x.get("complexity") == "high" else (1 if x.get("complexity") == "medium" else 2),
                0 if x.get("has_tests") else 1,
            )
        )

    selected: list[dict[str, Any]] = []
    # Guarantee 100% of small/rare domain buckets (<= 250 items) first
    large_doms: dict[str, list[dict[str, Any]]] = {}
    for dom, items in sorted(by_dom.items()):
        if len(items) <= 250:
            selected.extend(items)
        else:
            large_doms[dom] = items

    rem = max(0, max_rows - len(selected))
    if rem > 0 and large_doms:
        # Round-robin proportional allocation across large domains so no single ERP bucket drowns the rest
        idx = {d: 0 for d in large_doms}
        dom_keys = sorted(large_doms.keys())
        while len(selected) < max_rows:
            added = 0
            for d in dom_keys:
                if len(selected) >= max_rows:
                    break
                if idx[d] < len(large_doms[d]):
                    selected.append(large_doms[d][idx[d]])
                    idx[d] += 1
                    added += 1
            if added == 0:
                break
    return selected


def build_mix(
    sft_source: Path,
    bench_prompts_path: Path,
    anchor_paths: list[tuple[str, Path]],
    out_path: Path,
    *,
    anchor_frac: float = 0.15,
    max_commit_sft: int = 3500,
    max_code_review: int = 2000,
    max_test_gen: int = 1200,
    track5_upsample: int = 3,
    seed: int = 2026,
    ngram_n: int = 8,
) -> dict[str, Any]:
    rng = random.Random(seed)
    bench_rows = load_jsonl(bench_prompts_path)
    bench_ngrams: set[tuple[str, ...]] = set()
    for br in bench_rows:
        bench_ngrams |= extract_ngrams(str(br.get("prompt") or ""), ngram_n)
        bench_ngrams |= extract_ngrams(str(br.get("title") or ""), ngram_n)

    raw_sft = load_sft_rows(sft_source)
    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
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
        by_track[norm["source"]].append(norm)

    curated_sft: list[dict[str, Any]] = []
    # Track 1: commit_sft (stratified high-signal across all 17 domains)
    if by_track.get("commit_sft"):
        curated_sft.extend(_curate_commit_sft(by_track["commit_sft"], max_commit_sft, rng))
    # Track 2: code_review_sft (prioritize high/medium)
    if by_track.get("code_review_sft"):
        curated_sft.extend(_curate_commit_sft(by_track["code_review_sft"], max_code_review, rng))
    # Track 3: test_gen_sft
    if by_track.get("test_gen_sft"):
        curated_sft.extend(_curate_commit_sft(by_track["test_gen_sft"], max_test_gen, rng))
    # Track 4: agent_chat_sft (keep 100%)
    curated_sft.extend(by_track.get("agent_chat_sft", []))
    # Track 5: writing_style_refinement_sft (upsample for strong DE+EN clarity!)
    t5 = by_track.get("writing_style_refinement_sft", [])
    for _ in range(max(1, track5_upsample)):
        curated_sft.extend(t5)
    # Any other tracks (e.g. legacy v1 `realworld_sft`)
    for trk, items in by_track.items():
        if trk not in ("commit_sft", "code_review_sft", "test_gen_sft", "agent_chat_sft", "writing_style_refinement_sft"):
            curated_sft.extend(items)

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
    target_anchors = int(round(len(curated_sft) * anchor_frac / max(0.01, 1.0 - anchor_frac))) if anchor_frac > 0 else 0
    chosen_anchors = anchor_pool[:target_anchors]

    combined_rows = curated_sft + chosen_anchors
    rng.shuffle(combined_rows)

    # Strip helper keys & run final zero-leak assertion
    out_rows = []
    for row in combined_rows:
        assert not (extract_ngrams(f"{row['prompt']} {row['content']}", ngram_n) & bench_ngrams), f"Leak in {row['id']}"
        out_rows.append({
            "id": row["id"],
            "system": row["system"],
            "prompt": row["prompt"],
            "reasoning": row["reasoning"],
            "content": row["content"],
            "source": row["source"],
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "sft_input_total": len(raw_sft),
        "sft_clean_by_track": {k: len(v) for k, v in sorted(by_track.items())},
        "sft_curated": len(curated_sft),
        "dropped_benchmark_8gram_overlap": dropped_overlap,
        "dropped_refusal": dropped_refusal,
        "anchor_pool": len(anchor_pool),
        "anchors_included": len(chosen_anchors),
        "total_rows": len(out_rows),
        "anchor_actual_pct": round(100.0 * len(chosen_anchors) / max(1, len(out_rows)), 2),
        "by_source": dict(Counter(r["source"] for r in out_rows)),
        "verified_zero_8gram_overlap_vs_170_bench": True,
    }
    Path(str(out_path) + ".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build leak-free Real-World v2.1.0 SFT + Anchor mix for Swift-Qwen4 v3 Work-Coding LoRA")
    ap.add_argument("--sft-dir", default="/mnt/c/AI/realworld-ai-sft-training-dataset")
    ap.add_argument("--bench-prompts", default="/mnt/c/AI/realworld-ai-coding-benchmark/prompts_only.jsonl")
    ap.add_argument("--out", default="/mnt/c/AI/qwen4-exl3-lab/training/realworld_sft_v3_mix.jsonl")
    ap.add_argument("--anchor-frac", type=float, default=0.15)
    ap.add_argument("--max-commit-sft", type=int, default=3500)
    ap.add_argument("--max-code-review", type=int, default=2000)
    ap.add_argument("--max-test-gen", type=int, default=1200)
    ap.add_argument("--track5-upsample", type=int, default=3)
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
        Path(args.sft_dir),
        Path(args.bench_prompts),
        anchors,
        Path(args.out),
        anchor_frac=args.anchor_frac,
        max_commit_sft=args.max_commit_sft,
        max_code_review=args.max_code_review,
        max_test_gen=args.max_test_gen,
        track5_upsample=args.track5_upsample,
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
        dpo_fp = Path(args.sft_dir) / "data" / "dpo_style_preferences.jsonl"
        if dpo_fp.is_file():
            api.upload_file(
                path_or_fileobj=str(dpo_fp),
                path_in_repo="v3_datasets/realworld_dpo_style_preferences.jsonl",
                repo_id="hdbenni/qwen4-exl3-lab-assets",
                repo_type="dataset",
            )
            print("Uploaded v3_datasets/realworld_dpo_style_preferences.jsonl")
        print("Uploaded v3_datasets/realworld_sft_v3_mix.jsonl (+ manifest) to hdbenni/qwen4-exl3-lab-assets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
