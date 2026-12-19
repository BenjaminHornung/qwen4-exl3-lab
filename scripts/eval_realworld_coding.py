#!/usr/bin/env python3
"""Runner, deterministic rubric grader, and comparator for the Real-World AI Coding Benchmark (170 tasks).

Repo: https://github.com/BenjaminHornung/realworld-ai-coding-benchmark
Strictly blind generation: `generate` reads ONLY `prompts_only.jsonl` (never `tasks.jsonl`).
Outputs are 100% compatible with `scripts/eval_runner_template.py` (`build-judge-packets`, `score`, `compare`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_BENCH_CANDIDATES = (
    "/mnt/c/AI/realworld-ai-coding-benchmark",
    r"C:\AI\realworld-ai-coding-benchmark",
    "/tmp/realworld-ai-coding-benchmark",
    "/home/hornung/AI/qwen4/realworld-ai-coding-benchmark",
)

CANDIDATE_SYSTEM = (
    "You are a senior software engineer solving real-world production bugs and architecture tasks. "
    "Respond in the same language as the prompt (German or English). "
    "Provide: (1) Root Cause / technical analysis, (2) concrete fix or architecture plan addressing every "
    "acceptance criterion, (3) concrete code/SQL/config snippets or patch structure, and (4) edge cases & "
    "verification checks. Be precise, structured, and do not skip edge cases."
)

JUDGE_SYSTEM = (
    "You are a strict, impartial principal engineer grading a candidate model's solution to a real-world "
    "software engineering task against hidden ground truth and a weighted rubric. "
    "Evaluate technical correctness, completeness, and pitfalls strictly. "
    "Return ONLY valid JSON matching the requested schema — no markdown prose outside JSON."
)


def resolve_bench_dir(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if not (p / "prompts_only.jsonl").is_file():
            raise FileNotFoundError(f"prompts_only.jsonl not found in {p}")
        return p
    for cand in DEFAULT_BENCH_CANDIDATES:
        p = Path(cand)
        if (p / "prompts_only.jsonl").is_file():
            return p
    raise FileNotFoundError(f"Could not locate realworld-ai-coding-benchmark in {DEFAULT_BENCH_CANDIDATES}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def build_blind_prompt(row: dict[str, Any]) -> str:
    """Build strictly blind prompt from a `prompts_only.jsonl` row (zero ground truth / pitfalls)."""
    stack = ", ".join(row.get("tech_stack") or [])
    subs = ", ".join(row.get("sub_repos") or [])
    checks = row.get("automated_checks") or []
    parts = [
        f"# Task {row['id']}: {row.get('title', '')}",
        f"- Codebase: {row.get('codebase', '')} ({row.get('workspace_path', '')})",
        f"- Category: {row.get('category', '')} | Difficulty: {row.get('difficulty', '')}",
    ]
    if stack:
        parts.append(f"- Tech Stack: {stack}")
    if subs:
        parts.append(f"- Sub-Repos: {subs}")
    parts.append("")
    parts.append("## Problem & Requirements")
    parts.append(str(row.get("prompt", "")).strip())
    if checks:
        parts.append("")
        parts.append("## Relevant Verification Checks")
        for ck in checks:
            parts.append(f"- `{ck}`")
    return "\n".join(parts)


def _http_post_json(url: str, payload: dict[str, Any], api_key: str = "", timeout: int = 300) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _fetch_nefon_recent_stat(base_url: str) -> dict[str, Any]:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/stats", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            d = json.loads(resp.read().decode("utf-8", errors="replace"))
            rec = d.get("recent") or []
            return rec[0] if rec else {}
    except Exception:
        return {}


def call_chat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 3072,
    temperature: float = 0.0,
    seed: int = 2026,
    thinking_budget: int = 0,
    reasoning_effort: str = "",
    api_key: str = "",
    timeout: int = 300,
    fetch_stats: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if thinking_budget > 0:
        payload["thinking_budget"] = thinking_budget
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
    data = _http_post_json(endpoint, payload, api_key=api_key, timeout=timeout)
    latency_s = round(time.time() - t0, 3)

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    finish_reason = choice.get("finish_reason") or ""

    # Fallback split if server returned inline <think>...</think>
    if not reasoning and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.S)
        if m:
            reasoning = m.group(1).strip()
            content = m.group(2).strip()

    usage = data.get("usage") or {}
    out_tokens = int(usage.get("completion_tokens") or 0)
    think_tokens = int(usage.get("reasoning_tokens") or 0)
    decode_tps = 0.0
    spec_avg = 0.0
    if fetch_stats:
        st = _fetch_nefon_recent_stat(base_url)
        if st:
            out_tokens = int(st.get("out_tokens") or out_tokens)
            decode_tps = float(st.get("decode_tps") or 0.0)
            spec_avg = float(st.get("spec_avg") or 0.0)
    if out_tokens <= 0:
        out_tokens = max(1, (len(content) + len(reasoning)) // 4)
    if think_tokens <= 0 and reasoning:
        think_tokens = max(1, len(reasoning) // 4)
    answer_tokens = max(0, out_tokens - think_tokens)

    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "out_tokens": out_tokens,
        "think_tokens": think_tokens,
        "answer_tokens": answer_tokens,
        "decode_tps": round(decode_tps, 2),
        "spec_avg": round(spec_avg, 3),
        "latency_s": latency_s,
    }


def _loads_tolerant(raw: str) -> dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Repair unescaped backslashes (e.g. Windows paths `C:\AI\...` or regexes `\d` in judge rationales)
        fixed = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw)
        return json.loads(fixed, strict=False)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the outermost JSON object from judge output."""
    s = (text or "").strip()
    # Strip fenced ```json ... ```
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S | re.I)
    if m:
        return _loads_tolerant(m.group(1))
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        return _loads_tolerant(s[start : end + 1])
    raise ValueError(f"No JSON object found in judge output: {s[:200]!r}")


def compute_rubric_score(
    grading_criteria: list[dict[str, Any]],
    raw_criterion_scores: list[Any],
    pass_threshold: float = 60.0,
) -> dict[str, Any]:
    """Deterministically compute 0..100 weighted score and enforce hard `must_pass` gates (<0.7 -> FAIL, cap 40)."""
    if not grading_criteria:
        raise ValueError("grading_criteria must be non-empty")
    n = len(grading_criteria)
    scores: list[float] = []
    for i in range(n):
        v = 0.0
        if i < len(raw_criterion_scores):
            try:
                v = float(raw_criterion_scores[i])
            except (TypeError, ValueError):
                v = 0.0
        if math.isnan(v) or math.isinf(v):
            v = 0.0
        # Handle judges that accidentally output 0..100 instead of 0..1
        if v > 1.0 and v <= 100.0:
            v = v / 100.0
        scores.append(round(max(0.0, min(1.0, v)), 4))

    total_w = sum(float(c.get("weight", 0.0)) for c in grading_criteria)
    scale = (100.0 / total_w) if total_w > 0 else (100.0 / n)

    weighted = 0.0
    must_pass_failed = False
    for c, sc in zip(grading_criteria, scores):
        w = float(c.get("weight", 1.0)) if total_w > 0 else 1.0
        weighted += sc * w * scale
        if bool(c.get("must_pass")) and sc < 0.7:
            must_pass_failed = True

    total_score = round(weighted, 2)
    if must_pass_failed:
        total_score = round(min(total_score, 40.0), 2)
        passed = False
    else:
        passed = total_score >= pass_threshold

    return {
        "criterion_scores": scores,
        "total_score": total_score,
        "must_pass_failed": must_pass_failed,
        "passed": passed,
    }


def build_judge_user_prompt(packet: dict[str, Any]) -> str:
    criteria = packet["grading_criteria"]
    crit_lines = []
    for idx, c in enumerate(criteria):
        mp = " [MUST_PASS >= 0.7]" if c.get("must_pass") else ""
        crit_lines.append(f"  {idx}. (weight={c['weight']}{mp}) {c['criterion']}")
    gt = packet["hidden_ground_truth"]
    pitfalls = gt.get("common_pitfalls") or []
    pit_lines = "\n".join(f"  - {p}" for p in pitfalls) or "  - (none)"
    key_files = "\n".join(f"  - {kf}" for kf in (gt.get("key_files") or [])) or "  - (none)"

    return (
        f"Task ID: {packet['id']} | Codebase: {packet['codebase']} | Difficulty: {packet['difficulty']} | Category: {packet['category']}\n\n"
        f"## Original Problem Prompt\n{packet['prompt']}\n\n"
        f"## Hidden Ground Truth (Authoritative)\n"
        f"**Root Cause:** {gt.get('root_cause', '')}\n\n"
        f"**Expected Solution Summary:** {gt.get('expected_solution_summary', '')}\n\n"
        f"**Key Files / Modules:**\n{key_files}\n\n"
        f"**Common Pitfalls:**\n{pit_lines}\n\n"
        f"## Grading Criteria (Score EACH from 0.0 to 1.0 in exact order 0..{len(criteria)-1})\n"
        + "\n".join(crit_lines)
        + "\n\n"
        f"## Candidate Response (Evaluate ONLY this response against Ground Truth & Criteria)\n"
        f"{packet.get('candidate_response', '')}\n\n"
        f"## Required JSON Output (return ONLY JSON, no extra text)\n"
        f'{{"criterion_scores": [0.0, ... exactly {len(criteria)} floats in 0.0..1.0], '
        f'"pitfalls_triggered": ["short pitfall description if triggered"], '
        f'"rationale": "1-2 concise technical sentences explaining key hits/misses"}}'
    )


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def cmd_generate(args: argparse.Namespace) -> int:
    bench_dir = resolve_bench_dir(args.bench_dir)
    prompts = load_jsonl(bench_dir / "prompts_only.jsonl")
    if args.difficulty:
        prompts = [p for p in prompts if p.get("difficulty") == args.difficulty]
    if args.codebase:
        prompts = [p for p in prompts if args.codebase.lower() in str(p.get("codebase", "")).lower()]
    if args.limit > 0:
        prompts = prompts[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = Path(str(out_path) + ".partial.jsonl")

    done: dict[str, dict[str, Any]] = {}
    if args.resume:
        for src in (out_path, partial_path):
            if src.is_file():
                for row in load_jsonl(src):
                    if row.get("id") and not row.get("error"):
                        done[row["id"]] = row

    pending = [p for p in prompts if p["id"] not in done]
    print(f"[generate] label={args.label} total={len(prompts)} cached={len(done)} pending={len(pending)} workers={args.workers}", flush=True)

    lock = threading.Lock()
    t_start = time.time()
    completed = len(done)

    def _run_one(row: dict[str, Any]) -> dict[str, Any]:
        user_prompt = build_blind_prompt(row)
        try:
            res = call_chat(
                args.url,
                args.model,
                CANDIDATE_SYSTEM,
                user_prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
                thinking_budget=args.thinking_budget,
                reasoning_effort=args.reasoning_effort,
                api_key=args.api_key,
                timeout=args.timeout,
                fetch_stats=(args.workers <= 1),
            )
            return {
                "id": row["id"],
                "model": args.label,
                "response": res["content"],
                "git_diff": "",
                "check_exit_code": None,
                "reasoning": res["reasoning"],
                "out_tokens": res["out_tokens"],
                "think_tokens": res["think_tokens"],
                "answer_tokens": res["answer_tokens"],
                "finish_reason": res["finish_reason"],
                "decode_tps": res["decode_tps"],
                "spec_avg": res["spec_avg"],
                "latency_s": res["latency_s"],
                "error": "",
            }
        except Exception as e:
            return {
                "id": row["id"],
                "model": args.label,
                "response": "",
                "git_diff": "",
                "check_exit_code": None,
                "reasoning": "",
                "out_tokens": 0,
                "think_tokens": 0,
                "answer_tokens": 0,
                "finish_reason": "error",
                "decode_tps": 0.0,
                "spec_avg": 0.0,
                "latency_s": 0.0,
                "error": f"{type(e).__name__}: {e}",
            }

    def _record(rec: dict[str, Any]) -> None:
        nonlocal completed
        with lock:
            done[rec["id"]] = rec
            with partial_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            completed += 1
            if completed % 10 == 0 or completed == len(prompts) or rec.get("error"):
                elapsed = time.time() - t_start
                print(
                    f"  [{completed:3d}/{len(prompts)}] {rec['id']} out={rec['out_tokens']:4d}t "
                    f"(th={rec['think_tokens']:4d}t) tps={rec['decode_tps']:5.1f} spec={rec['spec_avg']:.2f} "
                    f"fin={rec['finish_reason']} elapsed={elapsed/60:.1f}m"
                    + (f" ERR={rec['error']}" if rec.get("error") else ""),
                    flush=True,
                )

    if args.workers <= 1:
        for row in pending:
            _record(_run_one(row))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_one, row) for row in pending]
            for fut in concurrent.futures.as_completed(futs):
                _record(fut.result())

    ordered = [done[p["id"]] for p in prompts if p["id"] in done]
    with out_path.open("w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = max(1, len(ordered))
    errs = sum(1 for r in ordered if r.get("error"))
    caps = sum(1 for r in ordered if r.get("finish_reason") == "length")
    tps_vals = [r["decode_tps"] for r in ordered if r.get("decode_tps", 0) > 0]
    spec_vals = [r["spec_avg"] for r in ordered if r.get("spec_avg", 0) > 0]
    meta = {
        "label": args.label,
        "model": args.model,
        "url": args.url,
        "n": len(ordered),
        "errors": errs,
        "cap_hits": caps,
        "avg_out_tokens": round(sum(r.get("out_tokens", 0) for r in ordered) / n, 1),
        "avg_think_tokens": round(sum(r.get("think_tokens", 0) for r in ordered) / n, 1),
        "avg_answer_tokens": round(sum(r.get("answer_tokens", 0) for r in ordered) / n, 1),
        "mean_decode_tps": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else 0.0,
        "mean_spec_avg": round(sum(spec_vals) / len(spec_vals), 3) if spec_vals else 0.0,
        "wall_min": round((time.time() - t_start) / 60.0, 2),
        "thinking_budget": args.thinking_budget,
        "max_tokens": args.max_tokens,
    }
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[generate] DONE -> {out_path} | {meta}", flush=True)
    return 0 if errs == 0 else 1


def cmd_grade(args: argparse.Namespace) -> int:
    bench_dir = resolve_bench_dir(args.bench_dir)
    tasks = {t["id"]: t for t in load_jsonl(bench_dir / "tasks.jsonl")}
    preds = load_jsonl(Path(args.predictions))
    packets = []
    for pr in preds:
        tid = pr.get("id")
        if tid not in tasks:
            continue
        t = tasks[tid]
        packets.append(
            {
                "id": tid,
                "model": pr.get("model", "unknown"),
                "codebase": t["codebase"],
                "difficulty": t["difficulty"],
                "category": t["category"],
                "prompt": t["prompt"],
                "candidate_response": pr.get("response", ""),
                "candidate_diff": pr.get("git_diff", ""),
                "check_exit_code": pr.get("check_exit_code"),
                "hidden_ground_truth": t["hidden_ground_truth"],
                "grading_criteria": t["evaluation_rubric"]["grading_criteria"],
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = Path(str(out_path) + ".partial.jsonl")

    done: dict[str, dict[str, Any]] = {}
    if args.resume:
        for src in (out_path, partial_path):
            if src.is_file():
                for row in load_jsonl(src):
                    if row.get("id") and not row.get("error"):
                        done[row["id"]] = row

    pending = [pkt for pkt in packets if pkt["id"] not in done]
    print(f"[grade] predictions={args.predictions} total={len(packets)} cached={len(done)} pending={len(pending)} judge={args.judge_model} workers={args.workers}", flush=True)

    lock = threading.Lock()
    completed = len(done)

    def _grade_one(pkt: dict[str, Any]) -> dict[str, Any]:
        # Empty candidate response deterministically fails with 0 without calling judge
        if not (pkt.get("candidate_response") or "").strip():
            sc = compute_rubric_score(pkt["grading_criteria"], [0.0] * len(pkt["grading_criteria"]), args.pass_threshold)
            return {
                "id": pkt["id"],
                "model": pkt["model"],
                "codebase": pkt["codebase"],
                "difficulty": pkt["difficulty"],
                "category": pkt["category"],
                "passed": False,
                "total_score": 0.0,
                "criterion_scores": sc["criterion_scores"],
                "must_pass_failed": True,
                "pitfalls_triggered": ["empty_candidate_response"],
                "rationale": "Candidate returned empty response.",
                "error": "",
            }

        prompt = build_judge_user_prompt(pkt)
        last_err = ""
        for attempt in range(2):
            try:
                res = call_chat(
                    args.judge_url,
                    args.judge_model,
                    JUDGE_SYSTEM,
                    prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=args.seed + attempt,
                    api_key=args.api_key,
                    timeout=args.timeout,
                    fetch_stats=False,
                )
                parsed = extract_json_object(res["content"])
                raw_scores = parsed.get("criterion_scores")
                if not isinstance(raw_scores, list) or len(raw_scores) == 0:
                    raise ValueError(f"Missing criterion_scores list: {parsed}")
                sc = compute_rubric_score(pkt["grading_criteria"], raw_scores, args.pass_threshold)
                pitfalls = parsed.get("pitfalls_triggered") or []
                if not isinstance(pitfalls, list):
                    pitfalls = [str(pitfalls)]
                return {
                    "id": pkt["id"],
                    "model": pkt["model"],
                    "codebase": pkt["codebase"],
                    "difficulty": pkt["difficulty"],
                    "category": pkt["category"],
                    "passed": sc["passed"],
                    "total_score": sc["total_score"],
                    "criterion_scores": sc["criterion_scores"],
                    "must_pass_failed": sc["must_pass_failed"],
                    "pitfalls_triggered": [str(x) for x in pitfalls],
                    "rationale": str(parsed.get("rationale", ""))[:500],
                    "error": "",
                }
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
        return {
            "id": pkt["id"],
            "model": pkt["model"],
            "codebase": pkt["codebase"],
            "difficulty": pkt["difficulty"],
            "category": pkt["category"],
            "passed": False,
            "total_score": 0.0,
            "criterion_scores": [0.0] * len(pkt["grading_criteria"]),
            "must_pass_failed": True,
            "pitfalls_triggered": [],
            "rationale": "",
            "error": last_err,
        }

    def _record(rec: dict[str, Any]) -> None:
        nonlocal completed
        with lock:
            done[rec["id"]] = rec
            with partial_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            completed += 1
            if completed % 10 == 0 or completed == len(packets) or rec.get("error"):
                print(
                    f"  [{completed:3d}/{len(packets)}] {rec['id']} score={rec['total_score']:5.1f} "
                    f"pass={rec['passed']} mp_fail={rec['must_pass_failed']}"
                    + (f" ERR={rec['error']}" if rec.get("error") else ""),
                    flush=True,
                )

    if args.workers <= 1:
        for pkt in pending:
            _record(_grade_one(pkt))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_grade_one, pkt) for pkt in pending]
            for fut in concurrent.futures.as_completed(futs):
                _record(fut.result())

    ordered = [done[pkt["id"]] for pkt in packets if pkt["id"] in done]
    with out_path.open("w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = max(1, len(ordered))
    p_cnt = sum(1 for r in ordered if r.get("passed"))
    avg_sc = sum(float(r.get("total_score", 0.0)) for r in ordered) / n
    errs = sum(1 for r in ordered if r.get("error"))
    print(f"[grade] DONE -> {out_path} | pass={p_cnt}/{len(ordered)} ({100*p_cnt/n:.1f}%) avg={avg_sc:.1f}/100 errs={errs}", flush=True)
    return 0 if errs == 0 else 1


def summarize_graded(graded: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(graded))
    passed = sum(1 for g in graded if g.get("passed"))
    avg = sum(float(g.get("total_score", 0.0)) for g in graded) / n
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in graded:
        by_diff[g.get("difficulty", "unknown")].append(g)
        by_cat[g.get("category", "unknown")].append(g)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        m = max(1, len(rows))
        p = sum(1 for x in rows if x.get("passed"))
        return {
            "n": len(rows),
            "passed": p,
            "pass_rate": round(100.0 * p / m, 2),
            "avg_score": round(sum(float(x.get("total_score", 0.0)) for x in rows) / m, 2),
        }

    return {
        "count": len(graded),
        "passed": passed,
        "pass_rate": round(100.0 * passed / n, 2),
        "avg_score": round(avg, 2),
        "by_diff": {k: _agg(v) for k, v in sorted(by_diff.items())},
        "by_cat": {k: _agg(v) for k, v in sorted(by_cat.items())},
    }


def cmd_compare(args: argparse.Namespace) -> int:
    runs = []
    for fp in args.runs:
        p = Path(fp)
        rows = load_jsonl(p)
        s = summarize_graded(rows)
        # Optional sibling meta.json for token stats
        meta = {}
        for cand_meta in (
            Path(str(p).replace(".graded.jsonl", ".pred.jsonl.meta.json")),
            p.with_suffix(".meta.json"),
        ):
            if cand_meta.is_file():
                meta = json.loads(cand_meta.read_text(encoding="utf-8"))
                break
        runs.append({"name": p.stem.replace(".graded", ""), "path": str(p), "rows": rows, "summary": s, "meta": meta})

    base_by_id = {r["id"]: r for r in runs[0]["rows"]} if runs else {}
    lines = [
        "# Real-World AI Coding Benchmark (170 Tasks) — Model Comparison",
        "",
        "| Model | Tasks | Pass % | Avg Score | Frontier % | Very Hard % | Hard % | Ø Out (Think) | McNemar p vs Base |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary_out = []
    for idx, run in enumerate(runs):
        s = run["summary"]
        m = run["meta"]
        fr = s["by_diff"].get("frontier", {}).get("pass_rate")
        vh = s["by_diff"].get("very_hard", {}).get("pass_rate")
        hd = s["by_diff"].get("hard", {}).get("pass_rate")
        tok_s = f"{m['avg_out_tokens']:.0f}t ({m['avg_think_tokens']:.0f}t)" if m.get("avg_out_tokens") else "—"
        if idx == 0:
            p_str = "baseline"
            p_val = None
        else:
            cur_by_id = {r["id"]: r for r in run["rows"]}
            common = [k for k in base_by_id if k in cur_by_id]
            b = sum(1 for k in common if base_by_id[k].get("passed") and not cur_by_id[k].get("passed"))
            c = sum(1 for k in common if not base_by_id[k].get("passed") and cur_by_id[k].get("passed"))
            p_val = mcnemar_p(b, c)
            p_str = f"{p_val:.4f} (+{c}/-{b})"
        lines.append(
            f"| `{run['name']}` | {s['count']} | **{s['pass_rate']:.1f}%** | **{s['avg_score']:.1f}** | "
            f"{f'{fr:.1f}%' if fr is not None else '—'} | {f'{vh:.1f}%' if vh is not None else '—'} | "
            f"{f'{hd:.1f}%' if hd is not None else '—'} | {tok_s} | {p_str} |"
        )
        summary_out.append({"name": run["name"], "summary": s, "meta": m, "mcnemar_p_vs_base": p_val})

    md = "\n".join(lines) + "\n"
    print(md)
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def run_self_test() -> int:
    # 1. Blind prompt must not contain hidden ground truth keys
    sample_row = {
        "id": "BENCH-999",
        "title": "Sample Task",
        "codebase": "demo-app",
        "workspace_path": "repos/demo",
        "tech_stack": ["Python", "SQL"],
        "category": "bugfix_root_cause",
        "difficulty": "frontier",
        "prompt": "Fix the race condition on order commit.",
        "automated_checks": ["pytest"],
    }
    bp = build_blind_prompt(sample_row)
    assert "BENCH-999" in bp and "Fix the race condition" in bp and "hidden_ground_truth" not in bp

    # 2. Rubric score calculation + hard must_pass gate
    criteria = [
        {"criterion": "c1", "weight": 40, "must_pass": True},
        {"criterion": "c2", "weight": 35, "must_pass": True},
        {"criterion": "c3", "weight": 25, "must_pass": False},
    ]
    ok = compute_rubric_score(criteria, [0.9, 0.8, 0.8])
    assert ok["passed"] is True and ok["must_pass_failed"] is False and abs(ok["total_score"] - 84.0) < 1e-6

    # Failing a must_pass (< 0.7) forces passed=False and caps total_score at 40!
    fail_mp = compute_rubric_score(criteria, [0.69, 1.0, 1.0])
    assert fail_mp["passed"] is False and fail_mp["must_pass_failed"] is True and fail_mp["total_score"] == 40.0

    # Percentage-scale judge inputs (0..100) normalize cleanly
    pct = compute_rubric_score(criteria, [80, 90, 100])
    assert pct["passed"] is True and abs(pct["total_score"] - 88.5) < 1e-6

    # 3. JSON extractor handles fenced & noisy outputs
    j1 = extract_json_object('Here is the grading:\n```json\n{"criterion_scores": [1.0, 0.5], "pitfalls_triggered": []}\n```')
    assert j1["criterion_scores"] == [1.0, 0.5]
    j2 = extract_json_object('{"criterion_scores": [0.8], "rationale": "ok"} trailing')
    assert j2["rationale"] == "ok"

    # 4. McNemar sanity
    assert abs(mcnemar_p(0, 0) - 1.0) < 1e-9
    assert mcnemar_p(0, 10) < 0.005

    print("REALWORLD-CODING SELF-TEST: 6 passed, 0 failed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Real-World AI Coding Benchmark (170 Tasks) Runner & Rubric Grader")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p1 = sub.add_parser("generate", help="Generate strictly blind predictions from prompts_only.jsonl")
    p1.add_argument("--bench-dir", default="")
    p1.add_argument("--url", default="http://127.0.0.1:4469")
    p1.add_argument("--model", default="qwen4")
    p1.add_argument("--label", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--difficulty", default="")
    p1.add_argument("--codebase", default="")
    p1.add_argument("--limit", type=int, default=0)
    p1.add_argument("--workers", type=int, default=1)
    p1.add_argument("--max-tokens", type=int, default=3072)
    p1.add_argument("--thinking-budget", type=int, default=1280)
    p1.add_argument("--reasoning-effort", default="")
    p1.add_argument("--temperature", type=float, default=0.0)
    p1.add_argument("--seed", type=int, default=2026)
    p1.add_argument("--timeout", type=int, default=300)
    p1.add_argument("--api-key", default="")
    p1.add_argument("--resume", action="store_true")

    p2 = sub.add_parser("grade", help="Grade predictions deterministically against hidden ground truth & rubric")
    p2.add_argument("--bench-dir", default="")
    p2.add_argument("--predictions", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--judge-url", default="http://127.0.0.1:8000")
    p2.add_argument("--judge-model", default="judge")
    p2.add_argument("--api-key", default="")
    p2.add_argument("--workers", type=int, default=1)
    p2.add_argument("--max-tokens", type=int, default=1024)
    p2.add_argument("--temperature", type=float, default=0.0)
    p2.add_argument("--seed", type=int, default=2026)
    p2.add_argument("--timeout", type=int, default=300)
    p2.add_argument("--pass-threshold", type=float, default=60.0)
    p2.add_argument("--resume", action="store_true")

    p3 = sub.add_parser("compare", help="Compare two or more graded runs with paired McNemar & token stats")
    p3.add_argument("--runs", nargs="+", required=True)
    p3.add_argument("--markdown-out", default="")
    p3.add_argument("--json-out", default="")

    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "grade":
        return cmd_grade(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
