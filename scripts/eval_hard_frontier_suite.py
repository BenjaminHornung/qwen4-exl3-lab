#!/usr/bin/env python3
"""Hard Frontier Benchmark Runner (Pure Python, Zero Paid API Keys, OpenAI-Compatible Endpoints).

Currently integrates:
  - bigcodebench_hard : bigcode/bigcodebench-hard (v0.1.4, FULL 148/148 multi-library tasks)
                        graded deterministically via isolated `python -I` unittest subprocesses
                        with local disk cache (`~/.cache/nefon_bench`).

Designed to complement:
  - scripts/run_bfcl_v4_local.sh         (Official BFCL V4 Core: 4,441 + 465 tool/memory cases)
  - scripts/run_harbor_tb4_and_swepro.sh (Official Harbor: Terminal-Bench 4.1 & SWE-bench Pro V2 HARD-51)

Supports --workers (parallel HTTP workers, default 1 = sequential), --resume, --prewarm-cache,
--thinking-budget, --reasoning-effort, --prompt-mode {instruct,complete}, --compare,
--markdown-table, and --self-test.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Callable

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def fetch_bigcodebench_hard(split: str = "v0.1.4", limit: int = 0) -> list[dict[str, Any]]:
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "nefon_bench")
    os.makedirs(cache_dir, exist_ok=True)
    cache_fp = os.path.join(cache_dir, f"bigcode_bigcodebench-hard__default__{split}.json")
    rows: list[dict[str, Any]] = []
    if os.path.exists(cache_fp):
        try:
            cached = json.load(open(cache_fp, encoding="utf-8"))
            if isinstance(cached, list) and cached:
                rows = cached
        except Exception:
            rows = []

    if not rows:
        offset = 0
        while True:
            q = urllib.parse.urlencode({
                "dataset": "bigcode/bigcodebench-hard",
                "config": "default",
                "split": split,
                "offset": offset,
                "length": 100,
            })
            req = urllib.request.Request(
                f"https://datasets-server.huggingface.co/rows?{q}",
                headers={"User-Agent": "nefon-hardbench/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            batch = [r["row"] for r in data.get("rows", [])]
            if not batch:
                break
            rows.extend(batch)
            offset += len(batch)
            if len(batch) < 100:
                break
        if rows:
            with open(cache_fp, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False)

    return rows[:limit] if limit > 0 else rows


def extract_python_code(text: str, entry_point: str = "task_func", code_prompt: str = "") -> str:
    blocks = _FENCE_RE.findall(text or "")
    cand = blocks[-1] if blocks else (text or "")
    cand = cand.strip("\n")
    if entry_point and re.search(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(", cand):
        if code_prompt:
            prefix_imports = "\n".join(
                ln for ln in code_prompt.splitlines()
                if ln.startswith(("import ", "from ")) and ln not in cand
            )
            if prefix_imports:
                return prefix_imports + "\n\n" + cand
        return cand
    if code_prompt:
        if cand and not cand.startswith((" ", "\t")):
            cand = "\n".join(("    " + ln if ln.strip() else ln) for ln in cand.splitlines())
        return code_prompt + "\n" + cand
    return cand


def run_unittest_sandbox(code: str, test_code: str, timeout: float = 15.0) -> tuple[bool, str]:
    """Run candidate code + BigCodeBench unittest.TestCase in isolated `python -I` tempdir."""
    runner = (
        "import os, sys, unittest\n"
        "os.environ['MPLBACKEND'] = 'Agg'\n\n"
        f"{code}\n\n"
        f"{test_code}\n\n"
        "if __name__ == '__main__':\n"
        "    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])\n"
        "    res = unittest.TextTestRunner(verbosity=0).run(suite)\n"
        "    sys.exit(0 if res.wasSuccessful() and res.testsRun > 0 else 1)\n"
    )
    with tempfile.TemporaryDirectory(prefix="bcb_sbx_") as td:
        fp = os.path.join(td, "test_run.py")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(runner)
        try:
            p = subprocess.run(
                [sys.executable, "-I", fp],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if p.returncode == 0:
                return True, ""
            err = (p.stderr or p.stdout or "").strip().splitlines()
            return False, (err[-1][:200] if err else f"rc={p.returncode}")
        except subprocess.TimeoutExpired:
            return False, f"timeout>{timeout}s"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"


def call_endpoint(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    seed: int = 2026,
    reasoning_effort: str = "",
    thinking_budget: int = 0,
    timeout: int = 300,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    chat_url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
    stats_url = f"{url[:-3]}/api/stats" if url.endswith("/v1") else f"{url}/api/stats"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert Python engineer. Return a complete, self-contained Python solution inside a single ```python code block."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if thinking_budget > 0:
        body["thinking_budget"] = thinking_budget

    req = urllib.request.Request(
        chat_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.time() - t0

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not reasoning and "</think>" in content:
        pre, post = content.split("</think>", 1)
        reasoning = pre.replace("<think>", "").strip()
        content = post.strip()

    usage = data.get("usage") or {}
    out_tokens = int(usage.get("completion_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    think_tokens = int(details.get("reasoning_tokens", usage.get("reasoning_tokens", 0)) or 0)

    decode_tps = spec_avg = 0.0
    try:
        with urllib.request.urlopen(stats_url, timeout=5) as sr:
            st = json.loads(sr.read().decode("utf-8"))
            recent = st.get("recent") or []
            if recent:
                decode_tps = float(recent[0].get("decode_tps") or 0.0)
                spec_avg = float(recent[0].get("spec_avg") or 0.0)
    except Exception:
        pass

    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason") or "",
        "out_tokens": out_tokens,
        "think_tokens": think_tokens,
        "wall_s": round(wall_s, 3),
        "decode_tps": round(decode_tps, 2),
        "spec_avg": round(spec_avg, 3),
    }


def render_markdown_table(runs: list[dict[str, Any]]) -> str:
    hdr = "| Benchmark | " + " | ".join(r["meta"]["label"] for r in runs) + " |"
    sep = "|---|" + "|".join("---:" for _ in runs) + "|"
    cells = []
    for r in runs:
        s = r["summary"]["bigcodebench_hard"]
        cells.append(f"**{s['acc']:.1f}%** ({s['avg_out']:.0f}t, {s['decode_tps']:.0f} t/s, spec {s['spec_avg']:.2f})")
    row = "| `bigcodebench_hard` (148) | " + " | ".join(cells) + " |"
    return "\n".join([hdr, sep, row])


def evaluate_task(args: Any, row: dict[str, Any]) -> dict[str, Any]:
    tid = str(row["task_id"])
    prompt = str(row["instruct_prompt"] if args.prompt_mode == "instruct" else row["complete_prompt"])
    ep = str(row.get("entry_point") or "task_func")
    code_prompt = str(row.get("code_prompt") or "")
    try:
        r = call_endpoint(
            args.url, args.model, prompt,
            max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed,
            reasoning_effort=args.reasoning_effort, thinking_budget=args.thinking_budget,
        )
        code = extract_python_code(r["content"], entry_point=ep, code_prompt=code_prompt)
        passed, fail_reason = run_unittest_sandbox(code, str(row["test"]), timeout=args.sandbox_timeout)
        return {
            "task_id": tid, "pass": passed, "fail_reason": fail_reason, "error": "",
            "out_tokens": r["out_tokens"], "think_tokens": r["think_tokens"],
            "finish_reason": r["finish_reason"], "decode_tps": r["decode_tps"], "spec_avg": r["spec_avg"],
            "wall_s": r["wall_s"],
        }
    except Exception as e:
        return {"task_id": tid, "pass": False, "fail_reason": "", "error": f"{type(e).__name__}: {e}", "out_tokens": 0, "think_tokens": 0, "decode_tps": 0.0, "spec_avg": 0.0}


def _run_parallel_pending(
    pending: list[tuple[int, dict[str, Any]]],
    worker: Callable[[int, dict[str, Any]], dict[str, Any]],
    handle: Callable[[int, dict[str, Any], dict[str, Any]], None],
    workers: int,
) -> dict[int, dict[str, Any]]:
    """Run pending rows in threads; `handle` (partial append + progress) is Lock-serialized."""
    results: dict[int, dict[str, Any]] = {}
    lock = threading.Lock()

    def _task(pos: int, row: dict[str, Any]) -> None:
        rec = worker(pos, row)
        with lock:
            results[pos] = rec
            handle(pos, row, rec)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_task, pos, row) for pos, row in pending]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    return results


def run_self_test() -> int:
    ok = fail = 0

    def chk(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"[FAIL] {name}: {detail}")

    test_src = (
        "class TestCases(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        self.assertEqual(task_func([1, 2, 3]), 6)\n"
        "        self.assertEqual(task_func([]), 0)\n"
    )
    good_code = extract_python_code("```python\ndef task_func(xs):\n    return sum(xs)\n```", "task_func")
    p_ok, err_ok = run_unittest_sandbox(good_code, test_src, timeout=5.0)
    chk("sandbox_pass_valid", p_ok, err_ok)

    bad_code = extract_python_code("```python\ndef task_func(xs):\n    return len(xs)\n```", "task_func")
    p_bad, err_bad = run_unittest_sandbox(bad_code, test_src, timeout=5.0)
    chk("sandbox_fail_wrong", not p_bad, "expected failure")

    # Missing import prepended from code_prompt
    comp = extract_python_code("```python\ndef task_func(x):\n    return math.isqrt(x)\n```", "task_func", "import math\ndef task_func(x):")
    p_imp, err_imp = run_unittest_sandbox(comp, "class T(unittest.TestCase):\n    def test_1(self):\n        self.assertEqual(task_func(16), 4)\n")
    chk("sandbox_prefix_import", p_imp, err_imp)

    md = render_markdown_table([{"meta": {"label": "v3"}, "summary": {"bigcodebench_hard": {"acc": 45.3, "avg_out": 420.0, "decode_tps": 220.0, "spec_avg": 2.35}}}])
    chk("md_render", "bigcodebench_hard" in md and "45.3%" in md, md)

    print(f"HARDBENCH SELF-TEST: {ok} passed, {fail} failed")
    return 0 if fail == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Hard Frontier Benchmark Suite (BigCodeBench-Hard 148)")
    ap.add_argument("--url", default="http://127.0.0.1:4469")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--split", default="v0.1.4")
    ap.add_argument("--prompt-mode", choices=("instruct", "complete"), default="instruct")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--thinking-budget", type=int, default=1280)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--sandbox-timeout", type=float, default=15.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="Parallel HTTP workers (default 1 = sequential)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="hardbench_bcb_hard.json")
    ap.add_argument("--compare", default="")
    ap.add_argument("--markdown-table", default="")
    ap.add_argument("--prewarm-cache", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    rows = fetch_bigcodebench_hard(split=args.split, limit=args.limit)
    print(f"[load] bigcodebench_hard ({args.split}): {len(rows)} tasks", flush=True)
    if args.prewarm_cache:
        print("[prewarm] cache ready!", flush=True)
        return 0

    partial_path = args.out + ".partial.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if args.resume and os.path.exists(partial_path):
        with open(partial_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    if not rec.get("error"):
                        done_map[rec["task_id"]] = rec
        print(f"[resume] loaded {len(done_map)} completed tasks", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    records: list[dict[str, Any]] = []
    t0 = time.time()
    with open(partial_path, "a", encoding="utf-8") as pf:
        if args.workers <= 1:
            for idx, row in enumerate(rows, 1):
                tid = str(row["task_id"])
                if tid in done_map:
                    records.append(done_map[tid])
                    continue
                rec = evaluate_task(args, row)
                records.append(rec)
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pf.flush()
                if idx % 10 == 0 or idx == len(rows):
                    acc = 100.0 * sum(1 for x in records if x["pass"]) / len(records)
                    print(f"  [{idx:3d}/{len(rows)}] bcb_hard acc={acc:5.1f}% last={'PASS' if rec['pass'] else 'FAIL'} out={rec['out_tokens']:4d} tps={rec['decode_tps']:.1f}", flush=True)
        else:
            committed: dict[int, dict[str, Any]] = {}
            for pos, row in enumerate(rows):
                tid = str(row["task_id"])
                if tid in done_map:
                    committed[pos] = done_map[tid]
            pending = [
                (pos, row) for pos, row in enumerate(rows)
                if str(row["task_id"]) not in done_map
            ]
            progress_n = [len(committed)]

            def _handle_parallel(pos: int, row: dict[str, Any], rec: dict[str, Any]) -> None:
                committed[pos] = rec
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pf.flush()
                progress_n[0] += 1
                if progress_n[0] % 10 == 0 or progress_n[0] == len(rows):
                    acc = 100.0 * sum(1 for x in committed.values() if x["pass"]) / max(1, len(committed))
                    print(f"  [{progress_n[0]:3d}/{len(rows)}] bcb_hard acc={acc:5.1f}% last={'PASS' if rec['pass'] else 'FAIL'} out={rec['out_tokens']:4d} tps={rec['decode_tps']:.1f}", flush=True)

            par_results = _run_parallel_pending(
                pending,
                lambda pos, row: evaluate_task(args, row),
                _handle_parallel,
                args.workers,
            )
            committed.update(par_results)
            records = [committed[i] for i in sorted(committed)]

    n = max(1, len(records))
    tps_vals = [x["decode_tps"] for x in records if x.get("decode_tps", 0) > 0]
    spec_vals = [x["spec_avg"] for x in records if x.get("spec_avg", 0) > 0]
    summary = {
        "bigcodebench_hard": {
            "n": len(records),
            "errors": sum(1 for x in records if x.get("error")),
            "acc": round(100.0 * sum(1 for x in records if x["pass"]) / n, 2),
            "avg_out": round(sum(x.get("out_tokens", 0) for x in records) / n, 1),
            "avg_think": round(sum(x.get("think_tokens", 0) for x in records) / n, 1),
            "cap_pct": round(100.0 * sum(1 for x in records if x.get("finish_reason") == "length") / n, 2),
            "decode_tps": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else 0.0,
            "spec_avg": round(sum(spec_vals) / len(spec_vals), 2) if spec_vals else 0.0,
        }
    }
    out_obj = {
        "meta": {
            "label": args.label, "url": args.url, "model": args.model, "split": args.split,
            "prompt_mode": args.prompt_mode, "reasoning_effort": args.reasoning_effort,
            "thinking_budget": args.thinking_budget, "wall_s": round(time.time() - t0, 1),
        },
        "summary": summary,
        "items": records,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    runs = [json.load(open(p.strip(), encoding="utf-8")) for p in args.compare.split(",") if p.strip() and os.path.exists(p.strip())]
    runs.append(out_obj)
    md = render_markdown_table(runs)
    print("\n" + md, flush=True)
    if args.markdown_table:
        with open(args.markdown_table, "w", encoding="utf-8") as f:
            f.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
