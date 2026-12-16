#!/usr/bin/env python3
"""
C3 student rollouts for Tier-2 OPSDC from any OpenAI-compatible endpoint.

The student = base + Tier-1 (C2) LoRA. IMPORTANT: the local nefon engine applies only the
QSA part of a PEFT LoRA and silently drops the shared_expert gate/up/down tensors, so the
rollouts must come from a server that applies the FULL adapter (vLLM / SGLang with the PEFT
adapter, or a merged BF16 checkpoint), e.g. on the Colab G4 (see scripts/colab_run_c3_opsdc.py
C3_GENERATE=1). This script is endpoint-agnostic: only `/v1/chat/completions` is used.

Input : training/tier2_prompts.jsonl ({id, prompt, system, hint, category, verify, ...})
Output: JSONL rows {id, prompt_id, prompt, system, response, reasoning, hint, category, slice,
        lang, finish_reason, completion_tokens, correct, sample}
        `response` is the visible answer; `reasoning` the think text (separate field or split
        from inline <think>...</think>). Resumable: rows whose id already exists are skipped.

  python training/generate_tier2_rollouts.py --url http://127.0.0.1:8000 --model c2 \\
      --prompts training/tier2_prompts.jsonl --out /content/tier2_rollouts.jsonl --n 2
  python training/generate_tier2_rollouts.py --dry-run          # mock server, no network
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "eval"))

THINK_O, THINK_C = "<think>", "</think>"


def log(msg):
    print(msg, flush=True)


def read_jsonl(path):
    rows = []
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
    return rows


def split_reasoning(message: dict):
    """OpenAI-style message -> (reasoning, content). Handles reasoning_content / reasoning fields
    (vLLM/SGLang reasoning parsers) and inline <think> blocks (no parser)."""
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if not reasoning and THINK_C in content:
        pre, content = content.split(THINK_C, 1)
        reasoning = pre.replace(THINK_O, "", 1)
    elif not reasoning and content.lstrip().startswith(THINK_O):
        reasoning, content = content.lstrip()[len(THINK_O):], ""
    return reasoning.strip(), content.strip()


def parse_completion(resp: dict):
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    reasoning, content = split_reasoning(msg)
    usage = resp.get("usage") or {}
    return {"reasoning": reasoning, "response": content, "finish_reason": choice.get("finish_reason"),
            "completion_tokens": usage.get("completion_tokens")}


class OpenAIClient:
    def __init__(self, url, model, api_key="", timeout=900, extra_body=None):
        self.url = url.rstrip("/")
        if not self.url.endswith("/v1"):
            self.url += "/v1"
        self.model, self.timeout, self.extra = model, timeout, dict(extra_body or {})
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def chat(self, system, prompt, temperature, top_p, max_tokens, seed):
        import requests
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.model, "messages": msgs, "temperature": temperature, "top_p": top_p,
                "max_tokens": max_tokens, "seed": seed, "stream": False, **self.extra}
        last = None
        for attempt in range(4):
            try:
                r = requests.post(f"{self.url}/chat/completions", json=body, headers=self.headers,
                                  timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}: {r.text[:200]}"
            except Exception as e:  # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
            time.sleep(3 * (attempt + 1))
        raise RuntimeError(last)


class MockClient:
    """Offline stand-in exercising every response shape the parser must handle."""

    def __init__(self):
        self.i = 0
        self.lock = threading.Lock()

    def chat(self, system, prompt, temperature, top_p, max_tokens, seed):
        with self.lock:
            self.i += 1
            k = self.i
        shapes = [
            {"content": "\\boxed{42}", "reasoning_content": "6*7=42"},
            {"content": "<think>\nshort\n</think>\n\n\\boxed{42}"},
            {"content": "\\boxed{42}", "reasoning": "via reasoning field"},
            {"content": "<think>\nrunaway " + "x " * 20},
        ]
        msg = shapes[k % len(shapes)]
        finish = "length" if msg["content"].startswith("<think>\nrunaway") else "stop"
        return {"choices": [{"message": msg, "finish_reason": finish}], "usage": {"completion_tokens": 7 + k}}


def verify(row, content):
    try:
        if row.get("verify") == "math" and row.get("answer"):
            from eval_heldout_gate_v2 import grade_math
            return bool(grade_math(content, row["answer"]))
        if row.get("verify") == "code_assert" and row.get("tests"):
            from eval_heldout_gate_v2 import check_py
            return bool(check_py(content, row.get("setup", ""), row["tests"]))
    except Exception:  # noqa: BLE001
        return None
    return None


def run(args, client):
    prompts = read_jsonl(args.prompts)
    if args.categories:
        keep = set(args.categories.split(","))
        prompts = [p for p in prompts if p.get("category") in keep]
    if args.limit:
        prompts = prompts[: args.limit]
    done = {r.get("id") for r in read_jsonl(args.out)}
    jobs = [(p, k) for p in prompts for k in range(args.n) if f"{p['id']}_r{k}" not in done]
    log(f"[gen] prompts={len(prompts)} n={args.n} -> {len(jobs)} pending ({len(done)} already done) "
        f"| T={args.temperature} top_p={args.top_p}")
    stats = {"ok": 0, "empty": 0, "truncated": 0, "errors": 0, "correct": 0, "verified": 0}
    lock = threading.Lock()
    t0 = time.time()

    def one(p, k):
        max_tokens = min(int(p.get("max_tokens") or args.max_tokens), args.max_tokens)
        resp = client.chat(p.get("system", ""), p["prompt"], args.temperature, args.top_p, max_tokens,
                           args.seed + k)
        out = parse_completion(resp)
        return p, k, out

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(one, p, k) for p, k in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                p, k, out = fut.result()
            except Exception as e:  # noqa: BLE001
                with lock:
                    stats["errors"] += 1
                log(f"  [WARN] {type(e).__name__}: {e}")
                continue
            if not (out["response"] or out["reasoning"]):
                stats["empty"] += 1
                continue
            truncated = out["finish_reason"] == "length"
            if truncated:
                stats["truncated"] += 1
                if args.drop_truncated:
                    continue
            correct = None if truncated else verify(p, out["response"])
            row = {"id": f"{p['id']}_r{k}", "prompt_id": p["id"], "prompt": p["prompt"],
                   "system": p.get("system", ""), "response": out["response"], "reasoning": out["reasoning"],
                   "hint": p.get("hint", ""), "category": p.get("category", "unknown"),
                   "slice": p.get("slice", ""), "lang": p.get("lang", ""),
                   "finish_reason": out["finish_reason"], "completion_tokens": out["completion_tokens"],
                   "correct": correct, "sample": k}
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                stats["ok"] += 1
                if correct is not None:
                    stats["verified"] += 1
                    stats["correct"] += int(correct)
            if i % args.log_every == 0 or i == len(futs):
                el = time.time() - t0
                log(f"  [gen] {i}/{len(futs)} ok={stats['ok']} trunc={stats['truncated']} err={stats['errors']} "
                    f"acc={stats['correct']}/{stats['verified']} | {i / max(el, 1e-6):.2f} req/s")
    log(f"[gen] DONE {stats} -> {args.out}")
    return stats


def dry_run():
    assert split_reasoning({"content": "<think>\na\n</think>\n\nb"}) == ("a", "b")
    assert split_reasoning({"content": "b", "reasoning_content": "a"}) == ("a", "b")
    assert split_reasoning({"content": "b"}) == ("", "b")
    assert split_reasoning({"content": "<think>unterminated"}) == ("unterminated", "")
    with tempfile.TemporaryDirectory() as td:
        prompts = os.path.join(td, "p.jsonl")
        out = os.path.join(td, "r.jsonl")
        with open(prompts, "w", encoding="utf-8") as f:
            for i in range(3):
                f.write(json.dumps({"id": f"p{i}", "prompt": "What is 6*7?", "hint": "42", "category": "math",
                                    "verify": "math", "answer": "42", "max_tokens": 64}) + "\n")
        ns = argparse.Namespace(prompts=prompts, out=out, n=2, temperature=0.7, top_p=0.95, max_tokens=128,
                                seed=0, concurrency=2, drop_truncated=False, categories="", limit=0, log_every=100)
        s1 = run(ns, MockClient())
        rows = read_jsonl(out)
        assert s1["ok"] == 6 and len(rows) == 6 and all(r["hint"] == "42" for r in rows)
        assert any(r["finish_reason"] == "length" and r["correct"] is None for r in rows)
        s2 = run(ns, MockClient())  # resume: nothing left to do
        assert s2["ok"] == 0 and len(read_jsonl(out)) == 6
        # The trainer accepts these rows (reasoning split, hint carried).
        sys.path.insert(0, _HERE)
        from train_opsdc_tier2 import normalize_rollout_row
        norm = [normalize_rollout_row(r, i) for i, r in enumerate(rows)]
        assert all(n and n["hint"] == "42" for n in norm)
        assert any(n["truncated"] for n in norm)
    log("[Self-test] response parsing (reasoning_content / reasoning / inline think / truncated), "
        "mock generation, resume, trainer compatibility: OK")
    log("DRY-RUN OK")


def main():
    ap = argparse.ArgumentParser(description="Generate C3 student rollouts from an OpenAI-compatible endpoint.")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="c2")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--prompts", default=os.path.join(_HERE, "tier2_prompts.jsonl"))
    ap.add_argument("--out", default=os.path.join(_HERE, "tier2_rollouts.jsonl"))
    ap.add_argument("--n", type=int, default=2, help="rollouts per prompt")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=3072, help="upper cap; rows may set a lower max_tokens")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--drop-truncated", action="store_true")
    ap.add_argument("--categories", default="", help="comma list filter, e.g. math,code")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--extra-body", default="", help="JSON merged into every request body")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--mock", action="store_true", help="use the offline mock server")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
        return
    client = MockClient() if args.mock else OpenAIClient(
        args.url, args.model, args.api_key, args.timeout, json.loads(args.extra_body) if args.extra_body else None)
    stats = run(args, client)
    if stats["ok"] == 0 and stats["errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
