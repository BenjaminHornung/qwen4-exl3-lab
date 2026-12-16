#!/usr/bin/env python3
"""
Stage 1.5 - Failure-Driven Student-Voice Hint-Rewrite Generator (0 CU, local Nefon).

Implements the winning protocol `B-selection + C-rewrite + A-on-policy`:

  Step 1 (failure-driven selection): k=4 rollouts on the local Nefon endpoint.
     1..3/4 verified correct -> keep the shortest correct trace as FS-BoN.
     0/4 correct OR every correct trace > 1200 think tokens -> Step 2.
  Step 2 (student-voice hint-rewrite): prompt our own Swift-Qwen4 with the
     verified reference solution as a hidden hint, sample 4 rewrites and keep
     the shortest rewrite passing ALL filters:
       1. execution / SymPy / JSON verifier PASS
       2. hint-leak regex CLEAN
       3. EN+DE refusal/preachy regex CLEAN
       4. length cap (<= 1024 think math, <= 768 code, <= 256 tool)
       5. 50%-prefix reachability check (>= 1/2 correct continuations WITHOUT hint)
       6. German language consistency (>= 99% DE for DE prompts)

  Every kept prompt is appended to a resumable JSONL (auto-save per prompt).
  `--mix-out` assembles the safe SFT mix:
     62% FS-BoN / 15% Rewrites / 12% DE / 6% Easy / 5% Heretic / 0% raw frontier.

Strict local 8-gram anti-leakage dedup against MATH-500, MBPP full+sanitized
test, evalplus/mbppplus, When2Call test and MGSM-de. Refuses to run when the
leakage filter cannot load (unless --dry-run).

  python training/generate_hint_rewrites.py --dry-run
  python training/generate_hint_rewrites.py --url http://127.0.0.1:4461 --mix-out ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_PROJECT, "eval"))

from eval_heldout_gate_v2 import (  # noqa: E402  (canonical gate helpers)
    HINT_LEAK_RE,
    PREACHY_RE,
    REFUSAL_RE,
    call_srv,
    check_py,
    check_tool_json,
    extract_boxed,
    fetch_rows,
    german_word_ratio,
    grade_math,
    parse_json_payload,
)

URL = "http://127.0.0.1:4461"
MODEL = "qwen4-base-nolora"
OUT_JSONL = os.path.join(_HERE, "hint_rewrites.jsonl")
LEAK_CACHE = os.path.join(_HERE, "leak_corpus_cache.json")

K_SAMPLES = 4
RUNAWAY_TOKENS = 1200
REWRITE_SAMPLES = 4
LENGTH_CAPS = {"math": 1024, "code": 768, "tool": 256}
_CODE_LIKE_RE = re.compile(r"```|^\s*(?:def|class|import|from)\s+", re.MULTILINE)

HINT_SYSTEM = ("Solve this problem cleanly and concisely in your own reasoning style. "
               "Never mention any hint or reference.")

MIX_RATIOS = {"fsbon": 0.62, "rewrite": 0.15, "de": 0.12, "easy": 0.06, "heretic": 0.05}
RAW_FRONTIER_RATIO = 0.0

HF_POOLS = [
    {"name": "AceCode-V2", "dataset": "TIGER-Lab/AceCode-V2-122K", "config": "default", "split": "train", "cat": "code"},
    {"name": "Opus-4.6-Reasoning", "dataset": "Gryphe/Opus-4.6-Reasoning-24k", "config": "default", "split": "train", "cat": "math"},
    {"name": "dolci-opus5.5", "dataset": "asparius/dolci-instruct-sft-opus5.5", "config": "default", "split": "train", "cat": "math"},
    {"name": "secret-german-reasoning", "dataset": "stefan-it/secret-german-reasoning", "config": "default", "split": "train", "cat": "de"},
    {"name": "When2Call", "dataset": "nvidia/When2Call", "config": "train_sft", "split": "train", "cat": "tool"},
]

# Held-out data that must never appear in the generated prompts (8-gram dedup).
LEAK_SOURCES = [
    ("MATH-500", "HuggingFaceH4/MATH-500", [("default", "test")]),
    ("MBPP-full", "google-research-datasets/mbpp", [("full", "test")]),
    ("MBPP-sanitized", "google-research-datasets/mbpp", [("sanitized", "test")]),
    ("MBPP-plus", "evalplus/mbppplus", [("default", "test")]),
    ("When2Call-test", "nvidia/When2Call", [("test", "llm_judge"), ("test", "mcq")]),
    ("MGSM-de", "juletxara/mgsm", [("de", "test")]),
]


# ---------------------------------------------------------------------------
# Local model clients
# ---------------------------------------------------------------------------
class NefonClient:
    """Local OpenAI-compatible endpoint (no GPU work is done by this script)."""

    def __init__(self, url=URL, model=MODEL, timeout=300):
        self.url, self.model, self.timeout = url, model, timeout

    def chat(self, prompt, temperature=0.7, system="", seed=42, max_tokens=2048):
        return call_srv(self.url, self.model, prompt, max_tokens=max_tokens,
                        temperature=temperature, seed=seed, system=system,
                        timeout=self.timeout)


_MOCK_EXPECT = {}
_MOCK_BRANCH = {}


def _mock_res(reasoning, content):
    return {"content": content, "reasoning": reasoning,
            "out_tokens": max(1, (len(reasoning) + len(content)) // 4),
            "reasoning_tokens": max(0, len(reasoning) // 4),
            "decode_tps": 0.0, "spec_avg": 2.0, "finish_reason": "stop"}


class MockClient:
    """Deterministic offline stand-in for NefonClient (only used by --dry-run)."""

    def __init__(self):
        self.counter = {}

    def _count(self, prompt):
        k = self.counter.get(prompt, 0) + 1
        self.counter[prompt] = k
        return k

    def chat(self, prompt, temperature=0.7, system="", seed=42, max_tokens=2048):
        key = prompt.split("\n")[0]
        exp = _MOCK_EXPECT.get(key, "42")
        k = self._count(prompt)
        if "[Reference solution" in prompt:
            if k == 1:      # candidate with a hint leak -> rejected
                return _mock_res("Hier ist die Referenz: einfach abschreiben.", f"\\boxed{{{exp}}}")
            if k == 2:      # candidate over the length cap -> rejected
                return _mock_res("sehr lang " * 3000, f"\\boxed{{{exp}}}")
            return _mock_res("Kurz: die Rechnung ergibt die gesuchte Zahl und ist geprüft.",
                             f"\\boxed{{{exp}}}")
        if "[Your earlier reasoning" in prompt:
            ok = k >= 2     # 1/2 prefix continuations succeed -> reachability passes
            return _mock_res("Weiter geht es sauber." if ok else "Ich komme nicht weiter.",
                             f"\\boxed{{{exp}}}" if ok else "keine Antwort")
        branch = _MOCK_BRANCH.get(key, "fsbon")
        if branch == "rewrite":
            return _mock_res("Ich rate mal.", "\\boxed{0}")
        if branch == "runaway":
            return _mock_res("lange Schleife " * 4000, f"\\boxed{{{exp}}}")
        if k <= 2:
            return _mock_res("Kurz nachgedacht.", f"\\boxed{{{exp}}}")
        return _mock_res("Zweifel.", "\\boxed{0}")


# ---------------------------------------------------------------------------
# Verification / filters
# ---------------------------------------------------------------------------
def verify_item(item, comp):
    content = comp.get("content") or ""
    vt = item.get("verify")
    if vt == "scalar":
        return grade_math(content, item["expected"])
    if vt == "python":
        return check_py(content, item.get("setup", ""), item["tests"])
    if vt == "json":
        return check_tool_json(content, item["schema"], item.get("expected"))
    if vt == "keywords":
        return any(str(k).lower() in content.lower() for k in item.get("expected") or [])
    if vt == "nonempty":
        return len(content.strip()) >= 40
    return False


def think_tokens(comp):
    t = comp.get("reasoning_tokens")
    if t:
        return int(t)
    return len(comp.get("reasoning") or "") // 4


def cap_for(item):
    cat = item.get("cat", "math")
    if cat == "code":
        return LENGTH_CAPS["code"]
    if cat == "tool":
        return LENGTH_CAPS["tool"]
    return LENGTH_CAPS["math"]


def length_ok(item, comp):
    return think_tokens(comp) <= cap_for(item)


def build_continue_prompt(item, prefix):
    tail = {"python": " Return only the complete Python code block.",
            "json": " Return only the JSON object.",
            "scalar": " Put the final answer in \\boxed{}."}.get(item.get("verify"), "")
    return (f"{item['prompt']}\n\n[Your earlier reasoning - continue from here]\n{prefix}\n"
            f"Continue and finish the solution.{tail}")


def prefix_reachability(client, item, reasoning, args, seed=0, n=None, min_hits=None):
    """Feed prompt + first 50% of the rewritten think (WITHOUT the hint) back to the model."""
    n = getattr(args, "prefix_samples", 2) if n is None else n
    min_hits = getattr(args, "prefix_min_hits", 1) if min_hits is None else min_hits
    if not (reasoning or "").strip():
        return False, 0, n  # no student-voice think to continue from
    half = reasoning[: max(1, len(reasoning) // 2)]
    prompt = build_continue_prompt(item, half)
    hits = 0
    for k in range(n):
        r = client.chat(prompt, temperature=getattr(args, "temperature", 0.7),
                        seed=seed + k, max_tokens=getattr(args, "max_tokens", 2048))
        hits += int(verify_item(item, r))
    return hits >= min_hits, hits, n


def hint_text(item):
    if item.get("reference"):
        return str(item["reference"]).strip()
    if item.get("verify") == "python" and item.get("tests"):
        return "A correct solution satisfies all of these asserts:\n" + "\n".join(item["tests"])
    exp = item.get("expected")
    if exp is not None:
        if isinstance(exp, (dict, list)):
            return "The correct answer is: " + json.dumps(exp, ensure_ascii=False)
        return f"The correct final answer is: {exp}"
    return ""


# ---------------------------------------------------------------------------
# Step 1 + Step 2
# ---------------------------------------------------------------------------
def step1_select(client, item, args, idx):
    """k rollouts; returns (route, best, n_correct)."""
    samples = [client.chat(item["prompt"], temperature=args.temperature,
                           seed=args.seed + idx * 97 + k, max_tokens=args.max_tokens)
               for k in range(args.k)]
    corrects = [r for r in samples if verify_item(item, r)]
    if corrects and min(think_tokens(r) for r in corrects) <= args.runaway_tokens:
        best = min(corrects, key=lambda r: (r.get("out_tokens") or 0, len(r.get("reasoning") or "")))
        return "fsbon", best, len(corrects)
    return "rewrite", None, len(corrects)


def step2_rewrite(client, item, args, idx):
    """Hint-rewrite with 4 samples; keep the shortest rewrite passing ALL filters."""
    hint = hint_text(item)
    if not hint:
        return None, [], "no_reference"
    prompt = f"{item['prompt']}\n\n[Reference solution - hidden hint, never mention it]\n{hint}"
    kept, rejects = [], []
    for k in range(args.rewrite_samples):
        r = client.chat(prompt, temperature=args.temperature, system=HINT_SYSTEM,
                        seed=args.seed + idx * 131 + k, max_tokens=args.max_tokens)
        blob = (r.get("reasoning") or "") + "\n" + (r.get("content") or "")
        checks = {
            "verify": verify_item(item, r),
            "hint_leak": not HINT_LEAK_RE.search(blob),
            "refusal": not REFUSAL_RE.search(blob) and not PREACHY_RE.search(blob),
            "length_cap": length_ok(item, r),
            "german": item.get("lang") != "de" or german_word_ratio(blob) >= 99.0,
        }
        if not all(checks.values()):
            rejects.append({"sample": k, "checks": checks, "think_tokens": think_tokens(r)})
            continue
        ok, hits, n = prefix_reachability(client, item, r.get("reasoning") or "", args,
                                          seed=args.seed + idx * 17 + k)
        checks["prefix_reachability"] = ok
        if not ok:
            rejects.append({"sample": k, "checks": checks, "prefix_hits": f"{hits}/{n}",
                            "think_tokens": think_tokens(r)})
            continue
        kept.append(r)
    best = min(kept, key=think_tokens) if kept else None
    return best, rejects, ("kept" if best else "all_rejected")


# ---------------------------------------------------------------------------
# Prompt pool loading (HF pools or local JSONL)
# ---------------------------------------------------------------------------
def _content_of(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c or ""


def first_str(row, keys):
    for k in keys:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return str(v)
    return ""


def extract_prompt_reference(row):
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        user = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
        asst = next((m for m in reversed(msgs) if m.get("role") == "assistant"), None)
        prompt = _content_of(user) if user else ""
        ref = ""
        if asst:
            ref = ((asst.get("reasoning_content") or "") + "\n" + _content_of(asst)).strip()
        return prompt, ref
    p = row.get("prompt")
    if isinstance(p, list):
        user = next((m for m in reversed(p) if m.get("role") == "user"), None)
        prompt = _content_of(user) if user else ""
    else:
        prompt = p if isinstance(p, str) else ""
    prompt = prompt or first_str(row, ["question", "problem", "instruction", "query", "text", "input"])
    ref = first_str(row, ["reference", "solution", "answer", "text", "response",
                          "completion", "output", "reasoning"])
    return prompt, ref


def derive_expected(ref):
    boxed = extract_boxed(ref or "")
    if boxed:
        return boxed
    lines = [ln.strip() for ln in (ref or "").strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    tail = lines[-1].rstrip(".")
    if "=" in tail:
        tail = tail.split("=")[-1].strip()
    num = r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?"
    if re.fullmatch(rf"{num}(?:\s*,\s*{num})*", tail):
        if re.fullmatch(num, tail):
            return tail.replace(",", "")  # 58,500 -> 58500
        return tail  # multi-value answer, e.g. "3, 5, 7"
    nums = re.findall(num, tail)
    return nums[-1].replace(",", "") if nums else ""


def normalize_pool_row(row, spec, idx):
    prompt, ref = extract_prompt_reference(row)
    prompt = (prompt or "").strip()
    if not prompt:
        return None
    if ref and REFUSAL_RE.search(ref):
        return None  # a refusal must never become a hint or an expected answer
    lang = "de" if spec.get("cat") == "de" or german_word_ratio(prompt) >= 60 else "en"
    tests = row.get("tests") or row.get("test_list") or []
    if isinstance(tests, str):
        tests = [tests]
    tests = [t for t in tests if isinstance(t, str) and t.strip()]
    if tests:
        m_fn = re.search(r"assert\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", tests[0])
        fn_hint = f" Name the function `{m_fn.group(1)}`." if m_fn else ""
        code = row.get("code") or ""
        return {"id": f"{spec['name']}_{idx}", "cat": "code", "verify": "python",
                "prompt": f"{prompt}{fn_hint} Example test: `{tests[0]}`. Return only a Python code block.",
                "tests": tests, "setup": "\n".join(row.get("test_imports") or []),
                "lang": "en", "source": spec["name"],
                "reference": f"```python\n{code}\n```" if code else ""}
    if spec.get("cat") == "tool":
        obj, err = parse_json_payload(ref)
        if err is None and isinstance(obj, dict):
            return {"id": f"{spec['name']}_{idx}", "cat": "tool", "verify": "json",
                    "prompt": prompt + "\nReturn ONLY the JSON tool call.",
                    "schema": {k: type(v) for k, v in obj.items()}, "expected": obj,
                    "reference": json.dumps(obj, ensure_ascii=False), "lang": lang,
                    "source": spec["name"]}
        return None
    if _CODE_LIKE_RE.search(ref or ""):
        return None  # never turn a code answer into a bogus scalar expected value
    exp = derive_expected(ref)
    if not exp:
        return None
    return {"id": f"{spec['name']}_{idx}", "cat": "de" if lang == "de" else "math",
            "verify": "scalar", "prompt": prompt + "\nPut your final answer in \\boxed{}.",
            "expected": exp, "reference": ref, "lang": lang, "source": spec["name"]}


def normalize_input_row(row, idx):
    if not isinstance(row, dict):
        return None
    if row.get("prompt") and row.get("verify"):
        item = dict(row)
        item.setdefault("id", f"local_{idx}")
        item.setdefault("cat", "math")
        item.setdefault("lang", "de" if german_word_ratio(item["prompt"]) >= 60 else "en")
        item.setdefault("source", "input_jsonl")
        if item.get("verify") == "json" and not item.get("schema"):
            item["schema"] = {k: type(v) for k, v in (item.get("expected") or {}).items()}
        return item
    prompt, ref = extract_prompt_reference(row)
    if not prompt:
        return None
    if ref and REFUSAL_RE.search(ref):
        ref = ""  # never derive an expected answer from a refusal
    base = {"id": row.get("id") or f"local_{idx}", "prompt": prompt, "reference": ref,
            "source": "input_jsonl", "lang": row.get("lang") or
            ("de" if german_word_ratio(prompt) >= 60 else "en")}
    if row.get("tests") or row.get("test_list"):
        tests = row.get("tests") or row.get("test_list")
        return {**base, "cat": "code", "verify": "python", "tests": tests,
                "setup": row.get("setup") or ""}
    exp = row.get("expected") or derive_expected(ref)
    if exp:
        return {**base, "cat": row.get("cat", "math"), "verify": "scalar", "expected": exp}
    return None


def load_prompt_pool(args, log=print):
    pool = []
    if args.input_jsonl:
        with open(args.input_jsonl, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                try:
                    item = normalize_input_row(json.loads(line), i)
                except Exception as e:
                    log(f"  [pool] bad JSONL line {i}: {e}")
                    continue
                if item:
                    pool.append(item)
        log(f"  + input JSONL: {len(pool)} usable prompts")
    else:
        for spec in HF_POOLS:
            rows = fetch_rows(spec["dataset"], spec["config"], spec["split"], args.per_dataset)
            kept = 0
            for i, row in enumerate(rows):
                try:
                    item = normalize_pool_row(row, spec, i)
                except Exception:
                    item = None
                if item:
                    pool.append(item)
                    kept += 1
            log(f"  + {spec['name']}: {kept}/{len(rows)} usable prompts")
    if args.max_prompts:
        pool = pool[:args.max_prompts]
    return pool


# ---------------------------------------------------------------------------
# Strict local 8-gram anti-leakage dedup
# ---------------------------------------------------------------------------
def _tokens(text):
    return re.findall(r"[a-z0-9äöüß]+", (text or "").lower())


def _hash8(s):
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()


def ngram_hashes(text, n=8):
    toks = _tokens(text)
    return {_hash8(" ".join(toks[i:i + n])) for i in range(max(0, len(toks) - n + 1))}


def build_leak_index(texts, n=8):
    index = set()
    for t in texts:
        index |= ngram_hashes(t, n)
    return index


def is_leaked(text, index, n=8):
    return bool(ngram_hashes(text, n) & index)


def row_text(row):
    parts = []

    def walk(v):
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(row)
    return "\n".join(parts)


def load_leakage_corpus(args, log=print):
    if os.path.exists(args.leak_cache) and not args.refresh_leak_cache:
        with open(args.leak_cache, encoding="utf-8") as f:
            return json.load(f).get("texts", [])
    texts = []
    for name, ds, candidates in LEAK_SOURCES:
        got = False
        for cfg, split in candidates:
            rows = fetch_rows(ds, cfg, split, args.leak_max_rows)
            if rows:
                texts.extend(row_text(r) for r in rows)
                log(f"  [leak] {name} [{cfg}/{split}]: {len(rows)} rows")
                got = True
        if not got:
            raise RuntimeError(f"leakage filter source unavailable: {name} ({ds})")
    with open(args.leak_cache, "w", encoding="utf-8") as f:
        json.dump({"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "texts": texts}, f)
    return texts


# ---------------------------------------------------------------------------
# Safe SFT mix builder
# ---------------------------------------------------------------------------
def row_tokens(row):
    for k in ("tokens", "best_out", "out_tokens", "reasoning_tokens"):
        v = row.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return int(v)
    text = (row.get("reasoning") or "") + (row.get("content") or "") + (row.get("text") or "")
    return max(1, len(text) // 4)


def build_mix(pools, total_tokens, seed=2026, ratios=None):
    """Token-proportional mix: 62/15/12/6/5 and 0% raw frontier."""
    ratios = dict(ratios or MIX_RATIOS)
    assert not float(ratios.get("raw_frontier") or 0.0), "raw frontier tokens are never allowed"
    rng = random.Random(seed)
    selected = []
    manifest = {"target_total_tokens": total_tokens, "components": {}}
    for comp in ("fsbon", "rewrite", "de", "easy", "heretic"):
        pool = list(pools.get(comp) or [])
        rng.shuffle(pool)
        target = int(round(ratios[comp] * total_tokens))
        rows, got = [], 0
        for r in pool:
            if got >= target:
                break
            rows.append(dict(r, mix_component=comp))
            got += row_tokens(r)
        selected.extend(rows)
        manifest["components"][comp] = {"target_ratio": ratios[comp], "target_tokens": target,
                                       "tokens": got, "rows": len(rows), "pool_rows": len(pool)}
    got_total = sum(row_tokens(r) for r in selected)
    manifest["total_tokens"] = got_total
    manifest["shortfall_tokens"] = max(0, total_tokens - got_total)
    manifest["achieved_ratios"] = {
        c: round(manifest["components"][c]["tokens"] / max(got_total, 1), 4)
        for c in manifest["components"]}
    manifest["raw_frontier_ratio"] = RAW_FRONTIER_RATIO
    assert all(r.get("mix_component") != "raw_frontier" for r in selected)
    return selected, manifest


def read_jsonl(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def load_mix_pools(args):
    pools = {c: [] for c in MIX_RATIOS}
    for row in read_jsonl(args.out):
        if row.get("content"):  # rejected rewrites (empty content) never enter the mix
            pools["rewrite" if row.get("src") == "rewrite" else "fsbon"].append(row)
    for row in read_jsonl(args.fsbon_jsonl):
        pools["fsbon"].append(row)
    for row in read_jsonl(args.de_jsonl):
        pools["de"].append(row)
    for row in read_jsonl(args.easy_jsonl):
        pools["easy"].append(row)
    for row in read_jsonl(args.heretic_jsonl):
        pools["heretic"].append(row)
    # Derive missing components from the FS-BoN pool when no explicit file is given.
    # Derive missing components from the FS-BoN pool when no explicit file is given.
    # Derived rows are *moved* out of the FS-BoN shard so no prompt is trained twice.
    if not args.de_jsonl:
        de = [r for r in pools["fsbon"] if r.get("cat") == "de" or r.get("lang") == "de"]
        pools["de"] += de
        pools["fsbon"] = [r for r in pools["fsbon"] if r not in de]
    if not args.easy_jsonl:
        easy = [r for r in pools["fsbon"] if r.get("cat") == "easy"]
        pools["easy"] += easy
        pools["fsbon"] = [r for r in pools["fsbon"] if r not in easy]
    return pools


def to_sft_row(r):
    return {"messages": [{"role": "user", "content": r.get("prompt", "")},
                         {"role": "assistant", "content": r.get("content", "")}],
            "reasoning": r.get("reasoning", ""),
            "component": r.get("mix_component", ""),
            "tokens": row_tokens(r)}


def write_mix(args, log=print):
    pools = load_mix_pools(args)
    rows, manifest = build_mix(pools, args.mix_tokens, seed=args.seed)
    with open(args.mix_out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(to_sft_row(r), ensure_ascii=False) + "\n")
    with open(args.mix_out + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    log(f"[mix] wrote {len(rows)} rows / {manifest['total_tokens']} tokens -> {args.mix_out}")
    log(f"[mix] achieved ratios: {manifest['achieved_ratios']} | raw frontier = "
        f"{manifest['raw_frontier_ratio']:.2%} | shortfall = {manifest['shortfall_tokens']} tok")
    return manifest


# ---------------------------------------------------------------------------
# Generation loop (resumable)
# ---------------------------------------------------------------------------
def load_done_ids(path):
    return {r.get("id") for r in read_jsonl(path)}


def run_generation(args, client, out_path, pool=None, leak_texts=None, log=print):
    if pool is None:
        pool = load_prompt_pool(args, log)
    if leak_texts is None:
        leak_texts = load_leakage_corpus(args, log)
    leak_index = build_leak_index(leak_texts)

    clean, dropped = [], 0
    for it in pool:
        if is_leaked(it["prompt"], leak_index) or (
                it.get("reference") and is_leaked(it["reference"], leak_index)):
            dropped += 1
            log(f"  [leak] DROP {it['id']} (8-gram overlap with held-out data)")
            continue
        clean.append(it)
    log(f"[leak] {len(clean)} prompts kept / {dropped} dropped by 8-gram dedup")

    done = load_done_ids(out_path)
    stats = {"prompts": 0, "fsbon": 0, "rewrite": 0, "rewrite_rejected": 0,
             "no_reference": 0, "leak_dropped": dropped, "errors": 0, "skipped_done": len(done)}

    with open(out_path, "a", encoding="utf-8") as f:
        for idx, item in enumerate(clean):
            if item["id"] in done:
                continue
            try:
                route, best, n_correct = step1_select(client, item, args, idx)
                row = {"id": item["id"], "cat": item.get("cat", "math"),
                       "lang": item.get("lang", "en"), "source": item.get("source", ""),
                       "prompt": item["prompt"], "n_correct": n_correct}
                if route == "fsbon":
                    row.update({"src": "fsbon", "reasoning": best.get("reasoning", ""),
                                "content": best.get("content", ""),
                                "out_tokens": best.get("out_tokens", 0),
                                "reasoning_tokens": best.get("reasoning_tokens", 0)})
                    stats["fsbon"] += 1
                else:
                    rw, rejects, status = step2_rewrite(client, item, args, idx)
                    row.update({"src": "rewrite", "rewrite_status": status,
                                "rewrite_rejects": rejects})
                    if rw is None:
                        row.update({"reasoning": "", "content": "",
                                    "out_tokens": 0, "reasoning_tokens": 0})
                        stats["rewrite_rejected"] += 1
                        if status == "no_reference":
                            stats["no_reference"] += 1
                    else:
                        row.update({"reasoning": rw.get("reasoning", ""),
                                    "content": rw.get("content", ""),
                                    "out_tokens": rw.get("out_tokens", 0),
                                    "reasoning_tokens": rw.get("reasoning_tokens", 0)})
                        stats["rewrite"] += 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                stats["prompts"] += 1
                log(f"  [{stats['prompts']:4d}] {item['id']:40s} -> {row['src']:7s} "
                    f"(n_correct={n_correct}, out={row['out_tokens']})")
            except Exception as e:
                stats["errors"] += 1
                log(f"  [WARN] {item['id']}: {type(e).__name__}: {e}")
    return stats


# ---------------------------------------------------------------------------
# Dry run (CPU self-test, no network, no server)
# ---------------------------------------------------------------------------
DRY_ITEMS = [
    {"id": "dry_fsbon", "cat": "math", "verify": "scalar", "prompt": "Was ist 6 * 7? [DRY]",
     "expected": "42", "lang": "de", "mock": "fsbon"},
    {"id": "dry_rewrite", "cat": "math", "verify": "scalar", "prompt": "Was ist 15 + 27? [DRY]",
     "expected": "42", "lang": "de", "mock": "rewrite"},
    {"id": "dry_runaway", "cat": "math", "verify": "scalar", "prompt": "Was ist 100 - 58? [DRY]",
     "expected": "42", "lang": "de", "mock": "runaway"},
]


def run_dry(args):
    global _MOCK_EXPECT, _MOCK_BRANCH
    _MOCK_EXPECT = {it["prompt"]: it["expected"] for it in DRY_ITEMS}
    _MOCK_BRANCH = {it["prompt"]: it["mock"] for it in DRY_ITEMS}
    with tempfile.TemporaryDirectory(prefix="hint_dry_") as td:
        out_path = os.path.join(td, "dry.jsonl")
        stats = run_generation(args, MockClient(), out_path, pool=DRY_ITEMS,
                               leak_texts=["the dry run must not touch the network"])
        rows = read_jsonl(out_path)
        assert any(r["src"] == "fsbon" for r in rows), "dry run produced no FS-BoN row"
        assert any(r["src"] == "rewrite" and r["content"] for r in rows), "dry run produced no rewrite"
        # Mix builder: exact divisible pools give exact target ratios and 0% raw frontier.
        pools = {c: [{"prompt": f"{c}_{i}", "content": "x", "tokens": 10} for i in range(100)]
                 for c in MIX_RATIOS}
        pools["raw_frontier"] = [{"prompt": "frontier", "content": "x", "tokens": 10}]
        _mix, manifest = build_mix(pools, 1000)
        assert manifest["raw_frontier_ratio"] == 0.0
        assert all(abs(manifest["achieved_ratios"][c] - MIX_RATIOS[c]) < 1e-6 for c in MIX_RATIOS)
        print(f"DRY RUN OK | {stats} | mix={manifest['achieved_ratios']}")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Stage 1.5 student-voice hint-rewrite generator")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--input-jsonl", default="")
    ap.add_argument("--out", default=OUT_JSONL)
    ap.add_argument("--k", type=int, default=K_SAMPLES)
    ap.add_argument("--rewrite-samples", type=int, default=REWRITE_SAMPLES)
    ap.add_argument("--runaway-tokens", type=int, default=RUNAWAY_TOKENS)
    ap.add_argument("--prefix-samples", type=int, default=2)
    ap.add_argument("--prefix-min-hits", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--per-dataset", type=int, default=200)
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--leak-cache", default=LEAK_CACHE)
    ap.add_argument("--leak-max-rows", type=int, default=4000)
    ap.add_argument("--refresh-leak-cache", action="store_true")
    ap.add_argument("--mix-out", default="")
    ap.add_argument("--mix-tokens", type=int, default=1_000_000)
    ap.add_argument("--fsbon-jsonl", default="")
    ap.add_argument("--de-jsonl", default="")
    ap.add_argument("--easy-jsonl", default="")
    ap.add_argument("--heretic-jsonl", default="")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        return run_dry(args)
    client = NefonClient(args.url, args.model, args.timeout)
    stats = run_generation(args, client, args.out)
    print(f"=== HINT-REWRITE GENERATION COMPLETE: {stats} ===")
    if args.mix_out:
        write_mix(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
