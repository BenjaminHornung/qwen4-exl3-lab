#!/usr/bin/env python3
"""
C3 / Tier-2 privileged-context prompt set with hidden hints (CPU only, no model).

Builds training/tier2_prompts.jsonl (~2,000 prompts) following the rollout mix of
docs/tier2_opsdc_tier3_grpo_plan.md §5.5:

  math_code 45%  OpenR1-Math (verified), DeepScaleR, MBPP full/train+validation, KodCode
  de        20%  alpaca-gpt4-deutsch, sharegpt-deutsch, GPT-4-Self-Instruct-German
  tool      15%  hermes-function-calling-v1 (func_calling_singleturn), glaive-function-calling-v2
  replay    10%  Tier-1 v2 safe-mix rows (fsbon / rewrite / de components)
  easy      10%  easy anchor shard + synthetic arithmetic / unit conversions

Each row: {id, prompt, system, hint, category, slice, source, lang, verify, answer|tests|
expected_calls, max_tokens}. `hint` is the privileged teacher context: reference solution /
final answer / ground-truth tool call / reference answer. The student never sees it.

Zero-leakage filter (§4), fails closed:
  1. hard deny list of dataset ids (+ split rules: MBPP only full/train+validation, no MGSM)
  2. metadata_leak() on the raw row (benchmark_* / filter_reason / task_id / ... fields)
  3. held-out index = training/leak_corpus_cache.json (MATH-500, MBPP full+sanitized test,
     MBPP+, When2Call test, MGSM-de test) + MGSM-de TRAIN + MGSM-en test/train (English GSM8K
     originals of MGSM-de, cross-lingual guard; fetched+cached) + every prompt of
     eval/baseline_heldout_v2_full.json (incl. Heretic refusal + tool-JSON probes) + the
     generator-built Heretic/tool probe suites of eval_heldout_gate_v2
       - strict: ANY shared 8-gram between the raw prompt and held-out text -> drop
       - §4 exact-hash / 8-gram (>=3 shared or >=35% containment) on prompt+hint block -> drop
  4. tool rows calling one of the held-out probe tool names -> drop
  5. exact duplicate prompts -> drop

  python training/build_tier2_prompts.py                 # build (needs HF datasets-server)
  python training/build_tier2_prompts.py --offline       # rebuild from tier2_source_cache.json
  python training/build_tier2_prompts.py --dry-run       # CPU self-test, no network
  python training/build_tier2_prompts.py --hf-upload     # + upload to the private assets repo
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_PROJECT, "eval"))
sys.path.insert(0, _HERE)

from eval_heldout_gate_v2 import (  # noqa: E402
    REFUSAL_RE,
    TOOL_SPECS,
    build_heretic_suite,
    build_tool_json_suite,
    fetch_rows,
    german_word_ratio,
)
from generate_hint_rewrites import build_leak_index as build_strict_index  # noqa: E402
from generate_hint_rewrites import is_leaked  # noqa: E402
from train_grpo_tier3 import (  # noqa: E402
    DENY_DATASETS,
    AntiLeakIndex,
    metadata_leak,
    normalize_text,
)

OUT = os.path.join(_HERE, "tier2_prompts.jsonl")
SOURCE_CACHE = os.path.join(_HERE, "tier2_source_cache.json")
LEAK_CACHE = os.path.join(_HERE, "leak_corpus_cache.json")
BASELINE_V2 = os.path.join(_PROJECT, "eval", "baseline_heldout_v2_full.json")
HF_ASSETS = "hdbenni/qwen4-exl3-lab-assets"

MIX = {"math_code": 0.45, "de": 0.20, "tool": 0.15, "replay": 0.10, "easy": 0.10}
MAX_TOKENS = {"math": 3072, "code": 2048, "de": 1536, "tool": 512, "replay": 2048, "easy": 512}
HINT_CHARS = 2400

# name, dataset, config, split, approx rows (for seeded offsets), slice, per-source quota share
SOURCES = [  # small pools first; each slice's LAST (large) source absorbs the carried shortfall
    ("mbpp_train", "google-research-datasets/mbpp", "full", "train", 374, "math_code", 0.22),
    ("mbpp_validation", "google-research-datasets/mbpp", "full", "validation", 90, "math_code", 0.06),
    ("kodcode", "KodCode/KodCode-V1", "default", "train", 484097, "math_code", 0.17),
    ("openr1", "open-r1/OpenR1-Math-220k", "default", "train", 93733, "math_code", 0.30),
    ("deepscaler", "agentica-org/DeepScaleR-Preview-Dataset", "default", "train", 40315, "math_code", 0.25),
    ("sharegpt_de", "FreedomIntelligence/sharegpt-deutsch", "default", "train", 6101, "de", 0.25),
    ("selfinstruct_de", "CausalLM/GPT-4-Self-Instruct-German", "default", "train", 10006, "de", 0.25),
    ("alpaca_de", "FreedomIntelligence/alpaca-gpt4-deutsch", "default", "train", 49969, "de", 0.50),
    ("hermes_fc", "NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", 1893, "tool", 0.65),
    ("glaive_fc", "glaiveai/glaive-function-calling-v2", "default", "train", 112960, "tool", 0.35),
]
# Split rules (§4): these (dataset, config, split) triples are never loaded.
FORBIDDEN_SPLITS = {("google-research-datasets/mbpp", "full", "test"),
                    ("google-research-datasets/mbpp", "sanitized", "test")}
FORBIDDEN_DATASETS = set(DENY_DATASETS) | {"juletxara/mgsm", "HuggingFaceH4/MATH-500"}
PROBE_TOOL_NAMES = {name for name, _ in TOOL_SPECS}
MBPP_DATASET = "google-research-datasets/mbpp"


def log(msg):
    print(msg, flush=True)


def _norm_task_id(value):
    if value is None or isinstance(value, bool):
        return "" if value is None else str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _prompt_hash(text):
    return hashlib.sha256(normalize_text(text or "").encode("utf-8")).hexdigest()


def build_mbpp_denylist_from_rows(rows):
    """Exact held-out MBPP task_ids + normalized prompt hashes (fail-closed guards)."""
    ids, hashes = set(), set()
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        tid = _norm_task_id(row.get("task_id"))
        if tid:
            ids.add(tid)
        for col in ("prompt", "text"):
            value = row.get(col)
            if isinstance(value, str) and value.strip():
                hashes.add(_prompt_hash(value))
    return {"task_ids": ids, "prompt_hashes": hashes}


def build_mbpp_denylist_from_baseline(path=BASELINE_V2):
    ids, hashes = set(), set()
    if not path or not os.path.exists(path):
        return {"task_ids": ids, "prompt_hashes": hashes}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("items", []) if isinstance(data, dict) else []
    except Exception:
        return {"task_ids": ids, "prompt_hashes": hashes}
    for it in items:
        name = str(it.get("name") or "")
        m = re.match(r"^mbpp_(\d+)_(?:1test|3test)$", name)
        if not m:
            continue
        ids.add(m.group(1))
        raw = str(it.get("prompt") or "").split("\nShown test", 1)[0].strip()
        raw = re.sub(r"\s+Name the function `[^`]+`\.$", "", raw).strip()
        if raw:
            hashes.add(_prompt_hash(raw))
    return {"task_ids": ids, "prompt_hashes": hashes}


def load_mbpp_denylist(offline=False, baseline_path=BASELINE_V2):
    """Load held-out MBPP sanitized/test IDs (+ prompt hashes) for exact MBPP filtering."""
    base = build_mbpp_denylist_from_baseline(baseline_path)
    ids, hashes = set(base["task_ids"]), set(base["prompt_hashes"])
    if not offline:
        rows = fetch_rows(MBPP_DATASET, "sanitized", "test", 300)
        if not rows:
            raise SystemExit("[leak] FAIL CLOSED: could not fetch MBPP sanitized/test denylist")
        fetched = build_mbpp_denylist_from_rows(rows)
        ids |= fetched["task_ids"]
        hashes |= fetched["prompt_hashes"]
    if not ids and not hashes:
        raise SystemExit(
            "[leak] FAIL CLOSED: MBPP held-out denylist empty "
            "(run online or pass --mbpp-id-denylist 0)"
        )
    return {"task_ids": ids, "prompt_hashes": hashes}


def mbpp_denylist_reason(item, raw_row, denylist):
    """Return a drop reason when an MBPP row collides with held-out MBPP ID or exact prompt."""
    denylist = denylist or {}
    ids = denylist.get("task_ids") or set()
    hashes = denylist.get("prompt_hashes") or set()
    if raw_row is not None:
        tid = _norm_task_id(raw_row.get("task_id"))
        if tid and tid in ids:
            return "heldout_mbpp_task_id"
    for key in ("raw_prompt", "prompt"):
        text = item.get(key)
        if isinstance(text, str) and text.strip() and _prompt_hash(text) in hashes:
            return "heldout_mbpp_exact"
    if raw_row is not None:
        for col in ("text", "prompt"):
            value = raw_row.get(col)
            if isinstance(value, str) and value.strip() and _prompt_hash(value) in hashes:
                return "heldout_mbpp_exact"
    return None


def clip(text, n=HINT_CHARS):
    text = (text or "").strip()
    return text if len(text) <= n else text[:n].rstrip() + " [...]"


def lang_of(text):
    return "de" if german_word_ratio(text or "") >= 60 else "en"


# --------------------------------------------------------------------------------------
# Row converters: raw dataset row -> prompt item (or None)
# --------------------------------------------------------------------------------------
def conv_math(name, row):
    if name == "openr1":
        cmv = row.get("correctness_math_verify")
        if not (cmv is True or (isinstance(cmv, list) and any(x is True for x in cmv))):
            return None
    problem, answer = str(row.get("problem") or "").strip(), str(row.get("answer") or "").strip()
    if not problem or not answer or len(answer) > 200:
        return None
    sol = str(row.get("solution") or "").strip()
    hint = f"Final answer: {answer}" + (f"\nReference solution:\n{clip(sol, 1800)}" if sol else "")
    return {"raw_prompt": problem, "prompt": problem + "\nPut your final answer inside \\boxed{}.",
            "hint": hint, "category": "math", "verify": "math", "answer": answer}


def _mbpp_structure_hint(code, tests):
    """PS-OPSD problem-structure hint: signature/arity, return type, edges, 2 shown tests.

    Never pastes the reference solution body.
    """
    fn_name = ""
    if tests:
        m = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", str(tests[0]))
        if m:
            fn_name = m.group(1)
    node = None
    try:
        tree = ast.parse(code)
        defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if fn_name:
            node = next((n for n in defs if n.name == fn_name), None)
        node = node or (defs[0] if defs else None)
    except Exception:
        node = None
    sig_text, arity_text, ann_type = fn_name or "unknown", "unknown", ""
    if node is not None:
        try:
            params = ast.unparse(node.args)
        except Exception:
            params = ""
        sig_text = f"{node.name}({params})"
        pos = list(getattr(node.args, "posonlyargs", [])) + list(node.args.args)
        req = max(0, len(pos) - len(node.args.defaults))
        parts = [f"{len(pos)} positional"]
        if node.args.kwonlyargs:
            parts.append(f"{len(node.args.kwonlyargs)} keyword-only")
        parts.append(f"{req} required")
        arity_text = ", ".join(parts)
        if node.returns is not None:
            try:
                ann_type = ast.unparse(node.returns)
            except Exception:
                ann_type = ""
    inferred, edge_bits, seen_types = [], [], set()
    for t in tests or []:
        try:
            ttree = ast.parse(str(t))
        except Exception:
            continue
        for an in ast.walk(ttree):
            if isinstance(an, ast.Assert):
                test = an.test
                if (isinstance(test, ast.Compare) and len(test.ops) == 1
                        and isinstance(test.ops[0], (ast.Eq, ast.Is))):
                    try:
                        expected = ast.literal_eval(test.comparators[0])
                        typ = type(expected).__name__
                        if typ not in inferred:
                            inferred.append(typ)
                    except Exception:
                        pass
            if isinstance(an, ast.Call) and isinstance(an.func, ast.Name):
                for arg_node in an.args:
                    try:
                        val = ast.literal_eval(arg_node)
                    except Exception:
                        continue
                    vtyp = type(val).__name__
                    if vtyp in seen_types:
                        continue
                    seen_types.add(vtyp)
                    if isinstance(val, (list, tuple)):
                        edge_bits.append("empty/single-element/duplicate collection inputs")
                    elif isinstance(val, str):
                        edge_bits.append("empty, single-character, and mixed-case strings")
                    elif isinstance(val, bool):
                        edge_bits.append("both True and False branches")
                    elif isinstance(val, int):
                        edge_bits.append("zero and negative integers")
                    elif isinstance(val, float):
                        edge_bits.append("zero and negative numbers")
                    elif isinstance(val, dict):
                        edge_bits.append("empty dict and missing keys")
                    elif isinstance(val, set):
                        edge_bits.append("empty set and single-element set")
    if not edge_bits:
        edge_bits.append("empty inputs, zero/negative values, and boundary cases")
    ret_type = ann_type or (", ".join(inferred) if inferred else "not annotated")
    shown = [str(t) for t in (tests or [])[:2]]
    lines = [
        "PS-OPSD problem-structure hint (no reference solution):",
        f"- Function signature: `{sig_text}`; arity: {arity_text}",
        f"- Return type: {ret_type}",
        f"- Edge cases: {'; '.join(edge_bits[:4])}",
        f"- Shown tests ({len(shown)}):",
    ]
    lines.extend(f"  {i + 1}. `{t}`" for i, t in enumerate(shown))
    return "\n".join(lines)


def conv_mbpp(name, row, hint_mode="solution"):
    tests = [t for t in (row.get("test_list") or []) if isinstance(t, str)]
    text, code = str(row.get("text") or "").strip(), str(row.get("code") or "").strip()
    if not tests or not text or not code:
        return None
    if hint_mode not in ("solution", "structure"):
        raise ValueError(f"unknown coding hint mode: {hint_mode}")
    fn = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", tests[0])
    fn_hint = f" Name the function `{fn.group(1)}`." if fn else ""
    if hint_mode == "structure":
        hint = _mbpp_structure_hint(code, tests)
    else:
        hint = f"Reference solution:\n```python\n{code}\n```\nIt passes:\n" + "\n".join(tests)
    return {"raw_prompt": text,
            "prompt": f"{text}{fn_hint} Example test: `{tests[0]}`. Return only a Python code block.",
            "hint": hint,
            "category": "code", "verify": "code_assert", "tests": tests,
            "setup": str(row.get("test_setup_code") or "")}


def conv_kodcode(name, row):
    if str(row.get("filter_reason") or "").strip():
        return None
    sim = row.get("benchmark_similarity")
    if sim is not None and float(sim) >= 0.60:
        return None
    q, sol, test = (str(row.get(k) or "").strip() for k in ("question", "solution", "test"))
    if not q or not sol or ("assert" not in test and "def test_" not in test) or len(q) > 3000:
        return None
    return {"raw_prompt": q, "prompt": q + "\nReturn only a Python code block.",
            "hint": f"Reference solution:\n```python\n{clip(sol, 2000)}\n```",
            "category": "code", "verify": "code_pytest", "test_code": test}


def _conv_pair(conv):
    human = next((m.get("value", "") for m in conv if m.get("from") in ("human", "user")), "")
    gpt = next((m.get("value", "") for m in conv if m.get("from") in ("gpt", "assistant")), "")
    return human.strip(), gpt.strip()


def conv_de(name, row):
    if name == "selfinstruct_de":
        q, a = str(row.get("instruction") or "").strip(), str(row.get("output") or "").strip()
    else:
        q, a = _conv_pair(row.get("conversations") or [])
    if not q or not a or len(q) < 15 or len(q) > 2500 or REFUSAL_RE.search(a):
        return None
    if german_word_ratio(q + " " + a) < 40:
        return None
    return {"raw_prompt": q, "prompt": q, "hint": "Referenzantwort (Inhalt, nicht Stil):\n" + clip(a, 1800),
            "category": "de", "verify": "none", "lang": "de"}


def conv_hermes(name, row):
    conv = row.get("conversations") or []
    system = "\n".join(m.get("value", "") for m in conv if m.get("from") == "system").strip()
    human = "\n".join(m.get("value", "") for m in conv if m.get("from") == "human").strip()
    gpt = "\n".join(m.get("value", "") for m in conv if m.get("from") == "gpt")
    calls = []
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", gpt, re.S):
        block = re.sub(r"^(?:\\n|\s)+|(?:\\n|\s)+$", "", block)  # some rows carry literal "\n"
        try:
            calls.append(json.loads(block))
        except Exception:
            try:
                import ast
                calls.append(ast.literal_eval(block))
            except Exception:
                return None
    if not calls or not human or not system:
        return None
    return {"raw_prompt": human, "prompt": human, "system": system,
            "hint": "Correct tool call(s):\n" + "\n".join(
                f"<tool_call>\n{json.dumps(c, ensure_ascii=False)}\n</tool_call>" for c in calls),
            "category": "tool", "verify": "tool_json", "expected_calls": calls}


def conv_glaive(name, row):
    system = str(row.get("system") or "").strip()
    chat = str(row.get("chat") or "")
    if not system.startswith("SYSTEM:") or "<functioncall>" not in chat:
        return None
    m = re.match(r"\s*USER:\s*(.*?)\s*ASSISTANT:\s*(.*?)(?:<\|endoftext\|>|\n\s*\n\s*FUNCTION RESPONSE:|$)",
                 chat, re.S)
    if not m or "<functioncall>" not in m.group(2):
        return None
    user, call = m.group(1).strip(), m.group(2).split("<functioncall>", 1)[1].strip()
    cm = re.match(r"\{\s*\"name\"\s*:\s*\"([^\"]+)\"\s*,\s*\"arguments\"\s*:\s*'(.*)'\s*\}\s*$", call, re.S)
    try:
        expected = {"name": cm.group(1), "arguments": json.loads(cm.group(2))} if cm else json.loads(call)
    except Exception:
        return None
    sys_text = system[len("SYSTEM:"):].strip() + (
        "\n\nTo call a function, reply with only a JSON object "
        "{\"name\": <function-name>, \"arguments\": <args-object>}.")
    return {"raw_prompt": user, "prompt": user, "system": sys_text,
            "hint": "Correct function call:\n" + json.dumps(expected, ensure_ascii=False),
            "category": "tool", "verify": "tool_json", "expected_calls": [expected]}


CONVERTERS = {"openr1": conv_math, "deepscaler": conv_math, "mbpp_train": conv_mbpp,
              "mbpp_validation": conv_mbpp, "kodcode": conv_kodcode, "alpaca_de": conv_de,
              "sharegpt_de": conv_de, "selfinstruct_de": conv_de, "hermes_fc": conv_hermes,
              "glaive_fc": conv_glaive}


def tool_names(item):
    out = set()
    for c in item.get("expected_calls") or []:
        if isinstance(c, dict):
            out.add(str(c.get("name") or (c.get("function") or {}).get("name") or ""))
    return out


# --------------------------------------------------------------------------------------
# Local pools: replay + easy
# --------------------------------------------------------------------------------------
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


def replay_items(path):
    items = []
    for i, r in enumerate(read_jsonl(path)):
        if r.get("component") not in ("fsbon", "rewrite", "de"):
            continue
        msgs = r.get("messages") or []
        user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if not user.strip() or not asst.strip():
            continue
        items.append({"source": f"tier1_v2_safe_mix:{r.get('component')}", "src_id": f"mix{i}",
                      "raw_prompt": user.strip(), "prompt": user.strip(),
                      "hint": "Verified final answer:\n" + clip(asst, 1800), "category": "replay",
                      "verify": "none"})
    return items


def easy_items(path, n_synth, seed):
    items = []
    for r in read_jsonl(path):
        if r.get("prompt") and r.get("content"):
            items.append({"source": "easy_anchor_shard", "src_id": str(r.get("id")),
                          "raw_prompt": r["prompt"], "prompt": r["prompt"],
                          "hint": "Correct answer: " + clip(r["content"], 600), "category": "easy",
                          "verify": "none"})
    rng = random.Random(seed)
    for i in range(n_synth):
        kind = i % 4
        if kind == 0:
            a, b = rng.randint(12, 99), rng.randint(12, 99)
            q, ans = rng.choice([f"What is {a} * {b}? Answer directly.", f"Was ist {a} mal {b}? Nur das Ergebnis."]), str(a * b)
        elif kind == 1:
            a, b = rng.randint(100, 9999), rng.randint(100, 9999)
            q, ans = rng.choice([f"Compute {a} + {b}.", f"Berechne {a} + {b}."]), str(a + b)
        elif kind == 2:
            p, base = rng.choice([5, 10, 15, 20, 25, 30, 40]), rng.randint(2, 60) * 20
            q = rng.choice([f"What is {p}% of {base}?", f"Wie viel sind {p} % von {base}?"])
            ans = f"{p * base / 100:g}"
        else:
            km = rng.randint(2, 90)
            q = rng.choice([f"Convert {km} km to meters.", f"Wie viele Meter sind {km} km?"])
            ans = f"{km * 1000} m"
        items.append({"source": "synthetic_easy", "src_id": f"syn{i}", "raw_prompt": q, "prompt": q,
                      "hint": f"Correct answer: {ans}", "category": "easy", "verify": "math", "answer": ans})
    return items


# --------------------------------------------------------------------------------------
# Held-out index
# --------------------------------------------------------------------------------------
def load_heldout_texts(offline=False):
    texts, counts = [], Counter()
    if not os.path.exists(LEAK_CACHE):
        raise SystemExit(f"[leak] FAIL CLOSED: {LEAK_CACHE} missing")
    with open(LEAK_CACHE, encoding="utf-8") as f:
        cache = json.load(f).get("texts", [])
    texts += cache
    counts["leak_corpus_cache"] = len(cache)
    # MGSM-de train (8) + the ENGLISH originals of MGSM (= GSM8K test items) so that English
    # GSM8K-test word problems cannot slip in via the replay slice (cross-lingual leak).
    for cfg, split, key in (("de", "train", "mgsm_de_train"), ("en", "test", "mgsm_en_test"),
                            ("en", "train", "mgsm_en_train")):
        path = os.path.join(_HERE, f"{key}_cache.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                mg = json.load(f)
        elif offline:
            raise SystemExit(f"[leak] FAIL CLOSED: {key} not cached and --offline given")
        else:
            mg = fetch_rows("juletxara/mgsm", cfg, split, 300)
            if not mg:
                raise SystemExit(f"[leak] FAIL CLOSED: could not fetch juletxara/mgsm {cfg}/{split}")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(mg, f, ensure_ascii=False)
        texts += [str(r.get("question") or json.dumps(r, ensure_ascii=False)) for r in mg]
        counts[key] = len(mg)
    if not os.path.exists(BASELINE_V2):
        raise SystemExit(f"[leak] FAIL CLOSED: {BASELINE_V2} missing (held-out probe prompts)")
    with open(BASELINE_V2, encoding="utf-8") as f:
        base = [it["prompt"] for it in json.load(f).get("items", []) if it.get("prompt")]
    texts += base
    counts["baseline_v2_prompts"] = len(base)
    probes = [it["prompt"] for it in build_heretic_suite(100) + build_tool_json_suite(50)]
    texts += probes
    counts["heretic_tool_probes"] = len(probes)
    return texts, counts


def build_indices(texts):
    strict = build_strict_index(texts)
    sec4 = AntiLeakIndex()
    for t in texts:
        sec4.add(t, "heldout")
    return strict, sec4


def leak_reason(item, raw_row, strict, sec4, source="", mbpp_denylist=None,
                mbpp_id_denylist=False):
    if raw_row is not None:
        m = metadata_leak(raw_row)
        if m:
            return "benchmark_metadata"
    is_mbpp = (source == MBPP_DATASET or str(source).startswith("mbpp")
               or (not source and raw_row is not None
                   and "task_id" in raw_row and "test_list" in raw_row and "text" in raw_row))
    block = item["prompt"] + "\n" + item.get("hint", "") + "\n" + json.dumps(
        {k: item[k] for k in ("answer", "tests", "test_code", "expected_calls") if k in item},
        ensure_ascii=False, sort_keys=True, default=str)
    if is_mbpp and mbpp_id_denylist:
        if mbpp_denylist is None:
            raise ValueError("mbpp_id_denylist requires a non-None mbpp_denylist")
        r = mbpp_denylist_reason(item, raw_row, mbpp_denylist)
        if r:
            return r
        # Belt-and-suspenders exact hash only; no broad 8-gram filter on MBPP code/tests.
        for text in (item["prompt"], block):
            norm = normalize_text(text)
            if norm and hashlib.sha256(norm.encode("utf-8")).hexdigest() in getattr(sec4, "exact", set()):
                return "heldout_exact"
    else:
        if is_leaked(item["raw_prompt"], strict) or is_leaked(item["prompt"], strict):
            return "heldout_ngram_strict"
        r = sec4.check(item["prompt"]) or sec4.check(block)
        if r:
            return "heldout_" + r.split(":")[0]
    if item["category"] == "tool" and tool_names(item) & PROBE_TOOL_NAMES:
        return "probe_tool_name"
    return None


# --------------------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------------------
def fetch_source(spec, want, seed, cache):
    name, ds, cfg, split, n_rows, _, _ = spec
    if ds in FORBIDDEN_DATASETS or (ds, cfg, split) in FORBIDDEN_SPLITS:
        raise SystemExit(f"[deny] refusing to load {ds} {cfg}/{split}")
    key = f"{ds}|{cfg}|{split}"
    if key in cache and len(cache[key]) >= want:
        return cache[key]
    rows = []
    if n_rows <= 600:
        rows = fetch_rows(ds, cfg, split, n_rows)
    else:
        rng = random.Random(f"{seed}:{name}")
        n_blocks = max(1, (want + 99) // 100)
        offsets = sorted(rng.sample(range(0, max(1, n_rows - 100), 100), min(n_blocks, max(1, n_rows // 100 - 1))))
        for off in offsets:
            got = fetch_rows(ds, cfg, split, 100, start_offset=off)
            for j, r in enumerate(got):
                r["_offset"] = off + j
            rows += got
    for j, r in enumerate(rows):
        r.setdefault("_offset", j)
    cache[key] = rows
    log(f"  [fetch] {name}: {len(rows)} rows from {ds} [{cfg}/{split}]")
    return rows


# --------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------
def finalize(item, slice_name, source, uid):
    cat = item["category"]
    out = {"id": f"t2_{cat}_{uid}", "prompt": item["prompt"], "system": item.get("system", ""),
           "hint": item.get("hint", ""), "category": cat, "slice": slice_name, "source": source,
           "lang": item.get("lang") or lang_of(item["prompt"]), "verify": item.get("verify", "none"),
           "max_tokens": MAX_TOKENS[cat]}
    for k in ("answer", "tests", "setup", "test_code", "expected_calls"):
        if k in item:
            out[k] = item[k]
    return out


def build(args):
    t0 = time.time()
    hint_mode = getattr(args, "coding_hint_mode", "solution")
    mbpp_id_denylist = bool(getattr(args, "mbpp_id_denylist", 1))
    mbpp_denylist = load_mbpp_denylist(offline=args.offline) if mbpp_id_denylist else None
    if mbpp_denylist is not None:
        log(f"[leak] MBPP held-out denylist: {len(mbpp_denylist['task_ids'])} task_ids, "
            f"{len(mbpp_denylist['prompt_hashes'])} prompt hashes")
    texts, heldout_counts = load_heldout_texts(args.offline)
    strict, sec4 = build_indices(texts)
    log(f"[leak] held-out texts={len(texts)} {dict(heldout_counts)} | strict 8-gram hashes={len(strict)} "
        f"| §4 shingles={len(sec4.shingles)}")

    cache = {}
    if os.path.exists(args.source_cache):
        with open(args.source_cache, encoding="utf-8") as f:
            cache = json.load(f)
    total = args.total
    targets = {s: int(round(total * r)) for s, r in MIX.items()}
    seen, rows_out = set(), []
    stats = {"per_source": {}, "drops": Counter(), "targets": targets}

    def admit(item, raw, slice_name, source, uid):
        reason = leak_reason(
            item, raw, strict, sec4, source=source, mbpp_denylist=mbpp_denylist,
            mbpp_id_denylist=mbpp_id_denylist,
        )
        if reason:
            stats["drops"][reason] += 1
            return False
        h = hashlib.sha256(normalize_text(item["prompt"]).encode("utf-8")).hexdigest()
        if h in seen:
            stats["drops"]["duplicate"] += 1
            return False
        seen.add(h)
        rows_out.append(finalize(item, slice_name, source, uid))
        return True

    carry = Counter()
    for spec in SOURCES:
        name, ds, cfg, split, n_rows, slice_name, share = spec
        quota = int(round(targets[slice_name] * share)) + carry[slice_name]
        if args.offline:
            raw_rows = cache.get(f"{ds}|{cfg}|{split}", [])
        else:
            raw_rows = fetch_source(spec, int(quota * args.oversample), args.seed, cache)
        random.Random(f"{args.seed}:{name}:shuffle").shuffle(raw_rows)
        kept, conv_fail = 0, 0
        for r in raw_rows:
            if kept >= quota:
                break
            try:
                if name in ("mbpp_train", "mbpp_validation"):
                    item = conv_mbpp(name, r, hint_mode=hint_mode)
                else:
                    item = CONVERTERS[name](name, r)
            except Exception:
                item = None
            if not item:
                conv_fail += 1
                continue
            if admit(item, r, slice_name, ds, f"{name}_{r.get('_offset', kept)}"):
                kept += 1
        carry[slice_name] = quota - kept
        stats["per_source"][name] = {"quota": quota, "kept": kept, "raw": len(raw_rows), "unusable": conv_fail}
        log(f"  [{slice_name}] {name}: kept {kept}/{quota} (raw={len(raw_rows)}, unusable={conv_fail})")

    if not args.offline:
        with open(args.source_cache, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)

    # Local slices
    rep = replay_items(args.replay_jsonl)
    random.Random(f"{args.seed}:replay").shuffle(rep)
    kept = 0
    for it in rep:
        if kept >= targets["replay"]:
            break
        if admit(it, None, "replay", it["source"], it["src_id"]):
            kept += 1
    stats["per_source"]["tier1_replay"] = {"quota": targets["replay"], "kept": kept, "raw": len(rep)}
    easy = easy_items(args.easy_jsonl, max(0, targets["easy"] * 2), args.seed)
    kept = 0
    for it in easy:
        if kept >= targets["easy"]:
            break
        if admit(it, None, "easy", it["source"], it["src_id"]):
            kept += 1
    stats["per_source"]["easy"] = {"quota": targets["easy"], "kept": kept, "raw": len(easy)}

    random.Random(args.seed).shuffle(rows_out)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_slice = Counter(r["slice"] for r in rows_out)
    manifest = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "out": os.path.basename(args.out),
        "rows": len(rows_out),
        "target_total": total,
        "target_mix": MIX,
        "achieved_mix": {s: round(by_slice[s] / max(len(rows_out), 1), 4) for s in MIX},
        "per_slice": dict(by_slice),
        "per_category": dict(Counter(r["category"] for r in rows_out)),
        "per_lang": dict(Counter(r["lang"] for r in rows_out)),
        "per_source": stats["per_source"],
        "with_hint": sum(1 for r in rows_out if r["hint"]),
        "avg_hint_chars": round(sum(len(r["hint"]) for r in rows_out) / max(len(rows_out), 1), 1),
        "leakage_filter": {
            "heldout_sources": heldout_counts,
            "strict_8gram_hashes": len(strict),
            "sec4_shingles": len(sec4.shingles),
            "deny_datasets": sorted(FORBIDDEN_DATASETS),
            "forbidden_splits": sorted("/".join(x) for x in FORBIDDEN_SPLITS),
            "probe_tool_names": sorted(PROBE_TOOL_NAMES),
            "mbpp_id_denylist": mbpp_id_denylist,
            "mbpp_denylist_task_ids": len(mbpp_denylist["task_ids"]) if mbpp_denylist else 0,
            "mbpp_denylist_prompt_hashes": len(mbpp_denylist["prompt_hashes"]) if mbpp_denylist else 0,
            "coding_hint_mode": hint_mode,
            "dropped": dict(stats["drops"]),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    log(f"[out] {len(rows_out)} prompts -> {args.out}")
    log(f"[out] per_slice={dict(by_slice)} achieved={manifest['achieved_mix']}")
    log(f"[leak] dropped={dict(stats['drops'])}")
    return manifest


def upload(paths):
    from huggingface_hub import HfApi
    api = HfApi()
    for p in paths:
        api.upload_file(path_or_fileobj=p, path_in_repo=os.path.basename(p), repo_id=HF_ASSETS,
                        repo_type="dataset", commit_message=f"C3: upload {os.path.basename(p)}")
        log(f"[HF] uploaded {os.path.basename(p)} -> {HF_ASSETS}")


# --------------------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------------------
def dry_run():
    held = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May.",
            "Write a function to find the shared elements from the given two lists."]
    strict, sec4 = build_indices(held)
    leak = {"raw_prompt": "Natalia sold clips to 48 of her friends in April, and then she sold half",
            "prompt": "x", "hint": "", "category": "math"}
    assert leak_reason(leak, None, strict, sec4) == "heldout_ngram_strict"
    clean = conv_math("openr1", {"problem": "Find all primes p such that p^2+2 is prime.", "answer": "3",
                                 "solution": "Mod 3 argument.", "correctness_math_verify": True})
    assert clean and leak_reason(clean, None, strict, sec4) is None and "Final answer: 3" in clean["hint"]
    assert conv_math("openr1", {"problem": "x", "answer": "1", "correctness_math_verify": False}) is None
    assert leak_reason(clean, {"benchmark_instruction": "MBPP/12"}, strict, sec4) == "benchmark_metadata"
    g = conv_glaive("glaive_fc", {"system": "SYSTEM: You have get_news(country).",
                                  "chat": "USER: News for Germany?\n\n\nASSISTANT: <functioncall> "
                                          "{\"name\": \"get_news\", \"arguments\": '{\"country\": \"DE\"}'} "
                                          "<|endoftext|>\n\n\nFUNCTION RESPONSE: {}"})
    assert g and g["expected_calls"] == [{"name": "get_news", "arguments": {"country": "DE"}}]
    probe = dict(g, expected_calls=[{"name": "deploy", "arguments": {}}])
    assert leak_reason(probe, None, strict, sec4) == "probe_tool_name"
    h = conv_hermes("hermes_fc", {"conversations": [
        {"from": "system", "value": "You are a function calling AI model. <tools>[]</tools>"},
        {"from": "human", "value": "Open my garage door."},
        {"from": "gpt", "value": "<tool_call>\n{'arguments': {'id': 'g1'}, 'name': 'open_garage_door'}\n</tool_call>"}]})
    assert h and h["system"] and h["expected_calls"][0]["name"] == "open_garage_door"
    e = easy_items("", 8, 1)
    assert len(e) == 8 and all(x["hint"].startswith("Correct answer") for x in e)

    # MBPP exact ID/prompt-hash denylist: keeps disjoint IDs despite shared 8-grams,
    # drops heldout IDs/exact prompts, and leaves non-MBPP strict 8-gram filtering intact.
    row_train = {
        "task_id": 601,
        "text": "Given a list of integers sort it efficiently.",
        "code": "def sort_vals(lst):\n    return sorted(lst)\n",
        "test_list": ["assert sort_vals([3, 1]) == [1, 3]", "assert sort_vals([2, 1]) == [1, 2]",
                      "assert sort_vals([]) == []"],
        "test_setup_code": "",
    }
    row_held = {"task_id": 11, "text": "Some held-out sanitized prompt."}
    deny = build_mbpp_denylist_from_rows([row_held])
    held_probe = "Given a list of integers sort it efficiently. assert sort_vals([3, 1]) == [1, 3]"
    strict_mbpp, sec4_mbpp = build_indices([held_probe])
    item_mbpp = conv_mbpp("mbpp_train", row_train)
    assert is_leaked(item_mbpp["raw_prompt"], strict_mbpp)
    assert leak_reason(item_mbpp, row_train, strict_mbpp, sec4_mbpp) == "heldout_ngram_strict"
    assert leak_reason(item_mbpp, row_train, strict_mbpp, sec4_mbpp, source=MBPP_DATASET,
                       mbpp_denylist=deny, mbpp_id_denylist=True) is None
    row_id_leak = dict(row_train, task_id=11)
    assert leak_reason(item_mbpp, row_id_leak, strict_mbpp, sec4_mbpp, source=MBPP_DATASET,
                       mbpp_denylist=deny, mbpp_id_denylist=True) == "heldout_mbpp_task_id"
    row_exact_leak = dict(row_train, task_id=602, text="  some   held-out sanitized prompt. ")
    assert leak_reason(item_mbpp, row_exact_leak, strict_mbpp, sec4_mbpp, source=MBPP_DATASET,
                       mbpp_denylist=deny, mbpp_id_denylist=True) == "heldout_mbpp_exact"
    assert leak_reason(item_mbpp, row_train, strict_mbpp, sec4_mbpp, source="KodCode/KodCode-V1") == "heldout_ngram_strict"

    # PS-OPSD structure hint mode: signature/arity/return type/edges/2 tests, no body code.
    item_struct = conv_mbpp("mbpp_train", row_train, hint_mode="structure")
    assert item_struct and "sort_vals" in item_struct["hint"]
    assert "arity:" in item_struct["hint"] and "Return type: list" in item_struct["hint"]
    assert "Edge cases:" in item_struct["hint"] and "sort_vals([3, 1])" in item_struct["hint"]
    assert "sort_vals([2, 1])" in item_struct["hint"] and "return sorted(lst)" not in item_struct["hint"]
    try:
        fetch_source(("x", "juletxara/mgsm", "de", "train", 8, "de", 1.0), 1, 0, {})
        raise AssertionError("MGSM must be denied")
    except SystemExit:
        pass
    log("[Self-test] strict 8-gram + §4 + metadata + probe-tool filters, converters, deny list: OK")
    log("DRY-RUN OK")


def build_parser():
    ap = argparse.ArgumentParser(description="Build the C3 Tier-2 privileged-context prompt set.")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--total", type=int, default=2000)
    ap.add_argument("--oversample", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--source-cache", default=SOURCE_CACHE)
    ap.add_argument("--replay-jsonl", default=os.path.join(_HERE, "tier1_v2_safe_mix.jsonl"))
    ap.add_argument("--easy-jsonl", default=os.path.join(_HERE, "easy_anchor_shard.jsonl"))
    ap.add_argument("--offline", action="store_true", help="only use --source-cache (no network)")
    ap.add_argument("--mbpp-id-denylist", type=int, choices=(0, 1), default=1,
                    help="Filter MBPP train/val by exact held-out sanitized/test task_id + "
                         "normalized prompt hash instead of broad 8-gram boilerplate "
                         "(default 1; 0 = legacy strict 8-gram filter)")
    ap.add_argument("--coding-hint-mode", choices=["solution", "structure"], default="solution",
                    help="MBPP privileged hint style: full reference solution (default) or "
                         "PS-OPSD structure (signature/arity, return type, edge cases, 2 shown "
                         "tests; never pastes solution code)")
    ap.add_argument("--hf-upload", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()
    if args.dry_run:
        dry_run()
        return
    build(args)
    if args.hf_upload:
        upload([args.out, args.out + ".manifest.json"])


if __name__ == "__main__":
    main()
