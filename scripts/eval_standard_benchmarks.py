#!/usr/bin/env python3
"""Full Industry-Standard Benchmark Suite Runner (OpenAI-compatible HTTP endpoints).

Runs FULL official splits (no toy subsets) for publishable HuggingFace Model Card tables:
  - humaneval       : openai/openai_humaneval (164/164) via isolated python -I subprocess
  - humaneval_plus  : evalplus/humanevalplus (164/164, base + plus oracle tests)
  - ifeval          : google/IFEval (541/541, all 25 official instruction verifiers, strict & loose)
  - aime            : AIME 2024 (30) + AIME 2025 (30) = 60/60 competition math
  - mbpp_plus       : evalplus/mbppplus (378/378, base + plus tests)

Supports --resume (incremental partial JSONL), --thinking-budget, --reasoning-effort,
--compare (paired two-sided exact McNemar), --markdown-table, --list-benchmarks, --self-test.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from typing import Any

# ---------------------------------------------------------------------------
# Dataset fetching (datasets lib first, HF datasets-server REST fallback)
# ---------------------------------------------------------------------------
def _fetch_hf_rest(dataset: str, config: str, split: str, max_rows: int = 2000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < max_rows:
        length = min(100, max_rows - len(rows))
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                    "offset": offset, "length": length})
        url = f"https://datasets-server.huggingface.co/rows?{q}"
        req = urllib.request.Request(url, headers={"User-Agent": "nefon-bench/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def load_hf_rows(dataset: str, config: str | None, split: str, max_rows: int = 2000) -> list[dict[str, Any]]:
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "nefon_bench")
    os.makedirs(cache_dir, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{dataset}__{config or 'default'}__{split}__{max_rows}")
    cache_fp = os.path.join(cache_dir, f"{slug}.json")
    if os.path.exists(cache_fp):
        try:
            cached = json.load(open(cache_fp, encoding="utf-8"))
            if isinstance(cached, list) and cached:
                return cached
        except Exception:
            pass
    try:
        from datasets import load_dataset  # type: ignore
        ds = load_dataset(dataset, config, split=split) if config else load_dataset(dataset, split=split)
        out = [dict(r) for r in ds][:max_rows]
    except Exception:
        out = _fetch_hf_rest(dataset, config or "default", split, max_rows=max_rows)
    if out:
        try:
            json.dump(out, open(cache_fp, "w", encoding="utf-8"), ensure_ascii=False)
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Code extraction & sandbox execution (HumanEval / HumanEval+ / MBPP+)
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str, entry_point: str = "", prompt_prefix: str = "") -> str:
    blocks = _FENCE_RE.findall(text or "")
    cand = blocks[-1] if blocks else (text or "")
    cand = cand.strip("\n")
    if entry_point and re.search(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(", cand):
        # Full function definition emitted: include any imports from prompt_prefix if missing
        prefix_imports = "\n".join(
            ln for ln in (prompt_prefix or "").splitlines()
            if ln.startswith(("import ", "from ")) and ln not in cand
        )
        return (prefix_imports + "\n\n" + cand).strip() if prefix_imports else cand
    if prompt_prefix:
        # Completion-only body: indent if needed
        if cand and not cand.startswith((" ", "\t")):
            cand = "\n".join(("    " + ln if ln.strip() else ln) for ln in cand.splitlines())
        return prompt_prefix + "\n" + cand
    return cand


def run_python_sandbox(script: str, timeout: float = 5.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="he_sbx_") as td:
        fp = os.path.join(td, "run.py")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(script)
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
            err = (p.stderr or p.stdout or f"rc={p.returncode}").strip().splitlines()[-1][:160]
            return False, err
        except subprocess.TimeoutExpired:
            return False, "TimeoutExpired"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"


def grade_humaneval(item: dict[str, Any], content: str) -> tuple[bool, str]:
    code = extract_python_code(content, item["entry_point"], item["raw_prompt"])
    script = f"{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
    return run_python_sandbox(script, timeout=5.0)


_ORACLE_HARNESS = r'''
import json, math, sys

def _eq(a, b, atol):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        if atol and atol > 0:
            return abs(a - b) <= atol
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k], atol) for k in a)
    return a == b

def _run_oracle(ref_fn, cand_fn, inputs, atol):
    for inp in inputs:
        args = inp if isinstance(inp, list) else [inp]
        try:
            exp = ref_fn(*[x for x in args])
        except Exception:
            continue
        got = cand_fn(*[x for x in args])
        if not _eq(got, exp, atol):
            return False
    return True
'''


def grade_evalplus(item: dict[str, Any], content: str) -> tuple[bool, bool, str]:
    """Returns (base_ok, plus_ok, err)."""
    code = extract_python_code(content, item["entry_point"], item.get("raw_prompt", ""))
    ep = item["entry_point"]
    atol = float(item.get("atol") or 1e-6)
    base_inputs = item.get("base_input") or []
    plus_inputs = item.get("plus_input") or []
    ref_code = item.get("ref_code", "")

    # Fast base check first (uses official test if present, else base_input oracle)
    if item.get("test"):
        base_ok, err = run_python_sandbox(f"{code}\n\n{item['test']}\n\ncheck({ep})\n", timeout=5.0)
    elif item.get("test_list"):
        tests = "\n".join(item["test_list"])
        base_ok, err = run_python_sandbox(f"{code}\n\n{tests}\n", timeout=5.0)
    else:
        base_ok, err = True, ""
    if not base_ok:
        return False, False, err

    if not plus_inputs or not ref_code:
        return True, True, ""

    script = (
        f"{_ORACLE_HARNESS}\n"
        f"_ref_ns = {{}}\nexec({ref_code!r}, _ref_ns)\n"
        f"_cand_ns = {{}}\nexec({code!r}, _cand_ns)\n"
        f"_ref_fn = _ref_ns[{ep!r}]\n_cand_fn = _cand_ns[{ep!r}]\n"
        f"assert _run_oracle(_ref_fn, _cand_fn, {base_inputs!r}, {atol!r}), 'base_oracle_fail'\n"
        f"assert _run_oracle(_ref_fn, _cand_fn, {plus_inputs!r}, {atol!r}), 'plus_oracle_fail'\n"
    )
    plus_ok, perr = run_python_sandbox(script, timeout=8.0)
    return True, plus_ok, perr


# ---------------------------------------------------------------------------
# AIME exact integer grading
# ---------------------------------------------------------------------------
def extract_boxed_last(text: str) -> str:
    idx = text.rfind(r"\boxed{")
    if idx < 0:
        return ""
    i = idx + len(r"\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def grade_aime(content: str, expected_int: int) -> bool:
    cand = extract_boxed_last(content or "")
    if not cand:
        nums = re.findall(r"-?\d+", content or "")
        cand = nums[-1] if nums else ""
    m = re.search(r"-?\d+", cand.replace(",", "").replace(" ", ""))
    if not m:
        return False
    try:
        return int(m.group(0)) == int(expected_int)
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Google IFEval: ALL 25 official deterministic instruction verifiers
# ---------------------------------------------------------------------------
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"\b\w+(?:'\w+)?\b", re.UNICODE)
_LANG_STOPWORDS = {
    "en": {"the", "and", "is", "in", "to", "of", "that", "for", "with", "this", "are"},
    "de": {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "für", "auf"},
    "fr": {"le", "la", "les", "de", "des", "et", "est", "dans", "pour", "une", "que"},
    "es": {"el", "la", "los", "las", "de", "que", "en", "por", "para", "con", "una"},
    "it": {"il", "la", "che", "di", "per", "una", "con", "non", "sono", "del"},
    "pt": {"que", "para", "com", "uma", "não", "dos", "das", "por", "como", "mais"},
    "nl": {"het", "een", "van", "dat", "niet", "met", "voor", "zijn", "ook", "naar"},
}


def _cmp_rel(val: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").lower().strip()
    if rel in ("at least", ">=", "more than or equal to"):
        return val >= target
    if rel in ("less than", "<"):
        return val < target
    if rel in ("at most", "<="):
        return val <= target
    if rel in ("exact", "equal", "=="):
        return val == target
    return val >= target


def _detect_lang(text: str) -> str:
    try:
        import langdetect  # type: ignore
        return str(langdetect.detect(text)).split("-")[0].lower()
    except Exception:
        pass
    t = text or ""
    if re.search(r"[\u3040-\u30ff]", t):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", t):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", t):
        return "zh"
    if re.search(r"[\u0400-\u04ff]", t):
        return "ru"
    if re.search(r"[\u0600-\u06ff]", t):
        return "ar"
    if re.search(r"[\u0900-\u097f]", t):
        return "hi"
    words = [w.lower() for w in _WORD_RE.findall(t)]
    best, best_c = "en", -1
    for lang, sw in _LANG_STOPWORDS.items():
        c = sum(1 for w in words if w in sw)
        if c > best_c:
            best, best_c = lang, c
    return best


def verify_ifeval_instruction(inst_id: str, kw: dict[str, Any], resp: str, prompt: str = "") -> bool:
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    text = resp or ""
    low = text.lower()
    words = _WORD_RE.findall(text)

    if inst_id == "punctuation:no_comma":
        return "," not in text

    if inst_id == "detectable_format:number_bullet_lists":
        n = int(kw.get("num_bullets", 1))
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", text)
        return len(bullets) == n

    if inst_id == "detectable_format:constrained_response":
        t = text.strip()
        return any(opt in t for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))

    if inst_id == "detectable_format:number_highlighted_sections":
        n = int(kw.get("num_highlights", 1))
        hl = re.findall(r"\*[^*\n]+\*", text)
        return len(hl) >= n

    if inst_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "Section"))
        n = int(kw.get("num_sections", 1))
        hits = re.findall(rf"(?i)\b{re.escape(spl)}\s+\d+", text)
        return len(hits) >= n

    if inst_id == "detectable_format:json_format":
        t = text.strip()
        m = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", t, re.DOTALL | re.IGNORECASE)
        if m:
            t = m.group(1).strip()
        try:
            json.loads(t)
            return True
        except Exception:
            return False

    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))

    if inst_id == "detectable_content:number_placeholders":
        n = int(kw.get("num_placeholders", 1))
        ph = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(ph) >= n

    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S."))
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(rf"(?mi)(?:^|\n)\s*{pat}", text))

    if inst_id == "length_constraints:number_words":
        return _cmp_rel(len(words), int(kw.get("num_words", 1)), kw.get("relation", "at least"))

    if inst_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", text) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))

    if inst_id == "length_constraints:number_sentences":
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if re.search(r"\w", s)]
        return _cmp_rel(len(sents), int(kw.get("num_sentences", 1)), kw.get("relation", "at least"))

    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        n_p = int(kw.get("num_paragraphs", len(paras)))
        nth = int(kw.get("nth_paragraph", 1))
        fw = str(kw.get("first_word", "")).strip().lower()
        if len(paras) != n_p or nth < 1 or nth > len(paras):
            return False
        pw = _WORD_RE.findall(paras[nth - 1])
        return bool(pw) and pw[0].lower() == fw

    if inst_id == "keywords:existence":
        kws = kw.get("keywords") or []
        return all(re.search(rf"(?i)\b{re.escape(str(k))}\b", text) for k in kws)

    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"(?i)\b{re.escape(word)}\b", text))
        return _cmp_rel(cnt, int(kw.get("frequency", 1)), kw.get("relation", "at least"))

    if inst_id == "keywords:forbidden_words":
        fws = kw.get("forbidden_words") or []
        return all(not re.search(rf"(?i)\b{re.escape(str(w))}\b", text) for w in fws)

    if inst_id == "keywords:letter_frequency":
        ch = str(kw.get("letter", "")).lower()
        cnt = low.count(ch) if ch else 0
        return _cmp_rel(cnt, int(kw.get("let_frequency", 1)), kw.get("let_relation", "at least"))

    if inst_id == "change_case:english_capital":
        return text == text.upper() and any(c.isalpha() for c in text)

    if inst_id == "change_case:english_lowercase":
        return text == text.lower() and any(c.isalpha() for c in text)

    if inst_id == "change_case:capital_word_frequency":
        cap_words = [w for w in words if w.isupper() and any(c.isalpha() for c in w)]
        return _cmp_rel(len(cap_words), int(kw.get("capital_frequency", 1)), kw.get("capital_relation", "at least"))

    if inst_id == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip().lower()
        return text.strip().rstrip("\"' ").lower().endswith(ep)

    if inst_id == "startend:quotation":
        t = text.strip()
        return len(t) >= 2 and t[0] == '"' and t[-1] == '"'

    if inst_id == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat", prompt)).strip().lower()
        return low.strip().startswith(pr)

    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if inst_id == "language:response_language":
        target = str(kw.get("language", "en")).split("-")[0].lower()
        return _detect_lang(text) == target

    return False


def grade_ifeval_item(item: dict[str, Any], content: str) -> dict[str, Any]:
    inst_ids = item["instruction_id_list"]
    kw_list = item["kwargs"]
    prompt = item["prompt"]
    strict_res = [verify_ifeval_instruction(i, k, content, prompt) for i, k in zip(inst_ids, kw_list)]

    # Official Google IFEval loose transformations (8 variants)
    lines = (content or "").splitlines()
    variants = [
        content or "",
        (content or "").replace("*", ""),
        "\n".join(lines[1:]) if len(lines) > 1 else (content or ""),
        "\n".join(lines[:-1]) if len(lines) > 1 else (content or ""),
        "\n".join(lines[1:-1]) if len(lines) > 2 else (content or ""),
    ]
    variants += [v.replace("*", "") for v in variants[2:]]
    loose_res = [
        any(verify_ifeval_instruction(i, k, v, prompt) for v in variants)
        for i, k in zip(inst_ids, kw_list)
    ]
    return {
        "prompt_strict": all(strict_res),
        "prompt_loose": all(loose_res),
        "inst_strict_ok": sum(strict_res),
        "inst_loose_ok": sum(loose_res),
        "inst_total": len(inst_ids),
    }


# ---------------------------------------------------------------------------
# Benchmark builders
# ---------------------------------------------------------------------------
def build_humaneval(limit: int = 0) -> list[dict[str, Any]]:
    rows = load_hf_rows("openai/openai_humaneval", "openai_humaneval", "test", 200)
    items = []
    for r in rows:
        raw = r["prompt"]
        items.append({
            "bench": "humaneval",
            "id": r["task_id"],
            "prompt": (
                "Complete the following Python function. Return only valid Python code "
                "inside a ```python code block (include the function signature and any needed imports).\n\n"
                f"```python\n{raw}\n```"
            ),
            "raw_prompt": raw,
            "entry_point": r["entry_point"],
            "test": r["test"],
        })
    return items[:limit] if limit > 0 else items


def build_humaneval_plus(limit: int = 0) -> list[dict[str, Any]]:
    rows = load_hf_rows("evalplus/humanevalplus", "default", "test", 200)
    items = []
    for r in rows:
        raw = r["prompt"]
        bi = ast.literal_eval(r["base_input"]) if isinstance(r.get("base_input"), str) else (r.get("base_input") or [])
        pi = ast.literal_eval(r["plus_input"]) if isinstance(r.get("plus_input"), str) else (r.get("plus_input") or [])
        items.append({
            "bench": "humaneval_plus",
            "id": r["task_id"],
            "prompt": (
                "Complete the following Python function. Return only valid Python code "
                "inside a ```python code block (include the function signature and any needed imports).\n\n"
                f"```python\n{raw}\n```"
            ),
            "raw_prompt": raw,
            "entry_point": r["entry_point"],
            "test": r.get("test", ""),
            "ref_code": raw + "\n" + (r.get("canonical_solution") or ""),
            "base_input": bi,
            "plus_input": pi,
            "atol": float(r.get("atol") or 1e-6),
        })
    return items[:limit] if limit > 0 else items


def build_mbpp_plus(limit: int = 0) -> list[dict[str, Any]]:
    rows = load_hf_rows("evalplus/mbppplus", "default", "test", 450)
    items = []
    for r in rows:
        tlist = r.get("test_list") or []
        shown = "\n".join(tlist[:3])
        items.append({
            "bench": "mbpp_plus",
            "id": f"mbpp_plus_{r['task_id']}",
            "prompt": (
                f"{r['prompt']}\n\nYour code should pass these tests:\n```python\n{shown}\n```\n\n"
                "Return only a self-contained ```python code block."
            ),
            "raw_prompt": "",
            "entry_point": r.get("entry_point", ""),
            "test_list": tlist,
            "ref_code": r.get("code", ""),
            "base_input": r.get("base_input") or [],
            "plus_input": r.get("plus_input") or [],
            "atol": float(r.get("atol") or 1e-6),
        })
    return items[:limit] if limit > 0 else items


def build_ifeval(limit: int = 0) -> list[dict[str, Any]]:
    rows = load_hf_rows("google/IFEval", "default", "train", 600)
    items = []
    for r in rows:
        items.append({
            "bench": "ifeval",
            "id": f"ifeval_{r['key']}",
            "prompt": r["prompt"],
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": r["kwargs"],
        })
    return items[:limit] if limit > 0 else items


def build_aime(limit: int = 0) -> list[dict[str, Any]]:
    items = []
    r24 = load_hf_rows("HuggingFaceH4/aime_2024", "default", "train", 40)
    for i, r in enumerate(r24):
        items.append({
            "bench": "aime",
            "sub": "aime2024",
            "id": f"aime24_{r.get('id', i)}",
            "prompt": f"{r['problem']}\n\nPut your final integer answer inside \\boxed{{}}.",
            "expected": int(str(r["answer"]).strip()),
        })
    # Try AIME 2025 from opencompass/AIME2025 or MathArena/aime_2025
    r25: list[dict[str, Any]] = []
    for ds_name, cfgs, split in [
        ("opencompass/AIME2025", ["AIME2025-I", "AIME2025-II"], "test"),
        ("MathArena/aime_2025", ["default"], "train"),
    ]:
        try:
            tmp = []
            for cfg in cfgs:
                tmp.extend(load_hf_rows(ds_name, cfg, split, 40))
            if tmp:
                r25 = tmp
                break
        except Exception:
            continue
    for i, r in enumerate(r25):
        prob = r.get("question") or r.get("problem") or ""
        ans = r.get("answer")
        m_ans = re.search(r"-?\d+", str(ans)) if ans is not None else None
        if prob and m_ans:
            items.append({
                "bench": "aime",
                "sub": "aime2025",
                "id": f"aime25_{i + 1}",
                "prompt": f"{prob}\n\nPut your final integer answer inside \\boxed{{}}.",
                "expected": int(m_ans.group(0)),
            })
    return items[:limit] if limit > 0 else items


BENCH_BUILDERS = {
    "humaneval": ("Full HumanEval (164/164, openai/openai_humaneval)", build_humaneval),
    "humaneval_plus": ("Full HumanEval+ (164/164, evalplus/humanevalplus)", build_humaneval_plus),
    "ifeval": ("Full Google IFEval (541/541, 25 deterministic verifiers)", build_ifeval),
    "aime": ("Full AIME 2024 + 2025 (60/60 competition math)", build_aime),
    "mbpp_plus": ("Full MBPP+ (378/378, evalplus/mbppplus)", build_mbpp_plus),
}


# ---------------------------------------------------------------------------
# HTTP client + stats + McNemar + Markdown table
# ---------------------------------------------------------------------------
def call_endpoint(url: str, model: str, prompt: str, max_tokens: int, temperature: float,
                  seed: int, thinking_budget: int, reasoning_effort: str, timeout: int) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    if thinking_budget > 0:
        body["thinking_budget"] = thinking_budget
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = res["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    fin = res["choices"][0].get("finish_reason") or ""
    usage = res.get("usage") or {}
    out_tok = int(usage.get("completion_tokens") or 0)

    decode_tps, spec_avg = 0.0, 0.0
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/stats", timeout=5) as sr:
            recent = (json.loads(sr.read().decode("utf-8")).get("recent") or [])
            if recent:
                decode_tps = float(recent[0].get("decode_tps") or 0.0)
                spec_avg = float(recent[0].get("spec_avg") or 0.0)
                if out_tok == 0:
                    out_tok = int(recent[0].get("out_tokens") or 0)
    except Exception:
        pass
    if out_tok == 0:
        out_tok = max(1, (len(content) + len(reasoning)) // 4)
    if decode_tps == 0.0 and dt > 0:
        decode_tps = out_tok / dt
    tot_ch = max(len(content) + len(reasoning), 1)
    rsn_tok = int(round(out_tok * len(reasoning) / tot_ch)) if reasoning else 0
    return {
        "content": content, "reasoning": reasoning, "finish_reason": fin,
        "out_tokens": out_tok, "reasoning_tokens": rsn_tok,
        "decode_tps": round(decode_tps, 2), "spec_avg": round(spec_avg, 3),
        "wall_sec": round(dt, 3), "cap_hit": fin == "length",
    }


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_b: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_b[r["bench"]].append(r)
    summary: dict[str, Any] = {}
    for b, rs in by_b.items():
        n = len(rs)
        errs = sum(1 for r in rs if r.get("error"))
        avg_out = sum(r["out_tokens"] for r in rs) / max(n, 1)
        avg_rsn = sum(r["reasoning_tokens"] for r in rs) / max(n, 1)
        cap_pct = 100.0 * sum(1 for r in rs if r.get("cap_hit")) / max(n, 1)
        tps = sum(r["decode_tps"] for r in rs) / max(n, 1)
        spec = sum(r["spec_avg"] for r in rs) / max(n, 1)
        entry: dict[str, Any] = {
            "n": n, "errors": errs, "acc": round(100.0 * sum(1 for r in rs if r["pass"]) / max(n, 1), 2),
            "avg_out": round(avg_out, 1), "avg_think": round(avg_rsn, 1),
            "cap_pct": round(cap_pct, 2), "decode_tps": round(tps, 1), "spec_avg": round(spec, 2),
        }
        if b == "ifeval":
            tot_i = max(sum(r.get("inst_total", 0) for r in rs), 1)
            entry["prompt_strict"] = entry["acc"]
            entry["prompt_loose"] = round(100.0 * sum(1 for r in rs if r.get("prompt_loose")) / max(n, 1), 2)
            entry["inst_strict"] = round(100.0 * sum(r.get("inst_strict_ok", 0) for r in rs) / tot_i, 2)
            entry["inst_loose"] = round(100.0 * sum(r.get("inst_loose_ok", 0) for r in rs) / tot_i, 2)
        if b in ("humaneval_plus", "mbpp_plus"):
            entry["base_pass1"] = round(100.0 * sum(1 for r in rs if r.get("base_pass")) / max(n, 1), 2)
            entry["plus_pass1"] = entry["acc"]
        if b == "aime":
            for sub in ("aime2024", "aime2025"):
                sr = [r for r in rs if r.get("sub") == sub]
                if sr:
                    entry[sub] = round(100.0 * sum(1 for r in sr if r["pass"]) / len(sr), 2)
        summary[b] = entry
    return summary


def render_markdown_table(runs: list[dict[str, Any]]) -> str:
    benches = sorted({b for r in runs for b in (r.get("summary") or {})})
    lines = ["| Benchmark | " + " | ".join(r["meta"]["label"] for r in runs) + " |",
             "|---|" + "|".join("---:" for _ in runs) + "|"]
    for b in benches:
        cells = []
        for r in runs:
            s = (r.get("summary") or {}).get(b)
            if not s:
                cells.append("—")
            elif b == "ifeval":
                cells.append(f"**{s['prompt_strict']:.1f}%** (L:{s['prompt_loose']:.1f}%, {s['avg_out']:.0f}t)")
            elif b in ("humaneval_plus", "mbpp_plus"):
                cells.append(f"**{s['plus_pass1']:.1f}%** (base:{s['base_pass1']:.1f}%, {s['avg_out']:.0f}t)")
            else:
                cells.append(f"**{s['acc']:.1f}%** ({s['avg_out']:.0f}t, {s['decode_tps']:.0f} t/s)")
        lines.append(f"| `{b}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Self-test (CPU-only)
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    ok_n, fail_n = 0, 0
    def chk(name: str, cond: bool) -> None:
        nonlocal ok_n, fail_n
        if cond:
            ok_n += 1
        else:
            fail_n += 1
            print(f"  [FAIL] {name}")

    # 1. HumanEval sandbox
    he_item = {"raw_prompt": "def add(a: int, b: int) -> int:\n", "entry_point": "add",
               "test": "def check(fn):\n    assert fn(2, 3) == 5\n    assert fn(-1, 1) == 0\n"}
    chk("he_pass", grade_humaneval(he_item, "```python\ndef add(a, b):\n    return a + b\n```")[0])
    chk("he_fail", not grade_humaneval(he_item, "```python\ndef add(a, b):\n    return a - b\n```")[0])

    # 2. EvalPlus oracle
    ep_item = {"raw_prompt": "def sq(x: int) -> int:\n", "entry_point": "sq",
               "ref_code": "def sq(x: int) -> int:\n    return x * x\n",
               "base_input": [[2], [3]], "plus_input": [[-4], [0]], "atol": 1e-6}
    b_ok, p_ok, _ = grade_evalplus(ep_item, "```python\ndef sq(x):\n    return x * x\n```")
    chk("evalplus_pass", b_ok and p_ok)
    b_ok2, p_ok2, _ = grade_evalplus(ep_item, "```python\ndef sq(x):\n    return x * 2 if x == 2 else (9 if x == 3 else 1)\n```")
    chk("evalplus_catches_plus_fail", b_ok2 and not p_ok2)

    # 3. AIME extractor
    chk("aime_boxed", grade_aime(r"Therefore the answer is \boxed{042}.", 42))
    chk("aime_wrong", not grade_aime(r"\boxed{43}", 42))

    # 4. ALL 25 Google IFEval verifiers (positive + negative)
    ifeval_cases = [
        ("punctuation:no_comma", {}, "Hello world.", "Hello, world."),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "- one\n- two", "- one"),
        ("detectable_format:constrained_response", {}, "My answer is yes.", "Maybe later"),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*a* and *b*", "plain"),
        ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2}, "Section 1\nhi\nSection 2\nbye", "Section 1"),
        ("detectable_format:json_format", {}, '{"a": 1}', "not json"),
        ("detectable_format:title", {}, "<<My Title>>\nBody", "No title"),
        ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Hi [name] at [place]", "Hi Bob"),
        ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Hello.\nP.S. Bye", "Hello."),
        ("length_constraints:number_words", {"num_words": 3, "relation": "at least"}, "one two three four", "one two"),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "p1\n***\np2", "p1 only"),
        ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}, "One. Two.", "One."),
        ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"}, "First para.\n\nSecond para.", "First.\n\nOther."),
        ("keywords:existence", {"keywords": ["alpha", "beta"]}, "Alpha and beta.", "Alpha only."),
        ("keywords:frequency", {"keyword": "cat", "frequency": 2, "relation": "at least"}, "cat and cat", "one cat"),
        ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "good text", "bad text"),
        ("keywords:letter_frequency", {"letter": "e", "let_frequency": 3, "let_relation": "at least"}, "three trees", "cat"),
        ("change_case:english_capital", {}, "ALL CAPS HERE", "Not All Caps"),
        ("change_case:english_lowercase", {}, "all lower here", "Not Lower"),
        ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "BIG DOG runs", "big dog"),
        ("startend:end_checker", {"end_phrase": "the end."}, "Story. The end.", "Story."),
        ("startend:quotation", {}, '"Quoted response."', "Unquoted."),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi"}, "Say hi! Hello there.", "Hello there."),
        ("combination:two_responses", {}, "First answer.\n******\nSecond answer.", "Only one."),
        ("language:response_language", {"language": "de"}, "Das ist eine klare Antwort auf Deutsch mit vielen Wörtern.", "This is clearly an English response with many words."),
    ]
    for iid, kw, pos, neg in ifeval_cases:
        chk(f"ifeval_pos_{iid}", verify_ifeval_instruction(iid, kw, pos))
        chk(f"ifeval_neg_{iid}", not verify_ifeval_instruction(iid, kw, neg))

    # 5. Markdown table render
    md = render_markdown_table([{"meta": {"label": "A"}, "summary": {"humaneval": {"acc": 90.0, "avg_out": 150.0, "decode_tps": 210.0}}}])
    chk("md_table", "| `humaneval` |" in md and "90.0%" in md)
    print(f"SELF-TEST: {ok_n} passed, {fail_n} failed")
    return 0 if fail_n == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Full Industry Benchmark Runner (HumanEval/HE+/IFEval/AIME/MBPP+)")
    ap.add_argument("--url", default="http://127.0.0.1:4469")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--benchmarks", default="humaneval,ifeval,aime")
    ap.add_argument("--out", default="std_bench_out.json")
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--thinking-budget", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="0=full official split")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compare", default="", help="Comma-separated JSON paths for paired comparison & table")
    ap.add_argument("--markdown-table", default="")
    ap.add_argument("--list-benchmarks", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.list_benchmarks:
        for k, (desc, _) in BENCH_BUILDERS.items():
            print(f"  {k:16s} : {desc}")
        return 0
    if args.self_test:
        return run_self_test()

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    items: list[dict[str, Any]] = []
    for b in benches:
        if b not in BENCH_BUILDERS:
            sys.exit(f"Unknown benchmark: {b}")
        print(f"[load] {b} ...", flush=True)
        loaded = BENCH_BUILDERS[b][1](args.limit)
        print(f"[load] {b}: {len(loaded)} items", flush=True)
        items.extend(loaded)

    partial_path = args.out + ".partial.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if args.resume and os.path.exists(partial_path):
        with open(partial_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    done_map[f"{rec['bench']}::{rec['id']}"] = rec
        print(f"[resume] loaded {len(done_map)} completed items from {partial_path}", flush=True)

    t_start = time.time()
    records: list[dict[str, Any]] = []
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pf = open(partial_path, "a", encoding="utf-8")
    try:
        for idx, it in enumerate(items):
            key = f"{it['bench']}::{it['id']}"
            if key in done_map:
                records.append(done_map[key])
                continue
            try:
                r = call_endpoint(
                    args.url, args.model, it["prompt"], args.max_tokens, args.temperature,
                    args.seed + idx, args.thinking_budget, args.reasoning_effort, args.timeout,
                )
                err = ""
            except Exception as e:
                r = {"content": "", "reasoning": "", "finish_reason": "error", "out_tokens": 0,
                     "reasoning_tokens": 0, "decode_tps": 0.0, "spec_avg": 0.0, "wall_sec": 0.0, "cap_hit": False}
                err = f"{type(e).__name__}: {e}"

            rec: dict[str, Any] = {
                "bench": it["bench"], "id": it["id"], "sub": it.get("sub", ""),
                "pass": False, "error": err, **r,
            }
            if not err:
                b = it["bench"]
                if b == "humaneval":
                    ok, gerr = grade_humaneval(it, r["content"])
                    rec["pass"], rec["grade_err"] = ok, gerr
                elif b in ("humaneval_plus", "mbpp_plus"):
                    bok, pok, gerr = grade_evalplus(it, r["content"])
                    rec["base_pass"], rec["pass"], rec["grade_err"] = bok, pok, gerr
                elif b == "ifeval":
                    g = grade_ifeval_item(it, r["content"])
                    rec.update(g)
                    rec["pass"] = g["prompt_strict"]
                elif b == "aime":
                    rec["pass"] = grade_aime(r["content"], it["expected"])
            records.append(rec)
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                pf.flush()
                b_cur = it["bench"]
                b_rs = [x for x in records if x["bench"] == b_cur]
                b_acc = 100.0 * sum(1 for x in b_rs if x["pass"]) / max(len(b_rs), 1)
                print(f"  [{idx+1:4d}/{len(items)}] {b_cur:14s} running_acc={b_acc:5.1f}% "
                      f"last={'PASS' if rec['pass'] else 'FAIL'} out={rec['out_tokens']:4d} tps={rec['decode_tps']:5.1f}", flush=True)
    finally:
        pf.close()

    summary = summarize_results(records)
    out_obj = {
        "meta": {
            "label": args.label, "url": args.url, "model": args.model,
            "benchmarks": benches, "reasoning_effort": args.reasoning_effort,
            "thinking_budget": args.thinking_budget, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "seed": args.seed,
            "wall_sec": round(time.time() - t_start, 1),
            "timestamp": time.strftime("%F %T"),
        },
        "summary": summary,
        "items": records,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print("\n=== FULL INDUSTRY BENCHMARK SUMMARY ===", flush=True)
    for b, s in summary.items():
        print(f"  {b:15s}: {json.dumps(s)}", flush=True)

    runs = []
    if args.compare:
        for cp in [x.strip() for x in args.compare.split(",") if x.strip()]:
            if os.path.exists(cp):
                runs.append(json.load(open(cp, encoding="utf-8")))
    runs.append(out_obj)
    md = render_markdown_table(runs)
    print("\n" + md, flush=True)
    if args.markdown_table:
        with open(args.markdown_table, "w", encoding="utf-8") as f:
            f.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
